// Committed state of the inelastic laws, and steps that fail and are retried.
//
// mat.state: every inelastic law is driven through the type-erased Material<> handle
// that the elements use (relation, constitutive site and InelasticUpdate integrator).
// After a committed history, the response at a trial strain A is evaluated, then the
// response at an unrelated strain B, then again at A: stress and tangent must be
// bitwise the same, since evaluation must not touch the committed state. revert()
// discards whatever an evaluation left and must also return the response at A
// bitwise. A commit is not undone by revert(); a committed step is rolled back with a
// copy of the material (as Model::capture_checkpoint does), and restoring the copy
// must return the response at A bitwise.
//
// solve.cutback: two bilinear J2 bars in parallel under one load step. A solve profile
// that allows two Newton iterations cannot take the step at once (the full step needs
// three, one per change of the active set) but takes each half in two. The step is run
// three ways: as two half steps from the start, with bisection after the failed full
// step, and with the requested-step cutback after the failed full step. The failed
// attempt evaluates both bars at trial states beyond the solution of the first half
// (the second bar past yield), so any trace it left in the committed state shows up.
// Displacements, residuals at four probe displacements (which read the committed
// plastic strains and hardening) and the tangent must be bitwise the same.
//
// References: J. C. Simo, T. J. R. Hughes, Computational Inelasticity, Springer (1998),
// on return mapping and on committed and trial states; the bilinear response of
// parallel bars follows from the uniaxial J2 law with linear isotropic hardening.

#include "header_files.hh"
#include "src/elements/TrussElement.hh"
#include "src/materials/constitutive_models/non_lineal/ComponentwiseKentParkConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/CyclicCrackBandConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/FixedCrackBandConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete.hh"
#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/TensileCrackBandDamageConcreteProxy3D.hh"
#include "src/continuum/FiniteStrainDamageRelation.hh"

#include "check.hh"
#include "doctest.h"
#include "record.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

template <int N>
using VecN = Eigen::Matrix<double, N, 1>;

// ── Bitwise comparison ──────────────────────────────────────────────────────────

// Largest absolute difference between two value lists and whether every entry has the
// same bit pattern. A NaN on either side counts as an infinite difference.
struct Gap {
    double max_abs{0.0};
    bool identical{true};
};

Gap compare(const std::vector<double>& a, const std::vector<double>& b) {
    Gap gap;
    if (a.size() != b.size()) {
        return {std::numeric_limits<double>::infinity(), false};
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) {
            gap.identical = false;
        }
        const double d = std::abs(a[i] - b[i]);
        gap.max_abs = std::isnan(d) ? std::numeric_limits<double>::infinity()
                                    : std::max(gap.max_abs, d);
    }
    return gap;
}

// Checks a bitwise equality and records its largest difference against zero.
void check_identical(const char* test, const std::string& quantity, const Gap& gap) {
    INFO(quantity << ": largest difference " << gap.max_abs);
    CHECK(gap.identical);
    fall_n::test::record({test, quantity, gap.max_abs, 0.0, 0.0, "exact (bitwise)"});
}

// ── Strains ─────────────────────────────────────────────────────────────────────

fall_n::mat::Strain<1> strain1(double eps) {
    fall_n::mat::Strain<1> s;
    s.set_components(eps);
    return s;
}

fall_n::mat::Strain<3> strain3(double a, double b, double c) {
    VecN<3> v;
    v << a, b, c;
    fall_n::mat::Strain<3> s;
    s.set_components(v);
    return s;
}

fall_n::mat::Strain<6> strain6(double a, double b, double c, double d, double e, double f) {
    VecN<6> v;
    v << a, b, c, d, e, f;
    fall_n::mat::Strain<6> s;
    s.set_components(v);
    return s;
}

template <std::size_t N>
fall_n::mat::Strain<N> scaled(const fall_n::mat::Strain<N>& s, double factor) {
    fall_n::mat::Strain<N> out;
    if constexpr (N == 1) {
        out.set_components(factor * s.components());
    } else {
        const VecN<static_cast<int>(N)> v = factor * s.components();
        out.set_components(v);
    }
    return out;
}

// ── Material level ──────────────────────────────────────────────────────────────

constexpr char state_test[] = "mat.state";

// Stress components followed by the tangent entries, column by column.
template <typename Policy>
std::vector<double> respond(const fall_n::Material<Policy>& material,
                            const typename Policy::StateVariableT& strain) {
    constexpr std::size_t n = Policy::StateVariableT::num_components;
    const auto stress = material.compute_response(strain);
    const auto tangent = material.tangent(strain);
    std::vector<double> out;
    out.reserve(n + n * n);
    for (std::size_t i = 0; i < n; ++i) out.push_back(stress[i]);
    for (Eigen::Index j = 0; j < tangent.cols(); ++j) {
        for (Eigen::Index i = 0; i < tangent.rows(); ++i) out.push_back(tangent(i, j));
    }
    return out;
}

template <typename Policy>
struct LawCase {
    const char* name;
    fall_n::Material<Policy> material;
    std::vector<typename Policy::StateVariableT> history;  // committed in order
    typename Policy::StateVariableT trial;                 // A
    typename Policy::StateVariableT other;                 // B
};

template <typename Policy>
void check_law(LawCase<Policy> law) {
    INFO("law: " << std::string{law.name});
    auto& material = law.material;
    for (const auto& strain : law.history) {
        material.commit(strain);
    }

    // A, then B, then A: the committed state is read, never written.
    const auto base = respond(material, law.trial);
    static_cast<void>(respond(material, law.other));
    check_identical(state_test, std::string{law.name} + ": response at A after evaluating B",
                    compare(respond(material, law.trial), base));

    // revert() after evaluations returns the committed state.
    static_cast<void>(respond(material, law.other));
    material.revert();
    check_identical(state_test, std::string{law.name} + ": response at A after revert",
                    compare(respond(material, law.trial), base));

    // A commit changes the state; revert() keeps it; a copy taken before restores it.
    const fall_n::Material<Policy> saved = material;
    material.commit(law.other);
    const auto moved = respond(material, law.trial);
    CHECK_FALSE(compare(moved, base).identical);  // otherwise the rollback check is empty
    material.revert();
    CHECK(compare(respond(material, law.trial), moved).identical);
    CHECK(compare(respond(saved, law.trial), base).identical);
    material = saved;
    check_identical(state_test,
                    std::string{law.name} + ": response at A after commit of B and restore",
                    compare(respond(material, law.trial), base));
}

// The section of the fiber-section test: 4 x 6 Kent-Park fibers and four bars.
fall_n::mat::FiberSection3D fiber_section() {
    constexpr double width = 0.30;
    constexpr double depth = 0.50;
    constexpr int ny = 4;
    constexpr int nz = 6;
    const fall_n::mat::KentParkConcreteTensionConfig tension{
        .tensile_strength = 3.0, .softening_multiplier = 10.0, .residual_tangent_ratio = 0.0};
    std::vector<fall_n::mat::Fiber> fibers;
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            const double y = -0.5 * width + (iy + 0.5) * width / ny;
            const double z = -0.5 * depth + (iz + 0.5) * depth / nz;
            fall_n::Material<fall_n::mat::UniaxialMaterial> concrete{
                fall_n::mat::MaterialInstance<fall_n::mat::KentParkConcrete, fall_n::mat::MemoryState>{30.0, tension},
                fall_n::mat::InelasticUpdate{}};
            fibers.emplace_back(y, z, width * depth / (ny * nz), std::move(concrete));
        }
    }
    for (const double y : {-0.11, 0.11}) {
        for (const double z : {-0.21, 0.21}) {
            fall_n::Material<fall_n::mat::UniaxialMaterial> steel{
                fall_n::mat::MaterialInstance<fall_n::mat::MenegottoPintoSteel, fall_n::mat::MemoryState>{200000.0, 420.0, 0.01},
                fall_n::mat::InelasticUpdate{}};
            fibers.emplace_back(y, z, 3.1416e-4, std::move(steel));
        }
    }
    return fall_n::mat::FiberSection3D{30000.0 / 2.4, 5.0 / 6.0, 5.0 / 6.0, 2.8e-3, std::move(fibers)};
}

std::vector<double> section_respond(const fall_n::mat::FiberSection3D& section,
                                    const fall_n::mat::BeamGeneralizedStrain<6, 3>& strain) {
    const auto forces = section.compute_response(strain);
    const auto tangent = section.tangent(strain);
    std::vector<double> out;
    for (std::size_t i = 0; i < 6; ++i) out.push_back(forces[i]);
    for (Eigen::Index j = 0; j < 6; ++j) {
        for (Eigen::Index i = 0; i < 6; ++i) out.push_back(tangent(i, j));
    }
    return out;
}

fall_n::mat::BeamGeneralizedStrain<6, 3> section_strain(const VecN<6>& v) {
    fall_n::mat::BeamGeneralizedStrain<6, 3> e;
    e.set_components(v);
    return e;
}

// ── Two bars in parallel ────────────────────────────────────────────────────────

constexpr char cutback_test[] = "solve.cutback";

// Bars of unit length and area on both sides of the loaded node, E = 1000. Yield
// strains 1e-3 and 4e-3; the hardening modulus H = E / 9 gives the plastic slope
// E H / (E + H) = E / 10. The load F = 7.3 has the closed-form solution
// u = (F - 4.5) / 200 = 0.014, past the yield of both bars.
constexpr double bar_modulus = 1000.0;
constexpr double bar_area = 1.0;
constexpr double first_yield = 1.0;   // stress, strain 1e-3
constexpr double second_yield = 4.0;  // stress, strain 4e-3
constexpr double hardening = bar_modulus / 9.0;
constexpr double load = 7.3;
constexpr double exact_displacement = 0.014;
// The closed form is reached by Newton exactly on the last linear segment; the
// difference is round-off of a few operations on numbers of order 1e-2.
constexpr double closed_form_tol = 1.0e-15;

// With two Newton iterations allowed: the full step from rest predicts u = 3.65e-3
// (second bar still elastic), corrects to 5.82e-3 (second bar yields) and needs a
// third iteration. The first half predicts 1.825e-3 and is exact after the second; the
// second half predicts 4.33e-3 or more (both bars yielded) and is exact after the
// second. Each threshold is passed by at least 8 %, so the outcome is robust.
constexpr int newton_limit = 2;

using TrussModel = Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, 3, MultiElementPolicy>;
using TrussSolver = fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain,
                                              3, MultiElementPolicy>;

fall_n::Material<fall_n::mat::UniaxialMaterial> bar_material(double yield) {
    return fall_n::Material<fall_n::mat::UniaxialMaterial>{fall_n::mat::J2PlasticMaterial1D{bar_modulus, 0.3, yield, hardening},
                                      fall_n::mat::InelasticUpdate{}};
}

struct BarPair {
    fall_n::Domain<3> domain;
    std::unique_ptr<TrussModel> model;
    std::unique_ptr<TrussSolver> solver;

    BarPair() {
        domain.add_node(0, 0.0, 0.0, 0.0);   // loaded node
        domain.add_node(1, -1.0, 0.0, 0.0);
        domain.add_node(2, 1.0, 0.0, 0.0);
        std::array<PetscInt, 2> left{1, 0};
        std::array<PetscInt, 2> right{0, 2};
        domain.make_element<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, left.data());
        domain.make_element<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 1, right.data());
        domain.build();

        std::vector<FEM_Element> elements;
        elements.emplace_back(TrussElement<3>{&domain.cell(0), bar_material(first_yield), bar_area});
        elements.emplace_back(TrussElement<3>{&domain.cell(1), bar_material(second_yield), bar_area});
        model = std::make_unique<TrussModel>(domain, std::move(elements));
        model->fix_node(1);
        model->fix_node(2);
        model->constrain_dof(0, 1);
        model->constrain_dof(0, 2);
        model->setup();
        model->apply_node_force(0, load, 0.0, 0.0);

        solver = std::make_unique<TrussSolver>(model.get());
        solver->set_incremental_logging(false);
        auto profile = fall_n::make_newton_basic_profile("newton_two_iterations");
        profile.max_iterations = newton_limit;
        solver->set_solve_profiles({profile});
    }
};

std::vector<double> values(Vec v) {
    PetscInt n = 0;
    VecGetLocalSize(v, &n);
    const PetscScalar* data = nullptr;
    VecGetArrayRead(v, &data);
    std::vector<double> out(data, data + n);
    VecRestoreArrayRead(v, &data);
    return out;
}

// Final displacement, residuals at four probe displacements and the tangent at the
// solution. The probes reload, unload, reverse and overshoot the committed state.
struct Outcome {
    std::vector<double> displacement;
    std::vector<double> residuals;
    std::vector<double> tangent;
};

Outcome observe(TrussSolver& solver) {
    Outcome out;
    Vec u = solver.solution_vector();
    out.displacement = values(u);
    auto probe = solver.create_global_vector();
    auto residual = solver.create_global_vector();
    for (const double factor : {1.0, 0.5, -1.0, 1.5}) {
        VecCopy(u, probe.get());
        VecScale(probe.get(), factor);
        solver.evaluate_residual_at(probe.get(), residual.get());
        const auto r = values(residual.get());
        out.residuals.insert(out.residuals.end(), r.begin(), r.end());
    }
    auto tangent = solver.create_tangent_matrix();
    solver.evaluate_tangent_at(u, tangent.get());
    PetscInt rows = 0;
    PetscInt cols = 0;
    MatGetSize(tangent.get(), &rows, &cols);
    for (PetscInt i = 0; i < rows; ++i) {
        for (PetscInt j = 0; j < cols; ++j) {
            PetscScalar value = 0.0;
            MatGetValues(tangent.get(), 1, &i, 1, &j, &value);
            out.tangent.push_back(static_cast<double>(value));
        }
    }
    return out;
}

void check_same_path(const char* how, const Outcome& run, const Outcome& direct) {
    check_identical(cutback_test, std::string{how} + ": displacement against the direct path",
                    compare(run.displacement, direct.displacement));
    check_identical(cutback_test,
                    std::string{how} + ": residuals at the probes against the direct path",
                    compare(run.residuals, direct.residuals));
    check_identical(cutback_test, std::string{how} + ": tangent against the direct path",
                    compare(run.tangent, direct.tangent));
}

}  // namespace

TEST_CASE("evaluating an inelastic law without commit leaves its committed state unchanged") {
    SUBCASE("Menegotto-Pinto steel") {
        const double ey = 420.0 / 200000.0;
        check_law<fall_n::mat::UniaxialMaterial>(
            {"Menegotto-Pinto steel",
             fall_n::Material<fall_n::mat::UniaxialMaterial>{fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPintoSteel>{200000.0, 420.0, 0.01},
                                        fall_n::mat::InelasticUpdate{}},
             {strain1(3.0 * ey), strain1(-2.0 * ey)},
             strain1(0.5 * ey),
             strain1(-5.0 * ey)});
    }
    SUBCASE("Kent-Park concrete") {
        const fall_n::mat::KentParkConcreteTensionConfig tension{
            .tensile_strength = 3.0, .softening_multiplier = 10.0,
            .crack_transition_multiplier = 0.25};
        check_law<fall_n::mat::UniaxialMaterial>(
            {"Kent-Park concrete",
             fall_n::Material<fall_n::mat::UniaxialMaterial>{fall_n::mat::InelasticMaterial<fall_n::mat::KentParkConcrete>{30.0, tension},
                                        fall_n::mat::InelasticUpdate{}},
             {strain1(-2.5e-3), strain1(6.0e-4)},
             strain1(-5.0e-4),
             strain1(-4.0e-3)});
    }
    SUBCASE("J2 plasticity, three-dimensional, radial return") {
        const fall_n::mat::Strain<6> p = strain6(4.0e-3, -1.5e-3, -1.0e-3, 1.0e-3, 0.0, 5.0e-4);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"J2 plasticity 3D, radial return",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{fall_n::mat::J2PlasticMaterial3D{200000.0, 0.3, 250.0, 1000.0},
                                                fall_n::mat::InelasticUpdate{}},
             {p, scaled(p, 0.5)},
             scaled(p, 1.2),
             scaled(p, -1.0)});
    }
    SUBCASE("J2 plasticity, three-dimensional, Newton return") {
        using Law = fall_n::mat::PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial, fall_n::mat::VonMises, fall_n::mat::LinearIsotropicHardening,
                                       fall_n::mat::AssociatedFlow, fall_n::mat::StandardYieldFunction,
                                       fall_n::mat::NewtonConsistencyReturnAlgorithm<>>;
        const fall_n::mat::Strain<6> p = strain6(4.0e-3, -1.5e-3, -1.0e-3, 1.0e-3, 0.0, 5.0e-4);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"J2 plasticity 3D, Newton return",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{fall_n::mat::InelasticMaterial<Law>{200000.0, 0.3, 250.0, 1000.0},
                                                fall_n::mat::InelasticUpdate{}},
             {p, scaled(p, 0.5)},
             scaled(p, 1.2),
             scaled(p, -1.0)});
    }
    SUBCASE("J2 plasticity, uniaxial stress") {
        const double ey = 250.0 / 200000.0;
        check_law<fall_n::mat::UniaxialMaterial>(
            {"J2 plasticity uniaxial",
             fall_n::Material<fall_n::mat::UniaxialMaterial>{fall_n::mat::J2PlasticMaterial1D{200000.0, 0.3, 250.0, 20000.0},
                                        fall_n::mat::InelasticUpdate{}},
             {strain1(3.0 * ey), strain1(1.5 * ey)},
             strain1(3.6 * ey),
             strain1(-3.0 * ey)});
    }
    SUBCASE("componentwise Kent-Park 3D") {
        // B crushes every axis past the committed minimum, so its commit moves the
        // compressive envelope that the reloading at A follows. (A tensile B leaves the
        // response at A unchanged: the crack closes and the compressive branch is kept.)
        const fall_n::mat::Strain<6> crushed = strain6(-2.5e-3, -1.0e-3, -1.2e-3, 0.0, 0.0, 0.0);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"componentwise Kent-Park 3D",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                 fall_n::mat::InelasticMaterial<ComponentwiseKentParkConcrete3D>{
                     30.0,
                     fall_n::mat::KentParkConcreteTensionConfig{.tensile_strength = 3.0,
                                                   .softening_multiplier = 10.0},
                     0.2},
                 fall_n::mat::InelasticUpdate{}},
             {crushed, strain6(-1.5e-3, -5.0e-4, -7.0e-4, 0.0, 0.0, 0.0)},
             strain6(-2.2e-3, -9.0e-4, -1.1e-3, 0.0, 0.0, 5.0e-5),
             strain6(-4.0e-3, -2.0e-3, -2.4e-3, 1.0e-4, 0.0, 0.0)});
    }
    SUBCASE("tensile crack-band proxy 3D") {
        const fall_n::mat::Strain<6> opened = strain6(4.0e-4, 5.0e-5, 5.0e-5, 0.0, 0.0, 2.0e-5);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"tensile crack-band proxy 3D",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                 fall_n::mat::InelasticMaterial<TensileCrackBandDamageConcreteProxy3D>{
                     30000.0, 1.0, 0.2, 3.0, 0.1, 100.0},
                 fall_n::mat::InelasticUpdate{}},
             {scaled(opened, 0.5)},
             opened,
             scaled(opened, 2.0)});
    }
    SUBCASE("cyclic crack-band concrete 3D") {
        const fall_n::mat::Strain<6> opened = strain6(4.0e-4, 5.0e-5, 5.0e-5, 0.0, 0.0, 2.0e-5);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"cyclic crack-band concrete 3D",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                 fall_n::mat::InelasticMaterial<fall_n::mat::CyclicCrackBandConcrete3D>{30.0, 30000.0, 0.2, 3.0, 0.1, 100.0},
                 fall_n::mat::InelasticUpdate{}},
             {scaled(opened, 0.5)},
             scaled(opened, 0.25),
             scaled(opened, 2.0)});
    }
    SUBCASE("fixed crack-band concrete 3D") {
        const fall_n::mat::Strain<6> opened = strain6(4.0e-4, 5.0e-5, 4.0e-5, 1.0e-5, 2.0e-5, 3.0e-5);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"fixed crack-band concrete 3D",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                 fall_n::mat::InelasticMaterial<fall_n::mat::FixedCrackBandConcrete3D>{30.0, 30000.0, 0.2, 3.0, 0.1, 100.0},
                 fall_n::mat::InelasticUpdate{}},
             {opened},
             scaled(opened, 0.5),
             scaled(opened, 2.0)});
    }
    SUBCASE("Ko-Bathe plane stress") {
        check_law<fall_n::mat::PlaneMaterial>(
            {"Ko-Bathe plane stress",
             fall_n::Material<fall_n::mat::PlaneMaterial>{fall_n::mat::InelasticMaterial<fall_n::mat::KoBatheConcrete>{21.0}, fall_n::mat::InelasticUpdate{}},
             {strain3(-3.0e-4, -0.9e-4, 0.0)},
             strain3(-1.5e-4, -0.45e-4, 0.0),
             strain3(-1.2e-3, -3.6e-4, 1.0e-4)});
    }
    SUBCASE("Ko-Bathe 3D") {
        const fall_n::mat::Strain<6> crushed = strain6(-6.0e-4, -1.5e-4, -1.5e-4, 0.0, 0.0, 5.0e-5);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"Ko-Bathe 3D",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{fall_n::mat::InelasticMaterial<fall_n::mat::KoBatheConcrete3D>{30.0},
                                                fall_n::mat::InelasticUpdate{}},
             {crushed},
             scaled(crushed, 0.5),
             strain6(3.0e-4, 2.0e-5, 2.0e-5, 0.0, 0.0, 0.0)});
    }
    SUBCASE("finite-strain neo-Hookean damage") {
        const fall_n::mat::Strain<6> loaded = strain6(2.0e-3, -8.0e-4, -6.0e-4, 2.0e-4, 1.0e-4, 4.0e-4);
        check_law<fall_n::mat::ThreeDimensionalMaterial>(
            {"finite-strain neo-Hookean damage",
             fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                 fall_n::mat::NeoHookeanDamageMaterial3D{
                     fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(30000.0, 0.2)},
                 fall_n::mat::InelasticUpdate{}},
             {scaled(loaded, 0.5)},
             scaled(loaded, 0.25),
             scaled(loaded, 1.5)});
    }
    SUBCASE("fiber section of Kent-Park and Menegotto-Pinto fibers") {
        // The section holds its fibers' materials; update() commits them.
        VecN<6> bent;
        bent << -5.0e-4, 6.0e-3, 0.0, 1.0e-4, -5.0e-5, 2.0e-4;
        fall_n::mat::FiberSection3D section = fiber_section();
        section.update(section_strain(0.6 * bent));
        section.update(section_strain(bent));
        const auto trial = section_strain(0.7 * bent);
        const auto other = section_strain(-1.5 * bent);

        const auto base = section_respond(section, trial);
        static_cast<void>(section_respond(section, other));
        check_identical(state_test, "fiber section: response at A after evaluating B",
                        compare(section_respond(section, trial), base));

        const fall_n::mat::FiberSection3D saved = section;
        section.update(other);
        CHECK_FALSE(compare(section_respond(section, trial), base).identical);
        section = saved;
        check_identical(state_test, "fiber section: response at A after commit of B and restore",
                        compare(section_respond(section, trial), base));
    }
}

TEST_CASE("a load step that fails and is retried gives bitwise the direct path") {
    // Direct path: two half steps, each solved within the iteration limit.
    BarPair direct;
    REQUIRE(direct.solver->solve_incremental(2, 0));
    CHECK(direct.solver->last_increment_step_diagnostics().failed_attempt_count == 0);
    const Outcome reference = observe(*direct.solver);
    REQUIRE(reference.displacement.size() == 1);
    MESSAGE("displacement " << reference.displacement[0] << ", closed form "
            << exact_displacement);
    CHECK(std::abs(reference.displacement[0] - exact_displacement) <= closed_form_tol);
    fall_n::test::record({cutback_test, "displacement of the loaded node, two J2 bars in parallel",
                          reference.displacement[0], exact_displacement, closed_form_tol,
                          "closed form of the bilinear response"});

    // The full step does fail within the iteration limit, so the runs below retry it.
    {
        BarPair full;
        CHECK_FALSE(full.solver->solve_incremental(1, 0));
        CHECK(full.solver->last_increment_step_diagnostics().failed_attempt_count == 1);
    }

    // Bisection after the failed step: [0, 1] fails, then [0, 1/2] and [1/2, 1].
    {
        BarPair bisected;
        const bool solved = bisected.solver->solve_incremental(1, 1);
        CHECK(solved);
        const auto& diagnostics = bisected.solver->last_increment_step_diagnostics();
        CHECK(diagnostics.failed_attempt_count == 1);
        CHECK(diagnostics.accepted_substep_count == 2);
        CHECK(diagnostics.max_bisection_level == 1);
        if (solved) check_same_path("bisection", observe(*bisected.solver), reference);
    }

    // Requested-step cutback after the failed step: the increment is halved and the
    // two halves are taken in turn.
    {
        BarPair cut;
        TrussSolver::IncrementAdaptationSettings adaptation;
        adaptation.enabled = true;
        cut.solver->set_increment_adaptation(adaptation);
        const bool solved = cut.solver->solve_incremental(1, 0);
        CHECK(solved);
        const auto& diagnostics = cut.solver->last_increment_step_diagnostics();
        CHECK(diagnostics.failed_attempt_count == 1);
        CHECK(diagnostics.accepted_substep_count == 2);
        if (solved) check_same_path("cutback", observe(*cut.solver), reference);
    }
}
