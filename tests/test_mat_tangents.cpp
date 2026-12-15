// Compares the tangent of each constitutive law in src/materials and
// src/continuum with a central difference of the law's own stress response.
//
// A state is a committed history, replayed with commit(), plus a trial
// strain. The perturbed evaluations use the const response at that history,
// so nothing is committed between them, and the trial strain is never
// committed.
//
// Every law carries one declared class:
//   exact        consistent tangent; relative Frobenius gap <= 1e-6 with a
//                step of 1e-7 times the strain scale of the law;
//   approximate  a stated bound, justified at the test case;
//   secant       secant on purpose; checked for symmetry, positive
//                definiteness and C * strain == stress, and against the
//                difference only on branches where the secant is also the
//                derivative.
//
// Trial strains sit away from every kink of a law (sign changes, crack
// onset, knees, the committed strain that starts a reversal), so no central
// difference straddles two branches.

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/Material.hh"
#include "src/materials/constitutive_models/lineal/ElasticRelation.hh"
#include "src/materials/constitutive_models/lineal/IsotropicRelation.hh"
#include "src/materials/constitutive_models/lineal/MindlinShellSection.hh"
#include "src/materials/constitutive_models/lineal/OrthotropicBilinearConcreteProxy.hh"
#include "src/materials/constitutive_models/lineal/OrthotropicBimodularConcreteProxy.hh"
#include "src/materials/constitutive_models/lineal/TimoshenkoBeamSection.hh"
#include "src/materials/constitutive_models/non_lineal/ComponentwiseKentParkConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/CyclicCrackBandConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/FiberSection.hh"
#include "src/materials/constitutive_models/non_lineal/FixedCrackBandConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/InelasticRelation.hh"
#include "src/materials/constitutive_models/non_lineal/KentParkConcrete.hh"
#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete.hh"
#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/MenegottoPintoSteel.hh"
#include "src/materials/constitutive_models/non_lineal/PlasticityRelation.hh"
#include "src/materials/constitutive_models/non_lineal/TensileCrackBandDamageConcreteProxy3D.hh"
#include "src/continuum/FiniteStrainDamageRelation.hh"
#include "src/continuum/HyperelasticRelation.hh"

namespace {

template <int N>
using VecN = Eigen::Matrix<double, N, 1>;

template <int N>
using MatN = Eigen::Matrix<double, N, N>;

// Central-difference step relative to the strain scale of each law.
constexpr double kRelativeStep = 1.0e-7;

// Relative Frobenius gap accepted from an exact (consistent) tangent.
constexpr double kExactTolerance = 1.0e-6;

// Relative asymmetry accepted from a tangent built to be symmetric.
constexpr double kSymmetryTolerance = 1.0e-10;

[[nodiscard]] VecN<6> voigt6(
    double a, double b, double c, double d, double e, double f)
{
    VecN<6> v;
    v << a, b, c, d, e, f;
    return v;
}

[[nodiscard]] VecN<3> voigt3(double a, double b, double c)
{
    VecN<3> v;
    v << a, b, c;
    return v;
}

[[nodiscard]] fall_n::mat::Strain<1> strain1(double eps)
{
    fall_n::mat::Strain<1> s;
    s.set_components(eps);
    return s;
}

template <typename K>
[[nodiscard]] K kinematic(const VecN<static_cast<int>(K::num_components)>& v)
{
    K k;
    k.set_components(v);
    return k;
}

template <typename Law>
constexpr int dof = static_cast<int>(Law::KinematicT::num_components);

// Central-difference Jacobian of x -> response(x).
template <int N, typename ResponseFn>
[[nodiscard]] MatN<N> central_difference(
    const ResponseFn& response, const VecN<N>& x, double h)
{
    MatN<N> jacobian;
    for (int j = 0; j < N; ++j) {
        VecN<N> plus = x;
        VecN<N> minus = x;
        plus(j) += h;
        minus(j) -= h;
        jacobian.col(j) = (response(plus) - response(minus)) / (2.0 * h);
    }
    return jacobian;
}

// Gap between a value and its reference, relative to the reference size, or
// to a floor when the reference is near zero.
template <typename A, typename B>
[[nodiscard]] double relative_gap(
    const Eigen::MatrixBase<A>& value,
    const Eigen::MatrixBase<B>& reference,
    double floor)
{
    return (value - reference).norm() / std::max(reference.norm(), floor);
}

[[nodiscard]] double relative_gap(double value, double reference, double floor)
{
    return std::abs(value - reference) / std::max(std::abs(reference), floor);
}

template <typename D>
[[nodiscard]] double asymmetry(const Eigen::MatrixBase<D>& C)
{
    return (C - C.transpose()).norm() / std::max(C.norm(), 1.0e-300);
}

template <typename D>
[[nodiscard]] bool positive_definite(const Eigen::MatrixBase<D>& C)
{
    using M = typename D::PlainObject;
    const M symmetric_part = 0.5 * (C + C.transpose());
    const Eigen::SelfAdjointEigenSolver<M> solver(
        symmetric_part, Eigen::EigenvaluesOnly);
    return solver.eigenvalues().minCoeff() > 0.0;
}

// ---------------------------------------------------------------------------
//  Uniaxial laws
// ---------------------------------------------------------------------------

struct UniaxialProbe {
    const char* name;
    std::vector<double> history;  // strains committed in order
    double trial;                 // evaluation strain, never committed
};

template <typename Law>
[[nodiscard]] typename Law::InternalVariablesT replay_uniaxial(
    const Law& law, const std::vector<double>& history)
{
    typename Law::InternalVariablesT state{};
    for (const double eps : history) {
        law.commit(state, strain1(eps));
    }
    return state;
}

template <typename Law>
[[nodiscard]] double uniaxial_difference(
    const Law& law,
    const typename Law::InternalVariablesT& state,
    double eps,
    double h)
{
    const double plus =
        law.compute_response(strain1(eps + h), state).components();
    const double minus =
        law.compute_response(strain1(eps - h), state).components();
    return (plus - minus) / (2.0 * h);
}

template <typename Law>
void check_uniaxial_exact(
    const Law& law,
    const std::vector<UniaxialProbe>& probes,
    double h,
    double floor)
{
    for (const auto& probe : probes) {
        const auto state = replay_uniaxial(law, probe.history);
        const double C = law.tangent(strain1(probe.trial), state)(0, 0);
        const double fd = uniaxial_difference(law, state, probe.trial, h);
        const double gap = relative_gap(C, fd, floor);
        INFO(probe.name << ": tangent " << C << ", difference " << fd
                        << ", relative gap " << gap);
        CHECK(gap <= kExactTolerance);
    }
}

// ---------------------------------------------------------------------------
//  Path-independent laws
// ---------------------------------------------------------------------------

template <typename Law>
struct StrainPoint {
    const char* name;
    VecN<dof<Law>> strain;
};

template <typename Law>
void check_stateless_exact(
    const Law& law,
    const std::vector<StrainPoint<Law>>& points,
    double h,
    double floor)
{
    using K = typename Law::KinematicT;
    for (const auto& point : points) {
        const auto C = law.tangent(kinematic<K>(point.strain));
        const MatN<dof<Law>> C_fd = central_difference<dof<Law>>(
            [&law](const VecN<dof<Law>>& x) {
                const auto s = law.compute_response(kinematic<K>(x));
                const VecN<dof<Law>> out = s.components();
                return out;
            },
            point.strain, h);
        const double gap = relative_gap(C, C_fd, floor);
        INFO(point.name << ": relative gap " << gap);
        CHECK(gap <= kExactTolerance);
    }
}

// ---------------------------------------------------------------------------
//  Laws driven by an explicit state
// ---------------------------------------------------------------------------

template <typename Law>
struct Probe {
    const char* name;
    std::vector<VecN<dof<Law>>> history;  // strains committed in order
    VecN<dof<Law>> trial;                 // evaluation strain, never committed
};

template <typename Law>
[[nodiscard]] typename Law::InternalVariablesT replay(
    const Law& law, const std::vector<VecN<dof<Law>>>& history)
{
    typename Law::InternalVariablesT alpha{};
    for (const auto& eps : history) {
        law.commit(alpha, kinematic<typename Law::KinematicT>(eps));
    }
    return alpha;
}

// Difference of the const response at a fixed history.
template <typename Law>
[[nodiscard]] MatN<dof<Law>> frozen_difference(
    const Law& law,
    const typename Law::InternalVariablesT& alpha,
    const VecN<dof<Law>>& x,
    double h)
{
    return central_difference<dof<Law>>(
        [&law, &alpha](const VecN<dof<Law>>& y) {
            const auto s = law.compute_response(
                kinematic<typename Law::KinematicT>(y), alpha);
            const VecN<dof<Law>> out = s.components();
            return out;
        },
        x, h);
}

template <typename Law>
void check_exact(
    const Law& law,
    const std::vector<Probe<Law>>& probes,
    double h,
    double floor,
    double tolerance = kExactTolerance)
{
    for (const auto& probe : probes) {
        const auto alpha = replay(law, probe.history);
        const auto C = law.tangent(
            kinematic<typename Law::KinematicT>(probe.trial), alpha);
        const auto C_fd = frozen_difference(law, alpha, probe.trial, h);
        const double gap = relative_gap(C, C_fd, floor);
        INFO(probe.name << ": relative gap " << gap);
        CHECK(gap <= tolerance);
    }
}

// A secant operator maps the evaluation strain onto the stress; the laws
// that return one build it symmetric and positive definite.
template <typename Law>
void check_secant(const Law& law, const std::vector<Probe<Law>>& probes)
{
    using K = typename Law::KinematicT;
    for (const auto& probe : probes) {
        const auto alpha = replay(law, probe.history);
        const K k = kinematic<K>(probe.trial);
        const auto C = law.tangent(k, alpha);
        const auto s = law.compute_response(k, alpha);
        const VecN<dof<Law>> sigma = s.components();
        INFO(probe.name);
        CHECK(asymmetry(C) <= kSymmetryTolerance);
        CHECK(positive_definite(C));
        CHECK(relative_gap(C * probe.trial, sigma, 1.0e-12) <= 1.0e-10);
    }
}

// The same states serve the radial return and the Newton return.
template <typename Law>
[[nodiscard]] std::vector<Probe<Law>> j2_probes()
{
    // Equivalent trial stress 823 MPa against a 250 MPa yield stress.
    const VecN<6> P = voigt6(4.0e-3, -1.5e-3, -1.0e-3, 1.0e-3, 0.0, 5.0e-4);
    return {
        {"elastic", {}, voigt6(4.0e-4, -1.0e-4, -1.0e-4, 1.0e-4, 0.0, 5.0e-5)},
        {"plastic loading from the virgin state", {}, P},
        {"plastic loading after a committed plastic step", {0.5 * P}, P},
        {"elastic unloading", {P}, 0.85 * P},
        {"reversed plastic loading", {P}, -P},
        {"plastic reloading past the previous peak", {P, 0.5 * P}, 1.2 * P}};
}

// Uniaxial-stress states for the radial return and the Newton return.
[[nodiscard]] std::vector<UniaxialProbe> j2_uniaxial_probes(double eps_y)
{
    return {
        {"elastic", {}, 0.5 * eps_y},
        {"plastic tension from the virgin state", {}, 3.0 * eps_y},
        {"plastic compression from the virgin state", {}, -3.0 * eps_y},
        {"plastic loading after a committed plastic step",
         {2.0 * eps_y}, 3.0 * eps_y},
        {"elastic unloading", {3.0 * eps_y}, 2.0 * eps_y},
        {"reversed plastic loading", {3.0 * eps_y}, -3.0 * eps_y},
        {"plastic reloading past the previous peak",
         {3.0 * eps_y, 1.5 * eps_y}, 3.6 * eps_y}};
}

// 0.30 m x 0.50 m section: 4 x 6 Kent-Park fibers and four 20 mm bars.
// Units MN and m, so stresses are in MPa.
[[nodiscard]] fall_n::mat::FiberSection3D reinforced_concrete_section()
{
    constexpr double width = 0.30;
    constexpr double depth = 0.50;
    constexpr int ny = 4;
    constexpr int nz = 6;
    // Linear tension softening that ends at zero stress with a zero slope.
    const fall_n::mat::KentParkConcreteTensionConfig tension{
        .tensile_strength = 3.0,
        .softening_multiplier = 10.0,
        .residual_tangent_ratio = 0.0};

    std::vector<fall_n::mat::Fiber> fibers;
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            const double y = -0.5 * width + (iy + 0.5) * width / ny;
            const double z = -0.5 * depth + (iz + 0.5) * depth / nz;
            fall_n::Material<fall_n::mat::UniaxialMaterial> concrete{
                fall_n::mat::MaterialInstance<fall_n::mat::KentParkConcrete, fall_n::mat::MemoryState>{30.0, tension},
                fall_n::mat::InelasticUpdate{}};
            fibers.emplace_back(
                y, z, width * depth / (ny * nz), std::move(concrete));
        }
    }
    for (const double y : {-0.11, 0.11}) {
        for (const double z : {-0.21, 0.21}) {
            fall_n::Material<fall_n::mat::UniaxialMaterial> steel{
                fall_n::mat::MaterialInstance<fall_n::mat::MenegottoPintoSteel, fall_n::mat::MemoryState>{
                    200000.0, 420.0, 0.01},
                fall_n::mat::InelasticUpdate{}};
            fibers.emplace_back(y, z, 3.1416e-4, std::move(steel));
        }
    }
    return fall_n::mat::FiberSection3D{
        30000.0 / 2.4, 5.0 / 6.0, 5.0 / 6.0, 2.8e-3, std::move(fibers)};
}

}  // namespace

// ===========================================================================
//  Linear and path-independent laws (class: exact)
// ===========================================================================

TEST_CASE("uniaxial linear elastic tangent is exact")
{
    constexpr double E = 200000.0;
    const fall_n::mat::detail::ElasticRelation<fall_n::mat::UniaxialMaterial> law{E};
    const double h = kRelativeStep * 2.0e-3;
    for (const double eps : {-1.5e-3, 0.0, 2.5e-3}) {
        const double C = law.tangent(strain1(eps))(0, 0);
        const double fd =
            (law.compute_response(strain1(eps + h)).components()
             - law.compute_response(strain1(eps - h)).components())
            / (2.0 * h);
        INFO("strain " << eps);
        CHECK(relative_gap(C, fd, 1.0e-3 * E) <= kExactTolerance);
    }
}

TEST_CASE("isotropic linear elastic tangent is exact")
{
    using Law = fall_n::mat::ContinuumIsotropicRelation;
    const Law law{30000.0, 0.2};
    const std::vector<StrainPoint<Law>> points{
        {"triaxial with shear",
         voigt6(1.0e-4, -2.0e-4, 3.0e-4, 1.0e-4, -5.0e-5, 2.0e-4)},
        {"pure shear", voigt6(0.0, 0.0, 0.0, 4.0e-4, 0.0, 0.0)}};
    check_stateless_exact(law, points, kRelativeStep * 1.0e-3, 30.0);
}

TEST_CASE("Timoshenko 3D beam section tangent is exact")
{
    using Law = fall_n::mat::TimoshenkoBeamSection3D;
    const Law law{30000.0, 12500.0, 0.15, 3.125e-3, 1.125e-3, 2.8e-3};
    const std::vector<StrainPoint<Law>> points{
        {"axial, bending, shear and twist",
         voigt6(-2.0e-4, 3.0e-3, -1.0e-3, 1.0e-4, -5.0e-5, 2.0e-4)}};
    check_stateless_exact(law, points, kRelativeStep * 1.0e-3, 1.0);
}

TEST_CASE("Timoshenko 2D beam section tangent is exact")
{
    using Law = fall_n::mat::TimoshenkoBeamSection2D;
    const Law law{30000.0, 12500.0, 0.15, 3.125e-3};
    const std::vector<StrainPoint<Law>> points{
        {"axial, bending and shear", voigt3(-2.0e-4, 3.0e-3, 1.0e-4)}};
    check_stateless_exact(law, points, kRelativeStep * 1.0e-3, 1.0);
}

TEST_CASE("Mindlin shell section tangent is exact")
{
    using Law = fall_n::mat::MindlinShellSection;
    const Law law{30000.0, 0.2, 0.2};
    VecN<8> strain;
    strain << 2.0e-4, -1.0e-4, 5.0e-5, 1.0e-3, -2.0e-3, 5.0e-4, 1.0e-4, -2.0e-4;
    const std::vector<StrainPoint<Law>> points{
        {"membrane, bending and transverse shear", strain}};
    check_stateless_exact(law, points, kRelativeStep * 1.0e-3, 1.0);
}

TEST_CASE("bimodular concrete proxy tangent is exact away from sign changes")
{
    using Law = OrthotropicBimodularConcreteProxy;
    const Law law{30000.0, 0.1, 0.2};
    const std::vector<StrainPoint<Law>> points{
        {"triaxial compression",
         voigt6(-5.0e-4, -2.0e-4, -1.0e-4, 1.0e-4, 0.0, -5.0e-5)},
        {"triaxial tension",
         voigt6(1.0e-4, 5.0e-5, 2.0e-4, -1.0e-4, 5.0e-5, 0.0)},
        {"mixed signs",
         voigt6(-3.0e-4, 1.0e-4, -5.0e-5, 2.0e-4, -1.0e-4, 5.0e-5)}};
    check_stateless_exact(law, points, kRelativeStep * 1.0e-3, 30.0);
}

TEST_CASE("bilinear concrete proxy tangent is exact away from its knees")
{
    using Law = OrthotropicBilinearConcreteProxy;
    // Knees at -1e-3 in compression and 1e-4 in tension on every normal axis.
    const Law law{30000.0, 30.0, 0.05, 1.0, 3.0, 0.01, 0.2};
    const std::vector<StrainPoint<Law>> points{
        {"inside both knees",
         voigt6(-5.0e-4, 5.0e-5, -2.0e-4, 1.0e-4, -5.0e-5, 2.0e-4)},
        {"past both knees",
         voigt6(-2.0e-3, 3.0e-4, -1.5e-3, 2.0e-4, 0.0, -1.0e-4)}};
    check_stateless_exact(law, points, kRelativeStep * 1.0e-3, 30.0);
}

TEST_CASE("Saint Venant-Kirchhoff tangent is exact")
{
    using Law = fall_n::mat::SVKRelation<3>;
    constexpr double E = 200.0;
    constexpr double nu = 0.3;
    const Law law{E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
                  E / (2.0 * (1.0 + nu))};
    // Green-Lagrange strain, engineering shear.
    const std::vector<StrainPoint<Law>> points{
        {"moderate stretch and shear",
         voigt6(0.05, -0.02, 0.01, 0.03, -0.01, 0.02)},
        {"large stretch", voigt6(0.2, 0.1, -0.05, 0.08, 0.04, -0.06)}};
    check_stateless_exact(law, points, kRelativeStep * 0.1, 0.1);
}

TEST_CASE("compressible neo-Hookean tangent is exact")
{
    using Law = fall_n::mat::NeoHookeanRelation<3>;
    constexpr double E = 200.0;
    constexpr double nu = 0.3;
    const Law law{E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
                  E / (2.0 * (1.0 + nu))};
    // Green-Lagrange strain, engineering shear; C = 2E + I stays positive.
    const std::vector<StrainPoint<Law>> points{
        {"moderate stretch and shear",
         voigt6(0.05, -0.02, 0.01, 0.03, -0.01, 0.02)},
        {"large stretch", voigt6(0.2, 0.1, -0.05, 0.08, 0.04, -0.06)},
        {"compression", voigt6(-0.1, -0.05, -0.08, 0.02, 0.01, 0.0)}};
    check_stateless_exact(law, points, kRelativeStep * 0.1, 0.1);
}

// ===========================================================================
//  Uniaxial path-dependent laws (class: exact)
// ===========================================================================

TEST_CASE("Menegotto-Pinto tangent is exact on every branch")
{
    // The tangent is the derivative of the Menegotto-Pinto curve on the
    // branch chosen from the committed reversal point.
    constexpr double E0 = 200000.0;
    constexpr double fy = 420.0;
    const fall_n::mat::MenegottoPintoSteel steel{E0, fy, 0.01};
    const double ey = fy / E0;
    const std::vector<UniaxialProbe> probes{
        {"virgin branch below yield", {}, 0.5 * ey},
        {"virgin branch past yield", {}, 3.0 * ey},
        {"virgin branch in compression", {}, -1.5 * ey},
        {"loading after a committed step", {3.0 * ey}, 4.0 * ey},
        {"unloading after yield", {3.0 * ey}, 2.0 * ey},
        {"reversal into compressive yield", {3.0 * ey}, -2.0 * ey},
        {"reloading after a reversal", {3.0 * ey, -2.0 * ey}, 0.5 * ey}};
    check_uniaxial_exact(steel, probes, kRelativeStep * ey, 1.0e-3 * E0);
}

TEST_CASE("Kent-Park tangent is exact on its smooth branches")
{
    const fall_n::mat::KentParkConcrete concrete{
        30.0,
        fall_n::mat::KentParkConcreteTensionConfig{
            .tensile_strength = 3.0,
            .softening_multiplier = 10.0,
            .crack_transition_multiplier = 0.25}};
    const double Ec = concrete.initial_modulus();
    const double h = kRelativeStep * 2.0e-3;

    // Ec = 30000 MPa; crack onset 1e-4, end of the crack transition 3.5e-4,
    // zero tensile stress at 1.1e-3. After a committed -2.5e-3 the plastic
    // strain is -1.67e-3.
    const std::vector<UniaxialProbe> smooth{
        {"compression ascending branch", {}, -1.0e-3},
        {"compression descending branch", {}, -2.5e-3},
        {"tension before cracking", {}, 5.0e-5},
        {"tension crack transition", {}, 2.0e-4},
        {"tension softening", {}, 6.0e-4},
        {"compression unloading", {-2.5e-3}, -2.0e-3},
        {"compression reloading", {-2.5e-3, -1.8e-3}, -2.2e-3},
        {"tension unloading after cracking", {6.0e-4}, 3.0e-4},
        {"crack-closure bridge after compression and tension",
         {-2.5e-3, 6.0e-4}, -5.0e-4}};
    check_uniaxial_exact(concrete, smooth, h, 1.0e-3 * Ec);

    // Two constant-stress branches report 1e-6 Ec instead of zero so the
    // global matrix stays regular.
    const std::vector<UniaxialProbe> regularized{
        {"closed gap after compression", {-2.5e-3}, -1.0e-3},
        {"residual compressive plateau", {}, -1.0e-2}};
    for (const auto& probe : regularized) {
        const auto state = replay_uniaxial(concrete, probe.history);
        const double C = concrete.tangent(strain1(probe.trial), state)(0, 0);
        const double fd = uniaxial_difference(concrete, state, probe.trial, h);
        INFO(probe.name << ": tangent " << C << ", difference " << fd);
        CHECK(C == doctest::Approx(1.0e-6 * Ec).epsilon(1.0e-12));
        CHECK(std::abs(fd) <= 1.0e-9 * Ec);
    }
}

// ===========================================================================
//  J2 plasticity (class: exact)
// ===========================================================================

TEST_CASE("J2 radial return tangent is consistent")
{
    using Law = J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>;
    const Law law{200000.0, 0.3, 250.0, 1000.0};
    check_exact(law, j2_probes<Law>(), kRelativeStep * 1.25e-3, 200.0);
}

TEST_CASE("J2 Newton consistency return keeps the consistent tangent")
{
    using Law = fall_n::mat::PlasticityRelation<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<>>;
    const Law law{200000.0, 0.3, 250.0, 1000.0};
    check_exact(law, j2_probes<Law>(), kRelativeStep * 1.25e-3, 200.0);
}

// Uniaxial stress. The plastic slope E H / (E + H) is E / 11, large enough
// that the rounding of a trial stress near 1e3 MPa stays far below the gate
// at this step.
TEST_CASE("J2 uniaxial-stress radial return tangent is consistent")
{
    using Law = J2PlasticityRelation<fall_n::mat::UniaxialMaterial>;
    constexpr double E = 200000.0;
    const Law law{E, 0.3, 250.0, 20000.0};
    check_uniaxial_exact(law, j2_uniaxial_probes(250.0 / E),
                         kRelativeStep * 1.25e-3, 1.0e-3 * E);
}

TEST_CASE("J2 uniaxial-stress Newton consistency return keeps the consistent tangent")
{
    using Law = fall_n::mat::PlasticityRelation<
        fall_n::mat::UniaxialMaterial,
        fall_n::mat::VonMises,
        fall_n::mat::LinearIsotropicHardening,
        fall_n::mat::AssociatedFlow,
        fall_n::mat::StandardYieldFunction,
        fall_n::mat::NewtonConsistencyReturnAlgorithm<>>;
    constexpr double E = 200000.0;
    const Law law{E, 0.3, 250.0, 20000.0};
    check_uniaxial_exact(law, j2_uniaxial_probes(250.0 / E),
                         kRelativeStep * 1.25e-3, 1.0e-3 * E);
}

// ===========================================================================
//  3D concrete laws
// ===========================================================================

TEST_CASE("componentwise Kent-Park 3D tangent is exact except on tension softening")
{
    using Law = ComponentwiseKentParkConcrete3D;
    const Law law{
        30.0,
        fall_n::mat::KentParkConcreteTensionConfig{
            .tensile_strength = 3.0, .softening_multiplier = 10.0},
        0.2};
    const double h = kRelativeStep * 2.0e-3;

    // Each normal component follows uniaxial Kent-Park; shear is elastic.
    const VecN<6> crushed = voigt6(-2.5e-3, -1.0e-3, -1.2e-3, 0.0, 0.0, 0.0);
    const std::vector<Probe<Law>> exact{
        {"triaxial compression on the ascending branch", {},
         voigt6(-1.0e-3, -4.0e-4, -6.0e-4, 2.0e-4, -1.0e-4, 3.0e-4)},
        {"tension before cracking", {},
         voigt6(5.0e-5, 3.0e-5, 7.0e-5, 1.0e-4, 0.0, -5.0e-5)},
        {"compression unloading", {crushed},
         voigt6(-2.0e-3, -8.0e-4, -1.0e-3, 1.0e-4, 0.0, 0.0)},
        {"compression reloading",
         {crushed, voigt6(-1.5e-3, -5.0e-4, -7.0e-4, 0.0, 0.0, 0.0)},
         voigt6(-2.2e-3, -9.0e-4, -1.1e-3, 0.0, 0.0, 5.0e-5)}};
    check_exact(law, exact, h, 30.0);

    // On tension softening the negative slope is replaced by the positive
    // secant of that component.
    const std::vector<Probe<Law>> softening{
        {"tension softening along x", {},
         voigt6(6.0e-4, 5.0e-5, 5.0e-5, 0.0, 0.0, 0.0)}};
    check_secant(law, softening);
}

TEST_CASE("tensile crack-band proxy returns a secant tangent")
{
    using Law = TensileCrackBandDamageConcreteProxy3D;
    const Law law{30000.0, 1.0, 0.2, 3.0, 0.1, 100.0};
    const double h = kRelativeStep * 1.0e-3;

    // Crack onset 1e-4, softening scale 3.3e-4. While the damage stays
    // frozen the secant is the derivative.
    const VecN<6> opened = voigt6(4.0e-4, 5.0e-5, 5.0e-5, 0.0, 0.0, 2.0e-5);
    const std::vector<Probe<Law>> frozen{
        {"tension below the damage threshold", {},
         voigt6(5.0e-5, 3.0e-5, 4.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"compression without damage", {},
         voigt6(-5.0e-4, -2.0e-4, -3.0e-4, 1.0e-4, 0.0, -5.0e-5)},
        {"tension unloading at frozen damage", {opened}, 0.5 * opened},
        {"compression after damage", {opened},
         voigt6(-3.0e-4, -1.0e-4, -1.0e-4, 0.0, 0.0, 1.0e-5)}};
    check_exact(law, frozen, h, 30.0);

    const std::vector<Probe<Law>> loading{
        {"tension softening from the virgin state", {}, opened},
        {"tension softening after a committed step", {0.5 * opened}, opened}};
    check_secant(law, loading);
}

TEST_CASE("cyclic crack-band concrete returns a secant tangent by default")
{
    using Law = fall_n::mat::CyclicCrackBandConcrete3D;
    const Law law{30.0, 30000.0, 0.2, 3.0, 0.1, 100.0};
    const double h = kRelativeStep * 1.0e-3;

    // Crack onset 1e-4, softening scale 3.3e-4, crack closure strain
    // 3.06e-4 after the opening below.
    const VecN<6> opened = voigt6(4.0e-4, 5.0e-5, 5.0e-5, 0.0, 0.0, 2.0e-5);
    const std::vector<Probe<Law>> frozen{
        {"tension below the damage threshold", {},
         voigt6(5.0e-5, 3.0e-5, 4.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"compression on the ascending branch", {},
         voigt6(-1.0e-3, -4.0e-4, -6.0e-4, 1.0e-4, 0.0, -5.0e-5)},
        {"tension unloading at frozen damage", {opened}, 0.5 * opened},
        {"crack reclosure in compression", {opened},
         voigt6(-1.0e-4, -5.0e-5, -5.0e-5, 0.0, 0.0, 1.0e-5)}};
    check_exact(law, frozen, h, 30.0);

    const std::vector<Probe<Law>> loading{
        {"tension softening from the virgin state", {}, opened},
        {"tension softening after a committed step", {0.5 * opened}, opened}};
    check_secant(law, loading);

    // The audit mode returns a central difference of the same response with
    // a step of 0.5e-4 times the strain scale; its truncation error is of
    // order (step / softening scale)^2, about 1e-8.
    Law numerical = law;
    numerical.set_material_tangent_mode(
        fall_n::mat::CyclicCrackBandConcrete3DTangentMode::AdaptiveCentralDifference);
    check_exact(numerical, loading, h, 30.0, 1.0e-5);
}

TEST_CASE("fixed crack-band concrete returns a secant tangent")
{
    using Law = fall_n::mat::FixedCrackBandConcrete3D;
    const Law law{30.0, 30000.0, 0.2, 3.0, 0.1, 100.0};
    const double h = kRelativeStep * 1.0e-3;

    // The opening forms one crack close to x; on unloading every local
    // normal strain stays positive and the damage stays frozen.
    const VecN<6> opened =
        voigt6(4.0e-4, 5.0e-5, 4.0e-5, 1.0e-5, 2.0e-5, 3.0e-5);
    const std::vector<Probe<Law>> frozen{
        {"uncracked tension", {},
         voigt6(5.0e-5, 3.0e-5, 4.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"tension unloading after cracking", {opened}, 0.5 * opened}};
    check_exact(law, frozen, h, 30.0);

    const std::vector<Probe<Law>> secant{
        {"cracked tension loading", {opened}, 1.5 * opened},
        {"uncracked compression", {},
         voigt6(-1.0e-3, -4.0e-4, -6.0e-4, 1.0e-4, 0.0, -5.0e-5)}};
    check_secant(law, secant);
}

TEST_CASE("Ko-Bathe plane-stress tangent is approximate")
{
    // The tangent is built from the tangent moduli Kc, Gc. The response uses
    // secant moduli fed by the trial stress, the confining pressure
    // sigma_id, cracking and a plastic correction, none of which the tangent
    // linearizes, so no pointwise bound follows from the code. The gate 1.0
    // is the worst-point bound of the grid test; the states are points of
    // that grid and the step is its step, set by the local plastic Newton
    // that stops at |r| < 1e-12.
    const fall_n::mat::KoBatheConcrete model{21.0};
    const double h = 1.0e-8;
    const KoBatheState virgin{};
    for (const double s : {-1.0, -0.5, -1.0 / 6.0, 1.0 / 6.0, 0.5, 1.0}) {
        const VecN<3> eps = voigt3(s * 3.0e-4, 0.3 * s * 3.0e-4, 0.0);
        const auto C = model.tangent(kinematic<fall_n::mat::Strain<3>>(eps), virgin);
        const auto C_fd = frozen_difference(model, virgin, eps, h);
        const double gap = relative_gap(C, C_fd, 1.0e-12);
        INFO("grid scale " << s << ": relative gap " << gap);
        CHECK(gap < 1.0);
        CHECK(asymmetry(C) <= kSymmetryTolerance);
        if (s < 0.0) {
            CHECK(positive_definite(C));
        }
    }

    // On unloading below both octahedral maxima, without plastic flow, the
    // stress is linear with the secant moduli and the tangent is C(Ks, Gs).
    const std::vector<Probe<fall_n::mat::KoBatheConcrete>> unloading{
        {"biaxial compression unloading",
         {voigt3(-3.0e-4, -0.9e-4, 0.0)},
         voigt3(-1.5e-4, -0.45e-4, 0.0)}};
    check_exact(model, unloading, h, 1.0e-12);
}

TEST_CASE("Ko-Bathe 3D fracture-secant tangent")
{
    const fall_n::mat::KoBatheConcrete3D model{30.0};
    const double h = kRelativeStep * 1.0e-3;
    const double floor = 1.0e-3 * model.young_modulus();

    // All principal stresses of the compression state stay negative; the
    // tension state opens one crack normal to x (8.3 MPa against ft 2.9).
    const VecN<6> crushed =
        voigt6(-6.0e-4, -1.5e-4, -1.5e-4, 0.0, 0.0, 5.0e-5);
    const VecN<6> stretched = voigt6(3.0e-4, 2.0e-5, 2.0e-5, 0.0, 0.0, 0.0);

    // Uncracked no-flow branches: stress = committed stress + C (strain
    // step) with C fixed by the history, so the returned C is the
    // derivative.
    const std::vector<Probe<fall_n::mat::KoBatheConcrete3D>> no_flow{
        {"uncracked tension from the virgin state", {},
         voigt6(4.0e-5, 1.0e-5, 1.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"compression unloading", {crushed}, 0.5 * crushed},
        {"compression reloading below the previous peak",
         {crushed, 0.4 * crushed}, 0.8 * crushed}};
    check_exact(model, no_flow, h, floor);

    // Compressive flow: the tangent is C(Kc, Gc), not the derivative of the
    // plastic return; only symmetry and positivity are checked.
    const KoBatheState3D virgin{};
    const auto C_flow = model.tangent(kinematic<fall_n::mat::Strain<6>>(crushed), virgin);
    CHECK(asymmetry(C_flow) <= kSymmetryTolerance);
    CHECK(positive_definite(C_flow));

    // Cracked no-flow branch: the tangent is the secant of the elastic strain
    // the update settles on, stress = C (strain - plastic strain).
    const auto cracked = replay(model, {stretched});
    REQUIRE(cracked.num_cracks >= 1);
    const VecN<6> trial = 0.25 * stretched;
    const auto k = kinematic<fall_n::mat::Strain<6>>(trial);
    auto stepped = cracked;
    model.commit(stepped, k);
    REQUIRE(stepped.num_cracks == cracked.num_cracks);
    const auto C = model.tangent(k, cracked);
    const auto s = model.compute_response(k, cracked);
    const VecN<6> sigma = s.components();
    const VecN<6> elastic_strain = trial - stepped.eps_plastic;
    CHECK(asymmetry(C) <= kSymmetryTolerance);
    CHECK(relative_gap(C * elastic_strain, sigma, 1.0e-12) <= 1.0e-10);
}

// ===========================================================================
//  Finite-strain damage (class: exact)
// ===========================================================================

TEST_CASE("finite-strain damage tangent is consistent with its local update")
{
    using Law = fall_n::mat::NeoHookeanDamageRelation<3>;
    using State = Law::InternalVariablesT;
    const Law law{
        fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(30000.0, 0.2)};
    const double h = kRelativeStep * 2.0e-3;

    // The const response degrades with the damage it is given. The stepped
    // response first applies the local update to a copy of the committed
    // history, as every evaluation of the law does; the committed history
    // itself never changes.
    const auto stepped_stress =
        [&law](const State& committed, const VecN<6>& x) {
            State trial_state = committed;
            const auto k = kinematic<fall_n::mat::Strain<6>>(x);
            law.commit(trial_state, k);
            const auto s = law.compute_response(k, trial_state);
            const VecN<6> out = s.components();
            return out;
        };

    // Damage threshold 1e-4, softening scale 5e-3; the driving force is the
    // norm of the positive principal Green-Lagrange strains.
    const VecN<6> loaded =
        voigt6(2.0e-3, -8.0e-4, -6.0e-4, 2.0e-4, 1.0e-4, 4.0e-4);
    const std::vector<Probe<Law>> probes{
        {"below the damage threshold", {},
         voigt6(5.0e-5, -2.0e-5, -1.0e-5, 2.0e-5, 0.0, 1.0e-5)},
        {"damage loading from the virgin state", {}, loaded},
        {"damage loading after a committed step", {0.5 * loaded}, loaded},
        {"unloading at frozen damage", {loaded}, 0.5 * loaded},
        {"reversed strain at frozen damage", {loaded}, -0.5 * loaded},
        {"reloading past the previous maximum",
         {loaded, 0.5 * loaded}, 1.3 * loaded}};

    for (const auto& probe : probes) {
        const State committed = replay(law, probe.history);
        State trial_state = committed;
        const auto k = kinematic<fall_n::mat::Strain<6>>(probe.trial);
        law.commit(trial_state, k);
        const auto C = law.tangent(k, trial_state);
        const MatN<6> C_fd = central_difference<6>(
            [&stepped_stress, &committed](const VecN<6>& x) {
                return stepped_stress(committed, x);
            },
            probe.trial, h);
        const double gap = relative_gap(C, C_fd, 30.0);
        INFO(probe.name << ": relative gap " << gap);
        CHECK(gap <= kExactTolerance);
    }
}

// ===========================================================================
//  Fiber section (class: exact, inherited from its fibers)
// ===========================================================================

TEST_CASE("fiber section tangent is exact")
{
    using SectionStrain = fall_n::mat::BeamGeneralizedStrain<6, 3>;
    const double h = kRelativeStep * 1.0e-3;

    // Generalized strain: axial strain, curvatures about y and z, shear
    // strains, twist; fiber strain = e0 - z ky + y kz. Under `bent` the
    // concrete rows sit at 7.5e-4, 2.5e-4, -2.5e-4, -7.5e-4, -1.25e-3 and
    // -1.75e-3 and the bars below yield, clear of every Kent-Park kink; no
    // fiber reaches the closed gap or the residual plateau.
    const VecN<6> bent = voigt6(-5.0e-4, 6.0e-3, 0.0, 1.0e-4, -5.0e-5, 2.0e-4);
    const std::vector<Probe<fall_n::mat::FiberSection3D>> probes{
        {"elastic from the virgin state", {},
         voigt6(-1.0e-4, 2.0e-4, 1.0e-4, 1.0e-4, 0.0, 1.0e-4)},
        {"loading past cracking", {0.6 * bent}, bent},
        {"unloading", {bent}, 0.7 * bent},
        {"reloading", {bent, 0.4 * bent}, 0.8 * bent},
        {"reversed bending", {bent}, -0.5 * bent}};

    for (const auto& probe : probes) {
        fall_n::mat::FiberSection3D section = reinforced_concrete_section();
        for (const auto& e : probe.history) {
            section.update(kinematic<SectionStrain>(e));
        }
        const auto D = section.tangent(kinematic<SectionStrain>(probe.trial));
        const MatN<6> D_fd = central_difference<6>(
            [&section](const VecN<6>& x) {
                const auto forces =
                    section.compute_response(kinematic<SectionStrain>(x));
                const VecN<6> out = forces.components();
                return out;
            },
            probe.trial, h);
        const double gap = relative_gap(D, D_fd, 1.0);
        INFO(probe.name << ": relative gap " << gap);
        CHECK(gap <= kExactTolerance);
    }
}
