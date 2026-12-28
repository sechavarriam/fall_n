// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Differential test of the three ways a continuum element holds the points of one law: a
// Material built from the law, the stateless material of the law behind the type-erased block,
// and the points typed by the law. Internal force, tangent, reported strain and stress and
// internal variables must agree bit by bit along a cyclic path with trials that are discarded,
// reverts and commits at a displacement other than the last one evaluated. It also checks that
// Model{domain, law} deduces the typed element and solves to the bits of the erased model.

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

namespace {

namespace elem = fall_n::elem;
namespace kin = fall_n::kin;
namespace mat = fall_n::mat;

using Space = mat::Solid3D;
using Gradient = Eigen::Matrix3d;
using Corners = std::array<std::array<double, 3>, 8>;

// A unit cube, and the same cube with its corners moved so that no face stays plane.
constexpr Corners cube{{{0.0, 0.0, 0.0},
                        {1.0, 0.0, 0.0},
                        {0.0, 1.0, 0.0},
                        {1.0, 1.0, 0.0},
                        {0.0, 0.0, 1.0},
                        {1.0, 0.0, 1.0},
                        {0.0, 1.0, 1.0},
                        {1.0, 1.0, 1.0}}};
constexpr Corners distorted{{{0.00, 0.00, 0.00},
                             {1.00, 0.05, 0.00},
                             {0.10, 1.00, 0.00},
                             {1.10, 0.90, 0.05},
                             {0.00, 0.05, 1.00},
                             {0.95, 0.00, 1.10},
                             {0.05, 1.05, 0.95},
                             {1.00, 1.00, 1.00}}};

void build_hex(fall_n::Domain<3>& domain, const Corners& x)
{
    for (std::size_t a = 0; a < x.size(); ++a)
        domain.add_node(a, x[a][0], x[a][1], x[a][2]);
    std::array<PetscInt, 8> nodes{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        nodes.data());
    domain.build();
}

// Element displacements s (1 + 0.3 X_x X_z) G X, node-major. The factor makes the strain
// differ from one integration point to the next.
Eigen::VectorXd displacement(const fall_n::mesh::Cell<3>& cell, const Gradient& G, double s)
{
    const auto num_nodes = static_cast<Eigen::Index>(cell.num_nodes());
    Eigen::VectorXd u(3 * num_nodes);
    for (Eigen::Index i = 0; i < num_nodes; ++i) {
        const auto& node = cell.node(static_cast<std::size_t>(i));
        const Eigen::Vector3d X{node.coord(0), node.coord(1), node.coord(2)};
        u.segment<3>(3 * i) = s * (1.0 + 0.3 * X[0] * X[2]) * (G * X);
    }
    return u;
}

fall_n::petsc::OwnedDofField as_vector(const Eigen::VectorXd& u)
{
    Vec v = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(u.size()), &v) == PETSC_SUCCESS);
    for (Eigen::Index i = 0; i < u.size(); ++i)
        REQUIRE(VecSetValue(v, static_cast<PetscInt>(i), u[i], INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(v) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(v) == PETSC_SUCCESS);
    return fall_n::petsc::OwnedDofField{v};
}

// True when two arrays of double have the same length and the same bytes.
template <class A, class B>
bool same_bits(const A& a, const B& b)
{
    const auto n = static_cast<std::size_t>(a.size());
    if (n != static_cast<std::size_t>(b.size()))
        return false;
    return n == 0 || std::memcmp(a.data(), b.data(), n * sizeof(double)) == 0;
}

// The plastic strain of two records: absent in both, or present in both with the same bits.
bool same_plastic(const mat::FieldSnapshot& a, const mat::FieldSnapshot& b)
{
    if (!a.plastic_strain || !b.plastic_strain)
        return a.has_plastic_strain() == b.has_plastic_strain();
    return same_bits(*a.plastic_strain, *b.plastic_strain);
}

// The three elements on one cell, each with its own points of the same law.
template <class Law, class Policy>
struct Routes {
    using Erased = elem::Continuum<Space, Policy>;
    using Typed = elem::Continuum<Space, Policy, mat::PointBlock<Law>>;

    Erased handle; // Material{law}
    Erased block;  // the stateless material of the law, behind the type-erased block
    Typed typed;   // the points typed by the law

    Routes(fall_n::mesh::Cell<3>* cell, const Law& law)
        : handle{cell, fall_n::Material<Space>{law}},
          block{cell, fall_n::Material<Space>{law}},
          typed{cell, mat::LawMaterial<Law>{law}}
    {
    }

    void commit(fall_n::petsc::DofField u)
    {
        handle.commit(u);
        block.commit(u);
        typed.commit(u);
    }

    void revert()
    {
        handle.revert();
        block.revert();
        typed.revert();
    }
};

template <class Law, class Policy>
void compare_response(Routes<Law, Policy>& r, const Eigen::VectorXd& u, const char* stage)
{
    CAPTURE(stage);
    const Eigen::VectorXd f = r.handle.internal_force(u);
    CHECK(same_bits(r.block.internal_force(u), f));
    CHECK(same_bits(r.typed.internal_force(u), f));
    const Eigen::MatrixXd K = r.handle.K_T(u);
    CHECK(same_bits(r.block.K_T(u), K));
    CHECK(same_bits(r.typed.K_T(u), K));
}

template <class Law, class Policy>
void compare_points(const Routes<Law, Policy>& r, fall_n::petsc::DofField u)
{
    const auto a = r.handle.fields(u);
    const auto b = r.block.fields(u);
    const auto c = r.typed.fields(u);
    REQUIRE(a.size() == r.handle.num_points());
    REQUIRE(b.size() == a.size());
    REQUIRE(c.size() == a.size());
    for (std::size_t g = 0; g < a.size(); ++g) {
        CAPTURE(g);
        CHECK(same_bits(b[g].strain, a[g].strain));
        CHECK(same_bits(c[g].strain, a[g].strain));
        CHECK(same_bits(b[g].stress, a[g].stress));
        CHECK(same_bits(c[g].stress, a[g].stress));
        CHECK(same_plastic(b[g].fields, a[g].fields));
        CHECK(same_plastic(c[g].fields, a[g].fields));
        if constexpr (std::equality_comparable<mat::VariablesOf<Law>> &&
                      !std::same_as<mat::VariablesOf<Law>, mat::Absent>) {
            using Variables = mat::VariablesOf<Law>;
            const Variables& alpha = r.handle.points().variables_ref(g).template as<Variables>();
            CHECK(r.block.points().variables_ref(g).template as<Variables>() == alpha);
            CHECK(r.typed.points().variables(g) == alpha);
        }
    }
}

// Follows the displacements s G X for the scales s. Every step first evaluates a trial that
// no element keeps. Even steps commit the displacement just evaluated and odd steps commit
// one that was not, after a revert on every third step. At the end, evolved must hold for the
// internal variables of some point: a path that stayed elastic would compare nothing.
template <class Law, class Policy, class Evolved>
void follow(const Law& law,
            const Gradient& G,
            std::span<const double> scales,
            [[maybe_unused]] Evolved evolved)
{
    fall_n::Domain<3> domain;
    build_hex(domain, distorted);
    auto& cell = domain.cell(0);
    Routes<Law, Policy> r{&cell, law};

    r.handle.declare_dofs();
    for (std::size_t i = 0; i < cell.num_nodes(); ++i)
        for (std::size_t c = 0; c < 3; ++c)
            cell.node(i).set_dof_index(c, static_cast<PetscInt>(3 * i + c));

    std::size_t step = 0;
    for (const double s : scales) {
        CAPTURE(step);
        const Eigen::VectorXd u = displacement(cell, G, s);
        compare_response(r, displacement(cell, G, 1.25 * s + 0.1 * scales.front()), "trial");
        if (step % 3 == 2)
            r.revert();
        if (step % 2 == 0)
            compare_response(r, u, "before the commit");
        const auto u_vec = as_vector(u);
        r.commit(u_vec);
        compare_points(r, u_vec);
        compare_response(r, u, "after the commit");
        ++step;
    }

    if constexpr (!std::same_as<mat::VariablesOf<Law>, mat::Absent>) {
        bool any = false;
        for (std::size_t g = 0; g < r.typed.num_points(); ++g)
            any = any || evolved(r.typed.points().variables(g));
        CHECK(any);
    }
}

// For a law without internal variables.
constexpr auto nothing_to_evolve = [](const auto&) { return true; };

// Stretch along z with shear in the plane xz and lateral contraction, of size e.
Gradient sheared_stretch(double e)
{
    Gradient G = Gradient::Zero();
    G(2, 2) = e;
    G(0, 2) = 0.35 * e;
    G(0, 0) = -0.15 * e;
    G(1, 1) = -0.15 * e;
    return G;
}

} // namespace

TEST_CASE("an elastic element gives the same bits with typed and with type-erased points")
{
    constexpr std::array scales{0.5, 1.0, -0.7, 0.2};
    follow<mat::LinearElastic3D, kin::SmallStrain>(
        mat::LinearElastic3D{200000.0, 0.3}, sheared_stretch(1.0e-3), scales, nothing_to_evolve);
}

TEST_CASE("a J2 element gives the same bits with typed and with type-erased points")
{
    const mat::PlasticityParameters steel{.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 2000.0};
    constexpr std::array scales{0.2, 0.6, 1.0, 0.4, 0.0, -0.5, -0.9, 0.3};
    follow<mat::J2Plasticity<Space>, kin::SmallStrain>(
        mat::J2Plasticity<Space>{steel}, sheared_stretch(4.0e-3), scales,
        [](const auto& alpha) { return alpha.eps_bar_p() > 0.0; });
}

TEST_CASE("a Ko-Bathe element gives the same bits with typed and with type-erased points")
{
    // Cracks in tension, closes and goes into compression.
    constexpr std::array scales{0.2, 0.6, 1.0, 0.5, 0.0, -1.0, -3.0, -5.0, -1.0, 0.5};
    const auto cracked = [](const mat::KoBatheVariables3D& alpha) { return alpha.num_cracks > 0; };
    follow<mat::KoBathe3D, kin::SmallStrain>(mat::KoBathe3D{30.0}, sheared_stretch(3.0e-4), scales,
                                             cracked);
    const mat::KoBathe3D consistent{30.0, {.tangent = mat::Tangent::consistent}};
    follow<mat::KoBathe3D, kin::SmallStrain>(consistent, sheared_stretch(3.0e-4), scales, cracked);
}

TEST_CASE("a crack-band element gives the same bits with typed and with type-erased points")
{
    mat::CrackBandParameters p{};
    p.fc = 30.0;
    p.E = 30000.0;
    p.nu = 0.2;
    p.ft = 2.5;
    p.Gf = 0.08;
    p.band_width = 100.0;
    constexpr std::array scales{0.2, 0.6, 1.0, 0.5, 0.0, -1.0, -3.0, -5.0, -1.0, 0.5};
    follow<mat::CyclicCrackBand3D, kin::SmallStrain>(
        mat::CyclicCrackBand3D{p}, sheared_stretch(3.0e-4), scales,
        [](const auto& alpha) { return alpha.num_cracks > 0 && alpha.d() > 0.0; });
}

TEST_CASE("a finite-strain damage element gives the same bits with typed and with type-erased "
          "points")
{
    const auto energy = mat::NeoHookean<3>::from_E_nu(30000.0, 0.2);
    const mat::ExponentialDamage evolution{{.kappa0 = 0.020, .kappa_f = 0.050, .residual = 1.0e-6}};
    const mat::NeoHookeanDamage<3> law{energy, mat::PositiveStrainNorm<3>{}, evolution};
    constexpr std::array scales{0.2, 0.6, 1.0, 0.3, 1.2};
    const auto damaged = [](const auto& alpha) { return alpha.d() > 0.0; };
    follow<mat::NeoHookeanDamage<3>, kin::TotalLagrangian>(law, sheared_stretch(0.08), scales,
                                                           damaged);
    follow<mat::NeoHookeanDamage<3>, kin::UpdatedLagrangian>(law, sheared_stretch(0.08), scales,
                                                             damaged);
}

TEST_CASE("Model{domain, law} deduces the typed element and solves to the bits of the erased model")
{
    using Law = mat::J2Plasticity<Space>;
    const Law law{{.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 2000.0}};

    // Pulls the face x = 1 of a cube clamped at x = 0 past yield, and gives the solution back.
    const auto solve = [](auto& model) {
        model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        model.setup();
        for (const std::size_t node : {1u, 3u, 5u, 7u})
            model.add_load(node, 75.0, 0.0, 10.0);
        fall_n::NonlinearAnalysis analysis{model};
        REQUIRE(analysis.solve_incremental({.count = 4}));
        PetscInt n = 0;
        REQUIRE(VecGetLocalSize(model.displacement(), &n) == PETSC_SUCCESS);
        const PetscScalar* values = nullptr;
        REQUIRE(VecGetArrayRead(model.displacement(), &values) == PETSC_SUCCESS);
        std::vector<double> u(values, values + n);
        REQUIRE(VecRestoreArrayRead(model.displacement(), &values) == PETSC_SUCCESS);
        return u;
    };

    fall_n::Domain<3> typed_domain;
    build_hex(typed_domain, cube);
    fall_n::Model typed{typed_domain, law};
    static_assert(std::same_as<
                  decltype(typed),
                  fall_n::Model<elem::Continuum<Space, kin::SmallStrain, mat::PointBlock<Law>>>>);

    fall_n::Domain<3> erased_domain;
    build_hex(erased_domain, cube);
    fall_n::Model erased{erased_domain, fall_n::Material<Space>{law}};
    static_assert(
        std::same_as<decltype(erased), fall_n::Model<elem::Continuum<Space, kin::SmallStrain>>>);

    const std::vector<double> u_typed = solve(typed);
    const std::vector<double> u_erased = solve(erased);
    REQUIRE(!u_typed.empty());
    CHECK(same_bits(u_typed, u_erased));

    // The solution is past yield: the points of the typed model carry plastic strain.
    double largest = 0.0;
    for (const auto& element : typed.elements())
        for (std::size_t g = 0; g < element.num_points(); ++g)
            largest = std::max(largest, element.points().variables(g).eps_bar_p());
    CHECK(largest > 0.0);
}
