// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// End-to-end SNES tests of hyperelastic continuum models through Material<> type erasure.
//
// Pipeline: Domain → Model → elem::Continuum → kinematic formulation → Hyperelastic
// → Material<> → NonlinearAnalysis (SNES) → solution.
//
// Mesh: single hex8 element, unit cube [0,1]³.
// BCs:  x = 0 face clamped (all DOFs), uniaxial tension on x = 1 face.
// SNES uses the default profile of NonlinearAnalysis: Newton with backtracking and a
// direct LU solve.

#include <cmath>
#include <vector>
#include <array>
#include <algorithm>
#include <cstddef>

#include <petsc.h>

#include "doctest.h"

// ── Project headers ───────────────────────────────────────────────────────────

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mat/Hyperelastic.hh> // SvkElastic, NeoHookeanElastic

namespace {

constexpr std::size_t dim = 3;

constexpr double E_modulus = 200.0;
constexpr double nu_poisson = 0.3;

/// Create a unit cube [0,1]³ domain with 1 hex8 element (2×2×2 GP).
void create_unit_cube(fall_n::Domain<dim>& D)
{
    D.reserve_nodes(8);
    D.add_node(0, 0.0, 0.0, 0.0); // x=0 face
    D.add_node(1, 1.0, 0.0, 0.0); // x=1 face
    D.add_node(2, 0.0, 1.0, 0.0); // x=0 face
    D.add_node(3, 1.0, 1.0, 0.0); // x=1 face
    D.add_node(4, 0.0, 0.0, 1.0); // x=0 face
    D.add_node(5, 1.0, 0.0, 1.0); // x=1 face
    D.add_node(6, 0.0, 1.0, 1.0); // x=0 face
    D.add_node(7, 1.0, 1.0, 1.0); // x=1 face

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                   conn.data());
    D.build();
}

/// Extract full local solution vector from a model's displacement().
std::vector<double> extract_solution(auto& model)
{
    const PetscScalar* arr;
    PetscInt n;
    VecGetLocalSize(model.displacement(), &n);
    VecGetArrayRead(model.displacement(), &arr);
    std::vector<double> sol(arr, arr + n);
    VecRestoreArrayRead(model.displacement(), &arr);
    return sol;
}

/// Extract displacement of a specific node from a model's current_state.
std::array<double, dim> node_displacement(auto& model, std::size_t node_idx)
{
    auto& node = model.domain().node(node_idx);
    auto dof_idx = node.dofs();
    std::array<double, dim> u{};
    PetscInt idx[dim];
    for (std::size_t i = 0; i < dim; ++i)
        idx[i] = dof_idx[i];
    VecGetValues(model.displacement(), static_cast<PetscInt>(dim), idx, u.data());
    return u;
}

/// Apply distributed uniaxial tension on the x = 1 face (nodes 1,3,5,7).
template <typename ModelType>
void apply_uniaxial_tension(ModelType& M, double total_force)
{
    const double f_per_node = total_force / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);
}

/// L∞ relative error between two solution vectors.
double linf_relative_error(const std::vector<double>& a, const std::vector<double>& b)
{
    REQUIRE(a.size() == b.size());
    double max_err = 0.0;
    double max_val = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        max_err = std::max(max_err, std::abs(a[i] - b[i]));
        max_val = std::max(max_val, std::max(std::abs(a[i]), std::abs(b[i])));
    }
    return (max_val > 0.0) ? max_err / max_val : max_err;
}

/// Small-strain linear elastic solution under the small load, the reference for the
/// hyperelastic runs. Solved once on first use.
const std::vector<double>& reference_solution()
{
    static const std::vector<double> solution = [] {
        fall_n::Domain<dim> D;
        create_unit_cube(D);

        fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
        fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

        fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>> M{
            D, mat};
        M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        M.setup();
        apply_uniaxial_tension(M, 0.02);

        fall_n::NonlinearAnalysis nl{M};
        nl.solve();
        return extract_solution(M);
    }();
    return solution;
}

} // namespace

// A linear problem converges in one Newton iteration; it is also the reference solution.
TEST_CASE("small strain linear elastic SNES solve")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>> M{D,
                                                                                             mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis nl{M};
    nl.solve();

    auto reason = nl.converged_reason();
    auto its = nl.num_iter();

    REQUIRE(reason > 0);
    CHECK(its <= 2);

    // Tension: positive x-displacement on the x = 1 face.
    auto u1 = node_displacement(M, 1);
    CHECK(u1[0] > 0.0);

    // Uniform x-displacement on the x = 1 face.
    auto u3 = node_displacement(M, 3);
    auto u5 = node_displacement(M, 5);
    auto u7 = node_displacement(M, 7);
    double tol = 1e-10;
    CHECK(std::abs(u1[0] - u3[0]) < tol);
    CHECK(std::abs(u1[0] - u5[0]) < tol);
    CHECK(std::abs(u1[0] - u7[0]) < tol);
}

// SVK with SmallStrain reduces to linear elasticity, so it matches the reference.
TEST_CASE("small strain SVK through type erasure matches linear elasticity")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> svk_inst{svk_model};
    fall_n::Material<fall_n::mat::Solid3D> mat{svk_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>> M{D,
                                                                                             mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis nl{M};
    nl.solve();

    REQUIRE(nl.converged_reason() > 0);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, reference_solution());
    INFO("L∞ relative error vs linear elastic: " << rel_err);
    CHECK(rel_err < 1e-8);
}

// For a small load TL + SVK differs from small strain by O(ε²).
TEST_CASE("total Lagrangian SVK is close to small strain for a small load")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> svk_inst{svk_model};
    fall_n::Material<fall_n::mat::Solid3D> mat{svk_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>> M{
        D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis nl{M};
    nl.solve();

    REQUIRE(nl.converged_reason() > 0);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, reference_solution());
    INFO("SNES iterations: " << nl.num_iter()
                             << ", L∞ relative error vs small strain: " << rel_err);
    CHECK(rel_err < 1e-3);

    auto u1 = node_displacement(M, 1);
    CHECK(u1[0] > 0.0);
}

// All hyperelastic models share the linearization at the reference configuration.
TEST_CASE("total Lagrangian Neo-Hookean is close to small strain for a small load")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    auto nh_model = fall_n::mat::NeoHookean<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::Instance<fall_n::mat::NeoHookeanElastic<3>> nh_inst{nh_model};
    fall_n::Material<fall_n::mat::Solid3D> mat{nh_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>> M{
        D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis nl{M};
    nl.solve();

    REQUIRE(nl.converged_reason() > 0);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, reference_solution());
    INFO("SNES iterations: " << nl.num_iter()
                             << ", L∞ relative error vs small strain: " << rel_err);
    CHECK(rel_err < 1e-3);

    auto u1 = node_displacement(M, 1);
    CHECK(u1[0] > 0.0);
}

// A larger load makes geometric nonlinearity matter; five load steps converge.
TEST_CASE("total Lagrangian SVK converges under incremental loading")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> svk_inst{svk_model};
    fall_n::Material<fall_n::mat::Solid3D> mat{svk_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>> M{
        D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    apply_uniaxial_tension(M, 2.0);

    fall_n::NonlinearAnalysis nl{M};
    nl.solve_incremental({.count = 5}); // 5 load steps

    REQUIRE(nl.converged_reason() > 0);

    auto u1 = node_displacement(M, 1);
    INFO("final x-displacement at node 1: " << u1[0]);
    CHECK(u1[0] > 0.0);
    CHECK(std::isfinite(u1[0]));
}

TEST_CASE("total Lagrangian Neo-Hookean converges under incremental loading")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    auto nh_model = fall_n::mat::NeoHookean<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::Instance<fall_n::mat::NeoHookeanElastic<3>> nh_inst{nh_model};
    fall_n::Material<fall_n::mat::Solid3D> mat{nh_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>> M{
        D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    apply_uniaxial_tension(M, 2.0);

    fall_n::NonlinearAnalysis nl{M};
    nl.solve_incremental({.count = 5});

    REQUIRE(nl.converged_reason() > 0);

    auto u1 = node_displacement(M, 1);
    INFO("final x-displacement at node 1: " << u1[0]);
    CHECK(u1[0] > 0.0);
    CHECK(std::isfinite(u1[0]));
}

// The same problem solved twice gives identical solutions. Both runs use the two-phase
// compute-then-inject assembly; with OpenMP and a multi-element mesh this would exercise
// the parallel path.
TEST_CASE("two identical runs give identical solutions")
{
    std::vector<double> sol1;
    {
        fall_n::Domain<dim> D;
        create_unit_cube(D);
        auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
        fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> inst{svk};
        fall_n::Material<fall_n::mat::Solid3D> mat{inst, fall_n::mat::ElasticUpdate{}};

        fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>>
            M{D, mat};
        M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        M.setup();
        apply_uniaxial_tension(M, 0.5);

        fall_n::NonlinearAnalysis nl{M};
        nl.solve();
        sol1 = extract_solution(M);
    }

    std::vector<double> sol2;
    {
        fall_n::Domain<dim> D;
        create_unit_cube(D);
        auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
        fall_n::mat::Instance<fall_n::mat::SvkElastic<3>> inst{svk};
        fall_n::Material<fall_n::mat::Solid3D> mat{inst, fall_n::mat::ElasticUpdate{}};

        fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>>
            M{D, mat};
        M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
        M.setup();
        apply_uniaxial_tension(M, 0.5);

        fall_n::NonlinearAnalysis nl{M};
        nl.solve();
        sol2 = extract_solution(M);
    }

    REQUIRE(sol1.size() == sol2.size());
    double rel_err = linf_relative_error(sol1, sol2);
    INFO("L∞ relative error between runs: " << rel_err);
    CHECK(rel_err < 1e-14);
}
