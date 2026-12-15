// End-to-end SNES tests of hyperelastic continuum models through Material<> type erasure.
//
// Pipeline: Domain → Model → ContinuumElement → KinematicPolicy → HyperelasticRelation
// → Material<> → NonlinearAnalysis (SNES) → solution.
//
// Mesh: single hex8 element, unit cube [0,1]³.
// BCs:  x = 0 face clamped (all DOFs), uniaxial tension on x = 1 face.
// SNES uses a direct LU solve with tight tolerances, set in the options database.

#include <cmath>
#include <vector>
#include <array>

#include <petsc.h>

#include "doctest.h"

// ── Project headers ───────────────────────────────────────────────────────────

#include "header_files.hh"                        // Domain, Model, NLAnalysis, etc.
#include "src/continuum/HyperelasticRelation.hh"  // SVKRelation, NeoHookeanRelation

namespace {

constexpr std::size_t DIM  = 3;
constexpr std::size_t NDOF = DIM;

constexpr double E_modulus  = 200.0;
constexpr double nu_poisson = 0.3;

/// Direct solver with tight tolerances (deterministic, small problem).
void configure_direct_solver() {
    PetscOptionsSetValue(nullptr, "-ksp_type",  "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type",   "lu");
    PetscOptionsSetValue(nullptr, "-snes_rtol", "1e-12");
    PetscOptionsSetValue(nullptr, "-snes_atol", "1e-14");
}

/// Create a unit cube [0,1]³ domain with 1 hex8 element (2×2×2 GP).
void create_unit_cube(fall_n::Domain<DIM>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);  // x=0 face
    D.add_node(1, 1.0, 0.0, 0.0);  // x=1 face
    D.add_node(2, 0.0, 1.0, 0.0);  // x=0 face
    D.add_node(3, 1.0, 1.0, 0.0);  // x=1 face
    D.add_node(4, 0.0, 0.0, 1.0);  // x=0 face
    D.add_node(5, 1.0, 0.0, 1.0);  // x=1 face
    D.add_node(6, 0.0, 1.0, 1.0);  // x=0 face
    D.add_node(7, 1.0, 1.0, 1.0);  // x=1 face

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.make_element<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    D.build();
}

/// Extract full local solution vector from a model's state_vector().
std::vector<double> extract_solution(auto& model) {
    const PetscScalar* arr;
    PetscInt n;
    VecGetLocalSize(model.state_vector(), &n);
    VecGetArrayRead(model.state_vector(), &arr);
    std::vector<double> sol(arr, arr + n);
    VecRestoreArrayRead(model.state_vector(), &arr);
    return sol;
}

/// Extract displacement of a specific node from a model's current_state.
std::array<double, DIM> node_displacement(auto& model, std::size_t node_idx) {
    auto& node = model.get_domain().node(node_idx);
    auto dof_idx = node.dofs();
    std::array<double, DIM> u{};
    PetscInt idx[DIM];
    for (std::size_t i = 0; i < DIM; ++i)
        idx[i] = dof_idx[i];
    VecGetValues(model.state_vector(), static_cast<PetscInt>(DIM), idx, u.data());
    return u;
}

/// Apply distributed uniaxial tension on the x = 1 face (nodes 1,3,5,7).
template <typename ModelT>
void apply_uniaxial_tension(ModelT& M, double total_force) {
    const double f_per_node = total_force / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.apply_node_force(id, f_per_node, 0.0, 0.0);
}

/// L∞ relative error between two solution vectors.
double linf_relative_error(const std::vector<double>& a,
                           const std::vector<double>& b) {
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
const std::vector<double>& reference_solution() {
    static const std::vector<double> solution = [] {
        configure_direct_solver();

        fall_n::Domain<DIM> D;
        create_unit_cube(D);

        fall_n::mat::ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
        M.fix_x(0.0);
        M.setup();
        apply_uniaxial_tension(M, 0.02);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
        nl.solve();
        return extract_solution(M);
    }();
    return solution;
}

}  // namespace


// A linear problem converges in one Newton iteration; it is also the reference solution.
TEST_CASE("small strain linear elastic SNES solve") {
    configure_direct_solver();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
    nl.solve();

    auto reason = nl.converged_reason();
    auto its    = nl.num_iterations();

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
TEST_CASE("small strain SVK through type erasure matches linear elasticity") {
    configure_direct_solver();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> svk_inst{svk_model};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{svk_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::SmallStrain> nl{&M};
    nl.solve();

    REQUIRE(nl.converged_reason() > 0);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, reference_solution());
    INFO("L∞ relative error vs linear elastic: " << rel_err);
    CHECK(rel_err < 1e-8);
}


// For a small load TL + SVK differs from small strain by O(ε²).
TEST_CASE("total Lagrangian SVK is close to small strain for a small load") {
    configure_direct_solver();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> svk_inst{svk_model};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{svk_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    nl.solve();

    REQUIRE(nl.converged_reason() > 0);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, reference_solution());
    INFO("SNES iterations: " << nl.num_iterations()
         << ", L∞ relative error vs small strain: " << rel_err);
    CHECK(rel_err < 1e-3);

    auto u1 = node_displacement(M, 1);
    CHECK(u1[0] > 0.0);
}


// All hyperelastic models share the linearization at the reference configuration.
TEST_CASE("total Lagrangian Neo-Hookean is close to small strain for a small load") {
    configure_direct_solver();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    auto nh_model = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::MaterialInstance<fall_n::mat::NeoHookeanRelation<3>> nh_inst{nh_model};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{nh_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    apply_uniaxial_tension(M, 0.02);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    nl.solve();

    REQUIRE(nl.converged_reason() > 0);

    auto sol = extract_solution(M);
    double rel_err = linf_relative_error(sol, reference_solution());
    INFO("SNES iterations: " << nl.num_iterations()
         << ", L∞ relative error vs small strain: " << rel_err);
    CHECK(rel_err < 1e-3);

    auto u1 = node_displacement(M, 1);
    CHECK(u1[0] > 0.0);
}


// A larger load makes geometric nonlinearity matter; five load steps converge.
TEST_CASE("total Lagrangian SVK converges under incremental loading") {
    configure_direct_solver();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    auto svk_model = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> svk_inst{svk_model};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{svk_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    apply_uniaxial_tension(M, 2.0);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    nl.solve_incremental(5);  // 5 load steps

    REQUIRE(nl.converged_reason() > 0);

    auto u1 = node_displacement(M, 1);
    INFO("final x-displacement at node 1: " << u1[0]);
    CHECK(u1[0] > 0.0);
    CHECK(std::isfinite(u1[0]));
}


TEST_CASE("total Lagrangian Neo-Hookean converges under incremental loading") {
    configure_direct_solver();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    auto nh_model = fall_n::mat::CompressibleNeoHookean<3>::from_E_nu(E_modulus, nu_poisson);
    fall_n::mat::MaterialInstance<fall_n::mat::NeoHookeanRelation<3>> nh_inst{nh_model};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{nh_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    apply_uniaxial_tension(M, 2.0);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
    nl.solve_incremental(5);

    REQUIRE(nl.converged_reason() > 0);

    auto u1 = node_displacement(M, 1);
    INFO("final x-displacement at node 1: " << u1[0]);
    CHECK(u1[0] > 0.0);
    CHECK(std::isfinite(u1[0]));
}


// The same problem solved twice gives identical solutions. Both runs use the two-phase
// compute-then-inject assembly; with OpenMP and a multi-element mesh this would exercise
// the parallel path.
TEST_CASE("two identical runs give identical solutions") {
    configure_direct_solver();

    std::vector<double> sol1;
    {
        fall_n::Domain<DIM> D;
        create_unit_cube(D);
        auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
        fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
        M.fix_x(0.0);
        M.setup();
        apply_uniaxial_tension(M, 0.5);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
        nl.solve();
        sol1 = extract_solution(M);
    }

    std::vector<double> sol2;
    {
        fall_n::Domain<DIM> D;
        create_unit_cube(D);
        auto svk = fall_n::mat::SaintVenantKirchhoff<3>::from_E_nu(E_modulus, nu_poisson);
        fall_n::mat::MaterialInstance<fall_n::mat::SVKRelation<3>> inst{svk};
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{inst, fall_n::mat::ElasticUpdate{}};

        Model<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian, NDOF> M{D, mat};
        M.fix_x(0.0);
        M.setup();
        apply_uniaxial_tension(M, 0.5);

        fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial, fall_n::kin::TotalLagrangian> nl{&M};
        nl.solve();
        sol2 = extract_solution(M);
    }

    REQUIRE(sol1.size() == sol2.size());
    double rel_err = linf_relative_error(sol1, sol2);
    INFO("L∞ relative error between runs: " << rel_err);
    CHECK(rel_err < 1e-14);
}
