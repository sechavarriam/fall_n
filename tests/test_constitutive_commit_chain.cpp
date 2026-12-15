// Tests the constitutive state protocol: trial/committed storage, elastic and plastic
// commits, type-erased Material<> commits, and commits driven by SNES solves.

#include <cmath>
#include <vector>
#include <array>

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"
#include "src/continuum/HyperelasticRelation.hh"

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t DIM  = 3;
static constexpr std::size_t NDOF = DIM;

// =============================================================================
//  TrialCommittedState storage semantics
// =============================================================================

TEST_CASE("trial committed state semantics") {
    fall_n::mat::TrialCommittedState<double> state;

    // Initial: no trial, committed = 0, current = committed
    CHECK(!state.has_trial_value());
    CHECK(state.committed_value() == 0.0);
    CHECK(state.current_value() == 0.0);

    // Update sets the trial; committed is unchanged and current = trial
    state.update(42.0);
    CHECK(state.has_trial_value());
    CHECK(state.trial_value() == 42.0);
    CHECK(state.committed_value() == 0.0);
    CHECK(state.current_value() == 42.0);

    // Commit trial
    state.commit_trial();
    CHECK(!state.has_trial_value());
    CHECK(state.committed_value() == 42.0);
    CHECK(state.current_value() == 42.0);

    // Update again, then revert
    state.update(99.0);
    CHECK(state.trial_value() == 99.0);
    CHECK(state.committed_value() == 42.0);

    state.revert_trial();
    CHECK(!state.has_trial_value());
    CHECK(state.committed_value() == 42.0);
    CHECK(state.current_value() == 42.0);
}

// =============================================================================
//  Elastic material: commit is a no-op, tangent is constant
// =============================================================================

TEST_CASE("elastic material commit with the pass-through integrator") {
    using Policy  = fall_n::mat::ThreeDimensionalMaterial;
    using StateT  = typename Policy::StateVariableT;
    using MatrixT = Eigen::Matrix<double, StateT::num_components,
                                          StateT::num_components>;

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::PassThroughIntegrator{}};

    // Compute tangent at zero strain
    StateT zero_strain{};
    MatrixT C0 = mat.tangent(zero_strain);

    // Compute tangent at nonzero strain
    StateT strain1{};
    strain1[0] = 0.001;  // uniaxial e_xx
    MatrixT C1 = mat.tangent(strain1);

    // Tangent should be identical (path-independent)
    CHECK((C0 - C1).norm() < 1e-12);

    // Commit and verify tangent unchanged
    mat.commit(strain1);
    MatrixT C2 = mat.tangent(zero_strain);
    CHECK((C0 - C2).norm() < 1e-12);

    // Positive strain gives positive stress
    auto sigma = mat.compute_response(strain1);
    double sigma_xx = sigma[0];
    CHECK(sigma_xx > 0.0);
}

// =============================================================================
//  Plasticity: commit changes internal state
// =============================================================================

TEST_CASE("J2 plasticity commit chain") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;
    using StateT = typename Policy::StateVariableT;

    double E = 200.0, nu = 0.3, sigma_y = 0.250, H = 10.0;

    J2PlasticityRelation<Policy> plasticity(E, nu, sigma_y, H);

    // ── Step 1: apply elastic strain (below yield) ──
    StateT strain_elastic{};
    strain_elastic[0] = 0.0005;  // small uniaxial strain

    auto sigma_e = plasticity.compute_response(strain_elastic);
    CHECK(sigma_e[0] > 0.0);

    // ── Step 2: update internal variables at elastic strain ──
    plasticity.update(strain_elastic);
    auto alpha_before = plasticity.internal_state();
    double eps_p_before = alpha_before.eps_bar_p();
    CHECK(std::abs(eps_p_before) < 1e-14);

    // ── Step 3: apply large strain (beyond yield) ──
    StateT strain_plastic{};
    strain_plastic[0] = 0.01;  // large uniaxial strain -> yielding

    (void)plasticity.compute_response(strain_plastic);
    plasticity.update(strain_plastic);
    auto alpha_after = plasticity.internal_state();
    double eps_p_after = alpha_after.eps_bar_p();
    CHECK(eps_p_after > 1e-6);

    // ── Step 4: verify plastic strain increased ──
    CHECK(eps_p_after > eps_p_before);
}

// =============================================================================
//  Type-erased Material<> with plasticity
// =============================================================================

TEST_CASE("type-erased material with plasticity commit") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;
    using StateT = typename Policy::StateVariableT;

    double E = 200.0, nu = 0.3, sigma_y = 0.250, H = 10.0;

    fall_n::mat::J2PlasticMaterial3D site{E, nu, sigma_y, H};

    // Type-erase through Material<>
    fall_n::Material<Policy> mat(std::move(site), fall_n::mat::InelasticUpdate{});

    // ── Evaluate at elastic strain ──
    StateT strain_e{};
    strain_e[0] = 0.0005;
    auto sigma_e = mat.compute_response(strain_e);
    CHECK(sigma_e[0] > 0.0);

    // ── Evaluate at plastic strain (side-effect free) ──
    StateT strain_p{};
    strain_p[0] = 0.01;
    (void)mat.compute_response(strain_p);

    // ── Commit the plastic strain ──
    mat.commit(strain_p);

    // After commit, unloading to the elastic strain should give a different
    // stress because the committed eps_p is nonzero.
    auto sigma_after = mat.compute_response(strain_e);
    double stress_diff = std::abs(sigma_after[0] - sigma_e[0]);
    CHECK(stress_diff > 1e-6);
}

// =============================================================================
//  Helper: create unit cube domain
// =============================================================================

static void create_unit_cube(fall_n::Domain<DIM>& D) {
    D.preallocate_node_capacity(8);
    D.add_node(0, 0.0, 0.0, 0.0);
    D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);
    D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);
    D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);
    D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.make_element<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    D.build();
}

// =============================================================================
//  SNES single-step solve: commit only on convergence
// =============================================================================

TEST_CASE("SNES single-step solve with commit") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    // Apply moderate uniaxial tension on x=1 face
    const double f_per_node = 0.02 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.apply_node_force(id, f_per_node, 0.0, 0.0);

    // Verify initial state is zero
    PetscReal init_norm;
    VecNorm(M.state_vector(), NORM_2, &init_norm);
    CHECK(init_norm < 1e-12);

    // Solve
    fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain> nl{&M};
    bool converged = nl.solve();

    REQUIRE(converged);

    // the state is updated after convergence
    PetscReal final_norm;
    VecNorm(M.state_vector(), NORM_2, &final_norm);
    CHECK(final_norm > 1e-12);

    // a linear problem converges in at most 2 iterations
    CHECK(nl.num_iterations() <= 2);
}

// =============================================================================
//  Incremental solve: commit chain across multiple steps
// =============================================================================

TEST_CASE("incremental solve commit chain over three steps") {
    using Policy = fall_n::mat::ThreeDimensionalMaterial;

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic_site{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic_site, fall_n::mat::ElasticUpdate{}};

    Model<Policy, fall_n::kin::SmallStrain, NDOF> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    // Moderate uniaxial tension
    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.apply_node_force(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis<Policy, fall_n::kin::SmallStrain> nl{&M};
    bool all_ok = nl.solve_incremental(3);
    CHECK(all_ok);

    // Verify solution is non-trivial
    PetscReal norm;
    VecNorm(M.state_vector(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}
