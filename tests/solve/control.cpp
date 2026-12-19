// Tests the injectable incremental control schemes of NonlinearAnalysis: load control,
// displacement control, custom control, the small-residual acceptance policy and the
// trial residual and tangent evaluation API.

#include <cmath>
#include <vector>
#include <array>

#include <petsc.h>

#include "doctest.h"

#include "tests/support/library.hh"
#include <fall_n/io/query.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t DIM  = 3;

// ── Helper: create a single-hex unit cube domain ──────────────────────────────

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
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{}, 0, conn.data());
    D.build();
}

using Policy = fall_n::mat::Solid3D;

// =============================================================================
//  LoadControl
// =============================================================================

TEST_CASE("default load control solves the load steps") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};

    // The overload without a scheme uses pure load scaling.
    bool ok = nl.solve_incremental({.count = 3});
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}

TEST_CASE("explicit load control solves the load steps") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};

    bool ok = nl.solve_incremental({.count = 3, .max_bisections = 4}, fall_n::solve::LoadControl{});
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}

// =============================================================================
//  DisplacementControl
// =============================================================================

TEST_CASE("displacement control on a single dof") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};

    // Fix left face (x = 0)
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});

    // Pre-constrain the controlled DOF (node 1, dof 0 = x-direction)
    // with initial value 0.0 — the actual value is set by the scheme.
    M.prescribe(1, 0, 0.0);

    M.setup();

    // No external forces — pure displacement control
    fall_n::NonlinearAnalysis nl{M};

    const double target_disp = 0.005;
    std::vector<double> imposed_vs_total_state_mismatch;
    nl.set_step_callback([&](int /*step*/, double p, const auto& model) {
        // At every converged step the imposed value and the total state
        // follow the incremental target.
        const double expected = p * target_disp;
        const double imposed = model.prescribed_value(1, 0);
        const double total_state =
            fall_n::io::nodal_dof_value(model, model.displacement(), 1, 0);
        imposed_vs_total_state_mismatch.push_back(std::abs(imposed - total_state));
        CHECK(std::abs(imposed - expected) < 1e-10);
        CHECK(std::abs(total_state - expected) < 1e-10);
    });
    bool ok = nl.solve_incremental({.count = 5, .max_bisections = 4}, fall_n::solve::DisplacementControl{{.node = 1, .dof = 0, .value = target_disp}});
    CHECK(ok);

    // The state is non-trivial under displacement control.
    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-14);

    // The imposed solution holds the target displacement.
    const PetscScalar* vals;
    VecGetArrayRead(M.prescribed(), &vals);

    auto& node = D.node(1);
    auto dof_idx = node.dofs();
    double imposed_x = std::abs(vals[dof_idx[0]]);

    VecRestoreArrayRead(M.prescribed(), &vals);

    CHECK(std::abs(imposed_x - target_disp) < 1e-10);

    // The committed total state matches the imposed displacement.
    const double total_state_x =
        fall_n::io::nodal_dof_value(M, M.displacement(), 1, 0);
    CHECK(std::abs(total_state_x - target_disp) < 1e-10);
    // The step callback ran, and every converged step kept the imposed and
    // total constrained state aligned.
    CHECK(!imposed_vs_total_state_mismatch.empty());
    CHECK(std::ranges::all_of(
              imposed_vs_total_state_mismatch,
              [](double err) { return err < 1e-10; }));
}

TEST_CASE("displacement control on several dofs") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};

    // Fix left face
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});

    // Pre-constrain the controlled DOFs
    M.prescribe(1, 0, 0.0);
    M.prescribe(3, 0, 0.0);

    M.setup();

    const double target = 0.003;
    fall_n::solve::DisplacementControl dc{
        {{1, 0, target}, {3, 0, target}},
        0.0  // no proportional load
    };

    fall_n::NonlinearAnalysis nl{M};
    bool ok = nl.solve_incremental({.count = 4, .max_bisections = 4}, dc);
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-14);
}

TEST_CASE("a constrained dof removes one PETSc global unknown") {
    fall_n::Domain<DIM> D_ref;
    create_unit_cube(D_ref);
    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M_ref{D_ref, mat};
    M_ref.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M_ref.setup();

    Vec u_ref = nullptr;
    DMCreateGlobalVector(M_ref.dm(), &u_ref);
    PetscInt n_ref = 0;
    VecGetSize(u_ref, &n_ref);
    VecDestroy(&u_ref);

    fall_n::Domain<DIM> D_ctrl;
    create_unit_cube(D_ctrl);
    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M_ctrl{D_ctrl, mat};
    M_ctrl.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M_ctrl.prescribe(1, 0, 0.0);
    M_ctrl.setup();

    Vec u_ctrl = nullptr;
    DMCreateGlobalVector(M_ctrl.dm(), &u_ctrl);
    PetscInt n_ctrl = 0;
    VecGetSize(u_ctrl, &n_ctrl);
    VecDestroy(&u_ctrl);

    CHECK(n_ref - n_ctrl == 1);
}

TEST_CASE("batched imposed-value edits are visible after one finalization") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.prescribe(1, 0, 0.0);
    M.prescribe(3, 0, 0.0);
    M.setup();

    M.queue_prescribed(1, 0, 0.0015);
    M.queue_prescribed(3, 0, 0.0025);
    M.flush_prescribed();

    const auto imposed_1 =
        fall_n::io::nodal_dof_value(M, M.prescribed(), 1, 0);
    const auto imposed_3 =
        fall_n::io::nodal_dof_value(M, M.prescribed(), 3, 0);

    CHECK(std::abs(imposed_1 - 0.0015) < 1e-12);
    CHECK(std::abs(imposed_3 - 0.0025) < 1e-12);
}

// =============================================================================
//  CustomControl via make_control (lambda)
// =============================================================================

TEST_CASE("custom control from a lambda") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};

    // Custom: sqrt ramping of the load
    auto scheme = fall_n::solve::make_control(
        [](double p, Vec f_full, Vec f_ext, auto* /*model*/) {
            VecCopy(f_full, f_ext);
            VecScale(f_ext, std::sqrt(p));
        }
    );

    bool ok = nl.solve_incremental({.count = 5, .max_bisections = 4}, scheme);
    CHECK(ok);

    PetscReal norm;
    VecNorm(M.displacement(), NORM_2, &norm);
    CHECK(norm > 1e-12);
}

// =============================================================================
//  Typed small-residual acceptance policy
// =============================================================================

TEST_CASE("small-residual acceptance policy") {
    auto profile = fall_n::make_newton_backtracking_profile();
    profile.atol = 1.0e-10;
    profile.acceptance = {
        .atol = 0.0,
        .atol_factor = 100.0,
        .accept_diverged_line_search = true,
        .accept_diverged_tr_delta = false,
        .accept_diverged_dtol = false};

    // A line-search divergence with a tiny ||F|| is accepted as an override,
    // with the threshold resolved from the profile atol.
    const auto accepted = fall_n::assess_nonlinear_solve_attempt(
        profile, SNES_DIVERGED_LINE_SEARCH, 4.0e-9);
    CHECK(accepted.accepted);
    CHECK(accepted.by_residual);
    CHECK(std::abs(accepted.residual_limit - 1.0e-8) < 1.0e-18);

    // Unlisted negative SNES reasons are not accepted.
    const auto rejected = fall_n::assess_nonlinear_solve_attempt(
        profile, SNES_DIVERGED_DTOL, 4.0e-9);
    CHECK(!rejected.accepted);

    // Large residuals are still rejected.
    const auto rejected_large_residual = fall_n::assess_nonlinear_solve_attempt(
        profile, SNES_DIVERGED_LINE_SEARCH, 1.0e-4);
    CHECK(!rejected_large_residual.accepted);
}

// =============================================================================
//  Trial residual/tangent evaluation API
// =============================================================================

TEST_CASE("trial residual and tangent evaluation") {
    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial elastic{200.0, 0.3};
    fall_n::Material<Policy> mat{elastic, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    const double f_per_node = 1.0 / 4.0;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        M.add_load(id, f_per_node, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};
    nl.begin_incremental({.count = 4, .max_bisections = 2}, fall_n::solve::LoadControl{});

    auto trial_u = nl.copy_solution();
    auto residual = nl.make_vector();
    auto tangent = nl.make_K_T();

    nl.apply_control(0.5);
    nl.assemble_residual(trial_u.get(), residual.get());
    nl.assemble_K_T(trial_u.get(), tangent.get());

    PetscReal residual_norm = 0.0;
    PetscReal tangent_norm = 0.0;
    VecNorm(residual.get(), NORM_2, &residual_norm);
    MatNorm(tangent.get(), NORM_FROBENIUS, &tangent_norm);

    // The residual sees the applied half-load and the tangent assembles
    // through the same DMPlex algebra.
    CHECK(residual_norm > 1.0e-12);
    CHECK(tangent_norm > 1.0e-12);
    // Trial evaluation does not advance the incremental clock.
    CHECK(std::abs(nl.time()) < 1.0e-14);
}

// =============================================================================
//  Concept satisfaction (compile-time checks)
// =============================================================================

TEST_CASE("control schemes satisfy the incremental control concept") {
    using ModelT = fall_n::Model<fall_n::elem::Continuum<Policy, fall_n::kin::SmallStrain>>;

    // LoadControl
    static_assert(fall_n::solve::Control<fall_n::solve::LoadControl, ModelT>,
                  "LoadControl must satisfy IncrementalControlPolicy");

    // DisplacementControl
    static_assert(fall_n::solve::Control<fall_n::solve::DisplacementControl, ModelT>,
                  "DisplacementControl must satisfy IncrementalControlPolicy");

    // CustomControl with lambda
    auto lam = [](double, Vec, Vec, auto*){};
    using CC = fall_n::solve::CustomControl<decltype(lam)>;
    static_assert(fall_n::solve::Control<CC, ModelT>,
                  "CustomControl<lambda> must satisfy IncrementalControlPolicy");

    // One runtime marker per static_assert above.
    CHECK(true);
    CHECK(true);
    CHECK(true);
}
