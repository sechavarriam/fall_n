// Tests the timing and solver-configuration utilities: timers, PETSc log stages, matrix
// diagnostics, solver presets and the timers built into the analysis classes.
//
// Mesh: single hex8 (unit cube) built programmatically (8 nodes).
//
// The solver presets change the PETSc options database, which persists across test cases;
// the analysis test cases set the options they rely on.

#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <thread>
#include <chrono>

#include <petsc.h>

#include "doctest.h"

// ── Project headers ───────────────────────────────────────────────────────────

#include "header_files.hh"
#include "src/utils/SolverConfig.hh"

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t DIM  = 3;

static constexpr double E_modulus  = 1000.0;
static constexpr double nu_poisson = 0.0;
static constexpr double rho_density = 1.0;

// ── Helpers ───────────────────────────────────────────────────────────────────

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

// Direct LU for the linear solves.
static void set_direct_solver_options() {
    PetscOptionsSetValue(nullptr, "-ksp_type", "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type",  "lu");
}


// =============================================================================
//  ScopedTimer accumulates wall-clock time
// =============================================================================

TEST_CASE("scoped timer accumulates wall-clock time") {
    fall_n::util::TimingRecord rec;

    {
        fall_n::util::ScopedTimer t(rec);
        // Burn ~10 ms
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    CHECK(rec.call_count == 1);
    CHECK(rec.elapsed_s > 0.005);
    CHECK(rec.elapsed_s < 1.0);   // sanity bound

    // Accumulate a second measurement
    {
        fall_n::util::ScopedTimer t(rec);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    CHECK(rec.call_count == 2);
    CHECK(rec.elapsed_s > 0.010);
    CHECK(rec.average_s() > 0.005);
}


// =============================================================================
//  StopWatch manual start/stop
// =============================================================================

TEST_CASE("stopwatch start, stop and reset") {
    fall_n::util::Stopwatch sw;
    CHECK(!sw.is_running());
    CHECK(sw.num_calls() == 0);

    sw.start();
    CHECK(sw.is_running());
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    double dt = sw.stop();

    CHECK(!sw.is_running());
    CHECK(dt > 0.005);
    CHECK(sw.num_calls() == 1);
    CHECK(sw.elapsed() > 0.005);

    // Reset
    sw.reset();
    CHECK(sw.elapsed() == 0.0);
    CHECK(sw.num_calls() == 0);
}


// =============================================================================
//  AnalysisTimer phase tracking
// =============================================================================

TEST_CASE("analysis timer tracks named phases") {
    fall_n::util::Timer timer;

    timer.start("setup");
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    timer.stop("setup");

    timer.start("assembly");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    timer.stop("assembly");

    timer.start("solve");
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    timer.stop("solve");

    CHECK(timer.elapsed("setup") > 0.001);
    CHECK(timer.elapsed("assembly") > 0.005);
    CHECK(timer.elapsed("solve") > 0.010);
    CHECK(timer.num_calls("setup") == 1);
    CHECK(timer.num_calls("assembly") == 1);
    CHECK(timer.num_calls("solve") == 1);
    // An unknown phase reads as zero.
    CHECK(timer.elapsed("nonexistent") == 0.0);

    double total = timer.total_elapsed();
    CHECK(total > 0.020);

    // The summary prints without failing.
    timer.print_summary();

    // Reset
    timer.reset();
    CHECK(timer.elapsed("setup") == 0.0);
}


// =============================================================================
//  ElementTimer statistics
// =============================================================================

TEST_CASE("element timer statistics") {
    constexpr std::size_t N = 10;
    fall_n::util::ElementTimer et(N);

    CHECK(et.num_elements() == N);

    for (std::size_t e = 0; e < N; ++e) {
        et.start(e);
        // Variable workload — element 9 is a bit slower
        volatile double sum = 0.0;
        std::size_t iters = 100'000 * (e + 1);
        for (std::size_t i = 0; i < iters; ++i) sum += 0.001;
        (void)sum;
        et.stop(e);
    }

    CHECK(et.total() > 0.0);
    CHECK(et.average() > 0.0);
    CHECK(et.min_time() >= 0.0);
    CHECK(et.max_time() >= et.min_time());
    CHECK(et.slowest_element() < N);
    CHECK(et.element_calls(0) == 1);

    // The statistics print without failing.
    et.print_statistics();

    // Reset
    et.reset();
    CHECK(et.total() == 0.0);
}


// =============================================================================
//  PETSc log stage helpers
// =============================================================================

TEST_CASE("PETSc log stages register once and push and pop") {
    const auto& stages = fall_n::util::register_analysis_stages();

    // Re-calling should return the same handles (idempotent via static flag).
    const auto& stages2 = fall_n::util::register_analysis_stages();
    CHECK(stages.setup == stages2.setup);
    CHECK(stages.assembly == stages2.assembly);
    CHECK(stages.solve == stages2.solve);
    CHECK(stages.post == stages2.post);

    // ScopedStage push/pop should work without crash
    {
        fall_n::util::ScopedStage s(stages.assembly);
        // Some trivial PETSc operation inside the stage
        Vec v;
        VecCreateSeq(PETSC_COMM_SELF, 10, &v);
        VecSet(v, 1.0);
        VecDestroy(&v);
    }
    // Reached when push and pop did not crash.
    CHECK(true);
}


// =============================================================================
//  compute_bandwidth on a small matrix
// =============================================================================

TEST_CASE("compute_bandwidth on small matrices") {
    // Create a 10×10 tridiagonal matrix via PETSc
    Mat A;
    MatCreateSeqAIJ(PETSC_COMM_SELF, 10, 10, 3, nullptr, &A);

    for (PetscInt i = 0; i < 10; ++i) {
        PetscScalar v = 2.0;
        MatSetValue(A, i, i, v, INSERT_VALUES);
        if (i > 0)  MatSetValue(A, i, i - 1, -1.0, INSERT_VALUES);
        if (i < 9)  MatSetValue(A, i, i + 1, -1.0, INSERT_VALUES);
    }
    MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);

    PetscInt bw = solver_config::compute_bandwidth(A);
    CHECK(bw == 1);

    // A second matrix with corner entries has the full bandwidth
    Mat B;
    MatCreateSeqAIJ(PETSC_COMM_SELF, 10, 10, 4, nullptr, &B);
    for (PetscInt i = 0; i < 10; ++i) {
        MatSetValue(B, i, i, 2.0, INSERT_VALUES);
        if (i > 0)  MatSetValue(B, i, i - 1, -1.0, INSERT_VALUES);
        if (i < 9)  MatSetValue(B, i, i + 1, -1.0, INSERT_VALUES);
    }
    MatSetValue(B, 0, 9, 0.5, INSERT_VALUES);
    MatSetValue(B, 9, 0, 0.5, INSERT_VALUES);
    MatAssemblyBegin(B, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(B, MAT_FINAL_ASSEMBLY);

    bw = solver_config::compute_bandwidth(B);
    CHECK(bw == 9);

    MatDestroy(&B);

    MatDestroy(&A);
}


// =============================================================================
//  print_matrix_info diagnostic output
// =============================================================================

TEST_CASE("print_matrix_info prints a diagnostic") {
    Mat A;
    MatCreateSeqAIJ(PETSC_COMM_SELF, 5, 5, 3, nullptr, &A);
    for (PetscInt i = 0; i < 5; ++i) {
        MatSetValue(A, i, i, 2.0, INSERT_VALUES);
        if (i > 0) MatSetValue(A, i, i - 1, -1.0, INSERT_VALUES);
        if (i < 4) MatSetValue(A, i, i + 1, -1.0, INSERT_VALUES);
    }
    MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);

    // Should print without crashing
    solver_config::print_matrix_info(A, "test_tridiag");
    CHECK(true);

    MatDestroy(&A);
}


// =============================================================================
//  apply_rcm bandwidth reduction
// =============================================================================

TEST_CASE("apply_rcm does not increase the bandwidth") {
    // Create a 20×20 banded matrix with some off-diagonal entries
    // that a permutation can help
    const PetscInt n = 20;
    Mat A;
    MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 5, nullptr, &A);

    // Build a mesh-connectivity-like sparsity:
    // Chain connectivity: 0-1-2-...-19 but with numbering shuffled
    // Apply a scrambled numbering to create artificial bandwidth
    std::vector<PetscInt> perm = {0, 10, 5, 15, 2, 12, 7, 17,
                                   1, 11, 6, 16, 3, 13, 8, 18,
                                   4, 14, 9, 19};

    for (PetscInt i = 0; i < n - 1; ++i) {
        PetscInt r = perm[static_cast<std::size_t>(i)];
        PetscInt c = perm[static_cast<std::size_t>(i + 1)];
        MatSetValue(A, r, c,  1.0, INSERT_VALUES);
        MatSetValue(A, c, r,  1.0, INSERT_VALUES);
        MatSetValue(A, r, r, 10.0, ADD_VALUES);
        MatSetValue(A, c, c, 10.0, ADD_VALUES);
    }

    MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY);

    PetscInt bw_before = solver_config::compute_bandwidth(A);

    double ratio = solver_config::apply_rcm(&A);

    PetscInt bw_after = solver_config::compute_bandwidth(A);

    CHECK(bw_after <= bw_before);
    CHECK(ratio >= 1.0);

    MatDestroy(&A);
}


// =============================================================================
//  Solver presets execute without error
// =============================================================================

TEST_CASE("solver presets run") {
    // These just set PETSc options; they should not crash
    solver_config::direct_lu();
    CHECK(true);

    solver_config::iterative_cg_icc(2);
    CHECK(true);

    solver_config::iterative_gmres_ilu(1);
    CHECK(true);

    solver_config::amg_cg();
    CHECK(true);

    solver_config::enable_rcm();
    CHECK(true);

    solver_config::enable_nd();
    CHECK(true);

    // Reset to direct LU for subsequent tests
    solver_config::direct_lu();
}


// =============================================================================
//  LinearAnalysis timer integration
// =============================================================================

TEST_CASE("linear analysis records its timer phases") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial> M{D, mat};

    // Fix x=0 face
    M.fix_x(0.0);
    M.setup();

    // Apply a traction
    D.create_boundary_from_plane("LoadX1", 0, 1.0);
    M.apply_surface_traction("LoadX1", 10.0, 0.0, 0.0);

    fall_n::LinearAnalysis<fall_n::mat::ThreeDimensionalMaterial> lin{&M};
    lin.solve();

    const auto& timer = lin.timer();

    CHECK(timer.elapsed("setup") > 0.0);
    CHECK(timer.elapsed("assembly") > 0.0);
    CHECK(timer.elapsed("solve") > 0.0);
    CHECK(timer.elapsed("commit") > 0.0);
    CHECK(timer.num_calls("setup") == 1);
    CHECK(timer.num_calls("solve") == 1);
}


// =============================================================================
//  NonlinearAnalysis timer integration
// =============================================================================

TEST_CASE("nonlinear analysis records its timer phases") {
    set_direct_solver_options();
    PetscOptionsSetValue(nullptr, "-snes_rtol", "1e-8");
    PetscOptionsSetValue(nullptr, "-snes_atol", "1e-10");
    PetscOptionsSetValue(nullptr, "-snes_max_it", "50");
    PetscOptionsSetValue(nullptr, "-snes_linesearch_type", "basic");

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    D.create_boundary_from_plane("LoadX1", 0, 1.0);
    M.apply_surface_traction("LoadX1", 10.0, 0.0, 0.0);

    fall_n::NonlinearAnalysis<fall_n::mat::ThreeDimensionalMaterial> nl{&M};
    bool ok = nl.solve();

    CHECK(ok);

    const auto& timer = nl.timer();

    CHECK(timer.elapsed("setup") > 0.0);
    CHECK(timer.elapsed("solve") > 0.0);
    CHECK(timer.elapsed("commit") > 0.0);
    CHECK(timer.num_calls("setup") == 1);
    CHECK(timer.num_calls("solve") == 1);
}


// =============================================================================
//  DynamicAnalysis timer integration
// =============================================================================

TEST_CASE("dynamic analysis records its timer phases") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    Model<fall_n::mat::ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis<fall_n::mat::ThreeDimensionalMaterial> dyn(&M);

    // Small initial displacement to trigger dynamics
    fall_n::bc::Pattern<3> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }
    dyn.set_initial_conditions(bcs);

    // Very short simulation (a few steps)
    double omega_est = (M_PI / 2.0) * std::sqrt(E_modulus / rho_density);
    double T_est = 2.0 * M_PI / omega_est;
    double dt = T_est / 20.0;
    double t_final = 0.25 * T_est;  // Just a few steps

    bool ok = dyn.solve(t_final, dt);
    CHECK(ok);

    const auto& timer = dyn.timer();

    CHECK(timer.elapsed("setup") > 0.0);
    CHECK(timer.elapsed("solve") > 0.0);
    CHECK(timer.elapsed("post") > 0.0);
    CHECK(timer.num_calls("setup") == 1);
    CHECK(timer.num_calls("solve") == 1);
}
