// Tests the timing utilities: timers, PETSc log stages and the timers built into the analysis
// classes.
//
// Mesh: single hex8 (unit cube) built programmatically (8 nodes).
//
// The analysis test cases set the PETSc options they rely on.

#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <thread>
#include <chrono>
#include <sstream>
#include <string>

#include <petsc.h>

#include "doctest.h"

// ── Project headers ───────────────────────────────────────────────────────────

#include "tests/support/library.hh"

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
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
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

    // The summary goes to the given stream and lists every section and the total.
    std::ostringstream summary;
    timer.print_summary(summary);
    CHECK(summary.str().find("assembly") != std::string::npos);
    CHECK(summary.str().find("TOTAL") != std::string::npos);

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

    // The statistics go to the given stream.
    std::ostringstream statistics;
    et.print_statistics(statistics);
    CHECK(statistics.str().find("Element timing (10 elements)") != std::string::npos);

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
//  LinearAnalysis timer integration
// =============================================================================

TEST_CASE("linear analysis records its timer phases") {
    set_direct_solver_options();

    fall_n::Domain<DIM> D;
    create_unit_cube(D);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_inst{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};

    // Fix x=0 face
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // Apply a traction
    D.add_faces_on_plane("LoadX1", 0, 1.0);
    M.apply_surface_traction("LoadX1", 10.0, 0.0, 0.0);

    fall_n::LinearAnalysis lin{M};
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
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    D.add_faces_on_plane("LoadX1", 0, 1.0);
    M.apply_surface_traction("LoadX1", 10.0, 0.0, 0.0);

    fall_n::NonlinearAnalysis nl{M};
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
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis dyn(M);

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

    bool ok = dyn.solve({.end = t_final, .dt = dt});
    CHECK(ok);

    const auto& timer = dyn.timer();

    CHECK(timer.elapsed("setup") > 0.0);
    CHECK(timer.elapsed("solve") > 0.0);
    CHECK(timer.elapsed("post") > 0.0);
    CHECK(timer.num_calls("setup") == 1);
    CHECK(timer.num_calls("solve") == 1);
}
