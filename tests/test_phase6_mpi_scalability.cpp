// =============================================================================
//  test_phase6_mpi_scalability.cpp — Phase 6: MPI Scalability Audit
// =============================================================================
//
//  Verifies the MPI readiness of fall_n's PETSc-based infrastructure:
//
//    1. MPI initialization and communicator setup
//    2. DMPlex creation uses PETSC_COMM_WORLD
//    3. Global vector creation and scatter correctness
//    4. Stiffness assembly through the local-to-global mapping
//       (element DOF indices are local; MatSetValuesLocal semantics)
//    5. SNES solve under MPI (single-rank functional verification,
//       SNES communicator queried from the live handle)
//    6. TS solve under MPI (single-rank dynamic verification)
//    7. Consistent mass assembly through the local-to-global mapping
//    8. Readiness summary (prints what Tests 2 to 7 verified; adds no
//       checks of its own)
//
//  Run with:  mpirun -n 1 ./fall_n_phase6_mpi_test
//
//  Every PASS line is backed by a live PETSc or MPI query. The test
//  does not exercise OpenMP thread safety, PETSc logging stages or
//  multi-rank distribution; those are listed as unverified in Test 8.
//  The elements exercised are hex8 continuum elements only.
//
// =============================================================================

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include <array>

#include <petsc.h>
#include <mpi.h>

#include "header_files.hh"

// =============================================================================
//  Constants
// =============================================================================

static constexpr std::size_t DIM = 3;

static constexpr double E_mod = 1000.0;
static constexpr double nu    = 0.0;
static constexpr double rho   = 1.0;

static int passed = 0;
static int failed = 0;

static void check(bool cond, const char* msg) {
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; ++passed; }
    else      { std::cout << "  [FAIL] " << msg << "\n"; ++failed; }
}

/// Create unit cube [0,1]³ with 1 hex8, 8 nodes.
static void create_unit_cube(Domain<DIM>& D) {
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
    D.make_element<LagrangeElement<3, 2, 2, 2>>(
        GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn.data());
    D.assemble_sieve();
}


// =============================================================================
//  Test 1: MPI initialization and communicator properties
// =============================================================================

static void test_1_mpi_communicator() {
    std::cout << "\n--- Test 1: MPI communicator properties ---\n";

    int rank, size;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    MPI_Comm_size(PETSC_COMM_WORLD, &size);

    PetscPrintf(PETSC_COMM_WORLD,
        "  MPI rank = %d, size = %d\n", rank, size);

    check(size >= 1, "MPI_Comm_size ≥ 1");
    check(rank >= 0 && rank < size, "MPI_Comm_rank valid");

    // Verify PETSc is initialized
    PetscBool initialized;
    PetscInitialized(&initialized);
    check(initialized == PETSC_TRUE, "PETSc initialized");
}


// =============================================================================
//  Test 2: DMPlex uses PETSC_COMM_WORLD
// =============================================================================

static void test_2_dmplex_communicator() {
    std::cout << "\n--- Test 2: DMPlex communicator ---\n";

    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    Material<ThreeDimensionalMaterial> mat{mat_site, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    DM dm = M.get_plex();
    check(dm != nullptr, "DMPlex is non-null");

    // Check the DM's communicator
    MPI_Comm dm_comm;
    PetscObjectGetComm(reinterpret_cast<PetscObject>(dm), &dm_comm);

    int result;
    MPI_Comm_compare(dm_comm, PETSC_COMM_WORLD, &result);
    check(result == MPI_IDENT || result == MPI_CONGRUENT,
          "DM communicator is PETSC_COMM_WORLD (or congruent)");

    // Verify DMPlex dimension
    PetscInt plex_dim;
    DMGetDimension(dm, &plex_dim);
    check(plex_dim == 3, "DMPlex dimension = 3");
}


// =============================================================================
//  Test 3: Global vector creation and Local/Global scatter
// =============================================================================

static void test_3_local_global_scatter() {
    std::cout << "\n--- Test 3: Local/Global vector scatter ---\n";

    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    Material<ThreeDimensionalMaterial> mat{mat_site, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    DM dm = M.get_plex();

    // Create global and local vectors
    Vec g_vec, l_vec;
    DMCreateGlobalVector(dm, &g_vec);
    DMCreateLocalVector(dm, &l_vec);

    PetscInt g_size, l_size;
    VecGetSize(g_vec, &g_size);
    VecGetSize(l_vec, &l_size);

    PetscPrintf(PETSC_COMM_WORLD,
        "  Global vec size = %d, Local vec size = %d\n",
        (int)g_size, (int)l_size);

    // On a single rank, local ≥ global (local includes constrained DOFs)
    check(g_size > 0, "Global vector size > 0");
    check(l_size > 0, "Local vector size > 0");
    check(l_size >= g_size, "Local vec ≥ Global vec (constrained DOFs)");

    // Test scatter: set global vec to 1.0, scatter to local
    VecSet(g_vec, 1.0);
    VecSet(l_vec, 0.0);
    DMGlobalToLocal(dm, g_vec, INSERT_VALUES, l_vec);

    // Verify local vector received the values
    PetscReal l_norm;
    VecNorm(l_vec, NORM_INFINITY, &l_norm);
    check(l_norm > 0.5, "GlobalToLocal scatter transfers values");

    // Test reverse: set local to 2.0, scatter to global
    VecSet(l_vec, 2.0);
    VecSet(g_vec, 0.0);
    DMLocalToGlobal(dm, l_vec, INSERT_VALUES, g_vec);

    PetscReal g_norm;
    VecNorm(g_vec, NORM_INFINITY, &g_norm);
    check(g_norm > 1.5, "LocalToGlobal scatter transfers values");

    VecDestroy(&g_vec);
    VecDestroy(&l_vec);
}


// =============================================================================
//  Test 4: MatSetValuesLocal assembly via element injection
// =============================================================================

static void test_4_matrix_assembly_local() {
    std::cout << "\n--- Test 4: MatSetValuesLocal assembly ---\n";

    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    Material<ThreeDimensionalMaterial> mat{mat_site, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    DM dm = M.get_plex();
    Mat K;
    DMCreateMatrix(dm, &K);

    // Assemble stiffness via the model's element injection
    MatZeroEntries(K);
    for (auto& elem : M.elements())
        elem.inject_K(K);
    MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY);

    // Matrix should have non-zero entries
    MatInfo info;
    MatGetInfo(K, MAT_GLOBAL_SUM, &info);
    check(info.nz_used > 0, "Stiffness matrix has non-zero entries");

    // ── Local-index evidence for the MatSetValuesLocal route ──────
    // fix_x(0.0) constrains every DOF of the four nodes on the plane
    // x = 0, so the local numbering (24 DOFs) is wider than the global
    // one (12). The element DOF indices are local: their range exceeds
    // the global size, and only a call that applies the matrix's
    // local-to-global mapping can place them in a 12 x 12 matrix.
    PetscInt g_rows, g_cols;
    MatGetSize(K, &g_rows, &g_cols);
    Vec l_probe;
    DMCreateLocalVector(dm, &l_probe);
    PetscInt l_size;
    VecGetSize(l_probe, &l_size);
    VecDestroy(&l_probe);
    check(g_rows == g_cols && l_size > g_rows,
          "Local numbering is wider than the global matrix (constrained DOFs)");

    ISLocalToGlobalMapping l2g = nullptr;
    MatGetLocalToGlobalMapping(K, &l2g, nullptr);
    check(l2g != nullptr, "DM matrix carries a local-to-global mapping");

    std::vector<PetscInt> local_idx;
    for (auto& elem : M.elements()) {
        const auto& idx = elem.get_dof_indices();
        local_idx.insert(local_idx.end(), idx.begin(), idx.end());
    }
    const PetscInt max_local_index = local_idx.empty()
        ? -1 : *std::max_element(local_idx.begin(), local_idx.end());
    check(local_idx.size() == 24, "Element carries 24 local DOF indices");
    check(max_local_index >= g_rows,
          "Element DOF indices are local (range exceeds the global size)");

    // Applying the mapping must drop exactly the constrained DOFs
    // (negative global index) and keep every other index in range.
    std::vector<PetscInt> global_idx(local_idx.size(), 0);
    if (l2g) {
        ISLocalToGlobalMappingApply(l2g, static_cast<PetscInt>(local_idx.size()),
                                    local_idx.data(), global_idx.data());
    }
    PetscInt n_constrained = 0, n_in_range = 0;
    for (PetscInt g : global_idx) {
        if (g < 0) ++n_constrained;
        else if (g < g_rows) ++n_in_range;
    }
    PetscPrintf(PETSC_COMM_WORLD,
        "  local DOFs = %d, global rows = %d, mapped: %d constrained, %d in range\n",
        (int)l_size, (int)g_rows, (int)n_constrained, (int)n_in_range);
    check(n_constrained == l_size - g_rows,
          "Mapping drops exactly the constrained DOFs");
    check(n_constrained + n_in_range == static_cast<PetscInt>(local_idx.size()),
          "Every unconstrained element DOF maps inside the global matrix");

    PetscPrintf(PETSC_COMM_WORLD, "  K: nnz = %.0f\n", info.nz_used);

    // Matrix should be symmetric (for elastic, ν=0 material)
    PetscReal norm_diff;
    Mat KT;
    MatTranspose(K, MAT_INITIAL_MATRIX, &KT);
    MatAXPY(KT, -1.0, K, SAME_NONZERO_PATTERN);
    MatNorm(KT, NORM_FROBENIUS, &norm_diff);
    check(norm_diff < 1e-10, "Stiffness matrix is symmetric");

    MatDestroy(&KT);
    MatDestroy(&K);
}


// =============================================================================
//  Test 5: SNES solve (nonlinear) under MPI
// =============================================================================

static void test_5_snes_solve_mpi() {
    std::cout << "\n--- Test 5: SNES solve under MPI (elastic) ---\n";

    using Policy = ThreeDimensionalMaterial;

    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    Material<Policy> mat{mat_site, ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    fall_n::NonlinearAnalysis<Policy> nla(&M);

    // Apply force at x=1 face (fx, fy, fz per node)
    M.apply_node_force(1, 0.1, 0.0, 0.0);
    M.apply_node_force(3, 0.1, 0.0, 0.0);
    M.apply_node_force(5, 0.1, 0.0, 0.0);
    M.apply_node_force(7, 0.1, 0.0, 0.0);

    bool ok = nla.solve();
    check(ok, "SNES solve converged");

    // Verify convergence reason is positive
    check(nla.converged_reason() > 0, "SNES converged reason > 0");
    check(nla.num_iterations() > 0, "SNES took at least 1 iteration");

    PetscPrintf(PETSC_COMM_WORLD,
        "  SNES: reason = %d, iterations = %d\n",
        static_cast<int>(nla.converged_reason()),
        static_cast<int>(nla.num_iterations()));

    // Query the live SNES handle: its communicator must be
    // PETSC_COMM_WORLD (or congruent), as for the DM in Test 2.
    SNES snes = nla.get_snes();
    check(snes != nullptr, "SNES handle is non-null");
    MPI_Comm snes_comm;
    PetscObjectGetComm(reinterpret_cast<PetscObject>(snes), &snes_comm);
    int snes_cmp;
    MPI_Comm_compare(snes_comm, PETSC_COMM_WORLD, &snes_cmp);
    check(snes_cmp == MPI_IDENT || snes_cmp == MPI_CONGRUENT,
          "SNES communicator is PETSC_COMM_WORLD (or congruent)");
}


// =============================================================================
//  Test 6: TS solve (dynamic) under MPI
// =============================================================================

static void test_6_ts_solve_mpi() {
    std::cout << "\n--- Test 6: TS solve under MPI (dynamic) ---\n";

    using Policy = ThreeDimensionalMaterial;

    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    Material<Policy> mat{mat_site, ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    fall_n::DynamicAnalysis<Policy> dyn(&M);

    BoundaryConditionSet<DIM> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul})
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    dyn.set_initial_conditions(bcs);

    double omega_est = (M_PI / 2.0) * std::sqrt(E_mod / rho);
    double T_est = 2.0 * M_PI / omega_est;
    double dt = T_est / 50.0;

    bool ok = dyn.solve(0.5 * T_est, dt);
    check(ok, "TS solve converged");

    auto u = dyn.get_nodal_displacement(1);
    check(std::abs(u[0]) > 1e-10, "Non-zero dynamic displacement");

    PetscPrintf(PETSC_COMM_WORLD,
        "  u_x(node 1, t=T/2) = %.6e\n", u[0]);

    // Verify TS uses PETSC_COMM_WORLD
    TS ts = dyn.get_ts();
    MPI_Comm ts_comm;
    PetscObjectGetComm(reinterpret_cast<PetscObject>(ts), &ts_comm);

    int result;
    MPI_Comm_compare(ts_comm, PETSC_COMM_WORLD, &result);
    check(result == MPI_IDENT || result == MPI_CONGRUENT,
          "TS communicator is PETSC_COMM_WORLD");
}


// =============================================================================
//  Test 7: Mass matrix assembly via Model (parallel-safe pattern)
// =============================================================================

static void test_7_mass_matrix_assembly() {
    std::cout << "\n--- Test 7: Mass matrix assembly (parallel-safe) ---\n";

    using Policy = ThreeDimensionalMaterial;

    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial mat_site{E_mod, nu};
    Material<Policy> mat{mat_site, ElasticUpdate{}};

    Model<Policy> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho);

    DM dm = M.get_plex();
    Mat mass;
    DMCreateMatrix(dm, &mass);

    M.assemble_mass_matrix(mass);

    MatInfo info;
    MatGetInfo(mass, MAT_GLOBAL_SUM, &info);
    check(info.nz_used > 0, "Mass matrix has non-zero entries");

    // Mass matrix should be symmetric positive semi-definite
    PetscReal norm_diff;
    Mat MT;
    MatTranspose(mass, MAT_INITIAL_MATRIX, &MT);
    MatAXPY(MT, -1.0, mass, SAME_NONZERO_PATTERN);
    MatNorm(MT, NORM_FROBENIUS, &norm_diff);
    check(norm_diff < 1e-10, "Mass matrix is symmetric");

    // Total mass for unit cube with ρ=1 should equal volume = 1.0
    // Trace of mass matrix / ndofs gives a mass estimate
    Vec ones, Mones;
    DMCreateGlobalVector(dm, &ones);
    DMCreateGlobalVector(dm, &Mones);
    VecSet(ones, 1.0);
    MatMult(mass, ones, Mones);
    PetscReal total_mass;
    VecSum(Mones, &total_mass);

    // Analytic value for the consistent hex8 mass on the unit cube with
    // rho = 1: the full directional block sums to rho V = 1. fix_x(0.0)
    // constrains every DOF of the four nodes on the plane x = 0, so each
    // of the three directional blocks keeps only the 4 x 4 sub-block of
    // the x = 1 face, whose entries (8 diagonal, 4 edge, 2 face-diagonal,
    // over 216) sum to (4*8 + 8*4 + 4*2) / 216 = 1/3. Hence
    // sum(M·1) = 3 * 1/3 = 1. The value is reached only when inject_mass
    // goes through the local-to-global mapping: the element indices are
    // local (24) and the assembled matrix is global (12 x 12).
    PetscInt m_rows, m_cols;
    MatGetSize(mass, &m_rows, &m_cols);
    const double expected_sum = 1.0;
    PetscPrintf(PETSC_COMM_WORLD,
        "  Mass matrix: %d x %d, nnz = %.0f, sum(M·1) = %.10f (expected %.10f)\n",
        (int)m_rows, (int)m_cols, info.nz_used, total_mass, expected_sum);
    check(m_rows == 12 && m_cols == 12,
          "Mass matrix is global (12 x 12) while element indices are local (24)");
    check(std::abs(total_mass - expected_sum) < 1e-10,
          "sum(M·1) = 1: consistent mass assembled through the mapping");

    VecDestroy(&ones);
    VecDestroy(&Mones);
    MatDestroy(&MT);
    MatDestroy(&mass);
}


// =============================================================================
//  Test 8: MPI readiness scorecard
// =============================================================================

static void test_8_mpi_scorecard() {
    std::cout << "\n--- Test 8: MPI readiness scorecard ---\n";

    // This block only summarizes what Tests 2 to 7 verified with live
    // PETSc and MPI handles. It adds no checks of its own and does not
    // contribute to the PASS/FAIL count: a line below is either backed
    // by an assertion above or marked as unverified by this test.
    PetscPrintf(PETSC_COMM_WORLD,
        "\n  ─── MPI Readiness Summary (single rank) ───\n"
        "  verified    PETSC_COMM_WORLD on DM (Test 2), SNES (Test 5), TS (Test 6)\n"
        "  verified    DMLocalToGlobal / DMGlobalToLocal scatter (Test 3)\n"
        "  verified    hex8 stiffness and consistent mass assembled through the\n"
        "              local-to-global mapping (Tests 4 and 7); other element\n"
        "              families are not exercised here\n"
        "  unverified  KSP communicator: not queried by this test\n"
        "  unverified  OpenMP element-level thread safety: not exercised here\n"
        "  unverified  PETSc logging stages: not exercised here\n"
        "  missing     DMPlexDistribute: not yet called\n"
        "  missing     ghost/overlap cells: not configured\n"
        "  missing     multi-rank runs: need DMPlexDistribute first\n\n");
}


// =============================================================================
//  Main
// =============================================================================

int main(int argc, char* argv[]) {
    PetscInitialize(&argc, &argv, nullptr, nullptr);

    std::cout << "═══════════════════════════════════════════════════════\n"
              << "  Phase 6: MPI Scalability Audit\n"
              << "  (single-rank MPI infrastructure verification)\n"
              << "═══════════════════════════════════════════════════════\n";

    test_1_mpi_communicator();
    test_2_dmplex_communicator();
    test_3_local_global_scatter();
    test_4_matrix_assembly_local();
    test_5_snes_solve_mpi();
    test_6_ts_solve_mpi();
    test_7_mass_matrix_assembly();
    test_8_mpi_scorecard();

    std::cout << "\n═══════════════════════════════════════════════════════\n"
              << "  Results: " << passed << " PASSED, " << failed << " FAILED"
              << "  (total: " << (passed + failed) << " checks)\n"
              << "═══════════════════════════════════════════════════════\n";

    PetscFinalize();
    return (failed > 0) ? 1 : 0;
}
