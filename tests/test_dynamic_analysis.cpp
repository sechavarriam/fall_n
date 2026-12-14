// Tests the dynamic analysis pipeline on PETSc TS: time functions and their combinators,
// boundary and initial conditions, consistent and lumped mass, mass assembly, free,
// damped and forced vibration, the PVD time-series writer and damping assemblers.
//
// Mesh: single hex8 element, unit cube [0,1]³, 2×2×2 Gauss points.
// BCs: x=0 face clamped (12 DOFs fixed), x=1 face free (4 nodes).

#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <numeric>
#include <filesystem>

#include <petsc.h>

#include "doctest.h"

// ── Project headers ───────────────────────────────────────────────────────────

#include "header_files.hh"

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t DIM  = 3;

static constexpr double E_modulus  = 1000.0;   // Young's modulus
static constexpr double nu_poisson = 0.0;      // Poisson's ratio (1D-like)
static constexpr double rho_density = 1.0;     // Mass density

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Create a unit cube [0,1]³ domain with 1 hex8 element.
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
        fall_n::gauss::GaussLegendreCellIntegrator<2, 2, 2>{}, 0, conn.data());
    D.assemble_sieve();
}


// =============================================================================
//  TimeFunction factories
// =============================================================================

TEST_CASE("time function factories") {
    auto f_const = time_fn::constant(3.14);
    CHECK(std::abs(f_const(0.0) - 3.14) < 1e-12);
    CHECK(std::abs(f_const(99.0) - 3.14) < 1e-12);

    auto f_zero = time_fn::zero();
    CHECK(std::abs(f_zero(42.0)) < 1e-12);

    auto f_ramp = time_fn::linear_ramp(1.0, 3.0, 0.0, 10.0);
    CHECK(std::abs(f_ramp(0.5) - 0.0) < 1e-12);
    CHECK(std::abs(f_ramp(2.0) - 5.0) < 1e-12);
    CHECK(std::abs(f_ramp(5.0) - 10.0) < 1e-12);

    double omega = 2.0 * M_PI;
    auto f_harm = time_fn::harmonic(1.0, omega);
    CHECK(std::abs(f_harm(0.0)) < 1e-12);
    CHECK(std::abs(f_harm(0.25) - 1.0) < 1e-10);

    auto f_cos = time_fn::cosine(2.0, omega);
    CHECK(std::abs(f_cos(0.0) - 2.0) < 1e-12);

    auto f_step = time_fn::step(1.0, 0.0, 5.0);
    CHECK(std::abs(f_step(0.5) - 0.0) < 1e-12);
    CHECK(std::abs(f_step(1.5) - 5.0) < 1e-12);

    auto f_pulse = time_fn::pulse(1.0, 2.0, 7.0);
    CHECK(std::abs(f_pulse(0.5)) < 1e-12);
    CHECK(std::abs(f_pulse(1.5) - 7.0) < 1e-12);
    CHECK(std::abs(f_pulse(3.0)) < 1e-12);

    auto f_exp = time_fn::exponential_decay(10.0, 1.0);
    CHECK(std::abs(f_exp(0.0) - 10.0) < 1e-10);
    CHECK(std::abs(f_exp(1.0) - 10.0 * std::exp(-1.0)) < 1e-10);
}


// =============================================================================
//  TimeFunction combinators
// =============================================================================

TEST_CASE("time function combinators") {
    auto f = time_fn::constant(3.0);
    auto g = time_fn::constant(4.0);

    auto fg = time_fn::product(f, g);
    CHECK(std::abs(fg(0.0) - 12.0) < 1e-12);

    auto fpg = time_fn::sum(f, g);
    CHECK(std::abs(fpg(0.0) - 7.0) < 1e-12);

    auto sf = time_fn::scale(2.5, f);
    CHECK(std::abs(sf(0.0) - 7.5) < 1e-12);
}


// =============================================================================
//  Piecewise-linear TimeFunction
// =============================================================================

TEST_CASE("piecewise-linear time function") {
    std::vector<std::pair<double, double>> data = {
        {0.0, 0.0}, {1.0, 10.0}, {2.0, 5.0}, {3.0, 15.0}
    };
    auto f = time_fn::piecewise_linear(data);

    CHECK(std::abs(f(-1.0) - 0.0) < 1e-12);
    CHECK(std::abs(f(0.5) - 5.0) < 1e-12);
    CHECK(std::abs(f(1.5) - 7.5) < 1e-12);
    CHECK(std::abs(f(2.5) - 10.0) < 1e-12);
    CHECK(std::abs(f(5.0) - 15.0) < 1e-12);
}


// =============================================================================
//  BoundaryConditionSet force evaluation
// =============================================================================

TEST_CASE("boundary condition force evaluation") {
    // Checks the BoundaryConditionSet data structure only; PETSc assembly is
    // exercised by the vibration tests.

    BoundaryConditionSet<3> bcs;

    NodalForceBC<3> bc1;
    bc1.node_id = 5;
    bc1.components[0] = time_fn::constant(100.0);
    bc1.components[1] = time_fn::harmonic(50.0, 2.0 * M_PI);
    bc1.components[2] = time_fn::zero();
    bcs.add_force(std::move(bc1));

    REQUIRE(bcs.forces().size() == 1);
    auto f = bcs.forces()[0].evaluate(0.0);
    CHECK(std::abs(f[0] - 100.0) < 1e-12);
    CHECK(std::abs(f[1]) < 1e-10);
    CHECK(std::abs(f[2]) < 1e-12);

    auto f_quarter = bcs.forces()[0].evaluate(0.25);
    CHECK(std::abs(f_quarter[1] - 50.0) < 1e-8);
}


// =============================================================================
//  Prescribed BC evaluation
// =============================================================================

TEST_CASE("prescribed displacement boundary condition") {
    BoundaryConditionSet<3> bcs;

    PrescribedBC pbc;
    pbc.node_id = 3;
    pbc.local_dof = 0;
    pbc.displacement = time_fn::linear_ramp(0.0, 1.0, 0.0, 0.01);
    pbc.velocity = time_fn::constant(0.01);  // du/dt = const
    pbc.acceleration = time_fn::zero();

    bcs.add_prescribed(std::move(pbc));
    REQUIRE(bcs.has_prescribed());
    CHECK(std::abs(bcs.prescribed()[0].eval_displacement(0.5) - 0.005) < 1e-12);
    CHECK(std::abs(bcs.prescribed()[0].eval_velocity(0.5) - 0.01) < 1e-12);
}


// =============================================================================
//  Initial conditions
// =============================================================================

TEST_CASE("initial conditions") {
    BoundaryConditionSet<3> bcs;
    bcs.add_initial_condition({1, {0.01, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    bcs.add_initial_condition({3, {0.01, 0.0, 0.0}, {0.0, 0.0, 0.0}});

    REQUIRE(bcs.initial_conditions().size() == 2);
    CHECK(std::abs(bcs.initial_conditions()[0].displacement[0] - 0.01) < 1e-15);
}


// =============================================================================
//  Consistent mass matrix for hex8 unit cube
// =============================================================================
//
//  For a unit cube [0,1]³ with ρ=1 and 8-node hex element:
//  - Total mass = ρ·V = 1·1 = 1
//  - The consistent mass matrix M_e has the property:
//    Σ_i Σ_j M_ij = ρ·V (for each DOF direction)
//  - For ρ=1: Σ_i M_ii = 1 (diagonal sum per direction = total mass)

TEST_CASE("consistent mass matrix of a unit hex8") {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{linear_mat, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();

    // Set density
    M.set_density(rho_density);  // ρ = 1.0

    // Get first element, compute mass matrix
    auto& elem = M.elements()[0];
    CHECK(std::abs(elem.density() - 1.0) < 1e-15);

    auto M_e = elem.compute_consistent_mass_matrix();
    const auto n = static_cast<Eigen::Index>(3 * 8);  // 24 DOFs
    CHECK((M_e.rows() == n && M_e.cols() == n));

    // Total mass check: for each direction d, the sum of entries in 
    // rows/cols corresponding to direction d should equal ρ·V = 1
    // Sum ALL entries: this should equal dim * ρ * V = 3
    double total_sum = M_e.sum();
    CHECK(std::abs(total_sum - 3.0) < 1e-10);

    // Mass matrix should be symmetric
    CHECK((M_e - M_e.transpose()).norm() < 1e-12);

    // Mass matrix should be positive semi-definite (all eigenvalues ≥ 0)
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M_e);
    CHECK(es.eigenvalues().minCoeff() >= -1e-12);
}


// =============================================================================
//  Lumped mass vector (row-sum)
// =============================================================================

TEST_CASE("lumped mass vector") {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{linear_mat, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho_density);

    auto& elem = M.elements()[0];
    auto m_lumped = elem.compute_lumped_mass_vector();

    CHECK(m_lumped.size() == 24);

    // Total lumped mass = sum of diagonal = ρ·V per direction × dim
    double total_lumped = m_lumped.sum();
    CHECK(std::abs(total_lumped - 3.0) < 1e-10);

    // All entries should be positive (for standard elements)
    CHECK(m_lumped.minCoeff() > 0.0);

}


// =============================================================================
//  Mass matrix assembly in Model
// =============================================================================

TEST_CASE("mass matrix assembly in the model") {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{linear_mat, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho_density);

    // Assemble mass matrix via Model
    Mat M_global;
    DMCreateMatrix(M.get_plex(), &M_global);
    M.assemble_mass_matrix(M_global);

    // Check that matrix is assembled and has non-zero entries
    PetscInt m, n;
    MatGetSize(M_global, &m, &n);
    CHECK((m > 0 && n > 0));
    CHECK(m == n);

    MatInfo info;
    MatGetInfo(M_global, MAT_LOCAL, &info);
    CHECK(info.nz_used > 0);

    MatDestroy(&M_global);
}


// =============================================================================
//  SDOF free vibration via DynamicAnalysis
// =============================================================================
//
//  Setup: Unit cube, x=0 clamped, x=1 free.
//  With E=1000, ν=0, ρ=1, unit cross-section:
//    Axial stiffness: K = E·A/L = 1000 (for uniform bar)
//    But with a 3D hex8 element, the effective axial stiffness and mass
//    depend on the full 3D stiffness matrix and mass matrix.
//
//  The checks are qualitative: starting from an initial x-displacement u₀
//  on the x=1 face with zero velocity, the final displacement is non-zero
//  and bounded by 10·u₀.

TEST_CASE("free vibration with generalized-alpha") {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{linear_mat, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho_density);

    // ── Create DynamicAnalysis ──────────────────────────────────────

    fall_n::DynamicAnalysis<ThreeDimensionalMaterial> dyn(&M);

    // ── Set initial conditions: u₀ = 0.001 at x=1 face ─────────────

    BoundaryConditionSet<3> bcs;
    // Initial displacement: 0.001 in x at nodes 1,3,5,7
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }

    // No external forces — pure free vibration
    dyn.set_initial_conditions(bcs);

    // ── Estimate natural frequency ──────────────────────────────────
    //
    // For a uniform bar (simplified):
    //   ω₁ = (π/2L)·√(E/ρ) = (π/2)·√(1000/1) ≈ 49.67 rad/s
    //   T₁ = 2π/ω₁ ≈ 0.1265 s
    //
    // For the 3D hex8 element, the effective frequency will be
    // somewhat different due to the 3D nature, but on the same order.
    
    double omega_est = (M_PI / 2.0) * std::sqrt(E_modulus / rho_density);
    double T_est = 2.0 * M_PI / omega_est;

    // Solve for 1.5 periods with ~100 steps per period
    double dt = T_est / 100.0;
    double t_final = 1.5 * T_est;

    bool ok = dyn.solve(t_final, dt);
    REQUIRE(ok);

    auto u_final = dyn.get_nodal_displacement(1);
    double u_x_final = u_final[0];

    // At t = 1.5·T, for undamped vibration: u ≈ u₀·cos(ω·1.5T) = u₀·cos(3π) = −u₀
    // But the 3D element's actual frequency differs, so just verify magnitude
    CHECK(std::abs(u_x_final) < 10.0 * 0.001);
    CHECK(std::abs(u_x_final) > 1e-10);
}


// =============================================================================
//  SDOF with Rayleigh damping
// =============================================================================
//
//  Same setup as the undamped free vibration, with Rayleigh damping.
//  The final amplitude must be below the initial displacement.

TEST_CASE("free vibration with Rayleigh damping") {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{linear_mat, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis<ThreeDimensionalMaterial> dyn(&M);

    BoundaryConditionSet<3> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }
    dyn.set_initial_conditions(bcs);

    // Rayleigh damping: α_M=5.0, β_K=0.001 (moderate damping)
    dyn.set_rayleigh_damping(5.0, 0.001);

    double omega_est = (M_PI / 2.0) * std::sqrt(E_modulus / rho_density);
    double T_est = 2.0 * M_PI / omega_est;
    double dt = T_est / 100.0;
    double t_final = 3.0 * T_est;

    bool ok = dyn.solve(t_final, dt);
    REQUIRE(ok);

    auto u_final = dyn.get_nodal_displacement(1);
    double u_x_final = u_final[0];

    // After 3 periods with moderate damping, amplitude should be
    // significantly less than initial 0.001
    CHECK(std::abs(u_x_final) < 0.001);
}


// =============================================================================
//  Forced vibration (harmonic excitation)
// =============================================================================
//
//  Apply a harmonic force at the x=1 face and verify that the
//  DynamicAnalysis computes a non-trivial response.

TEST_CASE("forced harmonic vibration") {
    Domain<DIM> D;
    create_unit_cube(D);

    ContinuumIsotropicElasticMaterial linear_mat{E_modulus, nu_poisson};
    Material<ThreeDimensionalMaterial> mat{linear_mat, ElasticUpdate{}};

    Model<ThreeDimensionalMaterial> M{D, mat};
    M.fix_x(0.0);
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis<ThreeDimensionalMaterial> dyn(&M);

    // Apply harmonic force at x=1 face
    double F0 = 0.1;   // force amplitude per node
    double omega_f = 10.0;  // forcing frequency

    BoundaryConditionSet<3> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        NodalForceBC<3> fbc;
        fbc.node_id = id;
        fbc.components[0] = time_fn::harmonic(F0, omega_f);
        fbc.components[1] = time_fn::zero();
        fbc.components[2] = time_fn::zero();
        bcs.add_force(std::move(fbc));
    }

    dyn.set_boundary_conditions(bcs);

    // Light damping to reach steady state faster
    dyn.set_rayleigh_damping(0.5, 0.0001);

    double T_f = 2.0 * M_PI / omega_f;  // forcing period
    double dt = T_f / 40.0;
    double t_final = 5.0 * T_f;  // 5 forcing cycles

    bool ok = dyn.solve(t_final, dt);
    REQUIRE(ok);

    auto u_final = dyn.get_nodal_displacement(1);
    double u_x = u_final[0];

    // Displacement should be non-zero (response to forcing)
    CHECK(std::abs(u_x) > 1e-12);
}


// =============================================================================
//  PVDWriter
// =============================================================================

TEST_CASE("PVD writer") {
    auto tmp = std::filesystem::temp_directory_path() / "fall_n_test_dynamics";
    auto base = (tmp / "simulation").string();

    PVDWriter pvd(base);

    auto snap0  = (tmp / "simulation_000000.vtu").string();
    auto snap42 = (tmp / "simulation_000042.vtu").string();
    auto snap1  = (tmp / "simulation_000001.vtu").string();
    auto snap2  = (tmp / "simulation_000002.vtu").string();

    CHECK(pvd.snapshot_filename(0) == snap0);
    CHECK(pvd.snapshot_filename(42) == snap42);

    pvd.add_timestep(0.0, snap0);
    pvd.add_timestep(0.001, snap1);
    pvd.add_timestep(0.002, snap2);

    CHECK(pvd.num_timesteps() == 3);

    pvd.write();

    // Check that the .pvd file was created
    bool pvd_exists = std::filesystem::exists(tmp / "simulation.pvd");
    CHECK(pvd_exists);

    // Clean up
    std::filesystem::remove_all(tmp);
}


// =============================================================================
//  Concept checks
// =============================================================================

TEST_CASE("damping assemblers and mass method concepts") {
    // DampingAssembler is a callable
    DampingAssembler da = damping::rayleigh(1.0, 0.001);
    CHECK(static_cast<bool>(da));

    DampingAssembler da_none = damping::none();
    CHECK(!static_cast<bool>(da_none));

    // ContinuumElement has mass methods (compile-time check)
    using ElemT = ContinuumElement<ThreeDimensionalMaterial, 3, continuum::SmallStrain>;
    static_assert(requires(ElemT e) { e.set_density(1.0); },
                  "ContinuumElement has set_density");
    static_assert(requires(ElemT e) { e.density(); },
                  "ContinuumElement has density()");
    static_assert(requires(ElemT e) { e.compute_consistent_mass_matrix(); },
                  "ContinuumElement has compute_consistent_mass_matrix");
    static_assert(requires(ElemT e) { e.compute_lumped_mass_vector(); },
                  "ContinuumElement has compute_lumped_mass_vector");

    // The static_asserts above are the checks; reaching here means they compiled.
    CHECK(true);
}


// =============================================================================
//  Ground motion BC evaluation
// =============================================================================

TEST_CASE("ground motion boundary condition") {
    BoundaryConditionSet<3> bcs;
    GroundMotionBC gm;
    gm.direction = 0;  // x-direction
    gm.acceleration = time_fn::harmonic(9.81, 2.0 * M_PI);  // 1 Hz shaking

    bcs.add_ground_motion(std::move(gm));
    CHECK(bcs.has_ground_motion());
    REQUIRE(bcs.ground_motions().size() == 1);

    double ag = bcs.ground_motions()[0].eval(0.25);
    CHECK(std::abs(ag - 9.81) < 1e-8);
}
