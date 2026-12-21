// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the dynamic analysis pipeline on PETSc TS: time functions and their combinators,
// boundary and initial conditions, consistent and lumped mass, mass assembly, damped and
// forced vibration, the PVD time-series writer and damping assemblers. The undamped free
// vibration is in solve.time_order.
//
// Mesh: single hex8 element, unit cube [0,1]³, 2×2×2 Gauss points.
// BCs: x=0 face clamped (12 DOFs fixed), x=1 face free (4 nodes).

#include <cmath>
#include <numbers>
#include <cstring>
#include <vector>
#include <array>
#include <span>
#include <numeric>
#include <filesystem>
#include <cstddef>
#include <utility>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"
#include "paths.hh"

// ── Project headers ───────────────────────────────────────────────────────────

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/solve/Damping.hh>

// ── Constants ─────────────────────────────────────────────────────────────────

static constexpr std::size_t dim = 3;

static constexpr double E_modulus = 1000.0; // Young's modulus
static constexpr double nu_poisson = 0.0;   // Poisson's ratio (1D-like)
static constexpr double rho_density = 1.0;  // Mass density

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Create a unit cube [0,1]³ domain with 1 hex8 element.
static void create_unit_cube(fall_n::Domain<dim>& D)
{
    D.reserve_nodes(8);
    D.add_node(0, 0.0, 0.0, 0.0);
    D.add_node(1, 1.0, 0.0, 0.0);
    D.add_node(2, 0.0, 1.0, 0.0);
    D.add_node(3, 1.0, 1.0, 0.0);
    D.add_node(4, 0.0, 0.0, 1.0);
    D.add_node(5, 1.0, 0.0, 1.0);
    D.add_node(6, 0.0, 1.0, 1.0);
    D.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    D.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                   conn.data());
    D.build();
}

// =============================================================================
//  TimeFunction factories
// =============================================================================

TEST_CASE("time function factories")
{
    auto f_const = fall_n::bc::constant(3.14);
    CHECK(std::abs(f_const(0.0) - 3.14) < 1e-12);
    CHECK(std::abs(f_const(99.0) - 3.14) < 1e-12);

    auto f_ramp = fall_n::bc::linear_ramp(1.0, 3.0, 0.0, 10.0);
    CHECK(std::abs(f_ramp(0.5) - 0.0) < 1e-12);
    CHECK(std::abs(f_ramp(2.0) - 5.0) < 1e-12);
    CHECK(std::abs(f_ramp(5.0) - 10.0) < 1e-12);

    double omega = 2.0 * std::numbers::pi;
    auto f_harm = fall_n::bc::harmonic(1.0, omega);
    CHECK(std::abs(f_harm(0.0)) < 1e-12);
    CHECK(std::abs(f_harm(0.25) - 1.0) < 1e-10);

    auto f_cos = fall_n::bc::cosine(2.0, omega);
    CHECK(std::abs(f_cos(0.0) - 2.0) < 1e-12);

    auto f_step = fall_n::bc::step(1.0, 0.0, 5.0);
    CHECK(std::abs(f_step(0.5) - 0.0) < 1e-12);
    CHECK(std::abs(f_step(1.5) - 5.0) < 1e-12);

    auto f_pulse = fall_n::bc::pulse(1.0, 2.0, 7.0);
    CHECK(std::abs(f_pulse(0.5)) < 1e-12);
    CHECK(std::abs(f_pulse(1.5) - 7.0) < 1e-12);
    CHECK(std::abs(f_pulse(3.0)) < 1e-12);

    auto f_exp = fall_n::bc::exponential_decay(10.0, 1.0);
    CHECK(std::abs(f_exp(0.0) - 10.0) < 1e-10);
    CHECK(std::abs(f_exp(1.0) - 10.0 * std::exp(-1.0)) < 1e-10);
}

// =============================================================================
//  TimeFunction combinators
// =============================================================================

TEST_CASE("time function combinators")
{
    auto f = fall_n::bc::constant(3.0);
    auto g = fall_n::bc::constant(4.0);

    fall_n::bc::TimeFunction fg = [f, g](double t) { return f(t) * g(t); };
    CHECK(std::abs(fg(0.0) - 12.0) < 1e-12);

    fall_n::bc::TimeFunction fpg = [f, g](double t) { return f(t) + g(t); };
    CHECK(std::abs(fpg(0.0) - 7.0) < 1e-12);
}

// =============================================================================
//  Piecewise-linear TimeFunction
// =============================================================================

TEST_CASE("piecewise-linear time function")
{
    std::vector<std::pair<double, double>> data = {
        {0.0, 0.0}, {1.0, 10.0}, {2.0, 5.0}, {3.0, 15.0}};
    auto f = fall_n::bc::piecewise_linear(data);

    CHECK(std::abs(f(-1.0) - 0.0) < 1e-12);
    CHECK(std::abs(f(0.5) - 5.0) < 1e-12);
    CHECK(std::abs(f(1.5) - 7.5) < 1e-12);
    CHECK(std::abs(f(2.5) - 10.0) < 1e-12);
    CHECK(std::abs(f(5.0) - 15.0) < 1e-12);
}

// =============================================================================
//  bc::Pattern force evaluation
// =============================================================================

TEST_CASE("boundary condition force evaluation")
{
    // Checks the bc::Pattern data structure only; PETSc assembly is
    // exercised by the vibration tests.

    fall_n::bc::Pattern<3> bcs;

    fall_n::bc::NodalLoad<3> bc1;
    bc1.node_id = 5;
    bc1.components[0] = fall_n::bc::constant(100.0);
    bc1.components[1] = fall_n::bc::harmonic(50.0, 2.0 * std::numbers::pi);
    bcs.add_load(std::move(bc1));

    REQUIRE(bcs.loads().size() == 1);
    auto f = bcs.loads()[0].evaluate(0.0);
    CHECK(std::abs(f[0] - 100.0) < 1e-12);
    CHECK(std::abs(f[1]) < 1e-10);
    CHECK(std::abs(f[2]) < 1e-12);

    auto f_quarter = bcs.loads()[0].evaluate(0.25);
    CHECK(std::abs(f_quarter[1] - 50.0) < 1e-8);
}

namespace {

// A node with six degrees of freedom, three translations and three rotations, as a frame or
// shell node in 3D, with local dof indices 0..5.
struct SixDofNode {
    std::array<PetscInt, 6> ids{0, 1, 2, 3, 4, 5};
    std::size_t num_dofs() const { return 6; }
    std::span<const PetscInt> dofs() const { return ids; }
};
struct SixDofDomain {
    SixDofNode n;
    const SixDofNode& node(std::size_t) const { return n; }
};
struct SixDofModel {
    SixDofDomain d;
    SixDofDomain& domain() { return d; }
};

} // namespace

TEST_CASE("a nodal load on a node with rotations sets only the translations")
{
    Vec f;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, 6, &f) == 0);
    ISLocalToGlobalMapping map;
    const PetscInt identity[6] = {0, 1, 2, 3, 4, 5};
    REQUIRE(ISLocalToGlobalMappingCreate(PETSC_COMM_SELF, 1, 6, identity, PETSC_COPY_VALUES,
                                         &map) == 0);
    REQUIRE(VecSetLocalToGlobalMapping(f, map) == 0);

    fall_n::bc::Pattern<3> bcs;
    fall_n::bc::NodalLoad<3> load;
    load.node_id = 0;
    load.components = {fall_n::bc::constant(1.0), fall_n::bc::constant(2.0),
                       fall_n::bc::constant(3.0)};
    bcs.add_load(std::move(load));
    bcs.add_initial_condition({0, {0.1, 0.2, 0.3}, {0.0, 0.0, 0.0}});

    SixDofModel model;
    bcs.evaluate_forces(0.0, f, model);
    const PetscScalar* a;
    REQUIRE(VecGetArrayRead(f, &a) == 0);
    for (int k = 0; k < 3; ++k)
        CHECK(a[k] == doctest::Approx(k + 1.0));
    for (int k = 3; k < 6; ++k)
        CHECK(a[k] == 0.0);
    REQUIRE(VecRestoreArrayRead(f, &a) == 0);

    REQUIRE(VecSet(f, 7.0) == 0);
    Vec v;
    REQUIRE(VecDuplicate(f, &v) == 0);
    REQUIRE(VecSet(v, 7.0) == 0);
    bcs.fill_initial(f, v, model);
    REQUIRE(VecGetArrayRead(f, &a) == 0);
    for (int k = 0; k < 3; ++k)
        CHECK(a[k] == doctest::Approx(0.1 * (k + 1)));
    for (int k = 3; k < 6; ++k)
        CHECK(a[k] == 7.0); // rotations keep their values
    REQUIRE(VecRestoreArrayRead(f, &a) == 0);
    REQUIRE(VecGetArrayRead(v, &a) == 0);
    for (int k = 0; k < 3; ++k)
        CHECK(a[k] == 0.0);
    for (int k = 3; k < 6; ++k)
        CHECK(a[k] == 7.0);
    REQUIRE(VecRestoreArrayRead(v, &a) == 0);

    ISLocalToGlobalMappingDestroy(&map);
    VecDestroy(&v);
    VecDestroy(&f);
}

TEST_CASE("piecewise_linear keeps the input order of points that share a time")
{
    // a drop at t = 1: (1, 5) then (1, 2)
    auto g = fall_n::bc::piecewise_linear({{0.0, 0.0}, {1.0, 5.0}, {1.0, 2.0}, {2.0, 2.0}});
    CHECK(g(0.5) == doctest::Approx(2.5));
    CHECK(g(1.5) == doctest::Approx(2.0));
    // points given out of time order are sorted by time
    auto h = fall_n::bc::piecewise_linear({{2.0, 4.0}, {0.0, 0.0}});
    CHECK(h(1.0) == doctest::Approx(2.0));
}

// =============================================================================
//  Prescribed BC evaluation
// =============================================================================

TEST_CASE("prescribed displacement boundary condition")
{
    fall_n::bc::Pattern<3> bcs;

    fall_n::bc::Prescribed pbc;
    pbc.node_id = 3;
    pbc.dof = 0;
    pbc.value = fall_n::bc::linear_ramp(0.0, 1.0, 0.0, 0.01);

    bcs.prescribe(std::move(pbc));
    REQUIRE(bcs.has_prescribed());
    CHECK(std::abs(bcs.prescribed()[0].value(0.5) - 0.005) < 1e-12);
}

// =============================================================================
//  Initial conditions
// =============================================================================

TEST_CASE("initial conditions")
{
    fall_n::bc::Pattern<3> bcs;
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

TEST_CASE("consistent mass matrix of a unit hex8")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();

    // Set density
    M.set_density(rho_density); // ρ = 1.0

    // Get first element, compute mass matrix
    auto& elem = M.elements()[0];
    CHECK(std::abs(elem.density() - 1.0) < 1e-15);

    auto M_e = elem.consistent_mass();
    const auto n = static_cast<Eigen::Index>(3 * 8); // 24 DOFs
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

TEST_CASE("lumped mass vector")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    auto& elem = M.elements()[0];
    auto m_lumped = elem.lumped_mass();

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

TEST_CASE("mass matrix assembly in the model")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    // Assemble mass matrix via Model
    Mat M_global;
    DMCreateMatrix(M.dm(), &M_global);
    M.assemble_mass(M_global);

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
//  SDOF with Rayleigh damping
// =============================================================================
//
//  Unit cube, x=0 clamped, x=1 face displaced by 0.001 with zero velocity, with Rayleigh
//  damping. The final amplitude must be below the initial displacement. The undamped
//  free vibration is checked against its discrete mode in solve.time_order.

TEST_CASE("free vibration with Rayleigh damping")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis dyn(M);

    fall_n::bc::Pattern<3> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }
    dyn.set_initial_conditions(bcs);

    // Rayleigh damping: α_M=5.0, β_K=0.001 (moderate damping)
    dyn.set_damping(fall_n::solve::Rayleigh{.alpha_M = 5.0, .beta_K = 0.001});

    double omega_est = (std::numbers::pi / 2.0) * std::sqrt(E_modulus / rho_density);
    double T_est = 2.0 * std::numbers::pi / omega_est;
    double dt = T_est / 100.0;
    double t_final = 3.0 * T_est;

    bool ok = dyn.solve({.end = t_final, .dt = dt});
    REQUIRE(ok);

    auto u_final = dyn.nodal_displacement(1);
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

TEST_CASE("forced harmonic vibration")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::ElasticMaterial3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat, fall_n::mat::ElasticUpdate{}};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis dyn(M);

    // Apply harmonic force at x=1 face
    double F0 = 0.1;       // force amplitude per node
    double omega_f = 10.0; // forcing frequency

    fall_n::bc::Pattern<3> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        fall_n::bc::NodalLoad<3> fbc;
        fbc.node_id = id;
        fbc.components[0] = fall_n::bc::harmonic(F0, omega_f);
        bcs.add_load(std::move(fbc));
    }

    dyn.set_pattern(bcs);

    // Light damping to reach steady state faster
    dyn.set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.5, .beta_K = 0.0001});

    double T_f = 2.0 * std::numbers::pi / omega_f; // forcing period
    double dt = T_f / 40.0;
    double t_final = 5.0 * T_f; // 5 forcing cycles

    bool ok = dyn.solve({.end = t_final, .dt = dt});
    REQUIRE(ok);

    auto u_final = dyn.nodal_displacement(1);
    double u_x = u_final[0];

    // Displacement should be non-zero (response to forcing)
    CHECK(std::abs(u_x) > 1e-12);
}

// =============================================================================
//  io::vtk::PvdWriter
// =============================================================================

TEST_CASE("PVD writer")
{
    const auto tmp = fall_n::test::out_dir("solve.dynamic_analysis");
    auto base = (tmp / "simulation").string();

    fall_n::io::vtk::PvdWriter pvd(base);

    auto snap0 = (tmp / "simulation_000000.vtu").string();
    auto snap42 = (tmp / "simulation_000042.vtu").string();
    auto snap1 = (tmp / "simulation_000001.vtu").string();
    auto snap2 = (tmp / "simulation_000002.vtu").string();

    CHECK(pvd.snapshot_filename(0) == snap0);
    CHECK(pvd.snapshot_filename(42) == snap42);

    pvd.add(0.0, snap0);
    pvd.add(0.001, snap1);
    pvd.add(0.002, snap2);

    CHECK(pvd.num_steps() == 3);

    pvd.write();

    // Check that the .pvd file was created
    bool pvd_exists = std::filesystem::exists(tmp / "simulation.pvd");
    CHECK(pvd_exists);
}

// =============================================================================
//  Concept checks
// =============================================================================

TEST_CASE("damping assemblers and mass method concepts")
{
    // solve::Damping is a callable
    fall_n::solve::Damping da = fall_n::solve::Rayleigh{.alpha_M = 1.0, .beta_K = 0.001};
    CHECK(static_cast<bool>(da));

    fall_n::solve::Damping da_none = fall_n::solve::none();
    CHECK(!static_cast<bool>(da_none));

    // elem::Continuum has mass methods (compile-time check)
    using ElementType = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
    static_assert(
        requires(ElementType e) { e.set_density(1.0); }, "ContinuumElement has set_density");
    static_assert(requires(ElementType e) { e.density(); }, "ContinuumElement has density()");
    static_assert(
        requires(ElementType e) { e.consistent_mass(); },
        "ContinuumElement has compute_consistent_mass_matrix");
    static_assert(
        requires(ElementType e) { e.lumped_mass(); },
        "ContinuumElement has compute_lumped_mass_vector");

    // The static_asserts above are the checks; reaching here means they compiled.
    CHECK(true);
}

// =============================================================================
//  Ground motion BC evaluation
// =============================================================================

TEST_CASE("ground motion boundary condition")
{
    fall_n::bc::Pattern<3> bcs;
    fall_n::bc::UniformExcitation gm;
    gm.axis = 0;                                                          // x-direction
    gm.acceleration = fall_n::bc::harmonic(9.81, 2.0 * std::numbers::pi); // 1 Hz shaking

    bcs.add_excitation(std::move(gm));
    CHECK(bcs.has_excitation());
    REQUIRE(bcs.excitations().size() == 1);

    double ag = bcs.excitations()[0].acceleration(0.25);
    CHECK(std::abs(ag - 9.81) < 1e-8);
}
