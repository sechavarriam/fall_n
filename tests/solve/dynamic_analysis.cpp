// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests fall_n::DynamicAnalysis on PETSc TS: damped free and forced vibration, the damping
// assemblers and the mass methods they need, and the stiffness-proportional damping of a
// preloaded model. The undamped free vibration is in solve.time_order.
//
// Mesh: single hex8 element, unit cube [0,1]³, 2×2×2 Gauss points.
// BCs: x=0 face clamped (12 DOFs fixed), x=1 face free (4 nodes).

#include <vector>
#include <cmath>
#include <numbers>
#include <cstring>
#include <array>
#include <numeric>
#include <cstddef>
#include <utility>

#include <petsc.h>
#include <Eigen/Dense>

#include "doctest.h"

// ── Project headers ───────────────────────────────────────────────────────────

#include <fall_n/io/query.hh>
#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>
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
//  SDOF with Rayleigh damping
// =============================================================================
//
//  Unit cube, x=0 clamped, x=1 face displaced by 0.001 with zero velocity, with Rayleigh
//  damping. The final amplitude must be below the initial displacement. The undamped
//  free vibration is checked against its discrete mode in solve.time_order.

namespace {

/// The degrees of freedom of one node in the accepted displacement of a model, prescribed
/// values included.
template <typename ModelType>
std::vector<double> nodal_displacement(const ModelType& model, std::size_t node_id)
{
    const std::size_t count = model.domain().node(node_id).num_dofs();
    std::vector<double> values(count);
    for (std::size_t dof = 0; dof < count; ++dof) {
        values[dof] = fall_n::io::nodal_dof_value(model, model.displacement(), node_id, dof);
    }
    return values;
}

} // namespace

TEST_CASE("free vibration with Rayleigh damping")
{
    fall_n::Domain<dim> D;
    create_unit_cube(D);

    fall_n::mat::LinearElastic3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat};

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> M{D, mat};
    M.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    M.setup();
    M.set_density(rho_density);

    fall_n::DynamicAnalysis dyn(M);

    fall_n::bc::Pattern<3> bcs;
    for (std::size_t id : {1ul, 3ul, 5ul, 7ul}) {
        bcs.add_initial_condition({id, {0.001, 0.0, 0.0}, {0.0, 0.0, 0.0}});
    }
    dyn.model().set_pattern(bcs);

    // Rayleigh damping: α_M=5.0, β_K=0.001 (moderate damping)
    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 5.0, .beta_K = 0.001});

    double omega_est = (std::numbers::pi / 2.0) * std::sqrt(E_modulus / rho_density);
    double T_est = 2.0 * std::numbers::pi / omega_est;
    double dt = T_est / 100.0;
    double t_final = 3.0 * T_est;

    bool ok = dyn.solve({.end = t_final, .dt = dt});
    REQUIRE(ok);

    auto u_final = nodal_displacement(dyn.model(), 1);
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

    fall_n::mat::LinearElastic3D linear_mat{E_modulus, nu_poisson};
    fall_n::Material<fall_n::mat::Solid3D> mat{linear_mat};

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

    dyn.model().set_pattern(bcs);

    // Light damping to reach steady state faster
    dyn.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.5, .beta_K = 0.0001});

    double T_f = 2.0 * std::numbers::pi / omega_f; // forcing period
    double dt = T_f / 40.0;
    double t_final = 5.0 * T_f; // 5 forcing cycles

    bool ok = dyn.solve({.end = t_final, .dt = dt});
    REQUIRE(ok);

    auto u_final = nodal_displacement(dyn.model(), 1);
    double u_x = u_final[0];

    // Displacement should be non-zero (response to forcing)
    CHECK(std::abs(u_x) > 1e-12);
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
//  Damping matrix of a preloaded model
// =============================================================================
//
//  The elements assemble their linear stiffness from the tangent without a strain, the stiffness
//  of the virgin point (mat.initial_tangent), so the K₀ of the Rayleigh damping C = α M + β K₀
//  is a property of the undeformed, unloaded structure and cannot depend on a preload committed
//  before the analysis starts.

namespace {

constexpr double steel_modulus = 200000.0; // MPa

// RC column section of 0.5 m x 0.5 m.
fall_n::Material<fall_n::mat::Timoshenko3D> rc_column()
{
    return fall_n::rc::make_section(
        fall_n::rc::ColumnSpec{.b = 0.5,
                               .h = 0.5,
                               .cover = 0.04,
                               .bar_diameter = 0.020,
                               .tie_spacing = 0.10,
                               .fpc = 35.0,
                               .nu = 0.20,
                               .steel = {.E = steel_modulus, .fy = 420.0, .b = 0.01},
                               .tie_fy = 420.0});
}

void build_line(fall_n::Domain<3>& domain, std::size_t nodes, double length)
{
    for (std::size_t i = 0; i < nodes; ++i) {
        domain.add_node(static_cast<PetscInt>(i), 0.0, 0.0,
                        length * static_cast<double>(i) / static_cast<double>(nodes - 1));
    }
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    if (nodes == 2) {
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, conn.data());
    } else {
        domain.add_cell<fall_n::mesh::Lagrange<3, 4>>(fall_n::gauss::Legendre<3>{}, 0, conn.data());
    }
    domain.build();
}

// C = K₀ of a one-element RC column of 3.2 m, after a converged static step with the axial
// force P at the top when P ≠ 0.
Eigen::MatrixXd stiffness_damping(double P)
{
    fall_n::Domain<3> domain;
    build_line(domain, 2, 3.2);
    fall_n::FrameModel::container_type elements;
    elements.emplace_back(
        fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>{&domain.cell(0), rc_column()});
    fall_n::FrameModel model{domain, std::move(elements)};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();

    if (P != 0.0) {
        model.add_load(1, 0.0, 0.0, P, 0.0, 0.0, 0.0);
        fall_n::NonlinearAnalysis preload{model};
        REQUIRE(preload.solve_incremental({.count = 4, .max_bisections = 4}));
    }

    fall_n::DynamicAnalysis dynamics{model};
    dynamics.model().set_density(2.4e-3);
    dynamics.model().set_damping(fall_n::solve::Rayleigh{.alpha_M = 0.0, .beta_K = 1.0});
    dynamics.setup();

    Mat dense = nullptr;
    MatConvert(dynamics.damping_matrix(), MATSEQDENSE, MAT_INITIAL_MATRIX, &dense);
    PetscInt n = 0;
    MatGetSize(dense, &n, nullptr);
    Eigen::MatrixXd C(n, n);
    for (PetscInt i = 0; i < n; ++i) {
        for (PetscInt j = 0; j < n; ++j) {
            PetscScalar value = 0.0;
            MatGetValue(dense, i, j, &value);
            C(i, j) = value;
        }
    }
    MatDestroy(&dense);
    return C;
}

} // namespace

TEST_CASE("the stiffness-proportional damping does not depend on a static preload")
{
    const Eigen::MatrixXd virgin = stiffness_damping(0.0);
    const Eigen::MatrixXd preloaded = stiffness_damping(-1.0);
    INFO("axial entry of K0: virgin " << virgin(2, 2) << ", after 1 MN of compression "
                                      << preloaded(2, 2));
    REQUIRE(virgin.norm() > 0.0);
    CHECK((preloaded - virgin).norm() == 0.0);
}
