// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the XFEM shifted Heaviside enrichment: crack geometry, cohesive laws, enriched elements,
// crack-crossing bridges and direct tension against exact solutions.

#include <fall_n/xfem/cohesive_law.hh>
#include <fall_n/xfem/jump.hh>
#include <fall_n/xfem/RebarBridge.hh>
#include <fall_n/xfem/Continuum.hh>
#include <fall_n/petsc/dof.hh>
#include <fall_n/xfem/EnrichedDisplacement.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/Domain.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>

#include <Eigen/Dense>
#include <petsc.h>

#include "check.hh"
#include "dofs.hh"
#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void make_unit_cube(fall_n::Domain<3>& domain)
{
    domain.reserve_nodes(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        conn.data());
    domain.build();
}

using fall_n::xfem::Side;
using fall_n::xfem::PlaneLevelSet;
using fall_n::xfem::CrackPlane;
using fall_n::xfem::PlaneSource;
using fall_n::xfem::Enrichment;
using fall_n::xfem::CohesiveParameters;
using fall_n::xfem::CohesiveCrackVariables;
using fall_n::xfem::CohesiveTangent;
using fall_n::xfem::CohesiveSoftening;
using fall_n::xfem::evaluate_cohesive_law;
using fall_n::xfem::is_cut;
using fall_n::xfem::band_opening;
using fall_n::xfem::make_crack_band;
using fall_n::xfem::mark_enriched;
using fall_n::xfem::enrich;
using fall_n::xfem::EnrichedDisplacement;
using fall_n::petsc::global_dof;
using fall_n::petsc::local_dof;
using fall_n::xfem::split_jump;
using fall_n::xfem::RebarBridge;
using fall_n::xfem::AxisFrame;
using fall_n::xfem::SlipParameters;
using fall_n::xfem::SlipVariables;
using fall_n::xfem::evaluate_slip_law;

// Plane x = 0 with an unnormalized normal along +x.
const fall_n::xfem::PlaneLevelSet crack{Eigen::Vector3d::Zero(), Eigen::Vector3d{2.0, 0.0, 0.0}};

} // namespace

TEST_CASE("plane crack level set classifies both sides")
{
    // Plane crack level-set normal is normalized.
    CHECK(std::abs(crack.normal.norm() - 1.0) < 1.0e-14);
    // Level set classifies the negative side.
    CHECK(crack.side(Eigen::Vector3d{-1.0, 0.0, 0.0}) == fall_n::xfem::Side::negative);
    // Level set classifies the positive side.
    CHECK(crack.side(Eigen::Vector3d{1.0, 0.0, 0.0}) == fall_n::xfem::Side::positive);
    // Level set classifies points on the interface.
    CHECK(crack.side(Eigen::Vector3d::Zero()) == fall_n::xfem::Side::on_interface);
}

TEST_CASE("shifted Heaviside enrichment captures the crack jump")
{
    const fall_n::xfem::Enrichment enrichment{crack};
    const Eigen::Vector3d negative_node{-1.0, 0.0, 0.0};
    // Shifted Heaviside enrichment vanishes at its own node.
    CHECK(enrichment(negative_node, negative_node) == 0.0);
    // Shifted Heaviside enrichment captures the crack jump.
    CHECK(enrichment(Eigen::Vector3d{1.0, 0.0, 0.0}, negative_node) == 2.0);
}

TEST_CASE("shared crack kinematics split the jump")
{
    const auto jump =
        fall_n::xfem::split_jump(Eigen::Vector3d{2.0, 0.0, 0.0}, Eigen::Vector3d{0.10, 0.03, 0.0});
    // Shared crack kinematics extracts normal opening.
    CHECK(std::abs(jump.opening - 0.10) < 1.0e-14);
    // Shared crack kinematics extracts tangential slip.
    CHECK((jump.slip - Eigen::Vector3d{0.0, 0.03, 0.0}).norm() < 1.0e-14);
    // Crack-band strain converts to an objective opening length.
    CHECK(std::abs(fall_n::xfem::band_opening(2.0e-4, 400.0) - 0.08) < 1.0e-14);
}

TEST_CASE("cut elements and enriched nodes")
{
    const std::array<Eigen::Vector3d, 5> nodes{
        Eigen::Vector3d{-1.0, -1.0, 0.0}, Eigen::Vector3d{1.0, -1.0, 0.0},
        Eigen::Vector3d{-1.0, 1.0, 0.0}, Eigen::Vector3d{1.0, 1.0, 0.0},
        Eigen::Vector3d{2.0, 2.0, 0.0}};
    const std::array<std::size_t, 4> cut_element{0, 1, 2, 3};
    const std::array<std::size_t, 3> uncut_element{1, 3, 4};

    // Sign-changing element is classified as cut.
    CHECK(fall_n::xfem::is_cut(nodes, cut_element, crack));
    // Same-side element is not classified as cut.
    CHECK(!fall_n::xfem::is_cut(nodes, uncut_element, crack));

    const std::vector<std::vector<std::size_t>> elements{{0, 1, 2, 3}, {1, 3, 4}};
    const auto enriched = fall_n::xfem::mark_enriched(nodes, elements, crack);

    // XFEM enrichment mask has one flag per node.
    CHECK(enriched.size() == nodes.size());
    // Nodes belonging to a cut element are enriched.
    CHECK((enriched[0] && enriched[1] && enriched[2] && enriched[3]));
    // Node used only by an uncut element is not enriched.
    CHECK(!enriched[4]);
}

TEST_CASE("a 3D column crack enriches only the nodes of the cut base element")
{
    const fall_n::xfem::PlaneLevelSet base_crack{Eigen::Vector3d{0.0, 0.0, 0.25},
                                                 Eigen::Vector3d::UnitZ()};
    const std::array<Eigen::Vector3d, 12> column_nodes{
        Eigen::Vector3d{-1.0, -1.0, 0.0}, Eigen::Vector3d{1.0, -1.0, 0.0},
        Eigen::Vector3d{-1.0, 1.0, 0.0},  Eigen::Vector3d{1.0, 1.0, 0.0},
        Eigen::Vector3d{-1.0, -1.0, 1.0}, Eigen::Vector3d{1.0, -1.0, 1.0},
        Eigen::Vector3d{-1.0, 1.0, 1.0},  Eigen::Vector3d{1.0, 1.0, 1.0},
        Eigen::Vector3d{-1.0, -1.0, 2.0}, Eigen::Vector3d{1.0, -1.0, 2.0},
        Eigen::Vector3d{-1.0, 1.0, 2.0},  Eigen::Vector3d{1.0, 1.0, 2.0}};
    const std::vector<std::vector<std::size_t>> column_hexes{{0, 1, 3, 2, 4, 5, 7, 6},
                                                             {4, 5, 7, 6, 8, 9, 11, 10}};
    const auto column_enriched =
        fall_n::xfem::mark_enriched(column_nodes, column_hexes, base_crack);

    bool base_enriched = true;
    for (std::size_t node_id = 0; node_id < 8; ++node_id) {
        base_enriched = base_enriched && column_enriched[node_id];
    }
    bool top_unenriched = true;
    for (std::size_t node_id = 8; node_id < column_enriched.size(); ++node_id) {
        top_unenriched = top_unenriched && !column_enriched[node_id];
    }
    // 3D column crack enriches only nodes attached to the cut base element.
    CHECK(base_enriched);
    // 3D column crack does not enrich nodes used only by uncut elements.
    CHECK(top_unenriched);
}

TEST_CASE("linear softening cohesive law")
{
    const fall_n::xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                    .shear_stiffness = 500.0,
                                                    .tensile_strength = 10.0,
                                                    .fracture_energy = 0.10,
                                                    .mode_mixity_weight = 1.0,
                                                    .contact_stiffness = 2000.0,
                                                    .residual_shear = 0.20};
    const Eigen::Vector3d n = Eigen::Vector3d::UnitX();

    const auto elastic = fall_n::xfem::evaluate_cohesive_law(cohesive, CohesiveCrackVariables{}, n,
                                                             0.005, Eigen::Vector3d::Zero());
    // Cohesive law stays undamaged before the onset separation.
    CHECK(std::abs(elastic.damage) < 1.0e-14);
    // Cohesive law returns the elastic normal traction.
    CHECK(std::abs(elastic.traction.x() - 5.0) < 1.0e-12);

    const auto softening = fall_n::xfem::evaluate_cohesive_law(cohesive, elastic.variables, n,
                                                               0.015, Eigen::Vector3d::Zero());
    // Cohesive law follows the linear softening damage envelope.
    CHECK(std::abs(softening.damage - (2.0 / 3.0)) < 1.0e-12);
    // Cohesive softening traction lies on the descending branch.
    CHECK(std::abs(softening.traction.x() - 5.0) < 1.0e-12);

    auto central_cohesive = cohesive;
    central_cohesive.tangent_mode = fall_n::xfem::CohesiveTangent::fd_fallback;
    const auto fd_softening = fall_n::xfem::evaluate_cohesive_law(
        central_cohesive, elastic.variables, n, 0.015, Eigen::Vector3d::Zero());
    // Cohesive central tangent captures negative tensile softening.
    CHECK(fd_softening.tangent(0, 0) < 0.0);
    // Cohesive central tangent preserves the secant response field.
    CHECK(std::abs(fd_softening.secant(0, 0) - softening.secant(0, 0)) < 1.0e-10);

    auto active_cohesive = cohesive;
    active_cohesive.tangent_mode = fall_n::xfem::CohesiveTangent::consistent;
    const auto active_softening = fall_n::xfem::evaluate_cohesive_law(
        active_cohesive, elastic.variables, n, 0.015, Eigen::Vector3d::Zero());
    // Cohesive active-set tangent captures normal tensile softening.
    CHECK(active_softening.tangent(0, 0) < 0.0);
    // Cohesive active-set tangent matches central tangent in pure normal loading.
    CHECK(std::abs(active_softening.tangent(0, 0) - fd_softening.tangent(0, 0)) < 1.0e-3);

    const auto closed = fall_n::xfem::evaluate_cohesive_law(cohesive, softening.variables, n,
                                                            -0.001, Eigen::Vector3d::Zero());
    // Cohesive law uses contact stiffness under crack closure.
    CHECK(std::abs(closed.traction.x() + 2.0) < 1.0e-12);

    const auto failed_shear = fall_n::xfem::evaluate_cohesive_law(
        cohesive, CohesiveCrackVariables{.max_separation = 0.020}, n, 0.0,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    // Cohesive history reaches full damage at critical separation.
    CHECK(std::abs(failed_shear.damage - 1.0) < 1.0e-12);
    // Cohesive law keeps only the residual shear transfer after failure.
    CHECK(std::abs(failed_shear.traction.y() - 1.0) < 1.0e-12);

    auto capped_cohesive = cohesive;
    capped_cohesive.shear_cap = 0.25;
    const auto capped_shear = fall_n::xfem::evaluate_cohesive_law(
        capped_cohesive, CohesiveCrackVariables{}, n, 0.0, Eigen::Vector3d{0.0, 0.010, 0.0});
    // Cohesive law caps tangential crack transfer consistently.
    CHECK(std::abs(capped_shear.traction.y() - 0.25) < 1.0e-12);

    capped_cohesive.tangent_mode = fall_n::xfem::CohesiveTangent::consistent;
    const auto capped_shear_active_tangent = fall_n::xfem::evaluate_cohesive_law(
        capped_cohesive, CohesiveCrackVariables{}, n, 0.0, Eigen::Vector3d{0.0, 0.010, 0.0});
    // Cohesive active-set tangent freezes capped slip direction.
    CHECK(std::abs(capped_shear_active_tangent.tangent(1, 1)) < 1.0e-10);
    // Cohesive active-set tangent keeps transverse capped-slip stiffness.
    CHECK(std::abs(capped_shear_active_tangent.tangent(2, 2) - 25.0) < 1.0e-10);

    const auto band_cohesive =
        fall_n::xfem::make_crack_band(30000.0, 12500.0, 2.0, 0.06, 400.0, 1.0, 1.0, 1.0, 0.15);
    // Cohesive factory maps continuum Ec/lc to interface stiffness.
    CHECK(std::abs(band_cohesive.normal_stiffness - 75.0) < 1.0e-12);
    // Cohesive factory maps continuum G/lc to interface shear stiffness.
    CHECK(std::abs(band_cohesive.shear_stiffness - 31.25) < 1.0e-12);
    // Cohesive factory preserves residual shear transfer fraction.
    CHECK(std::abs(band_cohesive.residual_shear - 0.15) < 1.0e-14);

    const auto metre_cohesive = make_crack_band(30000.0, 12500.0, 2.0,
                                                1.0e-3 * 0.06, // G_f = 0.06 N/mm in MN/m
                                                0.40, 1.0, 1.0, 1.0, 0.15);
    // Metre-jump cohesive factory maps Ec/lc to MPa per metre.
    CHECK(std::abs(metre_cohesive.normal_stiffness - 75000.0) < 1.0e-10);
    // Metre-jump cohesive factory converts N/mm to MN/m.
    CHECK(std::abs(metre_cohesive.fracture_energy - 6.0e-5) < 1.0e-14);
    // Metre-jump cohesive factory returns delta_f in metres.
    CHECK(std::abs(2.0 * metre_cohesive.fracture_energy / metre_cohesive.tensile_strength -
                   6.0e-5) < 1.0e-14);

    auto contact_cohesive = cohesive;
    contact_cohesive.shear_retention = {.kind = fall_n::mat::RetentionKind::closure_gated,
                                        .residual_ratio = 0.05,
                                        .large_opening_ratio = 0.05,
                                        .opening_decay_strain = 0.01,
                                        .closure_shear_gain = 1.0,
                                        .max_closed_ratio = 1.0,
                                        .closure_scale = 1.0};
    contact_cohesive.residual_shear = 0.05;
    const auto open_sliding = fall_n::xfem::evaluate_cohesive_law(
        contact_cohesive, CohesiveCrackVariables{.max_separation = 0.020}, n, 0.010,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    const auto closed_sliding = fall_n::xfem::evaluate_cohesive_law(
        contact_cohesive, CohesiveCrackVariables{.max_separation = 0.020}, n, -0.010,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    // XFEM cohesive law can reuse compression-gated shear transfer.
    CHECK(closed_sliding.traction.y() > open_sliding.traction.y());
}

TEST_CASE("active-set cohesive tangent follows the stirrup shear floor")
{
    fall_n::xfem::CohesiveParameters law{.normal_stiffness = 1000.0,
                                         .shear_stiffness = 500.0,
                                         .tensile_strength = 10.0,
                                         .fracture_energy = 0.10,
                                         .mode_mixity_weight = 1.0,
                                         .contact_stiffness = 2000.0,
                                         .residual_shear = 0.0,
                                         .tangent_mode = fall_n::xfem::CohesiveTangent::consistent};
    law.shear_retention = {.kind = fall_n::mat::RetentionKind::stirrup_floor,
                           .residual_ratio = 0.05,
                           .large_opening_ratio = 0.15,
                           .opening_decay_strain = 0.01,
                           .closure_shear_gain = 1.0,
                           .max_closed_ratio = 1.0,
                           .closure_scale = 1.0};
    const Eigen::Vector3d n = Eigen::Vector3d::UnitX();

    // Linear softening from delta0 = 0.01 to deltaf = 0.02, so on loading
    // 1 - d = 0.02 / kappa - 1. The open floor is 0.12 at an opening of
    // 0.012 and 0.05 on a closed crack. Every probe keeps clear of the
    // switch points of the shear ratio.
    struct FloorCase {
        double stirrup_floor_ratio;
        double normal_opening;
        double slip;
    };
    const std::array<FloorCase, 4> probes{
        {// Only the stirrup floor binds, 0.12 < 1 - d = 0.28 < 0.42.
         {0.30, 0.012, 0.010},
         // Both floors bind, 1 - d = 0.063 lies below 0.12.
         {0.30, 0.012, 0.0145},
         // The stirrup floor sits on its cap of one.
         {0.95, 0.012, 0.010},
         // Closed crack, the floor 0.35 binds over 1 - d = 0.25.
         {0.30, -0.004, 0.016}}};

    const double h = 1.0e-7;
    for (const auto& probe : probes) {
        auto floor_law = law;
        floor_law.shear_retention.stirrup_floor_ratio = probe.stirrup_floor_ratio;
        const auto evaluate = [&](const Eigen::Vector3d& jump) {
            const auto split = fall_n::xfem::split_jump(n, jump);
            return fall_n::xfem::evaluate_cohesive_law(floor_law, CohesiveCrackVariables{}, n,
                                                       split.opening, split.slip);
        };
        const Eigen::Vector3d jump{probe.normal_opening, probe.slip, 0.0};
        Eigen::Matrix3d central = Eigen::Matrix3d::Zero();
        for (Eigen::Index column = 0; column < 3; ++column) {
            Eigen::Vector3d step = Eigen::Vector3d::Zero();
            step[column] = h;
            central.col(column) =
                (evaluate(jump + step).traction - evaluate(jump - step).traction) / (2.0 * h);
        }
        const Eigen::Matrix3d analytic = evaluate(jump).tangent;
        // The active-set tangent on the stirrup floor matches a central
        // difference of the traction.
        CHECK((analytic - central).norm() <= 1.0e-6 * central.norm());
    }
}

TEST_CASE("bounded-slip bridge law")
{
    const fall_n::xfem::SlipParameters bounded{
        .stiffness = 10.0, .yield_force = 1.0e-3, .hardening_ratio = 0.0, .force_cap = 1.0e-3};
    const auto elastic =
        fall_n::xfem::evaluate_slip_law(bounded, fall_n::xfem::SlipVariables{}, 5.0e-5);
    // Bounded-slip crack bridge is elastic before yield.
    CHECK(std::abs(elastic.force - 5.0e-4) < 1.0e-14);
    // Bounded-slip crack bridge exposes its elastic tangent.
    CHECK(std::abs(elastic.tangent - 10.0) < 1.0e-14);

    const auto plastic =
        fall_n::xfem::evaluate_slip_law(bounded, fall_n::xfem::SlipVariables{}, 2.0e-4);
    // Bounded-slip crack bridge caps the localized transfer force.
    CHECK(std::abs(plastic.force - 1.0e-3) < 1.0e-14);
    // Bounded-slip crack bridge returns a plastic tangent at the cap.
    CHECK(std::abs(plastic.tangent) < 1.0e-14);
}

TEST_CASE("the force cap of the bounded-slip law leaves a history that unloads from the cap")
{
    // Yield at s = 1e-3 with N_y = 1, hardening slope r k0 = 100 after it, and the cap 1.5 met at
    // s = 6e-3. The loading goes to 1e-2 in committed steps.
    constexpr double stiffness = 1000.0;
    constexpr double yield_force = 1.0;
    constexpr double cap = 1.5;
    const SlipParameters law{.stiffness = stiffness,
                             .yield_force = yield_force,
                             .hardening_ratio = 0.1,
                             .force_cap = cap};
    fall_n::xfem::SlipVariables alpha;
    fall_n::xfem::SlipResponse last_step;
    double slip = 0.0;
    for (int step = 1; step <= 40; ++step) {
        slip = 2.5e-4 * step;
        last_step = evaluate_slip_law(law, alpha, slip);
        alpha = last_step.variables;
    }
    // The last loading step ends at the cap with a zero tangent.
    CHECK(std::abs(last_step.force - cap) < 1.0e-12);
    CHECK(last_step.tangent == 0.0);

    // An unloading leaves the cap along the elastic stiffness.
    const auto unloaded = evaluate_slip_law(law, alpha, slip - 1.0e-4);
    CHECK(std::abs(unloaded.force - (cap - 0.1)) < 1.0e-12);
    CHECK(unloaded.tangent == stiffness);

    // The hardening surface stopped where it met the cap, so the reverse yield comes at
    // N = cap − 2 N_y, after an elastic range of 2 N_y.
    const double reverse_force = cap - 2.0 * yield_force;
    const double reverse_slip = slip - 2.0 * yield_force / stiffness;
    const auto before = evaluate_slip_law(law, alpha, reverse_slip + 1.0e-6);
    CHECK(std::abs(before.force - (reverse_force + 1.0e-3)) < 1.0e-12);
    CHECK(before.tangent == stiffness);
    const auto after = evaluate_slip_law(law, alpha, reverse_slip - 1.0e-6);
    CHECK(std::abs(after.force - (reverse_force - 1.0e-4)) < 1.0e-12);
    CHECK(std::abs(after.tangent - 100.0) < 1.0e-9);
}

TEST_CASE("shifted Heaviside DOF layout in a model")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    std::vector<bool> enriched_mask(domain.num_nodes(), false);
    enriched_mask[0] = true;
    enriched_mask[1] = true;

    fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>> model{domain, material};
    // Between the constructor and setup() the map takes the nodes of the mask and no other.
    CHECK(enrich<3>(model.dof_map(), enriched_mask) == 2);
    model.setup();
    const fall_n::DofMap& map = model.dof_map();

    // Enriched host node carries standard plus Heaviside DOFs.
    CHECK(map.num_dofs(0) == 6);
    // Unenriched host node keeps the standard displacement block.
    CHECK(map.num_dofs(2) == 3);
    // The field of the plane is on the enriched nodes alone.
    CHECK(map.has<EnrichedDisplacement<3>>(1, 1));
    CHECK(!map.has<EnrichedDisplacement<3>>(1, 2));
    CHECK(!map.has<EnrichedDisplacement<3>>(7, 1));

    PetscSection section = nullptr;
    ISLocalToGlobalMapping global_map = nullptr;
    DMGetLocalSection(model.dm(), &section);
    DMGetLocalToGlobalMapping(model.dm(), &global_map);

    PetscInt node0_dof = 0;
    PetscInt node2_dof = 0;
    PetscSectionGetDof(section, domain.vertex_plex_id(0), &node0_dof);
    PetscSectionGetDof(section, domain.vertex_plex_id(2), &node2_dof);
    // PETSc section stores six DOFs for an enriched node.
    CHECK(node0_dof == 6);
    // PETSc section stores three DOFs for a standard node.
    CHECK(node2_dof == 3);

    const auto enriched_x = static_cast<int>(map.position<EnrichedDisplacement<3>>(0, 1));
    CHECK(enriched_x == 3);
    const PetscInt local_index = local_dof(section, domain.vertex_plex_id(0), enriched_x);
    const PetscInt global_index =
        global_dof(section, global_map, domain.vertex_plex_id(0), enriched_x);
    // The section and the map give the enriched component the same local index.
    CHECK(local_index == map.dofs<EnrichedDisplacement<3>>(0, 1).front());
    // XFEM helper maps enriched component to a PETSc global index.
    CHECK(global_index >= 0);

    auto& element = model.elements().front();
    const auto& standard_dofs = element.dofs();
    // Standard continuum kernel gathers only the leading displacement block.
    CHECK(standard_dofs.size() == 24);
}

TEST_CASE("XFEM solid element on a horizontally cut cell")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    const fall_n::xfem::PlaneLevelSet mid_height_crack{Eigen::Vector3d{0.0, 0.0, 0.5},
                                                       Eigen::Vector3d::UnitZ()};
    const fall_n::xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                    .shear_stiffness = 500.0,
                                                    .tensile_strength = 10.0,
                                                    .fracture_energy = 0.10,
                                                    .mode_mixity_weight = 1.0,
                                                    .contact_stiffness = 2000.0,
                                                    .residual_shear = 0.10};

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(&geometry, material, mid_height_crack, cohesive);
    }

    using XFEMModel = fall_n::Model<XFEMElement>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    // Global XFEM solid element detects the cut cell.
    CHECK(element.is_cut());
    // Global XFEM solid element gathers standard plus enriched DOFs.
    CHECK(element.dofs().size() == 48);

    Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
    for (Eigen::Index local = 5; local < 48; local += 6) {
        u[local] = 1.0e-3;
    }
    const auto f = element.internal_force(u);
    const auto K = element.K_T(u);
    // Global XFEM solid residual has one entry per gathered DOF.
    CHECK(f.size() == 48);
    // Global XFEM solid tangent has the enriched algebraic size.
    CHECK((K.rows() == 48 && K.cols() == 48));
    // Global XFEM cohesive/volumetric residual acts on enriched DOFs.
    CHECK(f.tail(24).norm() > 0.0);
    // Global XFEM tangent couples enriched DOFs.
    CHECK(K.bottomRightCorner(24, 24).norm() > 0.0);

    const auto cut_report = element.cut_report(0);
    // The cut report of the enriched cell marks the horizontal plane as cut.
    CHECK(cut_report.status == std::string_view{"cut"});
    // The cut report of the enriched cell measures a finite crack interface.
    CHECK(cut_report.area > 0.0);
    // The cut report of the enriched cell integrates the full trace-polygon area (unit hex,
    // horizontal mid-plane => area 1).
    CHECK(std::abs(cut_report.area - 1.0) < 1.0e-9);
    // The cut report of the enriched cell conserves Gauss cell volume.
    CHECK(std::abs((cut_report.gauss_volume.positive + cut_report.gauss_volume.negative) -
                   cut_report.volume) < 1.0e-10);
    // The cut report of the enriched cell recovers horizontal split volume.
    CHECK(cut_report.error < 2.0e-2);
}

TEST_CASE("multi-plane XFEM solid element")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    std::vector<fall_n::xfem::CrackPlane> cracks{
        fall_n::xfem::CrackPlane{fall_n::xfem::PlaneLevelSet{Eigen::Vector3d{0.0, 0.0, 0.35},
                                                             Eigen::Vector3d{0.20, 0.30, 1.0}},
                                 10, 2, fall_n::xfem::PlaneSource::prescribed, 7, 0.25, true},
        fall_n::xfem::CrackPlane{fall_n::xfem::PlaneLevelSet{Eigen::Vector3d{0.50, 0.50, 0.50},
                                                             Eigen::Vector3d{1.0, 0.0, 1.0}},
                                 25, 5, fall_n::xfem::PlaneSource::prescribed, 9, 0.50, true}};
    const fall_n::xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                    .shear_stiffness = 500.0,
                                                    .tensile_strength = 10.0,
                                                    .fracture_energy = 0.10,
                                                    .mode_mixity_weight = 1.0,
                                                    .contact_stiffness = 2000.0,
                                                    .residual_shear = 0.10};

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(&geometry, material, cracks, cohesive);
    }

    using XFEMModel = fall_n::Model<XFEMElement>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    // Multi-plane XFEM solid gathers one enriched vector block per plane.
    CHECK(element.dofs().size() == 72);
    // Multi-plane XFEM solid preserves explicit descriptor ids.
    CHECK((element.planes().size() == 2 && element.planes()[0].id == 10 &&
           element.planes()[1].sequence == 5));

    Eigen::VectorXd u = Eigen::VectorXd::Zero(72);
    for (Eigen::Index node = 0; node < 8; ++node) {
        u[9 * node + 5] = 1.0e-4; // plane 1, z jump
        u[9 * node + 6] = 2.0e-4; // plane 2, x jump
    }
    const auto f = element.internal_force(u);
    const auto K = element.K_T(u);
    // Multi-plane XFEM residual and tangent use the expanded algebraic size.
    CHECK((f.size() == 72 && K.rows() == 72 && K.cols() == 72));
    // Multi-plane XFEM cohesive/volumetric residual acts on both enriched blocks.
    CHECK(f.tail(48).norm() > 0.0);

    const auto oblique_report = element.cut_report(1);
    // The cut report of the multi-plane cell marks the oblique plane as cut.
    CHECK(oblique_report.status == std::string_view{"cut"});
    // The cut report of the multi-plane cell preserves a two-sided oblique cut.
    CHECK((oblique_report.area > 0.0 && oblique_report.gauss_points.positive > 0 &&
           oblique_report.gauss_points.negative > 0));
    // The cut report of the multi-plane cell controls oblique split volume.
    CHECK(oblique_report.error < 2.0e-2);

    const auto records = element.crack_records(model.displacement());
    bool saw_first_plane = false;
    bool saw_second_plane = false;
    bool saw_oblique = false;
    bool saw_activation = false;
    for (const auto& record : records) {
        saw_first_plane = saw_first_plane || (record.plane == 10 && record.sequence == 2);
        saw_second_plane = saw_second_plane || (record.plane == 25 && record.sequence == 5);
        saw_oblique = saw_oblique || (record.plane == 25 &&
                                      std::abs(std::abs(record.normal_1.z()) - 1.0) > 1.0e-6);
        saw_activation =
            saw_activation ||
            (record.plane == 10 && record.activation_step == 7 &&
             std::abs(record.activation_time - 0.25) < 1.0e-14 &&
             record.source == fall_n::xfem::source_id(fall_n::xfem::PlaneSource::prescribed));
    }
    // Multi-plane XFEM crack records preserve explicit plane ids and sequence ids.
    CHECK((saw_first_plane && saw_second_plane));
    // Multi-plane XFEM crack records preserve arbitrary plane orientation.
    CHECK(saw_oblique);
    // Multi-plane XFEM crack records preserve activation metadata.
    CHECK(saw_activation);
}

TEST_CASE("total Lagrangian XFEM cohesive surface tangents")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{1.0e-6, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    const fall_n::xfem::PlaneLevelSet mid_height_crack{Eigen::Vector3d{0.0, 0.0, 0.5},
                                                       Eigen::Vector3d::UnitZ()};
    const fall_n::xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                    .shear_stiffness = 500.0,
                                                    .tensile_strength = 10.0,
                                                    .fracture_energy = 0.10,
                                                    .mode_mixity_weight = 1.0,
                                                    .contact_stiffness = 2000.0,
                                                    .residual_shear = 0.10};
    fall_n::xfem::ContinuumOptions options;
    options.surface_tangent = fall_n::xfem::SurfaceTangent::fd;
    options.traction = fall_n::xfem::TractionMeasure::current_spatial;
    options.h_rel = 0.0;
    options.min_h = 1.0e-7;

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D, fall_n::kin::TotalLagrangian>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(&geometry, material, mid_height_crack, cohesive, options);
    }

    using XFEMModel = fall_n::Model<XFEMElement>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
    for (Eigen::Index local = 5; local < 48; local += 6) {
        u[local] = 1.0e-4;
    }
    const auto K = element.cohesive_K_T(u);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(48);
    direction[6] = 1.0;
    constexpr double h = 1.0e-7;
    const auto f_plus = element.cohesive_force(u + h * direction);
    const auto f_minus = element.cohesive_force(u - h * direction);
    const Eigen::VectorXd fd_column = (f_plus - f_minus) / (2.0 * h);
    const double mismatch = (K.col(6) - fd_column).norm() / std::max(1.0e-14, fd_column.norm());
    // TL XFEM finite-difference surface tangent sees standard-DOF area sensitivity.
    CHECK(K.col(6).norm() > 1.0e-10);
    // TL XFEM finite-difference surface tangent matches cohesive residual derivative.
    CHECK(mismatch < 1.0e-8);

    fall_n::Domain<3> nanson_domain;
    make_unit_cube(nanson_domain);
    auto nanson_options = options;
    nanson_options.surface_tangent = fall_n::xfem::SurfaceTangent::nanson;
    std::vector<XFEMElement> nanson_elements;
    for (auto& geometry : nanson_domain.cells()) {
        nanson_elements.emplace_back(&geometry, material, mid_height_crack, cohesive,
                                     nanson_options);
    }
    XFEMModel nanson_model{nanson_domain, std::move(nanson_elements)};
    nanson_model.setup();
    auto& nanson_element = nanson_model.elements().front();
    const auto K_nanson = nanson_element.cohesive_K_T(u);
    const double nanson_mismatch =
        (K_nanson.col(6) - fd_column).norm() / std::max(1.0e-14, fd_column.norm());
    // TL XFEM Nanson-geometric surface tangent matches the residual derivative for area-
    // sensitive columns.
    CHECK(nanson_mismatch < 1.0e-5);

    fall_n::Domain<3> nominal_domain;
    make_unit_cube(nominal_domain);
    auto nominal_options = options;
    nominal_options.traction = fall_n::xfem::TractionMeasure::nominal;
    std::vector<XFEMElement> nominal_elements;
    for (auto& geometry : nominal_domain.cells()) {
        nominal_elements.emplace_back(&geometry, material, mid_height_crack, cohesive,
                                      nominal_options);
    }
    XFEMModel nominal_model{nominal_domain, std::move(nominal_elements)};
    nominal_model.setup();
    auto& nominal_element = nominal_model.elements().front();
    const auto K_nominal = nominal_element.cohesive_K_T(u);
    const auto f_nominal_plus = nominal_element.cohesive_force(u + h * direction);
    const auto f_nominal_minus = nominal_element.cohesive_force(u - h * direction);
    const Eigen::VectorXd fd_nominal = (f_nominal_plus - f_nominal_minus) / (2.0 * h);
    // TL XFEM reference-nominal traction removes current-area sensitivity from standard
    // DOFs.
    CHECK((K_nominal.col(6).norm() < 1.0e-10 && fd_nominal.norm() < 1.0e-10));
}

namespace {

// Displacements of the unit cube under the homogeneous deformation F = I + G, with G of order
// 0.1, one row of three standard DOFs per node, then the enriched DOFs of the node, if any.
[[nodiscard]] Eigen::VectorXd stretched_cube(std::size_t dofs_per_node, double enriched)
{
    Eigen::Matrix3d G;
    G << 0.08, 0.03, -0.02, 0.01, -0.05, 0.04, 0.02, 0.01, 0.06;
    Eigen::VectorXd u = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(8 * dofs_per_node));
    for (std::size_t node = 0; node < 8; ++node) {
        const Eigen::Vector3d X{static_cast<double>(node & 1U),
                                static_cast<double>((node >> 1U) & 1U),
                                static_cast<double>((node >> 2U) & 1U)};
        const auto first = static_cast<Eigen::Index>(node * dofs_per_node);
        u.segment<3>(first) = G * X;
        for (std::size_t k = 3; k < dofs_per_node; ++k) {
            u[first + static_cast<Eigen::Index>(k)] = enriched * static_cast<double>(k - 2);
        }
    }
    return u;
}

// K_T of an XFEM solid of the formulation KinematicPolicy on the unit cube with one plane, at u.
template <typename KinematicPolicy>
[[nodiscard]] Eigen::MatrixXd xfem_tangent(const fall_n::xfem::PlaneLevelSet& plane,
                                           const Eigen::VectorXd& u,
                                           Eigen::MatrixXd* finite_difference = nullptr)
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    fall_n::mat::LinearElastic3D site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{site};
    const fall_n::xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                    .shear_stiffness = 500.0,
                                                    .tensile_strength = 10.0,
                                                    .fracture_energy = 0.10,
                                                    .mode_mixity_weight = 1.0,
                                                    .contact_stiffness = 2000.0,
                                                    .residual_shear = 0.10};
    // A traction on the reference surface, whose frozen tangent is complete.
    fall_n::xfem::ContinuumOptions options;
    options.traction = fall_n::xfem::TractionMeasure::nominal;

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D, KinematicPolicy>;
    std::vector<XFEMElement> elements;
    elements.emplace_back(&domain.cells().front(), material, plane, cohesive, options);
    fall_n::Model<XFEMElement> model{domain, std::move(elements)};
    model.setup();
    auto& element = model.elements().front();
    REQUIRE(static_cast<Eigen::Index>(element.dofs().size()) == u.size());

    if (finite_difference != nullptr) {
        constexpr double h = 1.0e-7;
        finite_difference->resize(u.size(), u.size());
        for (Eigen::Index j = 0; j < u.size(); ++j) {
            Eigen::VectorXd step = Eigen::VectorXd::Zero(u.size());
            step[j] = h;
            finite_difference->col(j) =
                (element.internal_force(u + step) - element.internal_force(u - step)) / (2.0 * h);
        }
    }
    return element.K_T(u);
}

// K_T of the continuum element of the formulation KinematicPolicy on the unit cube, at u.
template <typename KinematicPolicy>
[[nodiscard]] Eigen::MatrixXd continuum_tangent(const Eigen::VectorXd& u)
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    fall_n::mat::LinearElastic3D site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{site};
    fall_n::elem::Continuum<fall_n::mat::Solid3D, KinematicPolicy> element{&domain.cells().front(),
                                                                           material};
    return element.K_T(u);
}

} // namespace

TEST_CASE("the tangent of a cut total Lagrangian XFEM solid is the derivative of its force")
{
    // Homogeneous stretch and shear of order 0.1 and a small elastic jump across the plane
    // z = 0.5: the bulk tangent needs the initial-stress stiffness, in the standard and in the
    // enriched columns.
    const fall_n::xfem::PlaneLevelSet plane{Eigen::Vector3d{0.0, 0.0, 0.5},
                                            Eigen::Vector3d::UnitZ()};
    const Eigen::VectorXd u = stretched_cube(6, 1.0e-5);
    Eigen::MatrixXd K_fd;
    const Eigen::MatrixXd K = xfem_tangent<fall_n::kin::TotalLagrangian>(plane, u, &K_fd);
    const double gap = (K - K_fd).norm() / K_fd.norm();
    MESSAGE("relative gap of the tangent to the finite differences: " << gap);
    CHECK(gap <= 1.0e-6);
}

TEST_CASE("an XFEM solid that no plane cuts has the tangent of the continuum element")
{
    // The plane z = 2 misses the cube, so the XFEM solid has no enriched DOF.
    const fall_n::xfem::PlaneLevelSet plane{Eigen::Vector3d{0.0, 0.0, 2.0},
                                            Eigen::Vector3d::UnitZ()};
    const Eigen::VectorXd u = stretched_cube(3, 0.0);

    const Eigen::MatrixXd K_tl = xfem_tangent<fall_n::kin::TotalLagrangian>(plane, u);
    const Eigen::MatrixXd K_tl_plain = continuum_tangent<fall_n::kin::TotalLagrangian>(u);
    CHECK((K_tl - K_tl_plain).norm() <= 1.0e-12 * K_tl_plain.norm());

    const Eigen::MatrixXd K_ul = xfem_tangent<fall_n::kin::UpdatedLagrangian>(plane, u);
    const Eigen::MatrixXd K_ul_plain = continuum_tangent<fall_n::kin::UpdatedLagrangian>(u);
    CHECK((K_ul - K_ul_plain).norm() <= 1.0e-12 * K_ul_plain.norm());
}

TEST_CASE("crack-crossing rebar bridge")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial> elastic_steel{200000.0};
    fall_n::Material<fall_n::mat::Uniaxial> steel{std::move(elastic_steel)};
    fall_n::xfem::RebarBridge bridge{
        &domain.cell(0),          steel,  std::array<double, 3>{0.0, 0.0, 0.0},
        Eigen::Vector3d::UnitZ(), 1.0e-4, 0.10};
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{domain}, bridge);

    // Crack-crossing rebar bridge declares enriched host DOFs.
    CHECK(map.num_dofs(0) == 6);
    // Crack-crossing rebar bridge gathers only axial enriched components.
    CHECK(bridge.dofs().size() == 8);

    Eigen::VectorXd u =
        Eigen::VectorXd::Constant(static_cast<Eigen::Index>(bridge.dofs().size()), 5.0e-5);
    const auto f = bridge.internal_force(u);
    const auto K = bridge.K_T(u);
    // Crack-crossing rebar bridge contributes internal force.
    CHECK(f.norm() > 0.0);
    // Crack-crossing rebar bridge tangent matches local residual size.
    CHECK((K.rows() == f.size() && K.cols() == f.size()));
    // Crack-crossing rebar bridge contributes a material tangent.
    CHECK(K.norm() > 0.0);

    const auto gauss = bridge.fields(u);
    // Crack-crossing rebar bridge exports uniaxial steel stress.
    CHECK((gauss.size() == 1 && std::abs(gauss.front().stress[0]) > 0.0));
}

TEST_CASE("bounded-slip crack-crossing rebar bridge")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::xfem::RebarBridge bridge{
        &domain.cell(0),
        std::array<double, 3>{0.0, 0.0, 0.0},
        Eigen::Vector3d::UnitZ(),
        1.0e-4,
        0.10,
        fall_n::xfem::SlipParameters{
            .stiffness = 2.0, .yield_force = 1.0e-4, .hardening_ratio = 0.0, .force_cap = 1.0e-4}};
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{domain}, bridge);

    Eigen::VectorXd small_u =
        Eigen::VectorXd::Constant(static_cast<Eigen::Index>(bridge.dofs().size()), 1.0e-5);
    const auto K = bridge.K_T(small_u);
    // Bounded-slip crack bridge contributes an elastic tangent before yield.
    CHECK(K.norm() > 0.0);

    Eigen::VectorXd large_u =
        Eigen::VectorXd::Constant(static_cast<Eigen::Index>(bridge.dofs().size()), 1.0e-3);
    const auto f = bridge.internal_force(large_u);
    const auto gauss = bridge.fields(large_u);
    // Bounded-slip crack bridge contributes capped internal force.
    CHECK(f.norm() > 0.0);
    // Bounded-slip crack bridge reports force-over-area equivalent stress.
    CHECK((gauss.size() == 1 && std::abs(gauss.front().stress[0] - 1.0) < 1.0e-12));
}

TEST_CASE("a rebar bridge takes the plastic slip of another one")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    const std::array<double, 3> center{0.0, 0.0, 0.0};
    const Eigen::Vector3d axis = Eigen::Vector3d::UnitZ();
    const SlipParameters bond{.stiffness = 2.0, .yield_force = 1.0e-4, .hardening_ratio = 0.1};
    RebarBridge slipped{&domain.cell(0), center, axis, 1.0e-4, 0.10, bond};
    RebarBridge virgin{&domain.cell(0), center, axis, 1.0e-4, 0.10, bond};
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{domain}, slipped, virgin);

    Vec u = nullptr;
    VecCreateSeq(PETSC_COMM_SELF, static_cast<PetscInt>(map.num_dofs()), &u);
    VecSet(u, 1.0e-3);
    slipped.commit(fall_n::petsc::DofField{u});
    VecDestroy(&u);

    // Back at rest, the plastic slip leaves a force that a virgin bond does not have.
    const Eigen::VectorXd rest =
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(slipped.dofs().size()));
    const Eigen::VectorXd locked = slipped.internal_force(rest);
    CHECK(locked.norm() > 0.0);
    CHECK(virgin.internal_force(rest).norm() == 0.0);

    CHECK(virgin.take_history(slipped));
    CHECK((virgin.internal_force(rest) - locked).norm() == 0.0);

    // A bar with a steel law and a bond with a slip law have nothing to give each other.
    fall_n::Material<fall_n::mat::Uniaxial> steel{
        fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial>{200000.0}};
    RebarBridge bar{&domain.cell(0), steel, center, axis, 1.0e-4, 0.10};
    CHECK_FALSE(bar.take_history(slipped));
    CHECK_FALSE(slipped.take_history(bar));
    CHECK((slipped.internal_force(rest) - locked).norm() == 0.0);
}

TEST_CASE("corotational crack-crossing rebar bridge")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    const fall_n::xfem::SlipParameters bridge_law{
        .stiffness = 1.0, .yield_force = 1.0, .hardening_ratio = 0.0, .force_cap = 1.0};
    fall_n::xfem::RebarBridge bridge{
        &domain.cell(0),
        std::array<double, 3>{0.0, 0.0, 0.0},
        Eigen::Vector3d::UnitX(),
        1.0e-4,
        0.10,
        bridge_law,
        fall_n::xfem::RebarBridge::BridgeOptions{.axis_frame = fall_n::xfem::AxisFrame::corotated,
                                                 .axis_tangent = true}};
    const auto map = fall_n::test::number_dofs(fall_n::DofMap{domain}, bridge);

    // Corotational crack bridge gathers host-frame plus enriched DOFs.
    CHECK(bridge.dofs().size() == 48);

    const double angle = 0.50 * std::numbers::pi;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(0, 0) = std::cos(angle);
    R(0, 1) = -std::sin(angle);
    R(1, 0) = std::sin(angle);
    R(1, 1) = std::cos(angle);

    Eigen::VectorXd u = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(bridge.dofs().size()));
    for (std::size_t node = 0; node < domain.num_nodes(); ++node) {
        const auto& p = domain.vertex(node);
        const Eigen::Vector3d X{p.coord(0), p.coord(1), p.coord(2)};
        const Eigen::Vector3d ui = R * X - X;
        for (std::size_t c = 0; c < 3; ++c) {
            u[static_cast<Eigen::Index>(6 * node + c)] = ui[static_cast<Eigen::Index>(c)];
        }
    }
    for (std::size_t node = 0; node < domain.num_nodes(); ++node) {
        u[static_cast<Eigen::Index>(6 * node + 4)] = 1.0e-4;
    }

    const auto f = bridge.internal_force(u);
    const auto K = bridge.K_T(u);
    double host_norm = 0.0;
    double enriched_norm = 0.0;
    double coupling_norm = 0.0;
    for (std::size_t node = 0; node < domain.num_nodes(); ++node) {
        host_norm += f.segment(static_cast<Eigen::Index>(6 * node), 3).squaredNorm();
        enriched_norm += f.segment(static_cast<Eigen::Index>(6 * node + 3), 3).squaredNorm();
        for (std::size_t other = 0; other < domain.num_nodes(); ++other) {
            coupling_norm += K.block(static_cast<Eigen::Index>(6 * node + 3),
                                     static_cast<Eigen::Index>(6 * other), 3, 3)
                                 .squaredNorm();
        }
    }
    // Corotational crack bridge projects slip on the rotated host axis.
    CHECK(enriched_norm > 0.0);
    // Corotational crack bridge tangent sees host-frame axis changes.
    CHECK(coupling_norm > 0.0);
    // Corotational crack bridge does not create artificial host-frame residual.
    CHECK(host_norm == 0.0);
}

TEST_CASE("XFEM solid element in a displacement-control solve")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    const fall_n::xfem::PlaneLevelSet mid_height_crack{Eigen::Vector3d{0.0, 0.0, 0.5},
                                                       Eigen::Vector3d::UnitZ()};
    const fall_n::xfem::CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                                    .shear_stiffness = 500.0,
                                                    .tensile_strength = 10.0,
                                                    .fracture_energy = 0.10,
                                                    .mode_mixity_weight = 1.0,
                                                    .contact_stiffness = 2000.0,
                                                    .residual_shear = 0.10};

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(&geometry, material, mid_height_crack, cohesive);
    }

    using XFEMModel = fall_n::Model<XFEMElement>;
    XFEMModel model{domain, std::move(elements)};

    for (std::size_t node : {0ul, 1ul, 2ul, 3ul}) {
        model.fix(node);
    }
    std::vector<fall_n::solve::DisplacementControl::Target> controls;
    for (std::size_t node : {4ul, 5ul, 6ul, 7ul}) {
        model.prescribe(node, 0, 0.0);
        model.prescribe(node, 1, 0.0);
        model.prescribe(node, 2, 0.0);
        controls.push_back({node, 2, 1.0e-4});
    }
    model.setup();

    fall_n::NonlinearAnalysis analysis{model};
    const bool ok = analysis.solve_incremental(
        {.count = 2, .max_bisections = 2}, fall_n::solve::DisplacementControl{std::move(controls)});
    // Global XFEM solid participates in a PETSc/SNES displacement-control solve.
    CHECK(ok);
}

namespace {

// Direct tension of a cut cell with an elastic host. The exact solution is an
// elastic spring in series with the cohesive law: peak load f_t * A and work
// to full separation G_f * A.
const fall_n::xfem::CohesiveParameters direct_tension_law{.normal_stiffness = 1000.0,
                                                          .shear_stiffness = 500.0,
                                                          .tensile_strength = 10.0,
                                                          .fracture_energy = 0.10,
                                                          .mode_mixity_weight = 1.0,
                                                          .contact_stiffness = 2000.0,
                                                          .residual_shear = 0.10};
const double direct_tension_wf =
    2.0 * direct_tension_law.fracture_energy / direct_tension_law.tensile_strength;

// Element level. A rigid opening w along the plane normal leaves the host
// strain free, so the enriched residual is the cohesive traction alone. The
// jump is twice the enriched interpolation. The samples sit at multiples of dw,
// which must hit every corner of the traction-separation envelope for the
// trapezoid rule to be exact.
void check_prescribed_opening(const fall_n::xfem::CohesiveParameters& law,
                              double dw,
                              int samples,
                              int first_separated_sample,
                              const Eigen::Vector3d& plane_point,
                              const Eigen::Vector3d& plane_normal,
                              const std::string& label)
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    const fall_n::xfem::PlaneLevelSet crack{plane_point, plane_normal};

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(&geometry, material, crack, law);
    }
    using XFEMModel = fall_n::Model<XFEMElement>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    const double area = element.cut_report(0).area;
    const Eigen::Vector3d n = plane_normal.normalized();

    double peak = 0.0;
    double work = 0.0;
    double previous = 0.0;
    double host_residual = 0.0;
    double separated_force = 0.0;
    for (int k = 1; k <= samples; ++k) {
        const double w = dw * static_cast<double>(k);
        Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
        for (int node = 0; node < 8; ++node) {
            const Eigen::Vector3d X{static_cast<double>(node & 1),
                                    static_cast<double>((node >> 1) & 1),
                                    static_cast<double>((node >> 2) & 1)};
            const bool positive_side = (X - plane_point).dot(n) > 0.0;
            for (int c = 0; c < 3; ++c) {
                u[6 * node + c] = positive_side ? w * n[c] : 0.0;
                u[6 * node + 3 + c] = 0.5 * w * n[c];
            }
        }
        const auto f = element.internal_force(u);
        double force = 0.0;
        for (int node = 0; node < 8; ++node) {
            for (int c = 0; c < 3; ++c) {
                force += 0.5 * f[6 * node + 3 + c] * n[c];
                host_residual = std::max(host_residual, std::abs(f[6 * node + c]));
            }
        }
        peak = std::max(peak, force);
        work += 0.5 * (force + previous) * dw;
        previous = force;
        if (k >= first_separated_sample) {
            separated_force = std::max(separated_force, std::abs(force));
        }
    }

    const double peak_exact = law.tensile_strength * area;
    const double work_exact = law.fracture_energy * area;
    INFO("direct tension, " << label << ": area = " << area << ", peak = " << peak << " (exact "
                            << peak_exact << "), work = " << work << " (exact " << work_exact
                            << "), host residual = " << host_residual);
    // The peak resultant equals f_t times the trace area.
    CHECK(std::abs(peak - peak_exact) < 1.0e-9 * peak_exact);
    // The work to full separation equals G_f times the trace area.
    CHECK(std::abs(work - work_exact) < 1.0e-9 * work_exact);
    // A rigid opening leaves the elastic host residual-free.
    CHECK(host_residual < 1.0e-9);
    // No traction is left beyond the critical opening.
    CHECK(separated_force < 1.0e-9);
}

// Boundary value problem solved through the global path. The host is stiff
// enough to exclude snap-back: its stiffness E / L exceeds the steepest
// softening slope of the law. The accepted points sit at multiples of
// final_displacement / steps, which must hit the peak, the kink and the full
// separation of the series system.
void check_direct_tension(const fall_n::xfem::CohesiveParameters& law,
                          double host_modulus,
                          double final_displacement,
                          int steps,
                          double separation_displacement,
                          const std::string& label)
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);

    fall_n::mat::LinearElastic3D mat_site{host_modulus, 0.0};
    fall_n::Material<fall_n::mat::Solid3D> material{mat_site};
    const fall_n::xfem::PlaneLevelSet mid_height_crack{Eigen::Vector3d{0.0, 0.0, 0.5},
                                                       Eigen::Vector3d::UnitZ()};

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(&geometry, material, mid_height_crack, law);
    }

    using XFEMModel = fall_n::Model<XFEMElement>;
    XFEMModel model{domain, std::move(elements)};

    // Only the standard displacement is held at the base. The enriched
    // degrees of freedom stay free on all eight nodes, since the exact
    // solution needs them on both sides of the plane.
    std::vector<fall_n::solve::DisplacementControl::Target> controls;
    for (std::size_t node : {0ul, 1ul, 2ul, 3ul}) {
        model.prescribe(node, 0, 0.0);
        model.prescribe(node, 1, 0.0);
        model.prescribe(node, 2, 0.0);
    }
    for (std::size_t node : {4ul, 5ul, 6ul, 7ul}) {
        model.prescribe(node, 0, 0.0);
        model.prescribe(node, 1, 0.0);
        model.prescribe(node, 2, 0.0);
        controls.push_back({node, 2, final_displacement});
    }
    model.setup();

    fall_n::NonlinearAnalysis analysis{model};

    std::vector<double> displacement{0.0};
    std::vector<double> reaction{0.0};
    analysis.set_step_callback([&](int, double p, const XFEMModel&) {
        auto& element = model.elements().front();
        const auto u_e = element.gather(model.displacement());
        const auto f_e = element.internal_force(u_e);
        double top_reaction = 0.0;
        for (int node = 4; node < 8; ++node) {
            top_reaction += f_e[6 * node + 2];
        }
        displacement.push_back(p * final_displacement);
        reaction.push_back(top_reaction);
    });
    const bool ok =
        analysis.solve_incremental({.count = steps, .max_bisections = 4},
                                   fall_n::solve::DisplacementControl{std::move(controls)});
    INFO("direct tension boundary value problem, " << label);
    // Converges through softening to full separation.
    CHECK(ok);

    double peak = 0.0;
    double u_peak = 0.0;
    double work = 0.0;
    double tail = 0.0;
    for (std::size_t i = 1; i < displacement.size(); ++i) {
        work += 0.5 * (reaction[i] + reaction[i - 1]) * (displacement[i] - displacement[i - 1]);
        if (reaction[i] > peak) {
            peak = reaction[i];
            u_peak = displacement[i];
        }
        if (displacement[i] > separation_displacement - 1.0e-12) {
            tail = std::max(tail, std::abs(reaction[i]));
        }
    }
    const double peak_exact = law.tensile_strength;
    const double work_exact = law.fracture_energy;
    const double u_peak_exact =
        law.tensile_strength / host_modulus + law.tensile_strength / law.normal_stiffness;
    INFO("accepted points = " << displacement.size() - 1 << ", peak = " << peak << " at " << u_peak
                              << " (exact " << peak_exact << " at " << u_peak_exact << "), work = "
                              << work << " (exact " << work_exact << "), tail = " << tail);
    // The peak reaction equals f_t times the area, at the series-system displacement.
    CHECK(std::abs(peak - peak_exact) < 1.0e-5 * peak_exact);
    CHECK(std::abs(u_peak - u_peak_exact) < 1.0e-9);
    // The work of the load equals G_f times the area.
    CHECK(std::abs(work - work_exact) < 1.0e-5 * work_exact);
    // The reaction vanishes after full separation.
    CHECK(tail < 1.0e-5 * peak_exact);
}

// Two-line softening (Petersson 1981): kink at f_t / 3 and at the separation
// 0.8 G_f / f_t. The exact direct tension solutions are the same as for one
// line. With K = 10000, f_t = 10 and G_f = 0.10 the envelope has its corners at
// 0.001, 0.008 and 0.037.
fall_n::xfem::CohesiveParameters two_line_parameters()
{
    return fall_n::xfem::CohesiveParameters{.normal_stiffness = 10000.0,
                                            .shear_stiffness = 5000.0,
                                            .tensile_strength = 10.0,
                                            .fracture_energy = 0.10,
                                            .mode_mixity_weight = 1.0,
                                            .contact_stiffness = 20000.0,
                                            .residual_shear = 0.10,
                                            .softening = fall_n::xfem::CohesiveSoftening::two_line};
}

} // namespace

TEST_CASE("direct tension of a cut cell under a prescribed opening")
{
    check_prescribed_opening(direct_tension_law, direct_tension_wf / 40.0, 48, 40,
                             Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ(),
                             "horizontal mid-height plane");
    check_prescribed_opening(direct_tension_law, direct_tension_wf / 40.0, 48, 40,
                             Eigen::Vector3d{0.0, 0.0, 0.35}, Eigen::Vector3d{0.20, 0.30, 1.0},
                             "inclined plane");
}

TEST_CASE("direct tension boundary value problem with one softening line")
{
    check_direct_tension(direct_tension_law, 20000.0, 1.1 * direct_tension_wf, 44,
                         direct_tension_wf, "one softening line");
}

TEST_CASE("two-line softening law")
{
    const auto two_line_law = two_line_parameters();
    const auto envelope = fall_n::xfem::cohesive_envelope(two_line_law);
    const Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d no_slip = Eigen::Vector3d::Zero();

    // Two-line softening: the fracture energy fixes the full separation once the kink is
    // given.
    CHECK((std::abs(envelope.delta_0 - 0.001) < 1.0e-15 &&
           std::abs(envelope.delta_k - 0.008) < 1.0e-15 &&
           std::abs(envelope.delta_f - 0.037) < 1.0e-14));

    auto rigid_law = two_line_law;
    rigid_law.normal_stiffness = 1.0e12;
    // Two-line softening: full separation tends to 3.6 G_f / f_t for a rigid initial
    // branch.
    CHECK(std::abs(fall_n::xfem::cohesive_envelope(rigid_law).delta_f - 3.6 * 0.10 / 10.0) <
          1.0e-9);

    const auto at_kink =
        fall_n::xfem::evaluate_cohesive_law(two_line_law, {}, normal, envelope.delta_k, no_slip);
    // Two-line softening: the traction at the kink is f_t / 3.
    CHECK(std::abs(at_kink.traction.dot(normal) - 10.0 / 3.0) < 1.0e-12);

    bool slope_matches = true;
    for (const double kappa : {0.004, 0.020}) {
        const double h = 1.0e-7;
        const double fd_slope = (fall_n::xfem::cohesive_damage(two_line_law, kappa + h) -
                                 fall_n::xfem::cohesive_damage(two_line_law, kappa - h)) /
                                (2.0 * h);
        const double analytic = fall_n::xfem::cohesive_damage_slope(two_line_law, kappa);
        slope_matches =
            slope_matches && std::abs(fd_slope - analytic) < 1.0e-6 * std::abs(analytic);
    }
    // Two-line softening: damage derivative matches a finite difference on both branches.
    CHECK(slope_matches);

    auto consistent_law = two_line_law;
    consistent_law.tangent_mode = fall_n::xfem::CohesiveTangent::consistent;
    const double first_slope = -(2.0 / 3.0) * 10.0 / (envelope.delta_k - envelope.delta_0);
    const double second_slope = -(10.0 / 3.0) / (envelope.delta_f - envelope.delta_k);
    const auto on_first_branch =
        fall_n::xfem::evaluate_cohesive_law(consistent_law, {}, normal, 0.004, no_slip);
    const auto on_second_branch =
        fall_n::xfem::evaluate_cohesive_law(consistent_law, {}, normal, 0.020, no_slip);
    // Two-line softening: the consistent tangent is the slope of each softening line.
    CHECK((std::abs(normal.dot(on_first_branch.tangent * normal) - first_slope) <
               1.0e-9 * std::abs(first_slope) &&
           std::abs(normal.dot(on_second_branch.tangent * normal) - second_slope) <
               1.0e-9 * std::abs(second_slope)));

    const auto unloaded = fall_n::xfem::evaluate_cohesive_law(
        two_line_law, CohesiveCrackVariables{.max_separation = 0.020}, normal, 0.010, no_slip);
    const double history_traction =
        (10.0 / 3.0) * (envelope.delta_f - 0.020) / (envelope.delta_f - envelope.delta_k);
    // Two-line softening: unloading follows the secant to the origin.
    CHECK(std::abs(unloaded.traction.dot(normal) - 0.5 * history_traction) < 1.0e-12);

    bool rejects_bad_kink = false;
    try {
        auto bad_ratio = two_line_law;
        bad_ratio.kink_ratio = 1.0;
        fall_n::xfem::validate_cohesive_law(bad_ratio);
    } catch (const fall_n::Error& bad_ratio_error) {
        try {
            auto kink_before_peak = two_line_law;
            kink_before_peak.kink_factor = 0.05;
            fall_n::xfem::validate_cohesive_law(kink_before_peak);
        } catch (const fall_n::Error& kink_error) {
            rejects_bad_kink = bad_ratio_error.kind() == fall_n::ErrorKind::input &&
                               kink_error.kind() == fall_n::ErrorKind::input;
        }
    }
    // Two-line softening: an inadmissible kink is rejected.
    CHECK(rejects_bad_kink);
}

TEST_CASE("two-line softening under a prescribed opening")
{
    const auto two_line_law = two_line_parameters();

    check_prescribed_opening(two_line_law, 0.001, 44, 37, Eigen::Vector3d{0.0, 0.0, 0.5},
                             Eigen::Vector3d::UnitZ(),
                             "two softening lines, horizontal mid-height plane");
    check_prescribed_opening(two_line_law, 0.001, 44, 37, Eigen::Vector3d{0.0, 0.0, 0.35},
                             Eigen::Vector3d{0.20, 0.30, 1.0},
                             "two softening lines, inclined plane");
}

TEST_CASE("direct tension boundary value problem with two softening lines")
{
    const auto two_line_law = two_line_parameters();
    const auto envelope = fall_n::xfem::cohesive_envelope(two_line_law);

    // Host modulus 100000 / 3 puts the peak at 0.0013, the kink at
    // 0.0081 and the full separation at 0.037, all multiples of the
    // step 0.0001.
    check_direct_tension(two_line_law, 100000.0 / 3.0, 0.0407, 407, envelope.delta_f,
                         "two softening lines");
}

TEST_CASE("an XFEM solid needs the integration points of its cell")
{
    fall_n::Domain<3> domain;
    domain.reserve_nodes(8);
    for (std::size_t id = 0; id < 8; ++id) {
        domain.add_node(id, static_cast<double>(id % 2), static_cast<double>((id / 2) % 2),
                        static_cast<double>(id / 4));
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        conn.data());
    domain.bind_points();

    fall_n::mat::LinearElastic3D site{30000.0, 0.2};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    const PlaneLevelSet mid_height{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;

    CHECK_THROWS_WITH_KIND(
        (XFEMElement{&domain.cell(0), material, mid_height, CohesiveParameters{}}),
        "fall_n::xfem::Continuum: the cell has 0 integration points for 8 material points; place "
        "them first with Domain::build() or Domain::setup_integration_points()",
        fall_n::ErrorKind::usage);

    domain.setup_integration_points();
    XFEMElement element{&domain.cell(0), material, mid_height, CohesiveParameters{}};
    CHECK(element.points().num_points() == 8);
}

TEST_CASE("an XFEM solid takes hexahedral cells only")
{
    fall_n::Domain<3> domain;
    domain.reserve_nodes(4);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 0.0, 0.0, 1.0);
    std::array<PetscInt, 4> conn{0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Simplex<3, 3, 1>>(fall_n::gauss::SimplexRule<3, 1>{}, 5,
                                                    conn.data());
    domain.build();

    fall_n::mat::LinearElastic3D site{30000.0, 0.2};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    const PlaneLevelSet mid_height{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;

    CHECK_THROWS_WITH_KIND(
        (XFEMElement{&domain.cell(0), material, mid_height, CohesiveParameters{}}),
        "fall_n::xfem::Continuum: the crack is sampled in the natural cube of a hexahedron, and "
        "cell 5 has 4 nodes and 4 faces.",
        fall_n::ErrorKind::usage);
}

TEST_CASE("an XFEM solid restores only a checkpoint with its number of bulk points")
{
    fall_n::Domain<3> coarse_domain;
    make_unit_cube(coarse_domain);
    fall_n::Domain<3> fine_domain;
    fine_domain.reserve_nodes(8);
    for (std::size_t id = 0; id < 8; ++id) {
        fine_domain.add_node(id, static_cast<double>(id % 2), static_cast<double>((id / 2) % 2),
                             static_cast<double>(id / 4));
    }
    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    fine_domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<3, 3, 3>{}, 0,
                                                             conn.data());
    fine_domain.build();

    fall_n::mat::LinearElastic3D site{30000.0, 0.2};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    const PlaneLevelSet mid_height{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    XFEMElement coarse{&coarse_domain.cell(0), material, mid_height, CohesiveParameters{}};
    XFEMElement fine{&fine_domain.cell(0), material, mid_height, CohesiveParameters{}};
    REQUIRE(coarse.points().num_points() == 8);
    REQUIRE(fine.points().num_points() == 27);

    CHECK_THROWS_WITH_KIND(fine.restore(coarse.checkpoint()),
                           "fall_n::xfem::Continuum::restore: the checkpoint holds 8 bulk material "
                           "points and the element has 27; restore a checkpoint of an element "
                           "with the same integration rule",
                           fall_n::ErrorKind::usage);
    CHECK(fine.points().num_points() == 27);
    CHECK_NOTHROW(fine.restore(fine.checkpoint()));
}

TEST_CASE("the sampled side volumes split the samples that lie on the plane")
{
    // The sampling of the side volumes divides the natural cube into 16³ cells and takes their
    // midpoints. On the unit cube the plane x = 0.53125 passes through the midpoints of the
    // ninth layer along x, so half of that layer lies on each side, and the sampled volumes are
    // the exact 0.46875 and 0.53125.
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    fall_n::mat::LinearElastic3D site{30000.0, 0.2};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    const PlaneLevelSet plane{Eigen::Vector3d{0.53125, 0.5, 0.5}, Eigen::Vector3d::UnitX()};
    fall_n::xfem::Continuum<fall_n::mat::Solid3D> element{&domain.cell(0), material, plane,
                                                          CohesiveParameters{}};

    const auto report = element.cut_report(0);
    REQUIRE(report.status == std::string_view{"cut"});
    CHECK(std::abs(report.reference_volume.positive - 0.46875) <= 1.0e-14);
    CHECK(std::abs(report.reference_volume.negative - 0.53125) <= 1.0e-14);
    CHECK(std::abs(report.gauss_volume.positive - 0.46875) <= 1.0e-12);
}

TEST_CASE("the step of the finite-difference cohesive tangent follows the scale of the jump")
{
    // A crack opening of 5e-8 below δ₀ = f_t/K_n = 5e-7: the law is linear about it, and the
    // frozen tangent is its exact derivative in small strain. The difference step must stay
    // well below δ₀, which no absolute floor of the unit of length can promise.
    const CohesiveParameters cohesive{.normal_stiffness = 1.0e6,
                                      .shear_stiffness = 1.0e6,
                                      .tensile_strength = 0.5,
                                      .fracture_energy = 1.0e-3,
                                      .mode_mixity_weight = 1.0,
                                      .contact_stiffness = 1.0e6};
    const PlaneLevelSet mid_height{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
    fall_n::mat::LinearElastic3D site{30000.0, 0.2};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    using XFEMModel = fall_n::Model<XFEMElement>;

    Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
    for (Eigen::Index local = 5; local < 48; local += 6) {
        u[local] = 2.5e-8; // enriched z DOF of each node: a jump of 5e-8
    }

    const auto cohesive_tangent = [&](fall_n::xfem::SurfaceTangent mode) {
        fall_n::Domain<3> domain;
        make_unit_cube(domain);
        fall_n::xfem::ContinuumOptions options;
        options.surface_tangent = mode;
        std::vector<XFEMElement> elements;
        elements.emplace_back(&domain.cell(0), material, mid_height, cohesive, options);
        XFEMModel model{domain, std::move(elements)};
        model.setup();
        return Eigen::MatrixXd{model.elements().front().cohesive_K_T(u)};
    };

    const Eigen::MatrixXd K_fd = cohesive_tangent(fall_n::xfem::SurfaceTangent::fd);
    const Eigen::MatrixXd K_frozen = cohesive_tangent(fall_n::xfem::SurfaceTangent::frozen);
    REQUIRE(K_frozen.norm() > 0.0);
    CHECK((K_fd - K_frozen).norm() <= 1.0e-6 * K_frozen.norm());
}

TEST_CASE("crack records read the cohesive states without creating them")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    fall_n::mat::LinearElastic3D site{200.0, 0.25};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    const PlaneLevelSet mid_height{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
    const CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                      .shear_stiffness = 500.0,
                                      .tensile_strength = 10.0,
                                      .fracture_energy = 0.10,
                                      .mode_mixity_weight = 1.0,
                                      .contact_stiffness = 2000.0};

    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;
    std::vector<XFEMElement> elements;
    elements.emplace_back(&domain.cell(0), material, mid_height, cohesive);
    fall_n::Model<XFEMElement> model{domain, std::move(elements)};
    for (std::size_t node : {0ul, 1ul, 2ul, 3ul}) {
        model.fix(node);
    }
    std::vector<fall_n::solve::DisplacementControl::Target> controls;
    for (std::size_t node : {4ul, 5ul, 6ul, 7ul}) {
        model.prescribe(node, 0, 0.0);
        model.prescribe(node, 1, 0.0);
        model.prescribe(node, 2, 0.0);
        controls.push_back({node, 2, 1.0e-4});
    }
    model.setup();

    // Before any evaluation of the cohesive terms the records read the virgin state, and the
    // element keeps no state.
    const XFEMElement& element = model.elements().front();
    const auto virgin = element.crack_records(model.displacement());
    REQUIRE(virgin.size() == 12);
    for (const auto& record : virgin) {
        CHECK(record.damage == 0.0);
    }
    const auto before = element.checkpoint().cohesive;
    CHECK(std::ranges::all_of(before, [](const auto& states) { return states.empty(); }));

    // After a solve the records of the const element are those of the mutable one, at the
    // committed states.
    fall_n::NonlinearAnalysis analysis{model};
    REQUIRE(analysis.solve_incremental({.count = 2, .max_bisections = 2},
                                       fall_n::solve::DisplacementControl{std::move(controls)}));
    const auto from_const = element.crack_records(model.displacement());
    const auto from_mutable = model.elements().front().crack_records(model.displacement());
    REQUIRE(from_const.size() == from_mutable.size());
    for (std::size_t q = 0; q < from_const.size(); ++q) {
        CHECK(from_const[q].displacement == from_mutable[q].displacement);
        CHECK(from_const[q].damage == from_mutable[q].damage);
        CHECK(from_const[q].peak_normal == from_mutable[q].peak_normal);
    }
    const auto after = element.checkpoint().cohesive;
    REQUIRE(after.size() == 1);
    CHECK(after.front().size() == from_const.size());

    // The sampled volumes are computed once and reported alike by every call.
    const auto first = element.cut_report(0);
    const auto again = element.cut_report(0);
    CHECK(first.reference_volume.positive == again.reference_volume.positive);
    CHECK(first.reference_volume.negative == again.reference_volume.negative);
}

TEST_CASE("crack records carry the area and the history of their points")
{
    fall_n::Domain<3> domain;
    make_unit_cube(domain);
    fall_n::mat::LinearElastic3D site{200.0, 0.25};
    const fall_n::Material<fall_n::mat::Solid3D> material{site};
    const CohesiveParameters cohesive{.normal_stiffness = 1000.0,
                                      .shear_stiffness = 500.0,
                                      .tensile_strength = 10.0,
                                      .fracture_energy = 0.10,
                                      .mode_mixity_weight = 1.0,
                                      .contact_stiffness = 2000.0};
    using XFEMElement = fall_n::xfem::Continuum<fall_n::mat::Solid3D>;

    SUBCASE("the areas of an oblique cut differ and add up to the crack area")
    {
        // The cut is a pentagon, which the element splits from its centroid into triangles of
        // different areas, so the mean area of the records is not the area of each one.
        const PlaneLevelSet oblique{Eigen::Vector3d{0.4, 0.5, 0.5}, Eigen::Vector3d{1.0, 1.0, 2.0}};
        std::vector<XFEMElement> elements;
        elements.emplace_back(&domain.cell(0), material, oblique, cohesive);
        fall_n::Model<XFEMElement> model{domain, std::move(elements)};
        model.setup();
        const auto& element = model.elements().front();

        const auto records = element.crack_records(model.displacement());
        REQUIRE(!records.empty());
        double sum = 0.0;
        double smallest = records.front().area;
        double largest = records.front().area;
        for (const auto& record : records) {
            sum += record.area;
            smallest = std::min(smallest, record.area);
            largest = std::max(largest, record.area);
        }
        CHECK(sum == element.cut_report(0).area);
        CHECK(smallest > 0.0);
        CHECK(largest - smallest > 1.0e-3 * largest);
    }

    SUBCASE("max_separation is the committed history after a solve")
    {
        const PlaneLevelSet mid_height{Eigen::Vector3d{0.0, 0.0, 0.5}, Eigen::Vector3d::UnitZ()};
        std::vector<XFEMElement> elements;
        elements.emplace_back(&domain.cell(0), material, mid_height, cohesive);
        fall_n::Model<XFEMElement> model{domain, std::move(elements)};
        for (std::size_t node : {0ul, 1ul, 2ul, 3ul}) {
            model.fix(node);
        }
        std::vector<fall_n::solve::DisplacementControl::Target> controls;
        for (std::size_t node : {4ul, 5ul, 6ul, 7ul}) {
            model.prescribe(node, 0, 0.0);
            model.prescribe(node, 1, 0.0);
            model.prescribe(node, 2, 0.0);
            controls.push_back({node, 2, 1.0e-4});
        }
        model.setup();
        fall_n::NonlinearAnalysis analysis{model};
        REQUIRE(
            analysis.solve_incremental({.count = 2, .max_bisections = 2},
                                       fall_n::solve::DisplacementControl{std::move(controls)}));

        const auto& element = model.elements().front();
        const auto records = element.crack_records(model.displacement());
        const auto states = element.checkpoint().cohesive;
        REQUIRE(states.size() == 1);
        REQUIRE(states.front().size() == records.size());
        for (std::size_t q = 0; q < records.size(); ++q) {
            CHECK(records[q].max_separation > 0.0);
            CHECK(records[q].max_separation == states.front()[q].max_separation);
            // The opening is below δ₀ = f_t / K_n, so the law has dissipated nothing yet.
            CHECK(fall_n::xfem::cohesive_dissipation(cohesive, records[q].max_separation) == 0.0);
        }
    }
}

namespace {

// Γ(κ) = ∫₀^κ t − ½ κ t(κ) by the trapezoidal rule, with the corners of the envelope among
// the abscissas, so that the rule integrates each straight piece of t exactly.
double integrated_dissipation(const CohesiveParameters& law, double kappa)
{
    const auto envelope = fall_n::xfem::cohesive_envelope(law);
    const auto traction = [&](double s) {
        return (1.0 - fall_n::xfem::cohesive_damage(law, s)) * law.normal_stiffness * s;
    };
    std::vector<double> corners{0.0};
    for (const double corner : {envelope.delta_0, envelope.delta_k, envelope.delta_f}) {
        if (corner < kappa && corner > corners.back()) {
            corners.push_back(corner);
        }
    }
    corners.push_back(kappa);
    double work = 0.0;
    for (std::size_t i = 1; i < corners.size(); ++i) {
        work +=
            0.5 * (traction(corners[i - 1]) + traction(corners[i])) * (corners[i] - corners[i - 1]);
    }
    return work - 0.5 * kappa * traction(kappa);
}

} // namespace

TEST_CASE("cohesive_dissipation is the work of the envelope less the secant energy")
{
    const CohesiveParameters linear{.normal_stiffness = 1000.0,
                                    .shear_stiffness = 500.0,
                                    .tensile_strength = 10.0,
                                    .fracture_energy = 0.10,
                                    .mode_mixity_weight = 1.0,
                                    .contact_stiffness = 2000.0};
    const auto two_line = two_line_parameters();

    for (const auto& law : {linear, two_line}) {
        const auto envelope = fall_n::xfem::cohesive_envelope(law);
        const double G_f = law.fracture_energy;
        INFO("delta_0 = " << envelope.delta_0 << ", delta_f = " << envelope.delta_f);
        CHECK(fall_n::xfem::cohesive_dissipation(law, 0.0) == 0.0);
        CHECK(fall_n::xfem::cohesive_dissipation(law, envelope.delta_0) == 0.0);
        CHECK(fall_n::xfem::cohesive_dissipation(law, envelope.delta_f) == G_f);
        CHECK(fall_n::xfem::cohesive_dissipation(law, 2.0 * envelope.delta_f) == G_f);

        double prior = 0.0;
        for (int k = 1; k < 40; ++k) {
            const double kappa = envelope.delta_0 + (envelope.delta_f - envelope.delta_0) *
                                                        static_cast<double>(k) / 40.0;
            const double gamma = fall_n::xfem::cohesive_dissipation(law, kappa);
            INFO("kappa = " << kappa);
            CHECK(std::abs(gamma - integrated_dissipation(law, kappa)) <= 1.0e-12 * G_f);
            CHECK(gamma >= prior);
            prior = gamma;
        }
    }

    // Linear softening: the closed form G_f (κ − δ₀) / (δ_f − δ₀).
    CHECK(std::abs(fall_n::xfem::cohesive_dissipation(linear, 0.015) - 0.05) <= 1.0e-15);

    // Two lines: continuous at the kink.
    const double kink = fall_n::xfem::cohesive_envelope(two_line).delta_k;
    CHECK(std::abs(fall_n::xfem::cohesive_dissipation(two_line, kink * (1.0 + 1.0e-12)) -
                   fall_n::xfem::cohesive_dissipation(two_line, kink)) <= 1.0e-12 * 0.10);

    auto invalid = linear;
    invalid.fracture_energy = -1.0;
    CHECK_THROWS_KIND((void)fall_n::xfem::cohesive_dissipation(invalid, 0.01),
                      fall_n::ErrorKind::input);
}
