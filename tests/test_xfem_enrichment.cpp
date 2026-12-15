// Tests for the XFEM shifted Heaviside enrichment: crack geometry, cohesive laws, enriched elements,
// crack-crossing bridges and direct tension against exact solutions.

#include "src/xfem/CohesiveCrackLaw.hh"
#include "src/xfem/CrackKinematics.hh"
#include "src/xfem/ShiftedHeavisideCrackCrossingRebarElement.hh"
#include "src/xfem/ShiftedHeavisideSolidElement.hh"
#include "src/xfem/XFEMDofManager.hh"
#include "src/xfem/XFEMEnrichedApproximation.hh"
#include "src/xfem/XFEMEnrichment.hh"
#include <fall_n/Domain.hh>
#include "src/elements/ContinuumElement.hh"
#include "src/elements/ElementPolicy.hh"
#include <fall_n/mesh/Lagrange.hh>
#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/Material.hh"
#include "src/materials/MaterialPolicy.hh"
#include "src/analysis/IncrementalControl.hh"
#include "src/analysis/NLAnalysis.hh"
#include "src/model/Model.hh"
#include <fall_n/gauss/Legendre.hh>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void make_unit_hex8_domain(fall_n::Domain<3>& domain)
{
    domain.preallocate_node_capacity(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);

    std::array<PetscInt, 8> conn{0, 1, 2, 3, 4, 5, 6, 7};
    domain.make_element<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
        fall_n::gauss::Legendre<2, 2, 2>{},
        0,
        conn.data());
    domain.build();
}

using fall_n::xfem::HeavisideSide;
using fall_n::xfem::PlaneCrackLevelSet;
using fall_n::xfem::XFEMCrackPlane;
using fall_n::xfem::XFEMCrackPlaneSource;
using fall_n::xfem::ShiftedHeavisideEnrichment;
using fall_n::xfem::BilinearCohesiveLawParameters;
using fall_n::xfem::CohesiveCrackState;
using fall_n::xfem::CohesiveCrackTangentMode;
using fall_n::xfem::CohesiveSofteningShape;
using fall_n::xfem::evaluate_shifted_heaviside_kinematics;
using fall_n::xfem::evaluate_bilinear_cohesive_law;
using fall_n::xfem::element_is_cut_by_crack;
using fall_n::xfem::crack_band_opening_mm;
using fall_n::xfem::make_crack_band_consistent_cohesive_law;
using fall_n::xfem::
    make_metre_jump_crack_band_consistent_cohesive_law_from_mpa_n_per_mm;
using fall_n::xfem::mark_heaviside_enriched_nodes;
using fall_n::xfem::apply_shifted_heaviside_dof_layout;
using fall_n::xfem::node_has_shifted_heaviside_enrichment;
using fall_n::xfem::petsc_global_dof_index;
using fall_n::xfem::petsc_local_dof_index;
using fall_n::xfem::shifted_heaviside_enriched_component;
using fall_n::xfem::split_crack_jump;
using fall_n::xfem::ShiftedHeavisideCrackCrossingRebarElement;
using fall_n::xfem::CrackCrossingRebarAxisFrameKind;
using fall_n::xfem::BoundedSlipBridgeParameters;
using fall_n::xfem::BoundedSlipBridgeState;
using fall_n::xfem::evaluate_bounded_slip_bridge_law;

// Plane x = 0 with an unnormalized normal along +x.
const PlaneCrackLevelSet crack{
    Eigen::Vector3d::Zero(),
    Eigen::Vector3d{2.0, 0.0, 0.0}};

} // namespace

TEST_CASE("plane crack level set classifies both sides") {
    // Plane crack level-set normal is normalized.
    CHECK(std::abs(crack.normal.norm() - 1.0) < 1.0e-14);
    // Level set classifies the negative side.
    CHECK(crack.side(Eigen::Vector3d{-1.0, 0.0, 0.0}) ==
              HeavisideSide::negative);
    // Level set classifies the positive side.
    CHECK(crack.side(Eigen::Vector3d{1.0, 0.0, 0.0}) ==
              HeavisideSide::positive);
    // Level set classifies points on the interface.
    CHECK(crack.side(Eigen::Vector3d::Zero()) ==
              HeavisideSide::on_interface);
}

TEST_CASE("shifted Heaviside enrichment captures the crack jump") {
    const ShiftedHeavisideEnrichment enrichment{crack};
    const Eigen::Vector3d negative_node{-1.0, 0.0, 0.0};
    // Shifted Heaviside enrichment vanishes at its own node.
    CHECK(enrichment(negative_node, negative_node) == 0.0);
    // Shifted Heaviside enrichment captures the crack jump.
    CHECK(enrichment(Eigen::Vector3d{1.0, 0.0, 0.0}, negative_node) == 2.0);
}

TEST_CASE("shared crack kinematics split the jump") {
    const auto jump = split_crack_jump(
        Eigen::Vector3d{2.0, 0.0, 0.0},
        Eigen::Vector3d{0.10, 0.03, 0.0});
    // Shared crack kinematics extracts normal opening.
    CHECK(std::abs(jump.normal_opening - 0.10) < 1.0e-14);
    // Shared crack kinematics extracts tangential slip.
    CHECK((jump.tangential_jump - Eigen::Vector3d{0.0, 0.03, 0.0}).norm() <
              1.0e-14);
    // Crack-band strain converts to an objective opening length.
    CHECK(std::abs(crack_band_opening_mm(2.0e-4, 400.0) - 0.08) <
              1.0e-14);
}

TEST_CASE("cut elements and enriched nodes") {
    const std::array<Eigen::Vector3d, 5> nodes{
        Eigen::Vector3d{-1.0, -1.0, 0.0},
        Eigen::Vector3d{1.0, -1.0, 0.0},
        Eigen::Vector3d{-1.0, 1.0, 0.0},
        Eigen::Vector3d{1.0, 1.0, 0.0},
        Eigen::Vector3d{2.0, 2.0, 0.0}};
    const std::array<std::size_t, 4> cut_element{0, 1, 2, 3};
    const std::array<std::size_t, 3> uncut_element{1, 3, 4};

    // Sign-changing element is classified as cut.
    CHECK(element_is_cut_by_crack(nodes, cut_element, crack));
    // Same-side element is not classified as cut.
    CHECK(!element_is_cut_by_crack(nodes, uncut_element, crack));

    const std::vector<std::vector<std::size_t>> elements{
        {0, 1, 2, 3},
        {1, 3, 4}};
    const auto enriched = mark_heaviside_enriched_nodes(nodes, elements, crack);

    // XFEM enrichment mask has one flag per node.
    CHECK(enriched.size() == nodes.size());
    // Nodes belonging to a cut element are enriched.
    CHECK((enriched[0] && enriched[1] && enriched[2] && enriched[3]));
    // Node used only by an uncut element is not enriched.
    CHECK(!enriched[4]);
}

TEST_CASE("a 3D column crack enriches only the nodes of the cut base element") {
    const PlaneCrackLevelSet base_crack{
        Eigen::Vector3d{0.0, 0.0, 0.25},
        Eigen::Vector3d::UnitZ()};
    const std::array<Eigen::Vector3d, 12> column_nodes{
        Eigen::Vector3d{-1.0, -1.0, 0.0},
        Eigen::Vector3d{1.0, -1.0, 0.0},
        Eigen::Vector3d{-1.0, 1.0, 0.0},
        Eigen::Vector3d{1.0, 1.0, 0.0},
        Eigen::Vector3d{-1.0, -1.0, 1.0},
        Eigen::Vector3d{1.0, -1.0, 1.0},
        Eigen::Vector3d{-1.0, 1.0, 1.0},
        Eigen::Vector3d{1.0, 1.0, 1.0},
        Eigen::Vector3d{-1.0, -1.0, 2.0},
        Eigen::Vector3d{1.0, -1.0, 2.0},
        Eigen::Vector3d{-1.0, 1.0, 2.0},
        Eigen::Vector3d{1.0, 1.0, 2.0}};
    const std::vector<std::vector<std::size_t>> column_hexes{
        {0, 1, 3, 2, 4, 5, 7, 6},
        {4, 5, 7, 6, 8, 9, 11, 10}};
    const auto column_enriched = mark_heaviside_enriched_nodes(
        column_nodes,
        column_hexes,
        base_crack);

    bool base_element_enriched = true;
    for (std::size_t node_id = 0; node_id < 8; ++node_id) {
        base_element_enriched =
            base_element_enriched && column_enriched[node_id];
    }
    bool healthy_top_unenriched = true;
    for (std::size_t node_id = 8; node_id < column_enriched.size();
         ++node_id) {
        healthy_top_unenriched =
            healthy_top_unenriched && !column_enriched[node_id];
    }
    // 3D column crack enriches only nodes attached to the cut base element.
    CHECK(base_element_enriched);
    // 3D column crack does not enrich nodes used only by uncut elements.
    CHECK(healthy_top_unenriched);
}

TEST_CASE("shifted Heaviside kinematics on both sides of the crack") {
    const std::array<double, 4> N{0.25, 0.25, 0.25, 0.25};
    const std::array<Eigen::Vector3d, 4> grad_N{
        Eigen::Vector3d{-0.25, -0.25, 0.0},
        Eigen::Vector3d{0.25, -0.25, 0.0},
        Eigen::Vector3d{-0.25, 0.25, 0.0},
        Eigen::Vector3d{0.25, 0.25, 0.0}};
    const std::array<Eigen::Vector3d, 4> local_nodes{
        Eigen::Vector3d{-1.0, -1.0, 0.0},
        Eigen::Vector3d{1.0, -1.0, 0.0},
        Eigen::Vector3d{-1.0, 1.0, 0.0},
        Eigen::Vector3d{1.0, 1.0, 0.0}};
    const std::array<Eigen::Vector3d, 4> standard_dofs = local_nodes;
    const std::array<Eigen::Vector3d, 4> enriched_dofs{
        Eigen::Vector3d{0.10, 0.02, 0.0},
        Eigen::Vector3d{0.10, 0.02, 0.0},
        Eigen::Vector3d{0.10, 0.02, 0.0},
        Eigen::Vector3d{0.10, 0.02, 0.0}};
    const std::array<std::uint8_t, 4> enriched_flags{1, 1, 1, 1};

    const auto positive_side = evaluate_shifted_heaviside_kinematics(
        N,
        grad_N,
        local_nodes,
        standard_dofs,
        enriched_dofs,
        enriched_flags,
        crack,
        Eigen::Vector3d{0.25, 0.0, 0.0});
    const auto negative_side = evaluate_shifted_heaviside_kinematics(
        N,
        grad_N,
        local_nodes,
        standard_dofs,
        enriched_dofs,
        enriched_flags,
        crack,
        Eigen::Vector3d{-0.25, 0.0, 0.0});

    // Shifted Heaviside bulk displacement evaluates the positive-side branch.
    CHECK((positive_side.displacement -
           Eigen::Vector3d{0.10, 0.02, 0.0}).norm() < 1.0e-12);
    // Shifted Heaviside bulk displacement evaluates the negative-side branch.
    CHECK((negative_side.displacement +
           Eigen::Vector3d{0.10, 0.02, 0.0}).norm() < 1.0e-12);
    // Bulk enriched gradient adds the shifted Heaviside contribution.
    CHECK(std::abs(positive_side.displacement_gradient(0, 0) - 0.9) <
              1.0e-12);
    // XFEM utility exports engineering strain from the enriched gradient.
    CHECK(std::abs(positive_side.engineering_strain[0] - 0.9) <
              1.0e-12);
    // Shifted Heaviside trace jump equals two times the enriched trace field.
    CHECK((positive_side.crack_jump -
           Eigen::Vector3d{0.20, 0.04, 0.0}).norm() < 1.0e-12);
    // Normal opening projects the crack jump onto the level-set normal.
    CHECK(std::abs(positive_side.normal_opening - 0.20) < 1.0e-12);
    // Tangential jump removes the normal opening component.
    CHECK((positive_side.tangential_jump -
           Eigen::Vector3d{0.0, 0.04, 0.0}).norm() < 1.0e-12);
}

TEST_CASE("bilinear cohesive law") {
    const BilinearCohesiveLawParameters cohesive{
        .normal_stiffness = 1000.0,
        .shear_stiffness = 500.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 2000.0,
        .residual_shear_fraction = 0.20};
    const Eigen::Vector3d n = Eigen::Vector3d::UnitX();

    const auto elastic = evaluate_bilinear_cohesive_law(
        cohesive,
        CohesiveCrackState{},
        n,
        0.005,
        Eigen::Vector3d::Zero());
    // Cohesive law stays undamaged before the onset separation.
    CHECK(std::abs(elastic.damage) < 1.0e-14);
    // Cohesive law returns the elastic normal traction.
    CHECK(std::abs(elastic.traction.x() - 5.0) < 1.0e-12);

    const auto softening = evaluate_bilinear_cohesive_law(
        cohesive,
        elastic.updated_state,
        n,
        0.015,
        Eigen::Vector3d::Zero());
    // Cohesive law follows the bilinear softening damage envelope.
    CHECK(std::abs(softening.damage - (2.0 / 3.0)) < 1.0e-12);
    // Cohesive softening traction lies on the descending branch.
    CHECK(std::abs(softening.traction.x() - 5.0) < 1.0e-12);

    auto central_tangent_cohesive = cohesive;
    central_tangent_cohesive.tangent_mode =
        fall_n::xfem::CohesiveCrackTangentMode::
            adaptive_central_difference_with_secant_fallback;
    const auto softening_with_tangent = evaluate_bilinear_cohesive_law(
        central_tangent_cohesive,
        elastic.updated_state,
        n,
        0.015,
        Eigen::Vector3d::Zero());
    // Cohesive central tangent captures negative tensile softening.
    CHECK(softening_with_tangent.tangent_stiffness(0, 0) < 0.0);
    // Cohesive central tangent preserves the secant response field.
    CHECK(std::abs(softening_with_tangent.secant_stiffness(0, 0) -
                   softening.secant_stiffness(0, 0)) < 1.0e-10);

    auto active_set_cohesive = cohesive;
    active_set_cohesive.tangent_mode =
        fall_n::xfem::CohesiveCrackTangentMode::
            active_set_consistent;
    const auto active_set_softening = evaluate_bilinear_cohesive_law(
        active_set_cohesive,
        elastic.updated_state,
        n,
        0.015,
        Eigen::Vector3d::Zero());
    // Cohesive active-set tangent captures normal tensile softening.
    CHECK(active_set_softening.tangent_stiffness(0, 0) < 0.0);
    // Cohesive active-set tangent matches central tangent in pure normal loading.
    CHECK(std::abs(active_set_softening.tangent_stiffness(0, 0) -
                   softening_with_tangent.tangent_stiffness(0, 0)) <
              1.0e-3);

    const auto closed = evaluate_bilinear_cohesive_law(
        cohesive,
        softening.updated_state,
        n,
        -0.001,
        Eigen::Vector3d::Zero());
    // Cohesive law uses contact stiffness under crack closure.
    CHECK(std::abs(closed.traction.x() + 2.0) < 1.0e-12);

    const auto failed_shear = evaluate_bilinear_cohesive_law(
        cohesive,
        CohesiveCrackState{.max_effective_separation = 0.020},
        n,
        0.0,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    // Cohesive history reaches full damage at critical separation.
    CHECK(std::abs(failed_shear.damage - 1.0) < 1.0e-12);
    // Cohesive law keeps only the residual shear transfer after failure.
    CHECK(std::abs(failed_shear.traction.y() - 1.0) < 1.0e-12);

    auto capped_shear_cohesive = cohesive;
    capped_shear_cohesive.shear_traction_cap = 0.25;
    const auto capped_shear = evaluate_bilinear_cohesive_law(
        capped_shear_cohesive,
        CohesiveCrackState{},
        n,
        0.0,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    // Cohesive law caps tangential crack transfer consistently.
    CHECK(std::abs(capped_shear.traction.y() - 0.25) < 1.0e-12);

    capped_shear_cohesive.tangent_mode =
        fall_n::xfem::CohesiveCrackTangentMode::
            active_set_consistent;
    const auto capped_shear_active_tangent = evaluate_bilinear_cohesive_law(
        capped_shear_cohesive,
        CohesiveCrackState{},
        n,
        0.0,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    // Cohesive active-set tangent freezes capped slip direction.
    CHECK(std::abs(
              capped_shear_active_tangent.tangent_stiffness(1, 1)) <
              1.0e-10);
    // Cohesive active-set tangent keeps transverse capped-slip stiffness.
    CHECK(std::abs(
              capped_shear_active_tangent.tangent_stiffness(2, 2) -
              25.0) < 1.0e-10);

    const auto crack_band_cohesive =
        make_crack_band_consistent_cohesive_law(
            30000.0,
            12500.0,
            2.0,
            0.06,
            400.0,
            1.0,
            1.0,
            1.0,
            0.15);
    // Cohesive factory maps continuum Ec/lc to interface stiffness.
    CHECK(std::abs(crack_band_cohesive.normal_stiffness - 75.0) <
              1.0e-12);
    // Cohesive factory maps continuum G/lc to interface shear stiffness.
    CHECK(std::abs(crack_band_cohesive.shear_stiffness - 31.25) <
              1.0e-12);
    // Cohesive factory preserves residual shear transfer fraction.
    CHECK(std::abs(crack_band_cohesive.residual_shear_fraction - 0.15) <
              1.0e-14);

    const auto metre_jump_cohesive =
        make_metre_jump_crack_band_consistent_cohesive_law_from_mpa_n_per_mm(
            30000.0,
            12500.0,
            2.0,
            0.06,
            0.40,
            1.0,
            1.0,
            1.0,
            0.15);
    // Metre-jump cohesive factory maps Ec/lc to MPa per metre.
    CHECK(std::abs(metre_jump_cohesive.normal_stiffness - 75000.0) <
              1.0e-10);
    // Metre-jump cohesive factory converts N/mm to MN/m.
    CHECK(std::abs(metre_jump_cohesive.fracture_energy - 6.0e-5) <
              1.0e-14);
    // Metre-jump cohesive factory returns delta_f in metres.
    CHECK(std::abs(
              2.0 * metre_jump_cohesive.fracture_energy /
                  metre_jump_cohesive.tensile_strength -
              6.0e-5) < 1.0e-14);

    auto contact_cohesive = cohesive;
    contact_cohesive.shear_transfer_law = {
        .kind = fall_n::mat::CrackShearTransferLawKind::
            compression_gated_opening,
        .residual_ratio = 0.05,
        .large_opening_ratio = 0.05,
        .opening_decay_strain = 0.01,
        .closure_shear_gain = 1.0,
        .max_closed_ratio = 1.0,
        .closure_reference_strain_multiplier = 1.0};
    contact_cohesive.residual_shear_fraction = 0.05;
    const auto open_sliding = evaluate_bilinear_cohesive_law(
        contact_cohesive,
        CohesiveCrackState{.max_effective_separation = 0.020},
        n,
        0.010,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    const auto closed_sliding = evaluate_bilinear_cohesive_law(
        contact_cohesive,
        CohesiveCrackState{.max_effective_separation = 0.020},
        n,
        -0.010,
        Eigen::Vector3d{0.0, 0.010, 0.0});
    // XFEM cohesive law can reuse compression-gated shear transfer.
    CHECK(closed_sliding.traction.y() > open_sliding.traction.y());
}

TEST_CASE("active-set cohesive tangent follows the stirrup shear floor") {
    BilinearCohesiveLawParameters law{
        .normal_stiffness = 1000.0,
        .shear_stiffness = 500.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 2000.0,
        .residual_shear_fraction = 0.0,
        .tangent_mode = CohesiveCrackTangentMode::active_set_consistent};
    law.shear_transfer_law = {
        .kind = fall_n::mat::CrackShearTransferLawKind::stirrup_informed,
        .residual_ratio = 0.05,
        .large_opening_ratio = 0.15,
        .opening_decay_strain = 0.01,
        .closure_shear_gain = 1.0,
        .max_closed_ratio = 1.0,
        .closure_reference_strain_multiplier = 1.0};
    const Eigen::Vector3d n = Eigen::Vector3d::UnitX();

    // Linear softening from delta0 = 0.01 to deltaf = 0.02, so on loading
    // 1 - d = 0.02 / kappa - 1. The open floor is 0.12 at an opening of
    // 0.012 and 0.05 on a closed crack. Every probe keeps clear of the
    // switch points of the shear ratio.
    struct FloorProbe {
        double stirrup_floor_ratio;
        double normal_opening;
        double slip;
    };
    const std::array<FloorProbe, 4> probes{{
        // Only the stirrup floor binds, 0.12 < 1 - d = 0.28 < 0.42.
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
        floor_law.shear_transfer_law.stirrup_floor_ratio =
            probe.stirrup_floor_ratio;
        const auto evaluate = [&](const Eigen::Vector3d& jump) {
            const auto split = split_crack_jump(n, jump);
            return evaluate_bilinear_cohesive_law(
                floor_law,
                CohesiveCrackState{},
                n,
                split.normal_opening,
                split.tangential_jump);
        };
        const Eigen::Vector3d jump{probe.normal_opening, probe.slip, 0.0};
        Eigen::Matrix3d central = Eigen::Matrix3d::Zero();
        for (Eigen::Index column = 0; column < 3; ++column) {
            Eigen::Vector3d step = Eigen::Vector3d::Zero();
            step[column] = h;
            central.col(column) =
                (evaluate(jump + step).traction -
                 evaluate(jump - step).traction) /
                (2.0 * h);
        }
        const Eigen::Matrix3d analytic = evaluate(jump).tangent_stiffness;
        // The active-set tangent on the stirrup floor matches a central
        // difference of the traction.
        CHECK((analytic - central).norm() <= 1.0e-6 * central.norm());
    }
}

TEST_CASE("bounded-slip bridge law") {
    const BoundedSlipBridgeParameters bounded{
        .initial_stiffness_mn_per_m = 10.0,
        .yield_force_mn = 1.0e-3,
        .hardening_ratio = 0.0,
        .force_cap_mn = 1.0e-3};
    const auto elastic = evaluate_bounded_slip_bridge_law(
        bounded,
        BoundedSlipBridgeState{},
        5.0e-5);
    // Bounded-slip crack bridge is elastic before yield.
    CHECK(std::abs(elastic.force_mn - 5.0e-4) < 1.0e-14);
    // Bounded-slip crack bridge exposes its elastic tangent.
    CHECK(std::abs(elastic.tangent_mn_per_m - 10.0) < 1.0e-14);

    const auto plastic = evaluate_bounded_slip_bridge_law(
        bounded,
        BoundedSlipBridgeState{},
        2.0e-4);
    // Bounded-slip crack bridge caps the localized transfer force.
    CHECK(std::abs(plastic.force_mn - 1.0e-3) < 1.0e-14);
    // Bounded-slip crack bridge returns a plastic tangent at the cap.
    CHECK(std::abs(plastic.tangent_mn_per_m) < 1.0e-14);
}

TEST_CASE("shifted Heaviside DOF layout in a model") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    std::vector<bool> enriched_mask(domain.num_nodes(), false);
    enriched_mask[0] = true;
    enriched_mask[1] = true;

    Model<fall_n::mat::ThreeDimensionalMaterial> model{
        domain,
        material,
        [&](fall_n::Domain<3>& dof_domain) {
            const auto count =
                apply_shifted_heaviside_dof_layout(
                    dof_domain,
                    enriched_mask);
            // XFEM DOF hook marks exactly the requested enriched nodes.
            CHECK(count == 2);
        }};
    model.setup();

    // Enriched host node carries standard plus Heaviside DOFs.
    CHECK(domain.node(0).num_dofs() == 6);
    // Unenriched host node keeps the standard displacement block.
    CHECK(domain.node(2).num_dofs() == 3);
    // XFEM layout query detects enriched nodes.
    CHECK(node_has_shifted_heaviside_enrichment(domain.node(1)));
    // XFEM layout query rejects standard nodes.
    CHECK(!node_has_shifted_heaviside_enrichment(domain.node(7)));

    PetscSection section = nullptr;
    ISLocalToGlobalMapping local_to_global = nullptr;
    DMGetLocalSection(model.get_plex(), &section);
    DMGetLocalToGlobalMapping(model.get_plex(), &local_to_global);

    PetscInt node0_dof = 0;
    PetscInt node2_dof = 0;
    PetscSectionGetDof(section, domain.node(0).sieve_id.value(), &node0_dof);
    PetscSectionGetDof(section, domain.node(2).sieve_id.value(), &node2_dof);
    // PETSc section stores six DOFs for an enriched node.
    CHECK(node0_dof == 6);
    // PETSc section stores three DOFs for a standard node.
    CHECK(node2_dof == 3);

    const auto enriched_x = static_cast<PetscInt>(
        shifted_heaviside_enriched_component<3>(0));
    const PetscInt local_index = petsc_local_dof_index(
        section,
        domain.node(0).sieve_id.value(),
        enriched_x);
    const PetscInt global_index = petsc_global_dof_index(
        section,
        local_to_global,
        domain.node(0).sieve_id.value(),
        enriched_x);
    // XFEM helper maps enriched component to a PETSc local index.
    CHECK(local_index >= 0);
    // XFEM helper maps enriched component to a PETSc global index.
    CHECK(global_index >= 0);

    auto& element = model.elements().front();
    const auto& standard_dofs = element.get_dof_indices();
    // Standard continuum kernel gathers only the leading displacement block.
    CHECK(standard_dofs.size() == 24);
}

TEST_CASE("XFEM solid element on a horizontally cut cell") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    const PlaneCrackLevelSet mid_height_crack{
        Eigen::Vector3d{0.0, 0.0, 0.5},
        Eigen::Vector3d::UnitZ()};
    const BilinearCohesiveLawParameters cohesive{
        .normal_stiffness = 1000.0,
        .shear_stiffness = 500.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 2000.0,
        .residual_shear_fraction = 0.10};

    using XFEMElement =
        fall_n::xfem::ShiftedHeavisideSolidElement<
            fall_n::mat::ThreeDimensionalMaterial>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(
            &geometry,
            material,
            mid_height_crack,
            cohesive);
    }

    using XFEMModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        SingleElementPolicy<XFEMElement>>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    // Global XFEM solid element detects the cut cell.
    CHECK(element.is_cut_by_crack());
    // Global XFEM solid element gathers standard plus enriched DOFs.
    CHECK(element.get_dof_indices().size() == 48);

    Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
    for (Eigen::Index local = 5; local < 48; local += 6) {
        u[local] = 1.0e-3;
    }
    const auto f = element.compute_internal_force_vector(u);
    const auto K = element.compute_tangent_stiffness_matrix(u);
    // Global XFEM solid residual has one entry per gathered DOF.
    CHECK(f.size() == 48);
    // Global XFEM solid tangent has the enriched algebraic size.
    CHECK((K.rows() == 48 && K.cols() == 48));
    // Global XFEM cohesive/volumetric residual acts on enriched DOFs.
    CHECK(f.tail(24).norm() > 0.0);
    // Global XFEM tangent couples enriched DOFs.
    CHECK(K.bottomRightCorner(24, 24).norm() > 0.0);

    const auto audit = element.enriched_cell_integration_audit(0);
    // XFEM enriched cell audit marks the horizontal plane as cut.
    CHECK(audit.status == std::string_view{"cut"});
    // XFEM enriched cell audit measures a finite crack interface.
    CHECK(audit.interface_area > 0.0);
    // XFEM enriched cell audit integrates the full trace-polygon area (unit hex, horizontal
    // mid-plane => area 1).
    CHECK(std::abs(audit.interface_area - 1.0) < 1.0e-9);
    // XFEM enriched cell audit conserves Gauss cell volume.
    CHECK(std::abs((audit.gauss_positive_volume +
                    audit.gauss_negative_volume) -
                   audit.total_volume) < 1.0e-10);
    // XFEM enriched cell audit recovers horizontal split volume.
    CHECK(audit.positive_volume_relative_error < 2.0e-2);
}

TEST_CASE("multi-plane XFEM solid element") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    std::vector<XFEMCrackPlane> cracks{
        XFEMCrackPlane{
            PlaneCrackLevelSet{
                Eigen::Vector3d{0.0, 0.0, 0.35},
                Eigen::Vector3d{0.20, 0.30, 1.0}},
            10,
            2,
            XFEMCrackPlaneSource::prescribed,
            7,
            0.25,
            true},
        XFEMCrackPlane{
            PlaneCrackLevelSet{
                Eigen::Vector3d{0.50, 0.50, 0.50},
                Eigen::Vector3d{1.0, 0.0, 1.0}},
            25,
            5,
            XFEMCrackPlaneSource::prescribed,
            9,
            0.50,
            true}};
    const BilinearCohesiveLawParameters cohesive{
        .normal_stiffness = 1000.0,
        .shear_stiffness = 500.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 2000.0,
        .residual_shear_fraction = 0.10};

    using XFEMElement =
        fall_n::xfem::ShiftedHeavisideSolidElement<
            fall_n::mat::ThreeDimensionalMaterial>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(
            &geometry,
            material,
            cracks,
            cohesive);
    }

    using XFEMModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        SingleElementPolicy<XFEMElement>>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    // Multi-plane XFEM solid gathers one enriched vector block per plane.
    CHECK(element.get_dof_indices().size() == 72);
    // Multi-plane XFEM solid preserves explicit descriptor ids.
    CHECK((element.crack_planes().size() == 2 &&
               element.crack_planes()[0].plane_id == 10 &&
               element.crack_planes()[1].sequence_id == 5));

    Eigen::VectorXd u = Eigen::VectorXd::Zero(72);
    for (Eigen::Index node = 0; node < 8; ++node) {
        u[9 * node + 5] = 1.0e-4; // plane 1, z jump
        u[9 * node + 6] = 2.0e-4; // plane 2, x jump
    }
    const auto f = element.compute_internal_force_vector(u);
    const auto K = element.compute_tangent_stiffness_matrix(u);
    // Multi-plane XFEM residual and tangent use the expanded algebraic size.
    CHECK((f.size() == 72 && K.rows() == 72 && K.cols() == 72));
    // Multi-plane XFEM cohesive/volumetric residual acts on both enriched blocks.
    CHECK(f.tail(48).norm() > 0.0);

    const auto oblique_audit =
        element.enriched_cell_integration_audit(1);
    // Multi-plane XFEM enriched audit marks the oblique plane as cut.
    CHECK(oblique_audit.status == std::string_view{"cut"});
    // Multi-plane XFEM enriched audit preserves a two-sided oblique cut.
    CHECK((oblique_audit.interface_area > 0.0 &&
               oblique_audit.positive_gauss_points > 0 &&
               oblique_audit.negative_gauss_points > 0));
    // Multi-plane XFEM enriched audit controls oblique split volume.
    CHECK(oblique_audit.positive_volume_relative_error < 2.0e-2);

    const auto records = element.collect_crack_records(model.state_vector());
    bool saw_first_plane = false;
    bool saw_second_plane = false;
    bool saw_oblique_normal = false;
    bool saw_activation_metadata = false;
    for (const auto& record : records) {
        saw_first_plane =
            saw_first_plane ||
            (record.plane_id == 10 && record.sequence_id == 2);
        saw_second_plane =
            saw_second_plane ||
            (record.plane_id == 25 && record.sequence_id == 5);
        saw_oblique_normal =
            saw_oblique_normal ||
            (record.plane_id == 25 &&
             std::abs(std::abs(record.normal_1.z()) - 1.0) > 1.0e-6);
        saw_activation_metadata =
            saw_activation_metadata ||
            (record.plane_id == 10 &&
             record.activation_step == 7 &&
             std::abs(record.activation_time - 0.25) < 1.0e-14 &&
             record.source_id ==
                 fall_n::xfem::source_id(
                     XFEMCrackPlaneSource::prescribed));
    }
    // Multi-plane XFEM crack records preserve explicit plane ids and sequence ids.
    CHECK((saw_first_plane && saw_second_plane));
    // Multi-plane XFEM crack records preserve arbitrary plane orientation.
    CHECK(saw_oblique_normal);
    // Multi-plane XFEM crack records preserve activation metadata.
    CHECK(saw_activation_metadata);
}

TEST_CASE("total Lagrangian XFEM cohesive surface tangents") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{1.0e-6, 0.25};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    const PlaneCrackLevelSet mid_height_crack{
        Eigen::Vector3d{0.0, 0.0, 0.5},
        Eigen::Vector3d::UnitZ()};
    const BilinearCohesiveLawParameters cohesive{
        .normal_stiffness = 1000.0,
        .shear_stiffness = 500.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 2000.0,
        .residual_shear_fraction = 0.10};
    fall_n::xfem::ShiftedHeavisideSolidOptions options;
    options.cohesive_surface_tangent_mode =
        fall_n::xfem::ShiftedHeavisideSolidOptions::
            CohesiveSurfaceTangentMode::
                finite_difference_surface_frame;
    options.cohesive_traction_measure_kind =
        fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind::
            current_spatial;
    options.cohesive_surface_tangent_relative_step = 0.0;
    options.cohesive_surface_tangent_absolute_step = 1.0e-7;

    using XFEMElement =
        fall_n::xfem::ShiftedHeavisideSolidElement<
            fall_n::mat::ThreeDimensionalMaterial,
            fall_n::kin::TotalLagrangian>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(
            &geometry,
            material,
            mid_height_crack,
            cohesive,
            options);
    }

    using XFEMModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::TotalLagrangian,
        3,
        SingleElementPolicy<XFEMElement>>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
    for (Eigen::Index local = 5; local < 48; local += 6) {
        u[local] = 1.0e-4;
    }
    const auto K = element.compute_cohesive_tangent_stiffness_matrix(u);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(48);
    direction[6] = 1.0;
    constexpr double h = 1.0e-7;
    const auto f_plus =
        element.compute_cohesive_internal_force_vector(u + h * direction);
    const auto f_minus =
        element.compute_cohesive_internal_force_vector(u - h * direction);
    const Eigen::VectorXd fd_column = (f_plus - f_minus) / (2.0 * h);
    const double mismatch =
        (K.col(6) - fd_column).norm() /
        std::max(1.0e-14, fd_column.norm());
    // TL XFEM finite-difference surface tangent sees standard-DOF area sensitivity.
    CHECK(K.col(6).norm() > 1.0e-10);
    // TL XFEM finite-difference surface tangent matches cohesive residual derivative.
    CHECK(mismatch < 1.0e-8);

    fall_n::Domain<3> nanson_domain;
    make_unit_hex8_domain(nanson_domain);
    auto nanson_options = options;
    nanson_options.cohesive_surface_tangent_mode =
        fall_n::xfem::ShiftedHeavisideSolidOptions::
            CohesiveSurfaceTangentMode::
                nanson_geometric_surface_frame;
    std::vector<XFEMElement> nanson_elements;
    for (auto& geometry : nanson_domain.cells()) {
        nanson_elements.emplace_back(
            &geometry,
            material,
            mid_height_crack,
            cohesive,
            nanson_options);
    }
    XFEMModel nanson_model{nanson_domain, std::move(nanson_elements)};
    nanson_model.setup();
    auto& nanson_element = nanson_model.elements().front();
    const auto K_nanson =
        nanson_element.compute_cohesive_tangent_stiffness_matrix(u);
    const double nanson_mismatch =
        (K_nanson.col(6) - fd_column).norm() /
        std::max(1.0e-14, fd_column.norm());
    // TL XFEM Nanson-geometric surface tangent matches the residual derivative for area-
    // sensitive columns.
    CHECK(nanson_mismatch < 1.0e-5);

    fall_n::Domain<3> nominal_domain;
    make_unit_hex8_domain(nominal_domain);
    auto nominal_options = options;
    nominal_options.cohesive_traction_measure_kind =
        fall_n::xfem::ShiftedHeavisideCohesiveTractionMeasureKind::
            reference_nominal;
    std::vector<XFEMElement> nominal_elements;
    for (auto& geometry : nominal_domain.cells()) {
        nominal_elements.emplace_back(
            &geometry,
            material,
            mid_height_crack,
            cohesive,
            nominal_options);
    }
    XFEMModel nominal_model{nominal_domain, std::move(nominal_elements)};
    nominal_model.setup();
    auto& nominal_element = nominal_model.elements().front();
    const auto K_nominal =
        nominal_element.compute_cohesive_tangent_stiffness_matrix(u);
    const auto f_nominal_plus =
        nominal_element.compute_cohesive_internal_force_vector(
            u + h * direction);
    const auto f_nominal_minus =
        nominal_element.compute_cohesive_internal_force_vector(
            u - h * direction);
    const Eigen::VectorXd fd_nominal_column =
        (f_nominal_plus - f_nominal_minus) / (2.0 * h);
    // TL XFEM reference-nominal traction removes current-area sensitivity from standard
    // DOFs.
    CHECK((K_nominal.col(6).norm() < 1.0e-10 &&
               fd_nominal_column.norm() < 1.0e-10));
}

TEST_CASE("crack-crossing rebar bridge") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::MaterialInstance<fall_n::mat::detail::ElasticRelation<fall_n::mat::UniaxialMaterial>> elastic_steel{
        200000.0};
    fall_n::Material<fall_n::mat::UniaxialMaterial> steel{
        std::move(elastic_steel),
        fall_n::mat::ElasticUpdate{}};
    ShiftedHeavisideCrackCrossingRebarElement bridge{
        &domain.cell(0),
        steel,
        std::array<double, 3>{0.0, 0.0, 0.0},
        Eigen::Vector3d::UnitZ(),
        1.0e-4,
        0.10};
    bridge.set_num_dof_in_nodes();

    int next_dof = 0;
    for (auto& node : domain.nodes()) {
        std::vector<PetscInt> dofs(node.num_dofs());
        for (auto& dof : dofs) {
            dof = next_dof++;
        }
        node.set_dof_index(dofs);
    }

    // Crack-crossing rebar bridge declares enriched host DOFs.
    CHECK(domain.node(0).num_dofs() == 6);
    // Crack-crossing rebar bridge gathers only axial enriched components.
    CHECK(bridge.get_dof_indices().size() == 8);

    Eigen::VectorXd u =
        Eigen::VectorXd::Constant(
            static_cast<Eigen::Index>(bridge.get_dof_indices().size()),
            5.0e-5);
    const auto f = bridge.compute_internal_force_vector(u);
    const auto K = bridge.compute_tangent_stiffness_matrix(u);
    // Crack-crossing rebar bridge contributes internal force.
    CHECK(f.norm() > 0.0);
    // Crack-crossing rebar bridge tangent matches local residual size.
    CHECK((K.rows() == f.size() && K.cols() == f.size()));
    // Crack-crossing rebar bridge contributes a material tangent.
    CHECK(K.norm() > 0.0);

    const auto gauss = bridge.collect_gauss_fields(u);
    // Crack-crossing rebar bridge exports uniaxial steel stress.
    CHECK((gauss.size() == 1 &&
               std::abs(gauss.front().stress[0]) > 0.0));
}

TEST_CASE("bounded-slip crack-crossing rebar bridge") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    ShiftedHeavisideCrackCrossingRebarElement bridge{
        &domain.cell(0),
        std::array<double, 3>{0.0, 0.0, 0.0},
        Eigen::Vector3d::UnitZ(),
        1.0e-4,
        0.10,
        BoundedSlipBridgeParameters{
            .initial_stiffness_mn_per_m = 2.0,
            .yield_force_mn = 1.0e-4,
            .hardening_ratio = 0.0,
            .force_cap_mn = 1.0e-4}};
    bridge.set_num_dof_in_nodes();

    int next_dof = 0;
    for (auto& node : domain.nodes()) {
        std::vector<PetscInt> dofs(node.num_dofs());
        for (auto& dof : dofs) {
            dof = next_dof++;
        }
        node.set_dof_index(dofs);
    }

    Eigen::VectorXd small_u =
        Eigen::VectorXd::Constant(
            static_cast<Eigen::Index>(bridge.get_dof_indices().size()),
            1.0e-5);
    const auto K = bridge.compute_tangent_stiffness_matrix(small_u);
    // Bounded-slip crack bridge contributes an elastic tangent before yield.
    CHECK(K.norm() > 0.0);

    Eigen::VectorXd large_u =
        Eigen::VectorXd::Constant(
            static_cast<Eigen::Index>(bridge.get_dof_indices().size()),
            1.0e-3);
    const auto f = bridge.compute_internal_force_vector(large_u);
    const auto gauss = bridge.collect_gauss_fields(large_u);
    // Bounded-slip crack bridge contributes capped internal force.
    CHECK(f.norm() > 0.0);
    // Bounded-slip crack bridge reports force-over-area equivalent stress.
    CHECK((gauss.size() == 1 &&
               std::abs(gauss.front().stress[0] - 1.0) < 1.0e-12));
}

TEST_CASE("corotational crack-crossing rebar bridge") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    const BoundedSlipBridgeParameters bridge_law{
        .initial_stiffness_mn_per_m = 1.0,
        .yield_force_mn = 1.0,
        .hardening_ratio = 0.0,
        .force_cap_mn = 1.0};
    ShiftedHeavisideCrackCrossingRebarElement bridge{
        &domain.cell(0),
        std::array<double, 3>{0.0, 0.0, 0.0},
        Eigen::Vector3d::UnitX(),
        1.0e-4,
        0.10,
        bridge_law,
        ShiftedHeavisideCrackCrossingRebarElement::Options{
            .axis_frame_kind =
                CrackCrossingRebarAxisFrameKind::corotational_host,
            .include_corotational_host_axis_tangent = true}};
    bridge.set_num_dof_in_nodes();

    int next_dof = 0;
    for (auto& node : domain.nodes()) {
        std::vector<PetscInt> dofs(node.num_dofs());
        for (auto& dof : dofs) {
            dof = next_dof++;
        }
        node.set_dof_index(dofs);
    }

    // Corotational crack bridge gathers host-frame plus enriched DOFs.
    CHECK(bridge.get_dof_indices().size() == 48);

    const double angle = 0.50 * std::numbers::pi;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(0, 0) = std::cos(angle);
    R(0, 1) = -std::sin(angle);
    R(1, 0) = std::sin(angle);
    R(1, 1) = std::cos(angle);

    Eigen::VectorXd u = Eigen::VectorXd::Zero(
        static_cast<Eigen::Index>(bridge.get_dof_indices().size()));
    for (std::size_t node = 0; node < domain.num_nodes(); ++node) {
        const auto& p = domain.node(node);
        const Eigen::Vector3d X{p.coord(0), p.coord(1), p.coord(2)};
        const Eigen::Vector3d ui = R * X - X;
        for (std::size_t c = 0; c < 3; ++c) {
            u[static_cast<Eigen::Index>(6 * node + c)] =
                ui[static_cast<Eigen::Index>(c)];
        }
    }
    for (std::size_t node = 0; node < domain.num_nodes(); ++node) {
        u[static_cast<Eigen::Index>(6 * node + 4)] = 1.0e-4;
    }

    const auto f = bridge.compute_internal_force_vector(u);
    const auto K = bridge.compute_tangent_stiffness_matrix(u);
    double host_residual_norm = 0.0;
    double enriched_residual_norm = 0.0;
    double enriched_by_host_tangent_norm = 0.0;
    for (std::size_t node = 0; node < domain.num_nodes(); ++node) {
        host_residual_norm +=
            f.segment(static_cast<Eigen::Index>(6 * node), 3)
                .squaredNorm();
        enriched_residual_norm +=
            f.segment(static_cast<Eigen::Index>(6 * node + 3), 3)
                .squaredNorm();
        for (std::size_t other = 0; other < domain.num_nodes();
             ++other) {
            enriched_by_host_tangent_norm +=
                K.block(static_cast<Eigen::Index>(6 * node + 3),
                        static_cast<Eigen::Index>(6 * other),
                        3,
                        3)
                    .squaredNorm();
        }
    }
    // Corotational crack bridge projects slip on the rotated host axis.
    CHECK(enriched_residual_norm > 0.0);
    // Corotational crack bridge tangent sees host-frame axis changes.
    CHECK(enriched_by_host_tangent_norm > 0.0);
    // Corotational crack bridge does not create artificial host-frame residual.
    CHECK(host_residual_norm == 0.0);
}

TEST_CASE("XFEM solid element in a displacement-control solve") {
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    const PlaneCrackLevelSet mid_height_crack{
        Eigen::Vector3d{0.0, 0.0, 0.5},
        Eigen::Vector3d::UnitZ()};
    const BilinearCohesiveLawParameters cohesive{
        .normal_stiffness = 1000.0,
        .shear_stiffness = 500.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 2000.0,
        .residual_shear_fraction = 0.10};

    using XFEMElement =
        fall_n::xfem::ShiftedHeavisideSolidElement<
            fall_n::mat::ThreeDimensionalMaterial>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(
            &geometry,
            material,
            mid_height_crack,
            cohesive);
    }

    using XFEMPolicy = SingleElementPolicy<XFEMElement>;
    using XFEMModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        XFEMPolicy>;
    XFEMModel model{domain, std::move(elements)};

    for (std::size_t node : {0ul, 1ul, 2ul, 3ul}) {
        model.fix_node(node);
    }
    std::vector<fall_n::DisplacementControl::PrescribedDOF> controls;
    for (std::size_t node : {4ul, 5ul, 6ul, 7ul}) {
        model.constrain_dof(node, 0, 0.0);
        model.constrain_dof(node, 1, 0.0);
        model.constrain_dof(node, 2, 0.0);
        controls.push_back({node, 2, 1.0e-4});
    }
    model.setup();

    fall_n::NonlinearAnalysis<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        XFEMPolicy> analysis{&model};
    const bool ok = analysis.solve_incremental(
        2,
        2,
        fall_n::DisplacementControl{std::move(controls)});
    // Global XFEM solid participates in a PETSc/SNES displacement-control solve.
    CHECK(ok);
}

namespace {

// Direct tension of a cut cell with an elastic host. The exact solution is an
// elastic spring in series with the cohesive law: peak load f_t * A and work
// to full separation G_f * A.
const BilinearCohesiveLawParameters direct_tension_law{
    .normal_stiffness = 1000.0,
    .shear_stiffness = 500.0,
    .tensile_strength = 10.0,
    .fracture_energy = 0.10,
    .mode_mixity_weight = 1.0,
    .compression_stiffness = 2000.0,
    .residual_shear_fraction = 0.10};
const double direct_tension_wf =
    2.0 * direct_tension_law.fracture_energy /
    direct_tension_law.tensile_strength;

// Element level. A rigid opening w along the plane normal leaves the host
// strain free, so the enriched residual is the cohesive traction alone. The
// jump is twice the enriched interpolation. The samples sit at multiples of dw,
// which must hit every corner of the traction-separation envelope for the
// trapezoid rule to be exact.
void check_prescribed_opening(const BilinearCohesiveLawParameters& law,
                              double dw,
                              int samples,
                              int first_separated_sample,
                              const Eigen::Vector3d& plane_point,
                              const Eigen::Vector3d& plane_normal,
                              const std::string& label)
{
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{200.0, 0.25};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    const PlaneCrackLevelSet crack{plane_point, plane_normal};

    using XFEMElement =
        fall_n::xfem::ShiftedHeavisideSolidElement<
            fall_n::mat::ThreeDimensionalMaterial>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(
            &geometry,
            material,
            crack,
            law);
    }
    using XFEMModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        SingleElementPolicy<XFEMElement>>;
    XFEMModel model{domain, std::move(elements)};
    model.setup();

    auto& element = model.elements().front();
    const double area =
        element.enriched_cell_integration_audit(0).interface_area;
    const Eigen::Vector3d n = plane_normal.normalized();

    double peak = 0.0;
    double work = 0.0;
    double previous = 0.0;
    double host_residual = 0.0;
    double force_after_separation = 0.0;
    for (int k = 1; k <= samples; ++k) {
        const double w = dw * static_cast<double>(k);
        Eigen::VectorXd u = Eigen::VectorXd::Zero(48);
        for (int node = 0; node < 8; ++node) {
            const Eigen::Vector3d X{
                static_cast<double>(node & 1),
                static_cast<double>((node >> 1) & 1),
                static_cast<double>((node >> 2) & 1)};
            const bool positive_side = (X - plane_point).dot(n) > 0.0;
            for (int c = 0; c < 3; ++c) {
                u[6 * node + c] = positive_side ? w * n[c] : 0.0;
                u[6 * node + 3 + c] = 0.5 * w * n[c];
            }
        }
        const auto f = element.compute_internal_force_vector(u);
        double force = 0.0;
        for (int node = 0; node < 8; ++node) {
            for (int c = 0; c < 3; ++c) {
                force += 0.5 * f[6 * node + 3 + c] * n[c];
                host_residual = std::max(
                    host_residual,
                    std::abs(f[6 * node + c]));
            }
        }
        peak = std::max(peak, force);
        work += 0.5 * (force + previous) * dw;
        previous = force;
        if (k >= first_separated_sample) {
            force_after_separation = std::max(
                force_after_separation,
                std::abs(force));
        }
    }

    const double peak_exact = law.tensile_strength * area;
    const double work_exact = law.fracture_energy * area;
    INFO("direct tension, " << label << ": area = " << area
         << ", peak = " << peak << " (exact " << peak_exact
         << "), work = " << work << " (exact " << work_exact
         << "), host residual = " << host_residual);
    // The peak resultant equals f_t times the trace area.
    CHECK(std::abs(peak - peak_exact) < 1.0e-9 * peak_exact);
    // The work to full separation equals G_f times the trace area.
    CHECK(std::abs(work - work_exact) < 1.0e-9 * work_exact);
    // A rigid opening leaves the elastic host residual-free.
    CHECK(host_residual < 1.0e-9);
    // No traction is left beyond the critical opening.
    CHECK(force_after_separation < 1.0e-9);
}

// Boundary value problem solved through the global path. The host is stiff
// enough to exclude snap-back: its stiffness E / L exceeds the steepest
// softening slope of the law. The accepted points sit at multiples of
// final_displacement / steps, which must hit the peak, the kink and the full
// separation of the series system.
void check_direct_tension_bvp(const BilinearCohesiveLawParameters& law,
                              double host_modulus,
                              double final_displacement,
                              int steps,
                              double separation_displacement,
                              const std::string& label)
{
    fall_n::Domain<3> domain;
    make_unit_hex8_domain(domain);

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_site{host_modulus, 0.0};
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> material{
        mat_site,
        fall_n::mat::ElasticUpdate{}};
    const PlaneCrackLevelSet mid_height_crack{
        Eigen::Vector3d{0.0, 0.0, 0.5},
        Eigen::Vector3d::UnitZ()};

    using XFEMElement =
        fall_n::xfem::ShiftedHeavisideSolidElement<
            fall_n::mat::ThreeDimensionalMaterial>;
    std::vector<XFEMElement> elements;
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(
            &geometry,
            material,
            mid_height_crack,
            law);
    }

    using XFEMPolicy = SingleElementPolicy<XFEMElement>;
    using XFEMModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        XFEMPolicy>;
    XFEMModel model{domain, std::move(elements)};

    // Only the standard displacement is held at the base. The enriched
    // degrees of freedom stay free on all eight nodes, since the exact
    // solution needs them on both sides of the plane.
    std::vector<fall_n::DisplacementControl::PrescribedDOF> controls;
    for (std::size_t node : {0ul, 1ul, 2ul, 3ul}) {
        model.constrain_dof(node, 0, 0.0);
        model.constrain_dof(node, 1, 0.0);
        model.constrain_dof(node, 2, 0.0);
    }
    for (std::size_t node : {4ul, 5ul, 6ul, 7ul}) {
        model.constrain_dof(node, 0, 0.0);
        model.constrain_dof(node, 1, 0.0);
        model.constrain_dof(node, 2, 0.0);
        controls.push_back({node, 2, final_displacement});
    }
    model.setup();

    fall_n::NonlinearAnalysis<
        fall_n::mat::ThreeDimensionalMaterial,
        fall_n::kin::SmallStrain,
        3,
        XFEMPolicy> analysis{&model};

    std::vector<double> displacement{0.0};
    std::vector<double> reaction{0.0};
    analysis.set_step_callback(
        [&](int, double p, const XFEMModel&) {
            auto& element = model.elements().front();
            const auto u_e =
                element.extract_element_dofs(model.state_vector());
            const auto f_e = element.compute_internal_force_vector(u_e);
            double top_reaction = 0.0;
            for (int node = 4; node < 8; ++node) {
                top_reaction += f_e[6 * node + 2];
            }
            displacement.push_back(p * final_displacement);
            reaction.push_back(top_reaction);
        });
    const bool ok = analysis.solve_incremental(
        steps,
        4,
        fall_n::DisplacementControl{std::move(controls)});
    INFO("direct tension boundary value problem, " << label);
    // Converges through softening to full separation.
    CHECK(ok);

    double peak = 0.0;
    double peak_displacement = 0.0;
    double work = 0.0;
    double tail = 0.0;
    for (std::size_t i = 1; i < displacement.size(); ++i) {
        work += 0.5 * (reaction[i] + reaction[i - 1]) *
                (displacement[i] - displacement[i - 1]);
        if (reaction[i] > peak) {
            peak = reaction[i];
            peak_displacement = displacement[i];
        }
        if (displacement[i] > separation_displacement - 1.0e-12) {
            tail = std::max(tail, std::abs(reaction[i]));
        }
    }
    const double peak_exact = law.tensile_strength;
    const double work_exact = law.fracture_energy;
    const double peak_displacement_exact =
        law.tensile_strength / host_modulus +
        law.tensile_strength / law.normal_stiffness;
    INFO("accepted points = " << displacement.size() - 1
         << ", peak = " << peak << " at " << peak_displacement
         << " (exact " << peak_exact << " at " << peak_displacement_exact
         << "), work = " << work << " (exact " << work_exact
         << "), tail = " << tail);
    // The peak reaction equals f_t times the area, at the series-system displacement.
    CHECK(std::abs(peak - peak_exact) < 1.0e-5 * peak_exact);
    CHECK(std::abs(peak_displacement - peak_displacement_exact) < 1.0e-9);
    // The work of the load equals G_f times the area.
    CHECK(std::abs(work - work_exact) < 1.0e-5 * work_exact);
    // The reaction vanishes after full separation.
    CHECK(tail < 1.0e-5 * peak_exact);
}

// Two-line softening (Petersson 1981): kink at f_t / 3 and at the separation
// 0.8 G_f / f_t. The exact direct tension solutions are the same as for one
// line. With K = 10000, f_t = 10 and G_f = 0.10 the envelope has its corners at
// 0.001, 0.008 and 0.037.
BilinearCohesiveLawParameters make_two_line_law()
{
    return BilinearCohesiveLawParameters{
        .normal_stiffness = 10000.0,
        .shear_stiffness = 5000.0,
        .tensile_strength = 10.0,
        .fracture_energy = 0.10,
        .mode_mixity_weight = 1.0,
        .compression_stiffness = 20000.0,
        .residual_shear_fraction = 0.10,
        .softening_shape = CohesiveSofteningShape::two_line};
}

} // namespace

TEST_CASE("direct tension of a cut cell under a prescribed opening") {
    check_prescribed_opening(
        direct_tension_law,
        direct_tension_wf / 40.0,
        48,
        40,
        Eigen::Vector3d{0.0, 0.0, 0.5},
        Eigen::Vector3d::UnitZ(),
        "horizontal mid-height plane");
    check_prescribed_opening(
        direct_tension_law,
        direct_tension_wf / 40.0,
        48,
        40,
        Eigen::Vector3d{0.0, 0.0, 0.35},
        Eigen::Vector3d{0.20, 0.30, 1.0},
        "inclined plane");
}

TEST_CASE("direct tension boundary value problem with one softening line") {
    check_direct_tension_bvp(
        direct_tension_law,
        20000.0,
        1.1 * direct_tension_wf,
        44,
        direct_tension_wf,
        "one softening line");
}

TEST_CASE("two-line softening law") {
    const auto two_line_law = make_two_line_law();
    const auto envelope = cohesive_softening_envelope(two_line_law);
    const Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d no_slip = Eigen::Vector3d::Zero();

    // Two-line softening: the fracture energy fixes the full separation once the kink is
    // given.
    CHECK((std::abs(envelope.delta0 - 0.001) < 1.0e-15 &&
               std::abs(envelope.delta_kink - 0.008) < 1.0e-15 &&
               std::abs(envelope.deltaf - 0.037) < 1.0e-14));

    auto rigid_law = two_line_law;
    rigid_law.normal_stiffness = 1.0e12;
    // Two-line softening: full separation tends to 3.6 G_f / f_t for a rigid initial
    // branch.
    CHECK(std::abs(cohesive_softening_envelope(rigid_law).deltaf -
                   3.6 * 0.10 / 10.0) < 1.0e-9);

    const auto at_kink = evaluate_bilinear_cohesive_law(
        two_line_law, {}, normal, envelope.delta_kink, no_slip);
    // Two-line softening: the traction at the kink is f_t / 3.
    CHECK(std::abs(at_kink.traction.dot(normal) - 10.0 / 3.0) < 1.0e-12);

    bool derivative_matches = true;
    for (const double kappa : {0.004, 0.020}) {
        const double h = 1.0e-7;
        const double finite_difference =
            (cohesive_damage_from_history(two_line_law, kappa + h) -
             cohesive_damage_from_history(two_line_law, kappa - h)) /
            (2.0 * h);
        const double analytic =
            cohesive_damage_history_derivative(two_line_law, kappa);
        derivative_matches =
            derivative_matches &&
            std::abs(finite_difference - analytic) <
                1.0e-6 * std::abs(analytic);
    }
    // Two-line softening: damage derivative matches a finite difference on both branches.
    CHECK(derivative_matches);

    auto consistent_law = two_line_law;
    consistent_law.tangent_mode =
        CohesiveCrackTangentMode::active_set_consistent;
    const double first_slope =
        -(2.0 / 3.0) * 10.0 / (envelope.delta_kink - envelope.delta0);
    const double second_slope =
        -(10.0 / 3.0) / (envelope.deltaf - envelope.delta_kink);
    const auto on_first_branch = evaluate_bilinear_cohesive_law(
        consistent_law, {}, normal, 0.004, no_slip);
    const auto on_second_branch = evaluate_bilinear_cohesive_law(
        consistent_law, {}, normal, 0.020, no_slip);
    // Two-line softening: the consistent tangent is the slope of each softening line.
    CHECK((std::abs(normal.dot(on_first_branch.tangent_stiffness * normal) -
                    first_slope) < 1.0e-9 * std::abs(first_slope) &&
               std::abs(normal.dot(
                            on_second_branch.tangent_stiffness * normal) -
                        second_slope) < 1.0e-9 * std::abs(second_slope)));

    const auto unloaded = evaluate_bilinear_cohesive_law(
        two_line_law,
        CohesiveCrackState{.max_effective_separation = 0.020},
        normal,
        0.010,
        no_slip);
    const double envelope_traction_at_history =
        (10.0 / 3.0) * (envelope.deltaf - 0.020) /
        (envelope.deltaf - envelope.delta_kink);
    // Two-line softening: unloading follows the secant to the origin.
    CHECK(std::abs(unloaded.traction.dot(normal) -
                   0.5 * envelope_traction_at_history) < 1.0e-12);

    bool rejects_bad_kink = false;
    try {
        auto bad_ratio = two_line_law;
        bad_ratio.softening_kink_stress_ratio = 1.0;
        validate_bilinear_cohesive_law(bad_ratio);
    } catch (const std::invalid_argument&) {
        try {
            auto kink_before_peak = two_line_law;
            kink_before_peak.softening_kink_opening_factor = 0.05;
            validate_bilinear_cohesive_law(kink_before_peak);
        } catch (const std::invalid_argument&) {
            rejects_bad_kink = true;
        }
    }
    // Two-line softening: an inadmissible kink is rejected.
    CHECK(rejects_bad_kink);
}

TEST_CASE("two-line softening under a prescribed opening") {
    const auto two_line_law = make_two_line_law();

    check_prescribed_opening(
        two_line_law,
        0.001,
        44,
        37,
        Eigen::Vector3d{0.0, 0.0, 0.5},
        Eigen::Vector3d::UnitZ(),
        "two softening lines, horizontal mid-height plane");
    check_prescribed_opening(
        two_line_law,
        0.001,
        44,
        37,
        Eigen::Vector3d{0.0, 0.0, 0.35},
        Eigen::Vector3d{0.20, 0.30, 1.0},
        "two softening lines, inclined plane");
}

TEST_CASE("direct tension boundary value problem with two softening lines") {
    const auto two_line_law = make_two_line_law();
    const auto envelope = cohesive_softening_envelope(two_line_law);

    // Host modulus 100000 / 3 puts the peak at 0.0013, the kink at
    // 0.0081 and the full separation at 0.037, all multiples of the
    // step 0.0001.
    check_direct_tension_bvp(
        two_line_law,
        100000.0 / 3.0,
        0.0407,
        407,
        envelope.deltaf,
        "two softening lines");
}
