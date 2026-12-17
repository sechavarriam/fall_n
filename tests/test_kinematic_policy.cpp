// Tests the kinematic policies (SmallStrain, TotalLagrangian, Corotational) through their
// gradient-based (_from_gradients) API, which depends only on Eigen, plus the compile-time
// formulation, family and analysis-route audit tables.
//
// The random displacements come from one seeded generator shared by the test cases, so the
// values each case sees depend on running the cases in file order (the doctest default).

#include <cmath>
#include <cstddef>
#include <random>

#include "doctest.h"

#include <fall_n/solve/Route.hh>
#include <fall_n/math/Tensor2.hh>
#include <fall_n/math/SymmetricTensor2.hh>
#include <fall_n/math/Tensor4.hh>
#include <fall_n/math/stress.hh>
#include <fall_n/math/strain.hh>
#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/detail/scope.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include "src/continuum/DiscreteVariationalSemantics.hh"
#include <fall_n/kin.hh>

using namespace fall_n::mat;

namespace {

constexpr bool approx(double a, double b, double tol = 1e-10) {
    return std::abs(a - b) <= tol;
}

// Random number generator for manufactured tests
std::mt19937 rng{42};
std::uniform_real_distribution<double> dist{-0.05, 0.05};  // small displacements
double rand_small() { return dist(rng); }

} // anonymous namespace


// =============================================================================
//  Compile-time trait verification
// =============================================================================

TEST_CASE("policy traits and audit tables") {
    // SmallStrain
    static_assert(fall_n::kin::SmallStrain::is_linear);
    static_assert(!fall_n::kin::SmallStrain::has_geometric_stiffness);
    static_assert(fall_n::kin::Formulation<fall_n::kin::SmallStrain>);

    // TotalLagrangian
    static_assert(!fall_n::kin::TotalLagrangian::is_linear);
    static_assert(fall_n::kin::TotalLagrangian::has_geometric_stiffness);
    static_assert(fall_n::kin::Formulation<fall_n::kin::TotalLagrangian>);

    // Additional policy slots
    static_assert(fall_n::kin::Formulation<fall_n::kin::UpdatedLagrangian>);
    static_assert(fall_n::kin::Formulation<fall_n::kin::detail::Corotational>);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::maturity == fall_n::kin::FormulationMaturity::implemented);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::maturity == fall_n::kin::FormulationMaturity::implemented);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::maturity == fall_n::kin::FormulationMaturity::partial);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::detail::Corotational>::maturity == fall_n::kin::FormulationMaturity::partial);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::virtual_work_compatibility ==
                  fall_n::kin::VirtualWorkCompatibilityKind::linearized_equivalent);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::virtual_work_compatibility ==
                  fall_n::kin::VirtualWorkCompatibilityKind::exact);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::virtual_work_compatibility ==
                  fall_n::kin::VirtualWorkCompatibilityKind::exact);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::detail::Corotational>::virtual_work_compatibility ==
                  fall_n::kin::VirtualWorkCompatibilityKind::unaudited_placeholder);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::audit_scope.is_reference_finite_kinematics_path());
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::audit_scope.requires_finite_kinematics_scope_disclaimer());
    static_assert(!fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::audit_scope.supports_finite_kinematics);
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::detail::Corotational>::audit_scope.has_runtime_path());
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::family_audit_scope.is_reference_geometric_nonlinearity_path());
    static_assert(fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::family_audit_scope.requires_geometric_nonlinearity_scope_disclaimer());
    static_assert(fall_n::kin::beam::BeamKinematicFormulationTraits<fall_n::kin::beam::Corotational>::audit_scope.is_reference_geometric_nonlinearity_path());
    static_assert(fall_n::kin::shell::ShellKinematicFormulationTraits<fall_n::kin::shell::detail::Corotational>::audit_scope.requires_geometric_nonlinearity_scope_disclaimer());
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::SmallStrain>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::TotalLagrangian>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::UpdatedLagrangian>);
    static_assert(!fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::detail::Corotational>);
    static_assert(fall_n::kin::FamilyReferenceGeometricNonlinearityKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::TotalLagrangian>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::beam::SmallRotation>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::beam::Corotational>);
    static_assert(!fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::TotalLagrangian>);
    static_assert(fall_n::kin::FamilyReferenceGeometricNonlinearityKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::beam::Corotational>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::shell::SmallRotation>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::shell::detail::Corotational>);
    static_assert(!fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::UpdatedLagrangian>);
    static_assert(!fall_n::kin::canonical_family_formulation_audit_scope(
        fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::FormulationKind::total).supports_normatively());
    static_assert(!fall_n::kin::canonical_family_formulation_audit_scope(
        fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::FormulationKind::updated).supports_normatively());
    static_assert(fall_n::kin::canonical_family_formulation_audit_row(fall_n::kin::ElementFamilyKind::continuum_solid_3d).size() == 4);
    static_assert(fall_n::kin::canonical_family_formulation_audit_table().size() == 12);
    static_assert(fall_n::kin::count_normatively_supported_family_formulations(fall_n::kin::ElementFamilyKind::continuum_solid_3d) == 3);
    static_assert(fall_n::kin::count_normatively_supported_family_formulations(fall_n::kin::ElementFamilyKind::beam_1d) == 2);
    static_assert(fall_n::kin::count_normatively_supported_family_formulations(fall_n::kin::ElementFamilyKind::shell_2d) == 2);
    static_assert(fall_n::kin::find_family_linear_reference_path(fall_n::kin::ElementFamilyKind::continuum_solid_3d).has_value());
    static_assert(fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::continuum_solid_3d)
                      .has_value());
    static_assert(fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::continuum_solid_3d)
                      ->formulation_kind == fall_n::kin::FormulationKind::total);
    static_assert(fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::beam_1d)
                      .has_value());
    static_assert(fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::beam_1d)
                      ->formulation_kind == fall_n::kin::FormulationKind::corotational);
    static_assert(!fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::shell_2d)
                       .has_value());
    static_assert(fall_n::kin::ReferencePlacement<3>::from_configuration == fall_n::kin::ConfigurationKind::material_body);
    static_assert(fall_n::kin::ReferencePlacement<3>::to_configuration == fall_n::kin::ConfigurationKind::reference);
    static_assert(fall_n::kin::CurrentPlacement<3>::to_configuration == fall_n::kin::ConfigurationKind::current);
    static_assert(fall_n::kin::CorotatedPlacement<3>::to_configuration == fall_n::kin::ConfigurationKind::corotated);
    static_assert(fall_n::solve::canonical_analysis_route_audit_scope(
                      fall_n::solve::AnalysisRouteKind::nonlinear_incremental_newton)
                      .supports_checkpoint_restart);
    static_assert(fall_n::solve::canonical_analysis_route_audit_scope(
                      fall_n::solve::AnalysisRouteKind::implicit_second_order_dynamics)
                      .supports_inertial_terms);
    static_assert(fall_n::solve::canonical_analysis_route_audit_scope(
                      fall_n::solve::AnalysisRouteKind::arc_length_continuation)
                      .requires_scope_disclaimer());
    static_assert(fall_n::solve::canonical_family_formulation_analysis_route_row(
                      fall_n::kin::ElementFamilyKind::continuum_solid_3d,
                      fall_n::kin::FormulationKind::total).size() == 4);
    static_assert(fall_n::solve::canonical_family_formulation_analysis_route_table().size() == 48);
    static_assert(fall_n::solve::count_normatively_supported_analysis_routes(
                      fall_n::kin::ElementFamilyKind::continuum_solid_3d,
                      fall_n::kin::FormulationKind::total) == 1);
    static_assert(fall_n::solve::count_runtime_declared_analysis_routes(
                      fall_n::kin::ElementFamilyKind::continuum_solid_3d,
                      fall_n::kin::FormulationKind::total) == 3);
    static_assert(fall_n::solve::canonical_family_formulation_analysis_route_audit_scope(
                      fall_n::kin::ElementFamilyKind::continuum_solid_3d,
                      fall_n::kin::FormulationKind::total,
                      fall_n::solve::AnalysisRouteKind::nonlinear_incremental_newton)
                      .is_reference_route_for_scope());
    static_assert(fall_n::solve::canonical_family_formulation_analysis_route_audit_scope(
                      fall_n::kin::ElementFamilyKind::continuum_solid_3d,
                      fall_n::kin::FormulationKind::total,
                      fall_n::solve::AnalysisRouteKind::implicit_second_order_dynamics)
                      .requires_scope_disclaimer());
    static_assert(fall_n::solve::canonical_family_formulation_analysis_route_audit_scope(
                      fall_n::kin::ElementFamilyKind::beam_1d,
                      fall_n::kin::FormulationKind::corotational,
                      fall_n::solve::AnalysisRouteKind::nonlinear_incremental_newton)
                      .has_runtime_path);
    static_assert(!fall_n::solve::canonical_family_formulation_analysis_route_audit_scope(
                       fall_n::kin::ElementFamilyKind::beam_1d,
                       fall_n::kin::FormulationKind::corotational,
                       fall_n::solve::AnalysisRouteKind::nonlinear_incremental_newton)
                       .supports_normatively());
    static_assert(fall_n::solve::canonical_family_formulation_analysis_route_audit_scope(
                      fall_n::kin::ElementFamilyKind::shell_2d,
                      fall_n::kin::FormulationKind::small_strain,
                      fall_n::solve::AnalysisRouteKind::linear_static)
                      .is_reference_route_for_scope());
    static_assert(fall_n::kin::canonical_family_formulation_discrete_variational_table().size() == 12);
    static_assert(fall_n::kin::count_structural_reduction_discrete_variational_paths(
                      fall_n::kin::ElementFamilyKind::continuum_solid_3d) == 0);
    static_assert(fall_n::kin::count_structural_reduction_discrete_variational_paths(
                      fall_n::kin::ElementFamilyKind::beam_1d) == 2);
    static_assert(fall_n::kin::count_structural_reduction_discrete_variational_paths(
                      fall_n::kin::ElementFamilyKind::shell_2d) == 2);
    static_assert(fall_n::kin::count_effective_operator_augmentation_paths(
                      fall_n::kin::ElementFamilyKind::beam_1d) == 2);
    static_assert(fall_n::kin::count_effective_operator_augmentation_paths(
                      fall_n::kin::ElementFamilyKind::shell_2d) == 0);

    constexpr auto continuum_tl_discrete =
        fall_n::kin::canonical_family_formulation_discrete_variational_semantics(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::total);
    static_assert(continuum_tl_discrete.kinematic_carrier ==
                  fall_n::kin::DiscreteKinematicCarrierKind::green_lagrange_tensor);
    static_assert(continuum_tl_discrete.stress_carrier ==
                  fall_n::kin::DiscreteStressCarrierKind::second_piola_kirchhoff_like_tensor);
    static_assert(continuum_tl_discrete.integration_domain ==
                  fall_n::kin::DiscreteIntegrationDomainKind::reference_volume);
    static_assert(continuum_tl_discrete.residual_construction ==
                  fall_n::kin::DiscreteResidualConstructionKind::continuum_domain_virtual_work);
    static_assert(continuum_tl_discrete.tangent_composition ==
                  fall_n::kin::DiscreteTangentCompositionKind::pointwise_constitutive_plus_geometric);
    static_assert(continuum_tl_discrete.history_topology ==
                  fall_n::kin::HistoryVariableTopologyKind::point_material_history);
    static_assert(continuum_tl_discrete.algorithmic_tangent_source ==
                  fall_n::kin::AlgorithmicTangentSourceKind::point_material_constitutive_update);
    static_assert(continuum_tl_discrete.is_normatively_coherent());
    static_assert(!continuum_tl_discrete.requires_scope_disclaimer());

    constexpr auto continuum_ul_discrete =
        fall_n::kin::canonical_family_formulation_discrete_variational_semantics(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::updated);
    static_assert(continuum_ul_discrete.kinematic_carrier ==
                  fall_n::kin::DiscreteKinematicCarrierKind::almansi_tensor);
    static_assert(continuum_ul_discrete.integration_domain ==
                  fall_n::kin::DiscreteIntegrationDomainKind::current_volume);
    static_assert(continuum_ul_discrete.integrates_on_current_like_domain());
    static_assert(continuum_ul_discrete.is_normatively_coherent());
    static_assert(continuum_ul_discrete.requires_scope_disclaimer());

    constexpr auto beam_cr_discrete =
        fall_n::kin::canonical_family_formulation_discrete_variational_semantics(
            fall_n::kin::ElementFamilyKind::beam_1d,
            fall_n::kin::FormulationKind::corotational);
    static_assert(beam_cr_discrete.kinematic_carrier ==
                  fall_n::kin::DiscreteKinematicCarrierKind::beam_generalized_section_strain);
    static_assert(beam_cr_discrete.stress_carrier ==
                  fall_n::kin::DiscreteStressCarrierKind::beam_section_resultants);
    static_assert(beam_cr_discrete.integration_domain ==
                  fall_n::kin::DiscreteIntegrationDomainKind::corotated_line);
    static_assert(beam_cr_discrete.residual_construction ==
                  fall_n::kin::DiscreteResidualConstructionKind::beam_section_virtual_work);
    static_assert(beam_cr_discrete.tangent_composition ==
                  fall_n::kin::DiscreteTangentCompositionKind::sectional_constitutive_plus_geometric);
    static_assert(beam_cr_discrete.has_sectional_or_fiber_history());
    static_assert(beam_cr_discrete.is_structural_reduction_path());
    static_assert(beam_cr_discrete.admits_effective_operator_injection);
    static_assert(beam_cr_discrete.is_normatively_coherent());

    constexpr auto shell_sr_discrete =
        fall_n::kin::canonical_family_formulation_discrete_variational_semantics(
            fall_n::kin::ElementFamilyKind::shell_2d,
            fall_n::kin::FormulationKind::small_strain);
    static_assert(shell_sr_discrete.kinematic_carrier ==
                  fall_n::kin::DiscreteKinematicCarrierKind::shell_generalized_section_strain);
    static_assert(shell_sr_discrete.stress_carrier ==
                  fall_n::kin::DiscreteStressCarrierKind::shell_section_resultants);
    static_assert(shell_sr_discrete.integration_domain ==
                  fall_n::kin::DiscreteIntegrationDomainKind::reference_surface);
    static_assert(shell_sr_discrete.residual_construction ==
                  fall_n::kin::DiscreteResidualConstructionKind::shell_section_virtual_work);
    static_assert(shell_sr_discrete.tangent_composition ==
                  fall_n::kin::DiscreteTangentCompositionKind::sectional_constitutive);
    static_assert(shell_sr_discrete.is_structural_reduction_path());
    static_assert(!shell_sr_discrete.admits_effective_operator_injection);

    constexpr auto continuum_corotational_discrete =
        fall_n::kin::canonical_family_formulation_discrete_variational_semantics(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::corotational);
    static_assert(continuum_corotational_discrete.kinematic_carrier ==
                  fall_n::kin::DiscreteKinematicCarrierKind::corotated_infinitesimal_strain_tensor);
    static_assert(!continuum_corotational_discrete.is_normatively_coherent());
    static_assert(continuum_corotational_discrete.requires_scope_disclaimer());

    constexpr auto beam_tl_discrete =
        fall_n::kin::canonical_family_formulation_discrete_variational_semantics(
            fall_n::kin::ElementFamilyKind::beam_1d,
            fall_n::kin::FormulationKind::total);
    static_assert(beam_tl_discrete.kinematic_carrier ==
                  fall_n::kin::DiscreteKinematicCarrierKind::unavailable);
    static_assert(!beam_tl_discrete.family_formulation_scope.has_runtime_path);

    // One runtime marker per group of static_asserts above.
    CHECK(true);  // SmallStrain
    CHECK(true);  // TotalLagrangian
    CHECK(true);  // audit status
    CHECK(true);  // family audit table helpers
    CHECK(true);  // analysis route audit helpers
    CHECK(true);  // discrete variational semantics
}


// =============================================================================
//  SmallStrain B matrix structure
// =============================================================================

TEST_CASE("SmallStrain B matrix in 1D") {
    // 2-node bar element:  N₁ = (1-ξ)/2,  N₂ = (1+ξ)/2
    // For a unit bar: dN₁/dx = -1/L,  dN₂/dx = 1/L,  L=2
    Eigen::Matrix<double, Eigen::Dynamic, 1> grad(2, 1);
    grad(0, 0) = -0.5;  // dN₁/dx
    grad(1, 0) =  0.5;  // dN₂/dx

    auto B = fall_n::kin::SmallStrain::b_matrix<1>(grad, 1);

    REQUIRE((B.rows() == 1 && B.cols() == 2));
    CHECK((approx(B(0,0), -0.5) && approx(B(0,1), 0.5)));
}

TEST_CASE("SmallStrain B matrix in 2D") {
    // 3-node triangular element (constant strain triangle)
    // Gradients in a unit right triangle:
    //  dN₁/dx₁ = -1,  dN₁/dx₂ = -1
    //  dN₂/dx₁ =  1,  dN₂/dx₂ =  0
    //  dN₃/dx₁ =  0,  dN₃/dx₂ =  1
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    auto B = fall_n::kin::SmallStrain::b_matrix<2>(grad, 2);

    // B should be 3×6:  Voigt {ε₁₁, ε₂₂, γ₁₂}
    REQUIRE((B.rows() == 3 && B.cols() == 6));

    // Row 0 (ε₁₁): B(0, 2I) = dN_I/dx₁
    CHECK((approx(B(0,0), -1.0) && approx(B(0,2), 1.0)
        && approx(B(0,4),  0.0)));

    // Row 1 (ε₂₂): B(1, 2I+1) = dN_I/dx₂
    CHECK((approx(B(1,1), -1.0) && approx(B(1,3), 0.0)
        && approx(B(1,5),  1.0)));

    // Row 2 (γ₁₂): B(2, 2I) = dN_I/dx₂,  B(2, 2I+1) = dN_I/dx₁
    CHECK((approx(B(2,0), -1.0) && approx(B(2,1), -1.0)
        && approx(B(2,2),  0.0) && approx(B(2,3),  1.0)
        && approx(B(2,4),  1.0) && approx(B(2,5),  0.0)));
}

TEST_CASE("SmallStrain B matrix in 3D") {
    // 4-node tetrahedral element
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,   // Node 1
             1.0,  0.0,  0.0,   // Node 2
             0.0,  1.0,  0.0,   // Node 3
             0.0,  0.0,  1.0;   // Node 4

    auto B = fall_n::kin::SmallStrain::b_matrix<3>(grad, 3);

    // B should be 6×12
    REQUIRE((B.rows() == 6 && B.cols() == 12));

    // Spot-check node 2 (I=1):  k = 1*3 = 3
    // Row 0 (ε₁₁): B(0, 3) = dN₂/dx₁ = 1.0
    CHECK(approx(B(0, 3), 1.0));
    // Row 5 (γ₁₂): B(5, 3) = dN₂/dx₂ = 0,  B(5, 4) = dN₂/dx₁ = 1
    CHECK((approx(B(5, 3), 0.0) && approx(B(5, 4), 1.0)));
}


// =============================================================================
//  SmallStrain evaluate consistency
// =============================================================================

TEST_CASE("SmallStrain evaluate in 2D") {
    // Triangular element with uniform strain ε₁₁ = 0.01
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    // Displacement: u = 0.01 · x₁  →  u_x increases linearly
    //  Node 1 at (0,0): u₁ = (0, 0)
    //  Node 2 at (1,0): u₂ = (0.01, 0)
    //  Node 3 at (0,1): u₃ = (0, 0)
    Eigen::VectorXd u_e(6);
    u_e << 0.0, 0.0,  0.01, 0.0,  0.0, 0.0;

    auto gp = fall_n::kin::SmallStrain::evaluate<2>(grad, 2, u_e);

    // ε₁₁ = du₁/dx₁ = 0.01
    CHECK(approx(gp.strain(0), 0.01, 1e-12));
    // ε₂₂ = du₂/dx₂ = 0
    CHECK(approx(gp.strain(1), 0.0, 1e-12));
    // γ₁₂ = du₁/dx₂ + du₂/dx₁ = 0
    CHECK(approx(gp.strain(2), 0.0, 1e-12));
    // F should be identity for SmallStrain
    CHECK(gp.F.is_close(fall_n::math::Tensor2<2>::identity(), 1e-15));
    CHECK(approx(gp.detF, 1.0, 1e-15));
}


// =============================================================================
//  TotalLagrangian deformation gradient
// =============================================================================

TEST_CASE("TotalLagrangian deformation gradient in 2D") {
    // Right triangle, gradients as above
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    // Simple shear: u_x = γ · x₂ with γ = 0.1
    //  Node 1 at (0,0): u₁ = (0, 0)
    //  Node 2 at (1,0): u₂ = (0, 0)
    //  Node 3 at (0,1): u₃ = (0.1, 0)
    Eigen::VectorXd u_e(6);
    u_e << 0.0, 0.0,  0.0, 0.0,  0.1, 0.0;

    auto F = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_e);

    // F = I + ∂u/∂X:
    //   F₁₁ = 1 + ∂u_x/∂X₁ = 1 + 0 = 1
    //   F₁₂ = ∂u_x/∂X₂ = γ = 0.1
    //   F₂₁ = ∂u_y/∂X₁ = 0
    //   F₂₂ = 1 + ∂u_y/∂X₂ = 1
    CHECK(approx(F(0,0), 1.0, 1e-12));
    CHECK(approx(F(0,1), 0.1, 1e-12));
    CHECK(approx(F(1,0), 0.0, 1e-12));
    CHECK(approx(F(1,1), 1.0, 1e-12));
    CHECK(approx(F.determinant(), 1.0, 1e-12));
}

TEST_CASE("TotalLagrangian deformation gradient in 3D") {
    // Tet gradients
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    // Uniaxial extension: u_x = λ·X₁,  λ = 0.05
    //  Node 1 at (0,0,0): u = (0, 0, 0)
    //  Node 2 at (1,0,0): u = (0.05, 0, 0)
    //  Node 3 at (0,1,0): u = (0, 0, 0)
    //  Node 4 at (0,0,1): u = (0, 0, 0)
    Eigen::VectorXd u_e(12);
    u_e << 0.0, 0.0, 0.0,   0.05, 0.0, 0.0,   0.0, 0.0, 0.0,   0.0, 0.0, 0.0;

    auto F = fall_n::kin::TotalLagrangian::deformation_gradient<3>(grad, u_e);

    // F = diag(1.05, 1, 1)
    CHECK(approx(F(0,0), 1.05, 1e-12));
    CHECK(approx(F(1,1), 1.0, 1e-12));
    CHECK(approx(F(2,2), 1.0, 1e-12));
    CHECK((approx(F(0,1), 0.0, 1e-12)
        && approx(F(0,2), 0.0, 1e-12)
        && approx(F(1,0), 0.0, 1e-12)
        && approx(F(2,0), 0.0, 1e-12)));
    CHECK(approx(F.determinant(), 1.05, 1e-12));
}


// =============================================================================
//  B_NL(F=I) == SmallStrain B
// =============================================================================

TEST_CASE("TotalLagrangian B_NL at F = I reduces to the linear B in 1D") {
    Eigen::Matrix<double, Eigen::Dynamic, 1> grad(2, 1);
    grad(0, 0) = -0.5;
    grad(1, 0) =  0.5;

    auto B_ss  = fall_n::kin::SmallStrain::b_matrix<1>(grad, 1);
    auto B_nl  = fall_n::kin::TotalLagrangian::b_nl_matrix<1>(
                     grad, 1, fall_n::math::Tensor2<1>::identity());

    double max_diff = (B_ss - B_nl).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-15);
}

TEST_CASE("TotalLagrangian B_NL at F = I reduces to the linear B in 2D") {
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    auto B_ss  = fall_n::kin::SmallStrain::b_matrix<2>(grad, 2);
    auto B_nl  = fall_n::kin::TotalLagrangian::b_nl_matrix<2>(
                     grad, 2, fall_n::math::Tensor2<2>::identity());

    double max_diff = (B_ss - B_nl).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-15);
}

TEST_CASE("TotalLagrangian B_NL at F = I reduces to the linear B in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    auto B_ss  = fall_n::kin::SmallStrain::b_matrix<3>(grad, 3);
    auto B_nl  = fall_n::kin::TotalLagrangian::b_nl_matrix<3>(
                     grad, 3, fall_n::math::Tensor2<3>::identity());

    double max_diff = (B_ss - B_nl).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-15);
}


// =============================================================================
//  B_NL numerical derivative verification
// =============================================================================
//
//  Verify B_NL = ∂(E_eng_voigt)/∂u using finite differences.
//

TEST_CASE("TotalLagrangian B_NL matches a finite difference in 1D") {
    Eigen::Matrix<double, Eigen::Dynamic, 1> grad(2, 1);
    grad(0, 0) = -0.5;
    grad(1, 0) =  0.5;

    Eigen::VectorXd u_e(2);
    u_e << 0.02, 0.05;  // Specific values for 1D

    auto F = fall_n::kin::TotalLagrangian::deformation_gradient<1>(grad, u_e);
    auto B_NL = fall_n::kin::TotalLagrangian::b_nl_matrix<1>(grad, 1, F);

    const double h = 1e-7;
    double max_err = 0.0;

    for (int dof = 0; dof < 2; ++dof) {
        Eigen::VectorXd u_p = u_e, u_m = u_e;
        u_p(dof) += h;
        u_m(dof) -= h;

        auto E_p = fall_n::math::green_lagrange(
            fall_n::kin::TotalLagrangian::deformation_gradient<1>(grad, u_p)).voigt_engineering();
        auto E_m = fall_n::math::green_lagrange(
            fall_n::kin::TotalLagrangian::deformation_gradient<1>(grad, u_m)).voigt_engineering();

        Eigen::Vector<double, 1> dE_num = (E_p - E_m) / (2.0 * h);

        double err = std::abs(B_NL(0, dof) - dE_num(0));
        max_err = std::max(max_err, err);
    }
    CHECK(max_err < 1e-6);
}

TEST_CASE("TotalLagrangian B_NL matches a finite difference in 2D") {
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    // Random displacement
    Eigen::VectorXd u_e(6);
    for (int i = 0; i < 6; ++i) u_e(i) = rand_small();

    auto F = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_e);
    auto B_NL = fall_n::kin::TotalLagrangian::b_nl_matrix<2>(grad, 2, F);

    // Numerical derivative of E_eng_voigt w.r.t. each DOF
    const double h = 1e-7;
    double max_err = 0.0;

    for (int dof = 0; dof < 6; ++dof) {
        Eigen::VectorXd u_p = u_e;
        u_p(dof) += h;
        auto F_p = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_p);
        auto E_p = fall_n::math::green_lagrange(F_p).voigt_engineering();

        Eigen::VectorXd u_m = u_e;
        u_m(dof) -= h;
        auto F_m = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_m);
        auto E_m = fall_n::math::green_lagrange(F_m).voigt_engineering();

        Eigen::Vector<double, 3> dE_num = (E_p - E_m) / (2.0 * h);

        for (int r = 0; r < 3; ++r) {
            double err = std::abs(B_NL(r, dof) - dE_num(r));
            max_err = std::max(max_err, err);
        }
    }
    CHECK(max_err < 1e-6);
}

TEST_CASE("TotalLagrangian B_NL matches a finite difference in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    Eigen::VectorXd u_e(12);
    for (int i = 0; i < 12; ++i) u_e(i) = rand_small();

    auto F = fall_n::kin::TotalLagrangian::deformation_gradient<3>(grad, u_e);
    auto B_NL = fall_n::kin::TotalLagrangian::b_nl_matrix<3>(grad, 3, F);

    const double h = 1e-7;
    double max_err = 0.0;

    for (int dof = 0; dof < 12; ++dof) {
        Eigen::VectorXd u_p = u_e, u_m = u_e;
        u_p(dof) += h;
        u_m(dof) -= h;

        auto E_p = fall_n::math::green_lagrange(
            fall_n::kin::TotalLagrangian::deformation_gradient<3>(grad, u_p)).voigt_engineering();
        auto E_m = fall_n::math::green_lagrange(
            fall_n::kin::TotalLagrangian::deformation_gradient<3>(grad, u_m)).voigt_engineering();

        Eigen::Vector<double, 6> dE_num = (E_p - E_m) / (2.0 * h);

        for (int r = 0; r < 6; ++r) {
            double err = std::abs(B_NL(r, dof) - dE_num(r));
            max_err = std::max(max_err, err);
        }
    }
    CHECK(max_err < 1e-6);
}


// =============================================================================
//  TotalLagrangian evaluate consistency
// =============================================================================

TEST_CASE("TotalLagrangian evaluate uses the Green-Lagrange strain in 2D") {
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    Eigen::VectorXd u_e(6);
    for (int i = 0; i < 6; ++i) u_e(i) = rand_small();

    auto gp = fall_n::kin::TotalLagrangian::evaluate<2>(grad, 2, u_e);

    // Verify: B_NL · u_e should equal the strain_voigt
    [[maybe_unused]] Eigen::Vector<double, 3> E_from_B = gp.B * u_e;
    Eigen::Vector<double, 3> E_direct = gp.strain;

    // They should NOT be identical in general (E is nonlinear in u).
    // However, evaluate computes E directly from green_lagrange(F),
    // while B_NL·u only equals E to first order. So we verify:
    //   evaluate uses green_lagrange, not B*u.
    auto E_expected = fall_n::math::green_lagrange(gp.F).voigt_engineering();
    double err = (E_direct - E_expected).cwiseAbs().maxCoeff();
    CHECK(err < 1e-14);

    // Also verify detF
    CHECK(approx(gp.detF, gp.F.determinant(), 1e-14));
}

TEST_CASE("TotalLagrangian evaluate uses the Green-Lagrange strain in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    Eigen::VectorXd u_e(12);
    for (int i = 0; i < 12; ++i) u_e(i) = rand_small();

    auto gp = fall_n::kin::TotalLagrangian::evaluate<3>(grad, 3, u_e);

    auto E_expected = fall_n::math::green_lagrange(gp.F).voigt_engineering();
    double err = (gp.strain - E_expected).cwiseAbs().maxCoeff();
    CHECK(err < 1e-14);
    CHECK(approx(gp.detF, gp.F.determinant(), 1e-14));
}


// =============================================================================
//  Geometric stiffness tests
// =============================================================================

TEST_CASE("geometric stiffness is symmetric in 2D") {
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    // Random symmetric stress
    Eigen::Matrix2d S;
    S << 100.0, 30.0,
          30.0, 50.0;

    auto K_sigma = fall_n::kin::TotalLagrangian::geometric_stiffness<2>(
        grad, 2, S);

    // K_σ must be symmetric
    double asym = (K_sigma - K_sigma.transpose()).cwiseAbs().maxCoeff();
    CHECK(asym < 1e-12);

    // K_σ should be 6×6
    CHECK((K_sigma.rows() == 6 && K_sigma.cols() == 6));
}

TEST_CASE("geometric stiffness is symmetric in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    Eigen::Matrix3d S;
    S << 200.0,  30.0, -10.0,
          30.0, 100.0,  20.0,
         -10.0,  20.0, 150.0;

    auto K_sigma = fall_n::kin::TotalLagrangian::geometric_stiffness<3>(
        grad, 3, S);

    double asym = (K_sigma - K_sigma.transpose()).cwiseAbs().maxCoeff();
    CHECK(asym < 1e-12);
    CHECK((K_sigma.rows() == 12 && K_sigma.cols() == 12));
}

TEST_CASE("geometric stiffness has scalar-identity node blocks in 2D") {
    // K_σ[I·d + a, J·d + b] = δ_{ab} · (g_Iᵀ · S · g_J)
    // So the (I,J) block is a scalar times the identity
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    Eigen::Matrix2d S;
    S << 100.0, 30.0,
          30.0, 50.0;

    auto K_sigma = fall_n::kin::TotalLagrangian::geometric_stiffness<2>(
        grad, 2, S);

    // For nodes I=0, J=1: block is K_sigma(0:2, 2:4)
    // Should be scalar * I₂
    double s01 = K_sigma(0, 2);  // g_0ᵀ·S·g_1
    CHECK((approx(K_sigma(0, 2), s01) && approx(K_sigma(1, 3), s01)
        && approx(K_sigma(0, 3), 0.0, 1e-12) && approx(K_sigma(1, 2), 0.0, 1e-12)));
}

TEST_CASE("geometric stiffness vanishes for zero stress") {
    // Zero stress → zero K_σ
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    Eigen::Matrix2d S = Eigen::Matrix2d::Zero();

    auto K_sigma = fall_n::kin::TotalLagrangian::geometric_stiffness<2>(
        grad, 2, S);

    CHECK(K_sigma.cwiseAbs().maxCoeff() < 1e-15);
}

TEST_CASE("geometric stiffness matches a finite difference in 2D") {
    // Verify K_σ numerically: K_σ = d/du [ B_NL(F(u))ᵀ · S_voigt ]
    // where S_voigt is held constant (initial stress stiffness).
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    Eigen::VectorXd u_e(6);
    for (int i = 0; i < 6; ++i) u_e(i) = rand_small();

    // Compute stress at current state (F used implicitly by B_NL below)
    [[maybe_unused]] auto F = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_e);
    Eigen::Matrix2d S;
    S << 100.0, 25.0,
          25.0, 80.0;

    // Voigt stress (tensor notation, no factor 2)
    Eigen::Vector3d S_voigt;
    S_voigt << S(0,0), S(1,1), S(0,1);

    // Analytical K_σ
    auto K_sigma_a = fall_n::kin::TotalLagrangian::geometric_stiffness<2>(
        grad, 2, S);

    // Numerical K_σ via finite differences on B_NLᵀ·S
    const double h = 1e-7;
    Eigen::MatrixXd K_sigma_n = Eigen::MatrixXd::Zero(6, 6);

    for (int j = 0; j < 6; ++j) {
        Eigen::VectorXd u_p = u_e, u_m = u_e;
        u_p(j) += h;
        u_m(j) -= h;

        auto F_p = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_p);
        auto F_m = fall_n::kin::TotalLagrangian::deformation_gradient<2>(grad, u_m);

        auto B_p = fall_n::kin::TotalLagrangian::b_nl_matrix<2>(grad, 2, F_p);
        auto B_m = fall_n::kin::TotalLagrangian::b_nl_matrix<2>(grad, 2, F_m);

        Eigen::VectorXd f_p = B_p.transpose() * S_voigt;
        Eigen::VectorXd f_m = B_m.transpose() * S_voigt;

        K_sigma_n.col(j) = (f_p - f_m) / (2.0 * h);
    }

    double max_err = (K_sigma_a - K_sigma_n).cwiseAbs().maxCoeff();
    CHECK(max_err < 1e-5);
}


// =============================================================================
//  stress_voigt_to_matrix round-trip
// =============================================================================

TEST_CASE("stress_voigt_to_matrix in 1D") {
    Eigen::Vector<double, 1> S_v;
    S_v << 42.0;
    auto S = fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<1>(S_v);
    CHECK(approx(S(0,0), 42.0));
}

TEST_CASE("stress_voigt_to_matrix in 2D") {
    Eigen::Vector3d S_v;
    S_v << 100.0, 50.0, 25.0;  // {S₁₁, S₂₂, S₁₂}
    auto S = fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<2>(S_v);

    CHECK((approx(S(0,0), 100.0) && approx(S(1,1), 50.0)
        && approx(S(0,1), 25.0)  && approx(S(1,0), 25.0)));
}

TEST_CASE("stress_voigt_to_matrix in 3D") {
    Eigen::Vector<double, 6> S_v;
    S_v << 100.0, 200.0, 300.0, 23.0, 13.0, 12.0;
    auto S = fall_n::kin::TotalLagrangian::stress_voigt_to_matrix<3>(S_v);

    CHECK((approx(S(0,0), 100.0) && approx(S(1,1), 200.0) && approx(S(2,2), 300.0)));
    CHECK((approx(S(1,2), 23.0) && approx(S(2,1), 23.0)
        && approx(S(0,2), 13.0) && approx(S(2,0), 13.0)
        && approx(S(0,1), 12.0) && approx(S(1,0), 12.0)));
}


// =============================================================================
//  GPKinematics struct integrity
// =============================================================================

TEST_CASE("GPKinematics sizes and determinant") {
    fall_n::kin::Evaluation<2> gp2;
    gp2.F = fall_n::math::Tensor2<2>::identity();
    gp2.detF = 1.0;
    CHECK(fall_n::kin::Evaluation<2>::num_components == 3);
    CHECK(fall_n::kin::Evaluation<3>::num_components == 6);
    CHECK(fall_n::kin::Evaluation<1>::num_components == 1);
    CHECK(approx(gp2.detF, 1.0));
}


// =============================================================================
//  CompatibleFormulation concept
// =============================================================================

TEST_CASE("compatible formulation concept") {
    // Continuum alias
    static_assert(fall_n::kin::CompatibleFormulation<fall_n::kin::SmallStrain, fall_n::kin::SmallStrain>);
    static_assert(fall_n::kin::CompatibleFormulation<fall_n::kin::TotalLagrangian, fall_n::kin::TotalLagrangian>);
    static_assert(!fall_n::kin::CompatibleFormulation<fall_n::kin::detail::Corotational, fall_n::kin::detail::Corotational>);

    // Family-aware constraints are the normative compile-time path.
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::beam::Corotational>);
    static_assert(!fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::UpdatedLagrangian>);
    static_assert(fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::shell::SmallRotation>);
    static_assert(!fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::TotalLagrangian>);
    // Runtime marker for the static_asserts above.
    CHECK(true);
}


// =============================================================================
//  Manufactured-solution patch test (uniform Green-Lagrange)
// =============================================================================
//
//  A patch of elements under uniform strain should produce the same
//  Green-Lagrange strain E at every Gauss point, and B_NL·u_e should
//  approximate E to first order.
//

TEST_CASE("TotalLagrangian uniform extension in 3D") {
    // Single tet under uniform uniaxial extension: λ = 1.1 (10% stretch)
    // u_x = (λ - 1) · X₁ = 0.1·X₁
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    // Nodes at (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    // u = 0.1·X₁ in x-direction only
    Eigen::VectorXd u_e(12);
    u_e << 0.0, 0.0, 0.0,   // Node 1: X=(0,0,0)
           0.1, 0.0, 0.0,   // Node 2: X=(1,0,0)
           0.0, 0.0, 0.0,   // Node 3: X=(0,1,0)
           0.0, 0.0, 0.0;   // Node 4: X=(0,0,1)

    auto gp = fall_n::kin::TotalLagrangian::evaluate<3>(grad, 3, u_e);

    // F = diag(1.1, 1, 1)
    CHECK(approx(gp.F(0,0), 1.1, 1e-12));

    // E₁₁ = ½(F₁₁² - 1) = ½(1.21 - 1) = 0.105
    // E₂₂ = E₃₃ = 0
    CHECK(approx(gp.strain(0), 0.105, 1e-12));
    CHECK(approx(gp.strain(1), 0.0, 1e-12));
    CHECK(approx(gp.strain(2), 0.0, 1e-12));
    CHECK((approx(gp.strain(3), 0.0, 1e-12)
        && approx(gp.strain(4), 0.0, 1e-12)
        && approx(gp.strain(5), 0.0, 1e-12)));

    CHECK(approx(gp.detF, 1.1, 1e-12));
}

TEST_CASE("TotalLagrangian simple shear in 2D") {
    // Simple shear: F = [[1, γ], [0, 1]] with γ = 0.2
    // E = ½(FᵀF - I) = ½([[1, γ], [γ, 1+γ²]] - I) = [[0, γ/2], [γ/2, γ²/2]]
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    const double gamma = 0.2;
    // u_x = γ · X₂,  u_y = 0
    // Node 1 (0,0): u=(0,0),  Node 2 (1,0): u=(0,0),  Node 3 (0,1): u=(γ,0)
    Eigen::VectorXd u_e(6);
    u_e << 0.0, 0.0,  0.0, 0.0,  gamma, 0.0;

    auto gp = fall_n::kin::TotalLagrangian::evaluate<2>(grad, 2, u_e);

    // E₁₁ = 0, E₂₂ = γ²/2, 2E₁₂ = 2·γ/2 = γ
    CHECK(approx(gp.strain(0), 0.0, 1e-12));
    CHECK(approx(gp.strain(1), gamma*gamma/2.0, 1e-12));
    CHECK(approx(gp.strain(2), gamma, 1e-12));
}


// =============================================================================
//  SmallStrain vs TotalLagrangian in the small deformation limit
// =============================================================================

TEST_CASE("SmallStrain and TotalLagrangian agree for small deformation in 2D") {
    // For very small displacements, TL and SS should give the same strain
    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    // Very small displacement: 1e-8 scale
    Eigen::VectorXd u_e(6);
    u_e << 0.0, 0.0,  1e-8, 0.0,  0.0, 5e-9;

    auto gp_ss = fall_n::kin::SmallStrain::evaluate<2>(grad, 2, u_e);
    auto gp_tl = fall_n::kin::TotalLagrangian::evaluate<2>(grad, 2, u_e);

    // Strains should be very close (differ by O(u²))
    double max_diff = (gp_ss.strain - gp_tl.strain).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-14);
}

TEST_CASE("SmallStrain and TotalLagrangian agree for small deformation in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    Eigen::VectorXd u_e(12);
    u_e << 0.0, 0.0, 0.0,  1e-8, 0.0, 0.0,  0.0, 2e-9, 0.0,  0.0, 0.0, 3e-9;

    auto gp_ss = fall_n::kin::SmallStrain::evaluate<3>(grad, 3, u_e);
    auto gp_tl = fall_n::kin::TotalLagrangian::evaluate<3>(grad, 3, u_e);

    double max_diff = (gp_ss.strain - gp_tl.strain).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-14);
}


// =============================================================================
//  Objectivity test: rigid rotation should give zero strain
// =============================================================================

TEST_CASE("TotalLagrangian rigid rotation gives zero strain in 2D") {
    // 45° rigid rotation applied to a triangle
    const double theta = M_PI / 4.0;
    const double c = std::cos(theta), s = std::sin(theta);

    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    // Nodes at (0,0), (1,0), (0,1)
    // After rotation: new_pos = R · X
    //   Node 1 (0,0) → (0,0), u = (0,0)
    //   Node 2 (1,0) → (c, s), u = (c-1, s)
    //   Node 3 (0,1) → (-s, c), u = (-s, c-1)
    Eigen::VectorXd u_e(6);
    u_e << 0.0, 0.0,  c-1.0, s,  -s, c-1.0;

    auto gp = fall_n::kin::TotalLagrangian::evaluate<2>(grad, 2, u_e);

    // F should be the rotation matrix R
    CHECK(approx(gp.detF, 1.0, 1e-10));

    // Green-Lagrange strain should be zero (E = ½(RᵀR - I) = 0)
    double max_strain = gp.strain.cwiseAbs().maxCoeff();
    CHECK(max_strain < 1e-10);
}

TEST_CASE("TotalLagrangian rigid rotation gives zero strain in 3D") {
    // 30° rotation about z-axis applied to a tet
    const double theta = M_PI / 6.0;
    const double c = std::cos(theta), s = std::sin(theta);

    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    // Nodes: (0,0,0), (1,0,0), (0,1,0), (0,0,1)
    // R_z(θ) = [[c,-s,0],[s,c,0],[0,0,1]]
    Eigen::VectorXd u_e(12);
    u_e << 0.0, 0.0, 0.0,          // Node 1 (0,0,0) → (0,0,0)
           c-1.0, s, 0.0,          // Node 2 (1,0,0) → (c,s,0)
           -s, c-1.0, 0.0,         // Node 3 (0,1,0) → (-s,c,0)
           0.0, 0.0, 0.0;          // Node 4 (0,0,1) → (0,0,1)

    auto gp = fall_n::kin::TotalLagrangian::evaluate<3>(grad, 3, u_e);

    CHECK(approx(gp.detF, 1.0, 1e-10));

    double max_strain = gp.strain.cwiseAbs().maxCoeff();
    CHECK(max_strain < 1e-10);
}

TEST_CASE("Corotational rotation filter and assembly transforms") {
    const double theta = M_PI / 2.0;
    const double c = std::cos(theta), s = std::sin(theta);

    Eigen::Matrix<double, Eigen::Dynamic, 2> grad(3, 2);
    grad << -1.0, -1.0,
             1.0,  0.0,
             0.0,  1.0;

    Eigen::VectorXd u_e(6);
    u_e << 0.0, 0.0,
           c - 1.0, s,
          -s, c - 1.0;

    // A rigid rotation leaves no corotated strain and an orthogonal rotation.
    auto gp = fall_n::kin::detail::Corotational::evaluate<2>(grad, 2, u_e);
    CHECK(approx(gp.detF, 1.0, 1e-10));
    CHECK(gp.strain.cwiseAbs().maxCoeff() < 1e-10);
    CHECK((gp.rotation.matrix().transpose() *
               gp.rotation.matrix() -
           Eigen::Matrix2d::Identity()).norm() < 1e-10);

    // A local x stress maps to a global y stress under the 90° rotation.
    Eigen::Vector3d sigma_hat = Eigen::Vector3d::Zero();
    sigma_hat(0) = 1.0;
    const auto sigma_global =
        fall_n::kin::detail::Corotational::rotate_stress<2>(
            sigma_hat, gp.rotation);
    CHECK((approx(sigma_global(0), 0.0, 1e-10) &&
           approx(sigma_global(1), 1.0, 1e-10) &&
           approx(sigma_global(2), 0.0, 1e-10)));

    // The rotated tangent stays finite and symmetric.
    auto C_hat = Eigen::Matrix3d::Identity();
    const auto C_global =
        fall_n::kin::detail::Corotational::rotate_tangent<2>(
            C_hat, gp.rotation);
    CHECK((C_global.allFinite() &&
           (C_global - C_global.transpose()).norm() < 1e-10));
}

TEST_CASE("Corotational agrees with SmallStrain for small deformation in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    Eigen::VectorXd u_e(12);
    u_e << 0.0, 0.0, 0.0,
           1.0e-8, 0.0, 0.0,
           0.0, 2.0e-9, 0.0,
           0.0, 0.0, 3.0e-9;

    const auto gp_ss = fall_n::kin::SmallStrain::evaluate<3>(grad, 3, u_e);
    const auto gp_cr = fall_n::kin::detail::Corotational::evaluate<3>(grad, 3, u_e);
    const double max_diff =
        (gp_ss.strain - gp_cr.strain).cwiseAbs().maxCoeff();
    CHECK(max_diff < 1e-14);
}

TEST_CASE("Corotational strain is invariant under a superposed rotation in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;

    auto nodal_displacements_from_F = [](
        const Eigen::Matrix3d& F) {
        Eigen::VectorXd u_e(12);
        u_e.setZero();
        u_e.segment<3>(3) = F.col(0) - Eigen::Vector3d::UnitX();
        u_e.segment<3>(6) = F.col(1) - Eigen::Vector3d::UnitY();
        u_e.segment<3>(9) = F.col(2) - Eigen::Vector3d::UnitZ();
        return u_e;
    };

    const Eigen::Matrix3d U =
        (Eigen::Vector3d{1.08, 0.96, 1.03}).asDiagonal();
    const double theta = 0.73;
    const double c = std::cos(theta), s = std::sin(theta);
    Eigen::Matrix3d Q = Eigen::Matrix3d::Identity();
    Q(0, 0) = c;  Q(0, 1) = -s;
    Q(1, 0) = s;  Q(1, 1) = c;

    const auto gp_unrotated = fall_n::kin::detail::Corotational::evaluate<3>(
        grad, 3, nodal_displacements_from_F(U));
    const auto gp_superposed = fall_n::kin::detail::Corotational::evaluate<3>(
        grad, 3, nodal_displacements_from_F(Q * U));

    // The Biot strain of U survives the rotation, which is extracted as Q.
    const Eigen::Vector<double, 6> expected =
        (Eigen::Vector<double, 6>() << 0.08, -0.04, 0.03, 0.0, 0.0, 0.0)
            .finished();
    CHECK((gp_superposed.strain - expected).cwiseAbs().maxCoeff() < 1e-10);
    CHECK((gp_superposed.strain - gp_unrotated.strain)
              .cwiseAbs().maxCoeff() < 1e-10);
    CHECK((gp_superposed.rotation.matrix() - Q).norm() < 1e-10);
}

// With R held fixed the corotational virtual work gives f_I = ∫ R σ̂ ∂N_I/∂X dV: the forces of a
// rotated element are the forces of the unrotated element turned by R, node by node, and the
// tangent is blkdiag(R) B₀ᵀ D̂ B₀ blkdiag(Rᵀ). One integration point of the affine tetrahedron.
TEST_CASE("Corotational forces and tangent of a rotated element are the rotated ones in 3D") {
    Eigen::Matrix<double, Eigen::Dynamic, 3> grad(4, 3);
    grad << -1.0, -1.0, -1.0,
             1.0,  0.0,  0.0,
             0.0,  1.0,  0.0,
             0.0,  0.0,  1.0;
    const Eigen::Matrix3d U = (Eigen::Vector3d{1.02, 0.99, 1.01}).asDiagonal();
    const Eigen::Matrix3d Q =
        Eigen::AngleAxisd(1.1, Eigen::Vector3d(1.0, 2.0, 2.0).normalized()).toRotationMatrix();
    const Eigen::Matrix3d F = Q * U;
    Eigen::VectorXd u_e = Eigen::VectorXd::Zero(12);
    u_e.segment<3>(3) = F.col(0) - Eigen::Vector3d::UnitX();
    u_e.segment<3>(6) = F.col(1) - Eigen::Vector3d::UnitY();
    u_e.segment<3>(9) = F.col(2) - Eigen::Vector3d::UnitZ();

    using Corot = fall_n::kin::detail::Corotational;
    const auto gp = Corot::evaluate<3>(grad, 3, u_e);
    REQUIRE((gp.rotation.matrix() - Q).norm() < 1e-10);

    // isotropic elastic tangent in the corotated frame, engineering Voigt order
    const double E = 30.0, nu = 0.2;
    const double lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), mu = E / (2.0 * (1.0 + nu));
    Eigen::Matrix<double, 6, 6> D_hat = Eigen::Matrix<double, 6, 6>::Zero();
    D_hat.topLeftCorner<3, 3>().setConstant(lam);
    D_hat.topLeftCorner<3, 3>() += 2.0 * mu * Eigen::Matrix3d::Identity();
    D_hat.bottomRightCorner<3, 3>() = mu * Eigen::Matrix3d::Identity();
    const Eigen::Vector<double, 6> sigma_hat = D_hat * gp.strain;

    const Eigen::VectorXd f =
        gp.B.transpose() * fall_n::kin::assembly_stress_voigt<Corot, 3>(sigma_hat, gp);
    const Eigen::MatrixXd K =
        gp.B.transpose() * fall_n::kin::assembly_tangent_matrix<Corot, 3>(D_hat, gp) * gp.B;

    const auto B0 = fall_n::kin::SmallStrain::b_matrix<3>(grad, 3);
    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(12, 12);
    for (int I = 0; I < 4; ++I) T.block<3, 3>(3 * I, 3 * I) = Q;
    const Eigen::VectorXd f_expected = T * (B0.transpose() * sigma_hat);
    const Eigen::MatrixXd K_expected = T * (B0.transpose() * D_hat * B0) * T.transpose();

    CHECK((f - f_expected).norm() <= 1e-12 * f_expected.norm());
    CHECK((K - K_expected).norm() <= 1e-12 * K_expected.norm());
}

TEST_CASE("Corotational tangent action matches the rotated stress increment in 3D") {
    const double theta = 0.41;
    const double c = std::cos(theta), s = std::sin(theta);
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(0, 0) = c;  R(0, 1) = -s;
    R(1, 0) = s;  R(1, 1) = c;
    const fall_n::math::Tensor2<3> rotation{R};

    Eigen::Matrix<double, 6, 6> C_hat = Eigen::Matrix<double, 6, 6>::Zero();
    C_hat.diagonal() << 10.0, 11.0, 12.0, 4.0, 5.0, 6.0;
    C_hat(0, 1) = C_hat(1, 0) = 2.0;
    C_hat(0, 2) = C_hat(2, 0) = 1.5;
    C_hat(1, 2) = C_hat(2, 1) = 1.25;
    C_hat(3, 4) = C_hat(4, 3) = 0.20;
    C_hat(4, 5) = C_hat(5, 4) = 0.15;

    const auto C_global =
        fall_n::kin::detail::Corotational::rotate_tangent<3>(C_hat, rotation);

    Eigen::Vector<double, 6> delta_eps_global;
    delta_eps_global << 0.003, -0.002, 0.001, 0.004, -0.005, 0.002;

    const auto delta_eps_hat =
        fall_n::kin::detail::Corotational::corotate_strain<3>(
            delta_eps_global, rotation);
    const auto delta_sigma_hat = C_hat * delta_eps_hat;
    const auto delta_sigma_global =
        fall_n::kin::detail::Corotational::rotate_stress<3>(
            delta_sigma_hat, rotation);

    CHECK((C_global * delta_eps_global - delta_sigma_global)
              .cwiseAbs().maxCoeff() < 1e-12);
}
