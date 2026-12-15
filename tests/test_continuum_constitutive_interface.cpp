// Tests the continuum constitutive interface: constitutive kinematics per formulation,
// direct continuum and spatial overloads of hyperelastic relations and erased materials,
// formulation and analysis-route audit traits, and configuration point semantics.

#include <cmath>
#include <cstddef>

#include "doctest.h"

#include "src/analysis/AnalysisRouteAudit.hh"
#include "src/continuum/Continuum.hh"
#include "src/continuum/HyperelasticRelation.hh"
#include "src/elements/BeamKinematicPolicy.hh"
#include "src/elements/MITCShellPolicy.hh"
#include "src/elements/ShellKinematicPolicy.hh"
#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/Material.hh"

using namespace continuum;

namespace {

constexpr bool approx(double a, double b, double tol = 1e-10) {
    return std::abs(a - b) <= tol;
}

template <typename VecA, typename VecB>
double max_abs_diff(const VecA& a, const VecB& b) {
    return (a - b).cwiseAbs().maxCoeff();
}

template <typename MatA, typename MatB>
double max_abs_diff_m(const MatA& a, const MatB& b) {
    return (a - b).cwiseAbs().maxCoeff();
}

} // namespace

TEST_CASE("constitutive kinematics for small strain") {
    fall_n::kin::GPKinematics<3> gp;
    gp.strain_voigt << 0.01, -0.02, 0.03, 0.04, -0.06, 0.02;
    gp.F = fall_n::math::Tensor2<3>::identity();
    gp.detF = 1.0;

    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::SmallStrain>(gp);

    CHECK(kin.active_strain_measure == fall_n::kin::StrainMeasureKind::infinitesimal);
    CHECK(kin.conjugate_stress_measure == fall_n::kin::StressMeasureKind::cauchy);
    CHECK(kin.formulation_kind == fall_n::kin::FormulationKind::small_strain);
    CHECK(kin.description_kind == fall_n::kin::KinematicDescriptionKind::linearized);
    CHECK(kin.assembly_configuration == fall_n::kin::ConfigurationKind::reference);
    CHECK(kin.measure_pair_is_normatively_audited);
    CHECK(kin.has_normatively_audited_work_conjugacy());
    CHECK(kin.virtual_work_compatibility == fall_n::kin::VirtualWorkCompatibilityKind::linearized_equivalent);
    CHECK(kin.has_normatively_acceptable_virtual_work_semantics());
    CHECK(kin.requires_finite_kinematics_scope_disclaimer());
    CHECK(!kin.is_reference_finite_kinematics_path());
    CHECK(max_abs_diff(kin.active_strain_voigt(), gp.strain_voigt) < 1e-14);
    CHECK(max_abs_diff(kin.infinitesimal_strain.voigt_engineering(), gp.strain_voigt) < 1e-14);
    CHECK(max_abs_diff(kin.green_lagrange_strain.voigt_engineering(), gp.strain_voigt) < 1e-14);
}

TEST_CASE("constitutive kinematics for total Lagrangian") {
    fall_n::math::Tensor2<3> F;
    F(0,0)=1.10; F(0,1)=0.02; F(0,2)=-0.01;
    F(1,0)=0.01; F(1,1)=0.97; F(1,2)=0.03;
    F(2,0)=-0.02; F(2,1)=0.01; F(2,2)=1.04;

    fall_n::kin::GPKinematics<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain_voigt = fall_n::math::green_lagrange(F).voigt_engineering();

    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::TotalLagrangian>(gp);
    auto E = fall_n::math::green_lagrange(F);

    CHECK(kin.active_strain_measure == fall_n::kin::StrainMeasureKind::green_lagrange);
    CHECK(kin.conjugate_stress_measure == fall_n::kin::StressMeasureKind::second_piola_kirchhoff);
    CHECK(kin.formulation_kind == fall_n::kin::FormulationKind::total_lagrangian);
    CHECK(kin.description_kind == fall_n::kin::KinematicDescriptionKind::material);
    CHECK((kin.strain_measure_configuration == fall_n::kin::ConfigurationKind::reference &&
        kin.stress_measure_configuration == fall_n::kin::ConfigurationKind::reference));
    CHECK(kin.has_normatively_audited_work_conjugacy());
    CHECK(kin.has_exact_virtual_work_semantics());
    CHECK(kin.is_reference_finite_kinematics_path());
    CHECK(kin.has_validated_continuum_3d_formulation_path());
    CHECK(max_abs_diff(kin.green_lagrange_strain.voigt_engineering(), E.voigt_engineering()) < 1e-14);
    CHECK(max_abs_diff(kin.active_strain_voigt(), E.voigt_engineering()) < 1e-14);
    CHECK(approx(kin.detF, F.determinant(), 1e-14));
}

TEST_CASE("constitutive kinematics for updated Lagrangian") {
    fall_n::math::Tensor2<3> F;
    F(0,0)=1.07; F(0,1)=0.04; F(0,2)=-0.01;
    F(1,0)=0.02; F(1,1)=0.96; F(1,2)=0.03;
    F(2,0)=-0.01; F(2,1)=0.01; F(2,2)=1.02;

    fall_n::kin::GPKinematics<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain_voigt = fall_n::math::almansi(F).voigt_engineering();

    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::UpdatedLagrangian>(gp);
    auto e = fall_n::math::almansi(F);
    auto E = fall_n::math::green_lagrange(F);

    CHECK(kin.active_strain_measure == fall_n::kin::StrainMeasureKind::almansi);
    CHECK(kin.conjugate_stress_measure == fall_n::kin::StressMeasureKind::cauchy);
    CHECK(kin.formulation_kind == fall_n::kin::FormulationKind::updated_lagrangian);
    CHECK(kin.description_kind == fall_n::kin::KinematicDescriptionKind::spatial);
    CHECK((kin.strain_measure_configuration == fall_n::kin::ConfigurationKind::current &&
        kin.stress_measure_configuration == fall_n::kin::ConfigurationKind::current));
    CHECK((kin.formulation_maturity == fall_n::kin::FormulationMaturity::partial &&
        kin.has_normatively_audited_work_conjugacy()));
    CHECK(kin.has_exact_virtual_work_semantics());
    CHECK(kin.requires_finite_kinematics_scope_disclaimer());
    CHECK(!kin.is_reference_finite_kinematics_path());
    CHECK(max_abs_diff(kin.almansi_strain.voigt_engineering(), e.voigt_engineering()) < 1e-14);
    CHECK(max_abs_diff(kin.active_strain_voigt(), e.voigt_engineering()) < 1e-14);
    CHECK(max_abs_diff(kin.green_lagrange_strain.voigt_engineering(), E.voigt_engineering()) < 1e-14);
}

TEST_CASE("hyperelastic relations through the direct continuum interface") {
    static_assert(ContinuumKinematicsAwareConstitutiveRelation<SVKRelation<3>>);
    static_assert(ContinuumKinematicsAwareConstitutiveRelation<NeoHookeanRelation<3>>);

    auto svk_model = SaintVenantKirchhoff<3>::from_E_nu(21000.0, 0.25);
    auto nh_model  = CompressibleNeoHookean<3>::from_E_nu(21000.0, 0.25);

    SVKRelation<3> svk{svk_model};
    NeoHookeanRelation<3> nh{nh_model};

    fall_n::math::Tensor2<3> F;
    F(0,0)=1.08; F(0,1)=0.03; F(0,2)=-0.01;
    F(1,0)=0.02; F(1,1)=0.98; F(1,2)=0.015;
    F(2,0)=-0.01; F(2,1)=0.00; F(2,2)=1.05;

    fall_n::kin::GPKinematics<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain_voigt = fall_n::math::green_lagrange(F).voigt_engineering();
    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::TotalLagrangian>(gp);

    Strain<6> voigt_strain;
    voigt_strain.set_strain(kin.active_strain_voigt());

    auto svk_voigt = svk.compute_response(voigt_strain);
    auto svk_kin = svk.compute_response(kin);
    auto nh_voigt = nh.compute_response(voigt_strain);
    auto nh_kin = nh.compute_response(kin);

    auto C_svk_voigt = svk.tangent(voigt_strain);
    auto C_svk_kin = svk.tangent(kin);
    auto C_nh_voigt = nh.tangent(voigt_strain);
    auto C_nh_kin = nh.tangent(kin);

    // the kinematics overload matches the Voigt strain overload
    CHECK(max_abs_diff(svk_voigt.components(), svk_kin.components()) < 1e-12);
    CHECK(max_abs_diff(nh_voigt.components(), nh_kin.components()) < 1e-10);
    CHECK(max_abs_diff_m(C_svk_voigt, C_svk_kin) < 1e-12);
    CHECK(max_abs_diff_m(C_nh_voigt, C_nh_kin) < 1e-10);
}

TEST_CASE("hyperelastic relations through the direct spatial interface") {
    auto svk_model = SaintVenantKirchhoff<3>::from_E_nu(21000.0, 0.25);
    auto nh_model  = CompressibleNeoHookean<3>::from_E_nu(21000.0, 0.25);

    SVKRelation<3> svk{svk_model};
    NeoHookeanRelation<3> nh{nh_model};

    fall_n::math::Tensor2<3> F;
    F(0,0)=1.06; F(0,1)=0.02; F(0,2)=-0.01;
    F(1,0)=0.01; F(1,1)=0.99; F(1,2)=0.025;
    F(2,0)=-0.02; F(2,1)=0.00; F(2,2)=1.03;

    fall_n::kin::GPKinematics<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain_voigt = fall_n::math::almansi(F).voigt_engineering();
    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::UpdatedLagrangian>(gp);
    auto E = fall_n::math::green_lagrange(F);

    auto S_svk = svk_model.second_piola_kirchhoff(E);
    auto sigma_svk = fall_n::math::cauchy_stress(S_svk, F);
    auto c_svk = fall_n::math::spatial_tangent(svk_model.material_tangent(E), F);

    auto S_nh = nh_model.second_piola_kirchhoff(E);
    auto sigma_nh = fall_n::math::cauchy_stress(S_nh, F);
    auto c_nh = fall_n::math::spatial_tangent(nh_model.material_tangent(E), F);

    auto svk_spatial = svk.compute_response(kin);
    auto nh_spatial = nh.compute_response(kin);

    auto C_svk_spatial = svk.tangent(kin);
    auto C_nh_spatial = nh.tangent(kin);

    CHECK(max_abs_diff(svk_spatial.components(), sigma_svk.voigt()) < 1e-12);
    CHECK(max_abs_diff(nh_spatial.components(), sigma_nh.voigt()) < 1e-10);
    CHECK(max_abs_diff_m(C_svk_spatial, c_svk.matrix()) < 1e-12);
    CHECK(max_abs_diff_m(C_nh_spatial, c_nh.matrix()) < 1e-10);
}

TEST_CASE("erased material continuum overload") {
    auto svk_model = SaintVenantKirchhoff<3>::from_E_nu(21000.0, 0.25);
    MaterialInstance<SVKRelation<3>> site{svk_model};
    Material<ThreeDimensionalMaterial> mat{site, ElasticUpdate{}};

    fall_n::math::Tensor2<3> F;
    F(0,0)=1.03; F(0,1)=0.01; F(0,2)=0.00;
    F(1,0)=0.00; F(1,1)=0.99; F(1,2)=0.02;
    F(2,0)=0.00; F(2,1)=0.00; F(2,2)=1.01;

    fall_n::kin::GPKinematics<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain_voigt = fall_n::math::green_lagrange(F).voigt_engineering();
    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::TotalLagrangian>(gp);

    Strain<6> voigt_strain;
    voigt_strain.set_strain(kin.active_strain_voigt());

    auto s_mat = mat.compute_response(kin);
    auto s_voigt = mat.compute_response(voigt_strain);

    // the kinematics overload matches the Voigt strain overload
    CHECK(max_abs_diff(s_mat.components(), s_voigt.components()) < 1e-12);
    CHECK(max_abs_diff_m(mat.tangent(kin), mat.tangent(voigt_strain)) < 1e-12);
}

TEST_CASE("erased material spatial overload") {
    auto nh_model = CompressibleNeoHookean<3>::from_E_nu(21000.0, 0.25);
    MaterialInstance<NeoHookeanRelation<3>> site{nh_model};
    Material<ThreeDimensionalMaterial> mat{site, ElasticUpdate{}};

    fall_n::math::Tensor2<3> F;
    F(0,0)=1.05; F(0,1)=0.02; F(0,2)=0.00;
    F(1,0)=0.01; F(1,1)=0.97; F(1,2)=0.03;
    F(2,0)=0.00; F(2,1)=0.00; F(2,2)=1.02;

    fall_n::kin::GPKinematics<3> gp;
    gp.F = F;
    gp.detF = F.determinant();
    gp.strain_voigt = fall_n::math::almansi(F).voigt_engineering();
    auto kin = fall_n::kin::make_constitutive_kinematics<fall_n::kin::UpdatedLagrangian>(gp);
    auto E = fall_n::math::green_lagrange(F);

    auto sigma_ref = fall_n::math::cauchy_stress(nh_model.second_piola_kirchhoff(E), F);
    auto c_ref = fall_n::math::spatial_tangent(nh_model.material_tangent(E), F);
    auto sigma_mat = mat.compute_response(kin);

    CHECK(max_abs_diff(sigma_mat.components(), sigma_ref.voigt()) < 1e-10);
    CHECK(max_abs_diff_m(mat.tangent(kin), c_ref.matrix()) < 1e-10);
}

TEST_CASE("kinematic formulation trait audit") {
    CHECK(fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::maturity == fall_n::kin::FormulationMaturity::implemented);
    CHECK(fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::maturity == fall_n::kin::FormulationMaturity::implemented);
    CHECK(fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::maturity == fall_n::kin::FormulationMaturity::partial);
    CHECK(fall_n::kin::KinematicFormulationTraits<fall_n::kin::Corotational>::maturity == fall_n::kin::FormulationMaturity::partial);
    CHECK((fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::conjugate_pair.is_work_conjugate() &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::conjugate_pair.is_work_conjugate() &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::conjugate_pair.is_work_conjugate()));
    CHECK((fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::virtual_work_compatibility ==
            fall_n::kin::VirtualWorkCompatibilityKind::linearized_equivalent &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::virtual_work_compatibility ==
            fall_n::kin::VirtualWorkCompatibilityKind::exact &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::virtual_work_compatibility ==
            fall_n::kin::VirtualWorkCompatibilityKind::exact &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::Corotational>::virtual_work_compatibility ==
            fall_n::kin::VirtualWorkCompatibilityKind::unaudited_placeholder));
    CHECK((fall_n::kin::canonical_virtual_work_semantics(fall_n::kin::FormulationKind::total_lagrangian).is_exact() &&
        fall_n::kin::canonical_virtual_work_semantics(fall_n::kin::FormulationKind::updated_lagrangian).is_exact() &&
        fall_n::kin::canonical_virtual_work_semantics(fall_n::kin::FormulationKind::small_strain).is_normatively_acceptable() &&
        !fall_n::kin::canonical_virtual_work_semantics(fall_n::kin::FormulationKind::corotational).is_normatively_acceptable()));
    CHECK((!fall_n::kin::KinematicFormulationTraits<fall_n::kin::SmallStrain>::audit_scope.supports_finite_kinematics &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::audit_scope.is_reference_finite_kinematics_path() &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::audit_scope.requires_finite_kinematics_scope_disclaimer() &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::Corotational>::audit_scope.has_runtime_path() &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::Corotational>::audit_scope.requires_finite_kinematics_scope_disclaimer()));
    CHECK((fall_n::kin::canonical_formulation_audit_scope(fall_n::kin::FormulationKind::total_lagrangian).is_reference_finite_kinematics_path() &&
        fall_n::kin::canonical_formulation_audit_scope(fall_n::kin::FormulationKind::updated_lagrangian).has_validation_evidence() &&
        fall_n::kin::canonical_formulation_audit_scope(fall_n::kin::FormulationKind::small_strain).requires_finite_kinematics_scope_disclaimer() &&
        !fall_n::kin::canonical_formulation_audit_scope(fall_n::kin::FormulationKind::corotational).supports_finite_kinematics_normatively()));
    CHECK((fall_n::kin::KinematicFormulationTraits<fall_n::kin::TotalLagrangian>::family_audit_scope.is_reference_geometric_nonlinearity_path() &&
        fall_n::kin::KinematicFormulationTraits<fall_n::kin::UpdatedLagrangian>::family_audit_scope.requires_geometric_nonlinearity_scope_disclaimer() &&
        fall_n::kin::canonical_family_formulation_audit_scope(fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::FormulationKind::corotational)
            .is_reference_geometric_nonlinearity_path() &&
        fall_n::kin::canonical_family_formulation_audit_scope(fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::FormulationKind::corotational)
            .requires_geometric_nonlinearity_scope_disclaimer()));
    CHECK((fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::TotalLagrangian> &&
        fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::UpdatedLagrangian> &&
        !fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::continuum_solid_3d, fall_n::kin::Corotational> &&
        fall_n::kin::FamilyReferenceGeometricNonlinearityKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::beam::Corotational> &&
        fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::shell_2d, fall_n::kin::shell::Corotational> &&
        !fall_n::kin::FamilyNormativelySupportedKinematicPolicy<fall_n::kin::ElementFamilyKind::beam_1d, fall_n::kin::TotalLagrangian>));
    CHECK((fall_n::kin::canonical_family_formulation_audit_table().size() == 12 &&
        fall_n::kin::count_normatively_supported_family_formulations(fall_n::kin::ElementFamilyKind::continuum_solid_3d) == 3 &&
        fall_n::kin::count_normatively_supported_family_formulations(fall_n::kin::ElementFamilyKind::beam_1d) == 2 &&
        fall_n::kin::count_normatively_supported_family_formulations(fall_n::kin::ElementFamilyKind::shell_2d) == 2 &&
        fall_n::kin::find_family_linear_reference_path(fall_n::kin::ElementFamilyKind::continuum_solid_3d).has_value() &&
        fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::continuum_solid_3d).has_value() &&
        fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::continuum_solid_3d)
            ->formulation_kind == fall_n::kin::FormulationKind::total_lagrangian &&
        fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::beam_1d).has_value() &&
        fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::beam_1d)
            ->formulation_kind == fall_n::kin::FormulationKind::corotational &&
        !fall_n::kin::find_family_geometric_nonlinearity_reference_path(fall_n::kin::ElementFamilyKind::shell_2d).has_value()));
    CHECK((canonical_analysis_route_audit_scope(fall_n::AnalysisRouteKind::linear_static)
            .is_reference_route() &&
        canonical_analysis_route_audit_scope(fall_n::AnalysisRouteKind::nonlinear_incremental_newton)
            .supports_trial_state_control &&
        canonical_analysis_route_audit_scope(fall_n::AnalysisRouteKind::implicit_second_order_dynamics)
            .supports_checkpoint_restart &&
        canonical_analysis_route_audit_scope(fall_n::AnalysisRouteKind::arc_length_continuation)
            .requires_scope_disclaimer()));
    CHECK((canonical_family_formulation_analysis_route_audit_scope(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::total_lagrangian,
            fall_n::AnalysisRouteKind::nonlinear_incremental_newton)
            .is_reference_route_for_scope() &&
        canonical_family_formulation_analysis_route_audit_scope(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::updated_lagrangian,
            fall_n::AnalysisRouteKind::nonlinear_incremental_newton)
            .supports_normatively() &&
        canonical_family_formulation_analysis_route_audit_scope(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::total_lagrangian,
            fall_n::AnalysisRouteKind::implicit_second_order_dynamics)
            .requires_scope_disclaimer() &&
        canonical_family_formulation_analysis_route_audit_scope(
            fall_n::kin::ElementFamilyKind::beam_1d,
            fall_n::kin::FormulationKind::corotational,
            fall_n::AnalysisRouteKind::nonlinear_incremental_newton)
            .has_runtime_path &&
        !canonical_family_formulation_analysis_route_audit_scope(
             fall_n::kin::ElementFamilyKind::beam_1d,
             fall_n::kin::FormulationKind::corotational,
             fall_n::AnalysisRouteKind::nonlinear_incremental_newton)
             .supports_normatively() &&
        fall_n::canonical_family_formulation_analysis_route_table().size() == 48 &&
        fall_n::count_normatively_supported_analysis_routes(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::small_strain) == 3 &&
        fall_n::count_runtime_declared_analysis_routes(
            fall_n::kin::ElementFamilyKind::continuum_solid_3d,
            fall_n::kin::FormulationKind::updated_lagrangian) == 3));
}

TEST_CASE("configuration points and motion semantics") {
    fall_n::kin::BodyPoint<3> body_point{0.10, 0.20, 0.30};
    fall_n::kin::ReferencePoint<3> reference_point{1.0, 2.0, 3.0};
    fall_n::kin::CurrentPoint<3> current_point{1.08, 1.97, 3.04};

    fall_n::math::Tensor2<3> F;
    F(0,0)=1.08; F(0,1)=0.01; F(0,2)=0.00;
    F(1,0)=0.00; F(1,1)=0.97; F(1,2)=0.02;
    F(2,0)=0.00; F(2,1)=0.00; F(2,2)=1.04;

    fall_n::kin::CurrentPlacement<3> placement{body_point, current_point, F};

    fall_n::kin::MotionSnapshot<3> snapshot;
    snapshot.time = 1.25;
    snapshot.body_point = body_point;
    snapshot.reference_point = reference_point;
    snapshot.current_point = current_point;
    snapshot.deformation_gradient = F;
    snapshot.jacobian = F.determinant();

    CHECK(fall_n::kin::BodyPoint<3>::configuration_kind == fall_n::kin::ConfigurationKind::material_body);
    CHECK(fall_n::kin::ReferencePoint<3>::configuration_kind == fall_n::kin::ConfigurationKind::reference);
    CHECK(fall_n::kin::CurrentPoint<3>::configuration_kind == fall_n::kin::ConfigurationKind::current);
    CHECK(fall_n::kin::CurrentPlacement<3>::to_configuration == fall_n::kin::ConfigurationKind::current);
    CHECK(approx(placement.jacobian, F.determinant(), 1e-14));
    CHECK(placement.is_orientation_preserving(1e-14));
    CHECK(snapshot.is_locally_invertible(1e-14));
    CHECK(approx(snapshot.time, 1.25, 1e-14));
}
