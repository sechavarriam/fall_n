#ifndef FALL_N_CONTINUUM_CONSTITUTIVE_KINEMATICS_HH
#define FALL_N_CONTINUUM_CONSTITUTIVE_KINEMATICS_HH

// =============================================================================
//  ConstitutiveKinematics.hh — Continuum constitutive carrier
// =============================================================================
//
//  This header introduces a semantic bridge between:
//
//    1. element-level kinematics (B, F, detF, engineering Voigt strain), and
//    2. constitutive laws that may need richer finite-strain information than a
//       flat Strain<N> carrier can provide.
//
//  The goal is not to replace the existing Strain<N>/Stress<N> interface.  The
//  goal is to add a compile-time friendly continuum-only carrier so that
//  large-displacement / finite-strain constitutive models can consume:
//
//    • the active engineering strain vector used by the current formulation,
//    • the infinitesimal strain tensor (when meaningful),
//    • the Green-Lagrange strain tensor,
//    • the deformation gradient F and its determinant.
//
//  `Material<>` keeps the legacy `compute_response(Strain<N>)` path as the
//  fallback.  Continuum-specific models can additionally opt into
//  `compute_response(ConstitutiveKinematics<dim>)`.  The law-side pieces
//  (the concepts and make_kinematic_measure) live in
//  materials/DeformationLaw.hh, so this header does not depend on materials.
//
// =============================================================================

#include <cstddef>
#include <concepts>

#include <Eigen/Dense>

#include "KinematicPolicy.hh"
#include "ContinuumSemantics.hh"

namespace fall_n::kin {

template <std::size_t dim>
struct ConstitutiveKinematics {
    static constexpr std::size_t dimension = dim;
    static constexpr std::size_t num_components = fall_n::math::voigt_size<dim>();

    using VoigtVectorT = Eigen::Vector<double, static_cast<int>(num_components)>;

    StrainMeasureKind active_strain_measure{StrainMeasureKind::infinitesimal};
    StressMeasureKind conjugate_stress_measure{StressMeasureKind::cauchy};
    FormulationKind formulation_kind{FormulationKind::small_strain};
    KinematicDescriptionKind description_kind{KinematicDescriptionKind::linearized};
    ConfigurationKind assembly_configuration{ConfigurationKind::reference};
    ConfigurationKind strain_measure_configuration{ConfigurationKind::reference};
    ConfigurationKind stress_measure_configuration{ConfigurationKind::current};
    VolumeMeasureKind volume_measure{VolumeMeasureKind::reference};
    VirtualWorkCompatibilityKind virtual_work_compatibility{
        VirtualWorkCompatibilityKind::linearized_equivalent};
    FormulationMaturity formulation_maturity{FormulationMaturity::implemented};
    bool measure_pair_is_normatively_audited{true};
    FormulationAuditScope formulation_audit =
        canonical_formulation_audit_scope(FormulationKind::small_strain);

    VoigtVectorT engineering_strain = VoigtVectorT::Zero();
    fall_n::math::SymmetricTensor2<dim> infinitesimal_strain = fall_n::math::SymmetricTensor2<dim>::zero();
    fall_n::math::SymmetricTensor2<dim> green_lagrange_strain = fall_n::math::SymmetricTensor2<dim>::zero();
    fall_n::math::SymmetricTensor2<dim> almansi_strain = fall_n::math::SymmetricTensor2<dim>::zero();
    fall_n::math::Tensor2<dim> F = fall_n::math::Tensor2<dim>::identity();
    fall_n::math::Tensor2<dim> corotational_rotation = fall_n::math::Tensor2<dim>::identity();
    double detF{1.0};
    bool has_corotational_frame{false};

    [[nodiscard]] bool is_finite_strain() const noexcept {
        return active_strain_measure != StrainMeasureKind::infinitesimal;
    }

    [[nodiscard]] const VoigtVectorT& active_strain_voigt() const noexcept {
        return engineering_strain;
    }

    [[nodiscard]] fall_n::math::SymmetricTensor2<dim> active_strain_tensor() const noexcept {
        if (active_strain_measure == StrainMeasureKind::green_lagrange) {
            return green_lagrange_strain;
        }
        if (active_strain_measure == StrainMeasureKind::almansi) {
            return almansi_strain;
        }
        return infinitesimal_strain;
    }

    [[nodiscard]] ConjugateMeasureSemantics measure_semantics() const noexcept {
        return {
            active_strain_measure,
            conjugate_stress_measure,
            strain_measure_configuration,
            stress_measure_configuration
        };
    }

    [[nodiscard]] bool has_work_conjugate_measure_pair() const noexcept {
        return measure_semantics().is_work_conjugate();
    }

    [[nodiscard]] bool has_normatively_audited_work_conjugacy() const noexcept {
        return measure_pair_is_normatively_audited && has_work_conjugate_measure_pair();
    }

    [[nodiscard]] VirtualWorkSemantics virtual_work_semantics() const noexcept {
        return {
            formulation_kind,
            measure_semantics(),
            assembly_configuration,
            volume_measure,
            virtual_work_compatibility,
            measure_pair_is_normatively_audited
        };
    }

    [[nodiscard]] bool has_exact_virtual_work_semantics() const noexcept {
        return virtual_work_semantics().is_exact();
    }

    [[nodiscard]] bool has_normatively_acceptable_virtual_work_semantics() const noexcept {
        return virtual_work_semantics().is_normatively_acceptable();
    }

    [[nodiscard]] bool has_validated_continuum_3d_formulation_path() const noexcept {
        return formulation_audit.validated_for_continuum_3d;
    }

    [[nodiscard]] bool is_reference_finite_kinematics_path() const noexcept {
        return formulation_audit.is_reference_finite_kinematics_path();
    }

    [[nodiscard]] bool requires_finite_kinematics_scope_disclaimer() const noexcept {
        return formulation_audit.requires_finite_kinematics_scope_disclaimer();
    }
};

}  // namespace fall_n::kin

namespace fall_n::kin::detail {

template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline fall_n::math::SymmetricTensor2<dim> engineering_voigt_to_tensor(
    const Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>& engineering_voigt) noexcept
{
    fall_n::math::SymmetricTensor2<dim> tensor;
    tensor.set_voigt_engineering(engineering_voigt);
    return tensor;
}

}  // namespace fall_n::kin::detail

namespace fall_n::kin {

template <typename Policy, std::size_t dim>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline ConstitutiveKinematics<dim> make_constitutive_kinematics(
    const GPKinematics<dim>& gp)
{
    ConstitutiveKinematics<dim> kin;
    using Traits = KinematicFormulationTraits<Policy>;

    kin.formulation_kind = Traits::formulation_kind;
    kin.description_kind = Traits::description_kind;
    kin.assembly_configuration = Traits::assembly_configuration;
    kin.strain_measure_configuration = Traits::conjugate_pair.strain_configuration;
    kin.stress_measure_configuration = Traits::conjugate_pair.stress_configuration;
    kin.volume_measure = Traits::volume_measure;
    kin.virtual_work_compatibility = Traits::virtual_work_compatibility;
    kin.formulation_maturity = Traits::maturity;
    kin.measure_pair_is_normatively_audited = Traits::pair_is_normatively_audited;
    kin.formulation_audit = Traits::audit_scope;
    kin.active_strain_measure = Traits::conjugate_pair.strain_measure;
    kin.conjugate_stress_measure = Traits::conjugate_pair.stress_measure;
    kin.engineering_strain = gp.strain_voigt;
    kin.F = gp.F;
    kin.corotational_rotation = gp.corotational_rotation;
    kin.detF = gp.detF;

    // Linearized diagnostic strain  sym(F) − sym(I): a companion measure the
    // finite-strain branches (UL/TL) expose alongside the exact strains.
    // Defined once here and shared by both branches.  Marked [[maybe_unused]]
    // on purpose: the SmallStrain and Corotational instantiations of this
    // template never reference it, and the build treats unused-variable
    // warnings as errors (-Werror), so an unattributed local would break those
    // instantiations.  The literal  sym(F) − sym(I)  form is kept deliberately
    // (not strain::infinitesimal, which subtracts I inside the symmetrization)
    // so the floating-point sequence is byte-for-byte unchanged.
    [[maybe_unused]] auto diagnostic_infinitesimal_strain = [&gp] {
        return fall_n::math::SymmetricTensor2<dim>{
            gp.F.symmetric_part() - fall_n::math::Tensor2<dim>::identity().symmetric_part()
        };
    };

    if constexpr (std::same_as<Policy, SmallStrain>) {
        kin.infinitesimal_strain = detail::engineering_voigt_to_tensor<dim>(gp.strain_voigt);
        kin.green_lagrange_strain = kin.infinitesimal_strain;
        kin.almansi_strain = kin.infinitesimal_strain;
    }
    else if constexpr (std::same_as<Policy, UpdatedLagrangian>) {
        kin.green_lagrange_strain = fall_n::math::green_lagrange(gp.F);
        kin.almansi_strain = fall_n::math::almansi(gp.F);
        kin.engineering_strain = kin.almansi_strain.voigt_engineering();
        kin.infinitesimal_strain = diagnostic_infinitesimal_strain();
    }
    else if constexpr (std::same_as<Policy, TotalLagrangian>) {
        kin.green_lagrange_strain = fall_n::math::green_lagrange(gp.F);
        kin.almansi_strain = fall_n::math::almansi(gp.F);
        kin.infinitesimal_strain = diagnostic_infinitesimal_strain();
    }
    else if constexpr (std::same_as<Policy, Corotational>) {
        kin.has_corotational_frame = true;
        kin.infinitesimal_strain = detail::engineering_voigt_to_tensor<dim>(gp.strain_voigt);
        kin.green_lagrange_strain = fall_n::math::green_lagrange(gp.F);
        kin.almansi_strain = fall_n::math::almansi(gp.F);
    }
    else {
        // Future continuum policies should at least keep all diagnostic strain
        // measures populated until they get a dedicated constitutive branch.
        kin.infinitesimal_strain = detail::engineering_voigt_to_tensor<dim>(gp.strain_voigt);
        kin.green_lagrange_strain = fall_n::math::green_lagrange(gp.F);
        kin.almansi_strain = fall_n::math::almansi(gp.F);
    }

    return kin;
}

}  // namespace fall_n::kin

#endif // FALL_N_CONTINUUM_CONSTITUTIVE_KINEMATICS_HH
