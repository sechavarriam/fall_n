#pragma once

/// \file
/// The carrier a finite-strain constitutive law reads at one integration point of a continuum
/// element: kin::Measures holds the active strain measure and its work-conjugate stress measure,
/// the strain tensors ε, E and e, F, R and det F, and kin::make_measures fills it from a
/// kin::Evaluation for each kinematic formulation. The laws that read it, and the conversion to a
/// law's strain object, are in materials/DeformationLaw.hh. Implements the strain measures and
/// work-conjugate pairs of [BonetWood2008] for the formulations of [Belytschko2014_NonlinearFEM].

#include <cstddef>
#include <concepts>

#include <Eigen/Dense>

#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/kin/Corotational.hh>
#include <fall_n/kin/StrainMeasure.hh>

namespace fall_n::kin {

/// Kinematic state of one integration point, as a finite-strain constitutive law reads it.
///
/// A law that takes a Measures reads the strain named by strain_measure, through strain_tensor()
/// or active_strain_voigt(), and returns the stress named by stress_measure: the second
/// Piola–Kirchhoff stress S for the pair (E, S), the Cauchy stress σ for the pairs (e, σ) and
/// (ε, σ) [BonetWood2008]. F and det F let a law work in another measure and convert its result.
/// A hyperelastic law, for instance, evaluates S(E) and returns σ = (det F)⁻¹ F S Fᵀ when σ is
/// requested. A law without a Measures overload receives active_strain_voigt() through
/// continuum::make_kinematic_measure.
///
/// The tensors infinitesimal, green_lagrange and almansi are filled under every formulation, and
/// each holds the strain its name says only where the formulation computes that strain:
/// make_measures lists what each one holds per formulation. A default-constructed Measures
/// describes an undeformed small-strain point: the pair (ε, σ), zero strains, F = R = I and
/// det F = 1.
///
/// The fields from kind to formulation_audit, and the queries that read them, describe the
/// formulation rather than the deformation. make_measures copies them from
/// KinematicFormulationTraits.
///
/// \tparam dim  spatial dimension, 1 ≤ dim ≤ 3 (math::voigt_size requires math::Embeddable)
template <std::size_t dim>
struct Measures {
    /// Spatial dimension dim.
    static constexpr std::size_t dimension = dim;
    /// Number of Voigt components of a symmetric tensor, voigt_size<dim>() = 1, 3 or 6.
    static constexpr std::size_t num_components = fall_n::math::voigt_size<dim>();

    /// Eigen column vector of num_components entries, the type of strain.
    using voigt_type = Eigen::Vector<double, static_cast<int>(num_components)>;

    /// Strain measure of the formulation, the one strain and strain_tensor() hold: ε, E or e.
    StrainMeasure strain_measure{StrainMeasure::infinitesimal};
    /// Stress measure the law must return, the work conjugate of strain_measure: σ or S.
    StressMeasure stress_measure{StressMeasure::cauchy};
    /// Formulation that filled the carrier.
    FormulationKind kind{FormulationKind::small_strain};
    /// Kinematic description of the formulation: linearized, material, spatial or corotated.
    KinematicDescriptionKind description_kind{KinematicDescriptionKind::linearized};
    /// Configuration over which the element integrates the internal virtual work.
    ConfigurationKind assembly_configuration{ConfigurationKind::reference};
    /// Configuration on which strain_measure is defined.
    ConfigurationKind strain_measure_configuration{ConfigurationKind::reference};
    /// Configuration on which stress_measure is defined.
    ConfigurationKind stress_measure_configuration{ConfigurationKind::current};
    /// Volume element of the internal virtual work: dV of Ω₀, dv of Ω or of the corotated frame.
    VolumeMeasureKind volume_measure{VolumeMeasureKind::reference};
    /// How the formulation's virtual work relates to the exact one: exact, linearized, unverified.
    VirtualWorkCompatibilityKind virtual_work_compatibility{
        VirtualWorkCompatibilityKind::linearized_equivalent};
    /// Implementation status the library declares for the formulation.
    FormulationMaturity formulation_maturity{FormulationMaturity::implemented};
    /// True when the library declares the pair (strain_measure, stress_measure) verified for the
    /// formulation. False under the corotational formulation.
    bool measure_pair_is_normatively_audited{true};
    /// Declared scope, status and evidence of the formulation (FormulationAuditScope).
    FormulationAuditScope formulation_audit =
        canonical_formulation_audit_scope(FormulationKind::small_strain);

    /// Active strain measure in engineering Voigt form, shear γ_ij = 2ε_ij [-].
    ///
    /// For dim = 3 the order is {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂}. It is the vector a law without
    /// a Measures overload receives: ε under SmallStrain, E under TotalLagrangian, e under
    /// UpdatedLagrangian and the corotated strain ê under the corotational formulation.
    voigt_type strain = voigt_type::Zero();
    /// Small strain [-], tensor shear. Holds ε under SmallStrain, the corotated strain
    /// ê = sym(RᵀF) − I under the corotational formulation, and the diagnostic sym(F) − I under
    /// TotalLagrangian and UpdatedLagrangian (see make_measures).
    fall_n::math::SymmetricTensor2<dim> infinitesimal = fall_n::math::SymmetricTensor2<dim>::zero();
    /// Green–Lagrange strain E = ½(FᵀF − I) [-], tensor shear. Holds ε under SmallStrain.
    fall_n::math::SymmetricTensor2<dim> green_lagrange = fall_n::math::SymmetricTensor2<dim>::zero();
    /// Almansi strain e = ½(I − b⁻¹), b = FFᵀ [-], tensor shear. Holds ε under SmallStrain.
    fall_n::math::SymmetricTensor2<dim> almansi = fall_n::math::SymmetricTensor2<dim>::zero();
    /// Deformation gradient F = I + ∂u/∂X [-]. I under SmallStrain, which does not form F.
    fall_n::math::Tensor2<dim> F = fall_n::math::Tensor2<dim>::identity();
    /// Rotation R of the polar decomposition F = RU under the corotational formulation [-].
    /// I under the other formulations.
    fall_n::math::Tensor2<dim> rotation = fall_n::math::Tensor2<dim>::identity();
    /// det F = dv/dV, the ratio of current to reference volume [-]. 1 under SmallStrain.
    double detF{1.0};
    /// True under the corotational formulation: strain, infinitesimal and the stress the law
    /// returns refer to the frame rotated by rotation, while F, green_lagrange and almansi stay in
    /// the global frame.
    bool is_corotated{false};

    /// Whether the active strain measure is a finite-strain measure, E or e.
    ///
    /// \return  true under TotalLagrangian and UpdatedLagrangian; false under SmallStrain and
    ///          under the corotational formulation, whose corotated strain carries the label ε
    [[nodiscard]] bool is_finite_strain() const noexcept {
        return strain_measure != StrainMeasure::infinitesimal;
    }

    /// Active strain measure in engineering Voigt form, a reference to strain [-].
    [[nodiscard]] const voigt_type& active_strain_voigt() const noexcept {
        return strain;
    }

    /// Active strain measure as a tensor with tensor shear [-].
    ///
    /// \return  green_lagrange when strain_measure is E, almansi when it is e, and infinitesimal
    ///          otherwise (ε under SmallStrain, ê under the corotational formulation)
    [[nodiscard]] fall_n::math::SymmetricTensor2<dim> strain_tensor() const noexcept {
        if (strain_measure == StrainMeasure::green_lagrange) {
            return green_lagrange;
        }
        if (strain_measure == StrainMeasure::almansi) {
            return almansi;
        }
        return infinitesimal;
    }

    /// The pair (strain_measure, stress_measure) with the configurations of both measures.
    [[nodiscard]] ConjugateMeasureSemantics measure_semantics() const noexcept {
        return {
            strain_measure,
            stress_measure,
            strain_measure_configuration,
            stress_measure_configuration
        };
    }

    /// Whether (strain_measure, stress_measure) is one of the pairs (ε, σ), (E, S) or (e, σ).
    ///
    /// The configurations are not compared (see are_work_conjugate).
    [[nodiscard]] bool has_work_conjugate_measure_pair() const noexcept {
        return measure_semantics().is_work_conjugate();
    }

    /// Whether the pair is work-conjugate and declared verified for the formulation.
    [[nodiscard]] bool has_normatively_audited_work_conjugacy() const noexcept {
        return measure_pair_is_normatively_audited && has_work_conjugate_measure_pair();
    }

    /// Virtual-work statement of the formulation, assembled from the fields of this carrier.
    [[nodiscard]] VirtualWorkSemantics virtual_work_semantics() const noexcept {
        return {
            kind,
            measure_semantics(),
            assembly_configuration,
            volume_measure,
            virtual_work_compatibility,
            measure_pair_is_normatively_audited
        };
    }

    /// Whether the formulation integrates the exact virtual work of a conjugate pair (TL and UL).
    [[nodiscard]] bool has_exact_virtual_work_semantics() const noexcept {
        return virtual_work_semantics().is_exact();
    }

    /// Whether the virtual-work statement is declared verified: true except under the
    /// corotational formulation.
    [[nodiscard]] bool has_normatively_acceptable_virtual_work_semantics() const noexcept {
        return virtual_work_semantics().is_normatively_acceptable();
    }

    /// Whether the formulation is declared validated for the 3D continuum element.
    [[nodiscard]] bool has_validated_continuum_3d_formulation_path() const noexcept {
        return formulation_audit.validated_for_continuum_3d;
    }

    /// Whether the formulation is the reference finite-kinematics path, true for TotalLagrangian.
    [[nodiscard]] bool is_reference_finite_kinematics_path() const noexcept {
        return formulation_audit.is_reference_finite_kinematics_path();
    }

    /// Whether results of the formulation need a statement of its finite-kinematics limits:
    /// true under every formulation except TotalLagrangian.
    [[nodiscard]] bool requires_finite_kinematics_scope_disclaimer() const noexcept {
        return formulation_audit.requires_finite_kinematics_scope_disclaimer();
    }
};

}  // namespace fall_n::kin

namespace fall_n::kin::detail {

/// Symmetric strain tensor from an engineering Voigt vector, halving the shear entries.
///
/// For dim = 3 the input {ε₁₁, ε₂₂, ε₃₃, γ₂₃, γ₁₃, γ₁₂} gives ε_ij = γ_ij/2 off the diagonal.
///
/// \tparam dim                spatial dimension, 1 ≤ dim ≤ 3 (models math::Embeddable)
/// \param engineering_voigt   strain with engineering shear γ_ij = 2ε_ij [-]
/// \return                    the strain tensor with tensor shear [-]
template <std::size_t dim>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline fall_n::math::SymmetricTensor2<dim> strain_tensor(
    const Eigen::Vector<double, static_cast<int>(fall_n::math::voigt_size<dim>())>& engineering_voigt) noexcept
{
    fall_n::math::SymmetricTensor2<dim> tensor;
    tensor.set_voigt_engineering(engineering_voigt);
    return tensor;
}

}  // namespace fall_n::kin::detail

namespace fall_n::kin {

/// Fills a Measures from the kinematics of one integration point under the formulation Policy.
///
/// strain_measure, stress_measure and the descriptive fields (kind, description_kind, the three
/// configurations, volume_measure, virtual_work_compatibility, formulation_maturity,
/// measure_pair_is_normatively_audited, formulation_audit) are copied from
/// KinematicFormulationTraits<Policy>. strain, F, rotation and detF are copied from gp. The
/// strain tensors depend on the formulation [BonetWood2008]:
///
///  - SmallStrain, pair (ε, σ): infinitesimal is ε, built from gp.strain = B u_e, and
///    green_lagrange and almansi hold ε as well. This policy leaves F = I, so E(F) and e(F) would
///    vanish. Holding ε in them lets a law written on E, such as a hyperelastic law, evaluate its
///    geometrically linear form S(ε), which with F = I is also σ.
///  - TotalLagrangian, pair (E, S): green_lagrange is E = ½(FᵀF − I) and almansi is
///    e = ½(I − b⁻¹), both from F. infinitesimal is the diagnostic sym(F) − I, the part of E
///    linear in ∂u/∂X = F − I, which is not invariant under a rigid rotation. strain stays
///    gp.strain, which TotalLagrangian::evaluate sets to E.
///  - UpdatedLagrangian, pair (e, σ): the same three tensors as TotalLagrangian, and strain is
///    recomputed as the engineering Voigt form of e, whatever gp.strain holds.
///  - detail::Corotational, pair (ε, σ) in the corotated frame: is_corotated is true, infinitesimal
///    is the corotated strain ê = sym(RᵀF) − I built from gp.strain, rotation is R, and
///    green_lagrange and almansi are E and e from F in the global frame.
///  - Any other policy with a traits specialization: infinitesimal from gp.strain, and E and e
///    from F.
///
/// Deviation from [Holzapfel2000]: with R the polar rotation, ê = sym(RᵀF) − I is the Biot
/// strain U − I, whose work conjugate is the symmetric part of RᵀP. The corotational formulation
/// pairs ê with the rotated Cauchy stress RᵀσR, which equals it only to first order in the strain.
///
/// \tparam Policy  kinematic formulation with a KinematicFormulationTraits specialization:
///                 SmallStrain, TotalLagrangian, UpdatedLagrangian or detail::Corotational
/// \tparam dim     spatial dimension, 1 ≤ dim ≤ 3 (models math::Embeddable)
/// \param gp       kinematics of the point, as Policy::evaluate returns them
/// \return         the filled carrier, which holds copies and does not refer to gp
/// \pre  gp comes from Policy::evaluate, so gp.strain is the strain of Policy and
///       gp.detF = det gp.F (not checked)
/// \pre  det gp.F ≠ 0 under every policy except SmallStrain, because e = ½(I − b⁻¹) inverts
///       b = FFᵀ (not checked)
template <typename Policy, std::size_t dim>
    requires fall_n::math::Embeddable<dim>
[[nodiscard]] inline Measures<dim> make_measures(
    const Evaluation<dim>& gp)
{
    Measures<dim> kin;
    using Traits = KinematicFormulationTraits<Policy>;

    kin.kind = Traits::kind;
    kin.description_kind = Traits::description_kind;
    kin.assembly_configuration = Traits::assembly_configuration;
    kin.strain_measure_configuration = Traits::conjugate_pair.strain_configuration;
    kin.stress_measure_configuration = Traits::conjugate_pair.stress_configuration;
    kin.volume_measure = Traits::volume_measure;
    kin.virtual_work_compatibility = Traits::virtual_work_compatibility;
    kin.formulation_maturity = Traits::maturity;
    kin.measure_pair_is_normatively_audited = Traits::pair_is_normatively_audited;
    kin.formulation_audit = Traits::audit_scope;
    kin.strain_measure = Traits::conjugate_pair.strain_measure;
    kin.stress_measure = Traits::conjugate_pair.stress_measure;
    kin.strain = gp.strain;
    kin.F = gp.F;
    kin.rotation = gp.rotation;
    kin.detF = gp.detF;

    // Diagnostic small strain sym(F) − I of the TotalLagrangian and UpdatedLagrangian branches.
    // It equals math::infinitesimal(F) = sym(F − I). [[maybe_unused]] because the SmallStrain
    // and corotational instantiations never call it, and an unused local would fail a build
    // that treats warnings as errors.
    [[maybe_unused]] auto diagnostic_infinitesimal_strain = [&gp] {
        return fall_n::math::SymmetricTensor2<dim>{
            gp.F.symmetric_part() - fall_n::math::Tensor2<dim>::identity().symmetric_part()
        };
    };

    if constexpr (std::same_as<Policy, SmallStrain>) {
        kin.infinitesimal = detail::strain_tensor<dim>(gp.strain);
        kin.green_lagrange = kin.infinitesimal;
        kin.almansi = kin.infinitesimal;
    }
    else if constexpr (std::same_as<Policy, UpdatedLagrangian>) {
        kin.green_lagrange = fall_n::math::green_lagrange(gp.F);
        kin.almansi = fall_n::math::almansi(gp.F);
        kin.strain = kin.almansi.voigt_engineering();
        kin.infinitesimal = diagnostic_infinitesimal_strain();
    }
    else if constexpr (std::same_as<Policy, TotalLagrangian>) {
        kin.green_lagrange = fall_n::math::green_lagrange(gp.F);
        kin.almansi = fall_n::math::almansi(gp.F);
        kin.infinitesimal = diagnostic_infinitesimal_strain();
    }
    else if constexpr (std::same_as<Policy, detail::Corotational>) {
        kin.is_corotated = true;
        kin.infinitesimal = detail::strain_tensor<dim>(gp.strain);
        kin.green_lagrange = fall_n::math::green_lagrange(gp.F);
        kin.almansi = fall_n::math::almansi(gp.F);
    }
    else {
        // A policy without a branch of its own: the strain of the policy goes to
        // infinitesimal, and E and e are formed from F so that every tensor is filled.
        kin.infinitesimal = detail::strain_tensor<dim>(gp.strain);
        kin.green_lagrange = fall_n::math::green_lagrange(gp.F);
        kin.almansi = fall_n::math::almansi(gp.F);
    }

    return kin;
}

}  // namespace fall_n::kin
