#ifndef FN_KO_BATHE_CONCRETE_3D_HH
#define FN_KO_BATHE_CONCRETE_3D_HH

/// \file
/// Ko–Bathe plastic-fracturing concrete law in 3D [Ko-Bathe2026_NewConcreteMaterialModel]: the
/// plane-stress algorithm in the Voigt space (σ_xx, σ_yy, σ_zz, τ_yz, τ_xz, τ_xy) with up to three
/// smeared cracks, the Lode angle in the crack envelope, solution modes with a no-flow update and a
/// crack regularization for the local models of FE² sites. Provides mat::KoBathe3D, its switches
/// mat::KoBathe3DOptions, the crack policy mat::KoBathe3DCrackStabilization with mat::Softening,
/// the tangent selector mat::Tangent and KoBatheState3D.

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <string_view>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include "KoBatheConcrete.hh"   // KoBatheParameters and the plastic multipliers
#include "../../MaterialBranch.hh"   // KoBathe3DSolutionMode
#include "../../InternalFieldSnapshot.hh"

// A build that defines KOBATHE_MULTI_CRACK, KOBATHE_CRACK_ANGLE_DEG or KOBATHE_ANCHOR_FT stops
// with an error that names the KoBathe3DOptions field setting the same switch. The library reads
// no environment variable: a driver that takes the switches KOBATHE_ANCHOR_CAP_RATIO,
// KOBATHE_CLOSURE_STIFF_FRAC or KOBATHE_VISCOUS_RATCHET_BETA from the environment reads them
// itself (src/validation/KoBathe3DEnvironmentOptions.hh) and passes KoBathe3DOptions.
#if defined(KOBATHE_MULTI_CRACK)
#error "KOBATHE_MULTI_CRACK was removed: set KoBathe3DOptions::multi_crack_angle"
#endif
#if defined(KOBATHE_CRACK_ANGLE_DEG)
#error "KOBATHE_CRACK_ANGLE_DEG was removed: set KoBathe3DOptions::crack_angle_threshold_deg"
#endif
#if defined(KOBATHE_ANCHOR_FT)
#error "KOBATHE_ANCHOR_FT was removed: set KoBathe3DOptions::anchor_ft"
#endif

namespace fall_n::mat {

/// Switches of the 3D Ko–Bathe law, passed to the constructor.
///
/// The defaults select the reference response: cracks 2 and 3 orthogonal to the first, the
/// formation anchor clamped at f_t, full normal stiffness on crack closure and a rate-independent
/// ratchet. The struct is an aggregate, so a caller sets only what it changes, for example
/// `KoBathe3D law{params, stabilization, {.closure_stiffness_fraction = 0.6}}`.
struct KoBathe3DOptions {
    /// Whether cracks 2 and 3 follow the major principal stress direction. Experimental.
    ///
    /// false forces crack 2 orthogonal to crack 1 and crack 3 orthogonal to both, so a rotating
    /// principal direction can lock spurious tension across the fixed cracks
    /// [RotsBlaauwendraad1989_CrackModels]. true gives fixed multi-directional cracking with a
    /// threshold angle (de Borst and Nauta): a further crack takes the major principal stress
    /// direction when that direction is at least crack_angle_threshold_deg away from every
    /// existing crack normal.
    bool multi_crack_angle{false};

    /// Threshold angle between the principal direction and every existing crack normal [deg].
    /// Read only when multi_crack_angle is set.
    double crack_angle_threshold_deg{30.0};

    /// Whether the formation anchor stress of a crack is clamped to [0, anchor_cap_ratio·f_t].
    /// false keeps max(σ_n, 0), the normal stress at formation, which a finite step may push
    /// above f_t; it serves comparisons with the unclamped anchor.
    bool anchor_ft{true};

    /// Upper bound of the anchor clamp in units of f_t [-]; read only when anchor_ft is set.
    /// 1 caps the anchor at f_t; large values let the octahedral overshoot through and stiffen
    /// the envelope.
    double anchor_cap_ratio{1.0};

    /// φ_c, fraction of the elastic normal stiffness recovered across a closed crack [-].
    /// Experimental. Values below 1 damp the stiffness jump at load reversal and leave the closed
    /// crack softer in compression. The opening branch does not change.
    double closure_stiffness_fraction{1.0};

    /// β, relaxation factor of the crack-opening ratchet (see KoBathe3D::update_cracks) [-].
    /// The constructor clamps it to [0, 1]; 1 is the rate-independent ratchet.
    double viscous_ratchet_beta{1.0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const KoBathe3DOptions&) const = default;
};

/// cos 30°, the cosine of the default crack angle threshold [-].
///
/// The literal 0x1.bb67ae8584cabp-1 = 0.8660254037844387 is the correctly rounded cosine of the
/// double nearest to 30·π/180, the value a compiler folds for std::cos at compile time. The
/// literal keeps the default threshold independent of the run-time math library.
inline constexpr double default_crack_cos = 0x1.bb67ae8584cabp-1;

/// Cosine of a crack angle threshold.
///
/// \param deg Threshold angle [deg].
/// \return default_crack_cos for 30°, std::cos(deg·π/180) for any other angle [-].
[[nodiscard]] inline double crack_angle_cos(double deg) noexcept
{
    if (deg == 30.0) {
        return default_crack_cos;
    }
    return std::cos(deg * 3.14159265358979323846 / 180.0);
}

/// Normal softening law of an open crack in the 3D law.
enum class Softening {
    /// Damage secant, linear envelope over the crack band with secant unloading.
    ///
    /// [Ko-Bathe2026_NewConcreteMaterialModel, App. A] [BazantOh1983_CrackBandConcrete]. The
    /// ratcheted maximum crack strain ê drives a linear envelope from f_t at ε_TP to zero at
    /// ε_TU, a crack band that holds G_f over l_b. The normal stiffness is the secant to the
    /// origin of that envelope, so unloading and reloading follow the same secant and the
    /// ratchet carries the dissipation. The secant stress never falls below the residual
    /// η_N·f_t, and a continuity bridge starts the envelope at the anchored formation stress.
    /// When the band would be empty (ε_TU ≤ ε_TP, l_b too large for G_f at f_t), the law takes
    /// f_t = min(f_t, √(2G_f·E₀/l_b)), ε_TP = f_t/E₀ and ε_TU = 2G_f/(f_t·l_b), with E₀ the
    /// normal stiffness of the crack frame. A lowered f_t gives ε_TU = ε_TP and
    /// ½·f_t·ε_TU = G_f/l_b (a vertical drop that still dissipates G_f) instead of disabling the
    /// softening [BazantOh1983_CrackBandConcrete]. A crack forms at σ₁ = f_t at the latest.
    damage_secant,
    /// Constant slope. Inside the band the normal stiffness is C_TS = f_t/(ε_TU − ε_TP) applied
    /// as a secant, and outside it η_N·E₀. σ_nn grows with the opening across an open crack, the
    /// tension chord never sheds and unloading shows no hysteresis. Kept to reproduce results
    /// computed with this law; cracks form only at commit.
    constant_slope
};

/// Crack regularization of the 3D law: retention factors, closure ramp, softening law and cap of
/// the damage rate.
///
/// [Ko-Bathe2026_NewConcreteMaterialModel] gives the retention factors η_N = 10⁻⁴ and η_S = 0.1
/// with an abrupt open/closed switch (preset paper()). The default preset stabilized_default()
/// retains η_N = 0.20 and η_S = 0.50 and ramps the closure smoothly, which keeps the Newton
/// iterations of the strongly coupled continuum local models of FE² sites robust. A driver
/// selects the preset without touching the constitutive algorithm.
///
/// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the default preset retains more
/// stiffness across open cracks and replaces the closure switch by the ramp of smooth_closure.
struct KoBathe3DCrackStabilization {
    /// η_N, retention of the open-crack normal response [-]. damage_secant: residual stress
    /// η_N·f_t. constant_slope: normal stiffness η_N·E₀ outside the band.
    double eta_N{0.20};
    /// η_S, fraction of the shear stiffness kept across a fully open crack [-].
    double eta_S{0.50};
    /// δ_c, crack strain that sets the width of the closure ramp [-]. Read when smooth_closure
    /// is set and δ_c > 10⁻¹².
    double closure_strain{1.0e-5};
    /// Whether the open fraction is α = ½(1 + tanh(e_nn/δ_c)); otherwise α = 1 for e_nn ≥ 0 and
    /// α = 0 below.
    bool smooth_closure{true};
    /// Normal softening law of an open crack.
    Softening softening{
        Softening::damage_secant};
    /// Largest growth of the ratcheted crack strain ê within one step from the committed state
    /// [-]; a negative value disables the cap.
    ///
    /// A delay-damage regularization that does not depend on the time step. When the softening
    /// envelope would descend further within one step, the excess stays as a Perzyna-type
    /// overstress above the inviscid envelope [SimoHughes1998_ComputationalInelasticity], which
    /// keeps the tangent positive definite through localization and lets fine meshes pass the
    /// snap-through. The response tends to the rate-independent one as the step is refined.
    double damage_rate_cap{-1.0};

    /// Default preset: η_N = 0.20, η_S = 0.50, smooth closure with δ_c = 10⁻⁵, damage-secant
    /// softening and no rate cap.
    [[nodiscard]] static constexpr KoBathe3DCrackStabilization
    stabilized_default() noexcept
    {
        return {};
    }

    /// Preset of [Ko-Bathe2026_NewConcreteMaterialModel]: η_N = 10⁻⁴, η_S = 0.1, abrupt
    /// open/closed switch, damage-secant softening and no rate cap.
    [[nodiscard]] static constexpr KoBathe3DCrackStabilization
    paper() noexcept
    {
        return {
            KoBatheParameters::eta_N,
            KoBatheParameters::eta_S,
            0.0,
            false,
            Softening::damage_secant};
    }

    /// Default retention and closure with the constant-slope softening law.
    [[nodiscard]] static constexpr KoBathe3DCrackStabilization
    constant_slope() noexcept
    {
        return {
            0.20,
            0.50,
            1.0e-5,
            true,
            Softening::constant_slope};
    }
};

}  // namespace fall_n::mat

/// History variables of the 3D Ko–Bathe law, mat::KoBathe3D.
///
/// Strains are in Voigt order (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) with engineering shears.
/// Besides the history, the state keeps the stress of the evaluation that produced it and the
/// diagnostics of its update. The type is declared in the global namespace.
struct KoBatheState3D {

    /// Meaning of (sigma_o_peak, tau_o_peak) for the field export: octahedral peaks.
    static constexpr fall_n::mat::PeakMeasure fracture_history_measure =
        fall_n::mat::PeakMeasure::octahedral_peak;
    /// σ_o,peak, most compressive octahedral normal stress reached, ≤ 0 [F/L²] in MPa.
    double sigma_o_peak{0.0};
    /// τ_o,peak, largest octahedral shear stress reached, ≥ 0 [F/L²] in MPa.
    double tau_o_peak{0.0};

    /// ε^p, plastic strain in Voigt order [-].
    Eigen::Matrix<double, 6, 1> eps_plastic = Eigen::Matrix<double, 6, 1>::Zero();

    /// ê_p1, hydrostatic effective plastic strain [-].
    double ep1{0.0};
    /// ê_p2, uniaxial effective plastic strain [-].
    double ep2{0.0};
    /// ê_p3, biaxial effective plastic strain [-].
    double ep3{0.0};

    /// Number of smeared cracks at the point, 0 to 3 [-].
    int num_cracks{0};
    /// Unit normal of each crack in the global frame; entry i belongs to crack i [-].
    std::array<Eigen::Vector3d, 3> crack_normals{
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};

    /// e_nn = n·ε^e·n, elastic normal strain across each crack, positive when open [-].
    std::array<double, 3> crack_strain{0.0, 0.0, 0.0};
    /// ê, ratcheted maximum of e_nn that drives the damage-secant envelope [-]. The viscous
    /// ratchet and the damage rate cap may hold it below the largest e_nn reached.
    std::array<double, 3> crack_strain_max{0.0, 0.0, 0.0};
    /// Whether e_nn < 0 for each crack at the evaluation that produced the state.
    std::array<bool, 3>   crack_closed{false, false, false};

    /// σ_anchor, normal stress on the crack plane when the crack formed, clamped as
    /// KoBathe3DOptions::anchor_ft states [F/L²]; 0 means no anchor and the nominal envelope.
    ///
    /// The octahedral criterion fires above f_t (about 1.32·f_t in uniaxial tension). An
    /// envelope that starts at f_t would then unload about 30 % of the transmitted stress in one
    /// iteration, a material discontinuity that no step bisection crosses. With the anchor the
    /// envelope starts from the intact state through the continuity bridge.
    std::array<double, 3> anchor_stress{0.0, 0.0, 0.0};
    /// Normal elastic strain on the crack plane when the crack formed, ≥ 0 [-]; the envelope uses
    /// e_form = max(anchor_strain, ε_TP).
    std::array<double, 3> anchor_strain{0.0, 0.0, 0.0};

    /// Total strain of the evaluation that produced the state, Voigt order [-].
    Eigen::Matrix<double, 6, 1> eps_committed =
        Eigen::Matrix<double, 6, 1>::Zero();
    /// Stress of that evaluation [F/L²] in MPa; the no-flow update adds its increments to it.
    Eigen::Matrix<double, 6, 1> sigma_committed =
        Eigen::Matrix<double, 6, 1>::Zero();

    /// Solution mode of that evaluation.
    fall_n::mat::KoBathe3DSolutionMode last_branch{
        fall_n::mat::KoBathe3DSolutionMode::predictor};
    /// σ_o of the trial secant stress that selected the mode [F/L²] in MPa.
    double last_sigma_o{0.0};
    /// τ_o of the trial secant stress that selected the mode [F/L²] in MPa.
    double last_tau_o{0.0};
    /// ‖ε^p − ε^p_start‖ of the no-flow update, the plastic strain it absorbed [-]; 0 in flow.
    double last_update_norm{0.0};
    /// ‖D·ε^e − σ‖/‖σ‖ of the strain recovery of the no-flow update [-]; 0 in flow.
    double last_residual{0.0};
    /// Iterations of the no-flow crack-state loop [-]; 0 in flow.
    int last_num_iter{0};
    /// Crack-state switches during those iterations [-].
    int last_num_switches{0};
    /// Whether the no-flow crack state settled within the iteration cap; true in flow.
    bool last_stabilized{true};

    /// Plastic strain ε^p, as the field export reads it.
    ///
    /// \return Reference to eps_plastic [-].
    [[nodiscard]] const Eigen::Matrix<double, 6, 1>& eps_p() const noexcept {
        return eps_plastic;
    }
    /// Norm of the effective plastic strains, √(ê_p1² + ê_p2² + ê_p3²).
    ///
    /// \return The norm [-].
    [[nodiscard]] double eps_bar_p() const noexcept {
        return std::sqrt(ep1 * ep1 + ep2 * ep2 + ep3 * ep3);
    }
};

namespace fall_n::mat {

/// Writes the fields of a 3D Ko–Bathe state into a field snapshot.
///
/// Exports the plastic strain and its effective norm, the smeared cracks, the octahedral fracture
/// history and the diagnostics of the update that produced the state (solution mode, trial
/// invariants and the no-flow measures).
///
/// \param s   State to export.
/// \param out Snapshot that receives the fields.
inline void fields(const KoBatheState3D& s, FieldSnapshot& out)
{
    set_plastic_strain(out, s.eps_p());
    out.eps_bar_p = s.eps_bar_p();
    set_cracks(out, s);
    set_fracture_history(out, s.sigma_o_peak, s.tau_o_peak, s.fracture_history_measure);
    out.solution_mode = s.last_branch;
    out.trial_sigma_o = s.last_sigma_o;
    out.trial_tau_o = s.last_tau_o;
    out.no_flow_coupling_update_norm = s.last_update_norm;
    out.no_flow_recovery_residual = s.last_residual;
    out.no_flow_stabilization_iterations = s.last_num_iter;
    out.no_flow_crack_state_switches = s.last_num_switches;
    out.no_flow_stabilized = s.last_stabilized;
}
static_assert(FieldSource<KoBatheState3D>);

/// Material tangent that KoBathe3D::tangent returns.
enum class Tangent {
    /// Tangent of the evaluation itself: the cracked matrix of K_c, G_c in compressive flow and
    /// the no-flow matrix in tension and unloading.
    secant,
    /// One-sided differences of the stress at steps h, symmetrized; seven evaluations.
    forward_fd,
    /// Central differences at h and h/2, symmetrized; each column takes the h/2 estimate when
    /// valid, else the h estimate, else zero.
    central_fd,
    /// Central differences that keep the column of the evaluation's own tangent unless both
    /// estimates are valid and agree with each other and with that column within the
    /// validation tolerance.
    central_fallback
};

/// Ko–Bathe plastic-fracturing concrete law in three dimensions.
///
/// The law of [Ko-Bathe2026_NewConcreteMaterialModel] with the fracturing moduli, the
/// confinement stress, the failure curves and the tension band of KoBathePlaneStress and the
/// coefficients of KoBatheParameters. Each evaluation selects a solution mode from the trial
/// octahedral state. Compressive flow (σ_o < 0 with τ_o
/// above its committed peak) runs the plastic return of plastic_correction_3d. Tension and
/// compressive unloading run no_flow_update, which integrates the stress from the committed
/// stress and moves the mismatch with the total relation σ = D·ε^e into the plastic strain.
/// Up to three smeared cracks reduce the stiffness in their own frames (cracked_tangent_3d)
/// under the policy of KoBathe3DCrackStabilization. Strains and stresses are Voigt vectors with
/// engineering shears, stresses in MPa. Models mat::DrivenLaw and mat::InjectableLaw.
///
/// Deviation from [Ko-Bathe2026_NewConcreteMaterialModel]: the default crack policy
/// (KoBathe3DCrackStabilization::stabilized_default) retains more stiffness across open cracks
/// and ramps the closure; the damage-secant law starts each envelope at the anchored formation
/// stress and forms a crack at σ₁ = f_t at the latest.
class KoBathe3D {

public:
    using space_type    = ThreeDimensionalConstitutiveSpace;  ///< 3D constitutive space.
    using strain_type         = Strain<6>;                    ///< Strain (ε_xx, …, γ_xy) [-].
    using stress_type         = Stress<6>;                    ///< Stress (σ_xx, …, τ_xy) [F/L²].
    using tangent_type           = Eigen::Matrix<double, 6, 6>;  ///< D = ∂σ/∂ε [F/L²].
    using state_type = KoBatheState3D;                        ///< History variables.

    static constexpr std::size_t num_components   = 6;  ///< Voigt components [-].
    static constexpr std::size_t dim = 3;               ///< Spatial dimension [-].

private:
    using Vec6 = Eigen::Matrix<double, 6, 1>;  ///< Voigt vector.
    using Mat6 = Eigen::Matrix<double, 6, 6>;  ///< Voigt matrix.
    using Vec3 = Eigen::Vector3d;              ///< Vector of the physical space.
    using Mat3 = Eigen::Matrix3d;              ///< Tensor or rotation of the physical space.

    /// Coefficients fitted from f'c.
    KoBatheParameters params_;
    /// Crack regularization policy.
    KoBathe3DCrackStabilization crack_stabilization_{};
    /// Switches, with viscous_ratchet_beta clamped to [0, 1].
    KoBathe3DOptions options_{};
    /// Cosine of options_.crack_angle_threshold_deg [-].
    double crack_angle_threshold_cos_{default_crack_cos};
    /// State that commit(strain) advances; the overloads with an explicit state ignore it.
    KoBatheState3D state_{};
    /// Tangent that tangent() returns.
    Tangent material_tangent_mode_{
        Tangent::secant};
    /// Relative finite-difference step, h = rel·max(|ε_j|, 10⁻⁵) [-].
    double numerical_tangent_rel_step_{1.0e-4};
    /// Smallest finite-difference step [-].
    double numerical_tangent_abs_step_{1.0e-8};
    /// Relative agreement required between central-difference columns and, with fallback,
    /// between the estimate and the evaluation's tangent [-].
    double numerical_tangent_validation_tol_{0.35};
    /// Cap of the iterations of the no-flow crack-state loop [-].
    int no_flow_stabilization_max_iterations_{6};

    /// Diagnostics of the last evaluation, the fields of the same meaning in KoBatheState3D.
    struct LastEvaluationDiagnostics {
        /// Solution mode (KoBatheState3D::last_branch).
        KoBathe3DSolutionMode solution_mode{
            KoBathe3DSolutionMode::predictor};
        double trial_sigma_o{0.0};                  ///< σ_o of the trial secant stress [F/L²].
        double trial_tau_o{0.0};                    ///< τ_o of the trial secant stress [F/L²].
        double no_flow_coupling_update_norm{0.0};   ///< Plastic strain absorbed by no-flow [-].
        double no_flow_recovery_residual{0.0};      ///< Relative strain-recovery residual [-].
        int no_flow_stabilization_iterations{0};    ///< Iterations of the crack-state loop [-].
        int no_flow_crack_state_switches{0};        ///< Crack-state switches in that loop [-].
        bool no_flow_stabilized{true};              ///< Whether the crack state settled.
    };
    /// Diagnostics written by every evaluation, including trial and finite-difference
    /// evaluations, so after tangent() in a finite-difference mode they describe the last
    /// perturbed evaluation. Written from const members, so one law object is not safe to
    /// evaluate from several threads.
    mutable LastEvaluationDiagnostics last_evaluation_diagnostics_{};

    /// Absolute tolerance 10⁻¹² of the activation tests and the zero guards (MPa or [-]).
    static constexpr double atol = 1.0e-12;
    static constexpr double sqrt2 = 1.4142135623730951;  ///< √2.
    static constexpr double sqrt3 = 1.7320508075688772;  ///< √3.

    /// Options with viscous_ratchet_beta clamped to [0, 1], whatever the caller passes.
    ///
    /// \param options Options as given.
    /// \return The options to store.
    [[nodiscard]] static KoBathe3DOptions normalized_options_(
        KoBathe3DOptions options) noexcept
    {
        options.viscous_ratchet_beta =
            std::clamp(options.viscous_ratchet_beta, 0.0, 1.0);
        return options;
    }

    /// Octahedral invariants and Lode angle of a stress.
    struct OctahedralStress {
        double sigma_o;     ///< σ_o = tr σ/3 [F/L²].
        double tau_o;       ///< τ_o = √(2J₂/3) [F/L²].
        double cos3theta;   ///< cos 3θ of the Lode angle θ, in [−1, 1] [-].
    };

    /// Octahedral invariants and Lode angle of a 3D stress [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// With the deviatoric principal stresses s_i: σ_o = tr σ/3, J₂ = ½(s₁² + s₂² + s₃²),
    /// τ_o = √(2J₂/3), J₃ = s₁s₂s₃ and cos 3θ = (3√3/2)·J₃/J₂^(3/2), clamped to [−1, 1].
    /// θ = 0 on the tensile meridian (uniaxial tension); cos 3θ = 0 when J₂ ≤ atol².
    ///
    /// \param stress Voigt stress [F/L²].
    /// \return σ_o, τ_o [F/L²] and cos 3θ [-].
    [[nodiscard]] static OctahedralStress octahedral_3d(const Vec6& stress) {
        // Build symmetric stress tensor
        Mat3 S;
        S(0,0) = stress[0]; S(0,1) = stress[5]; S(0,2) = stress[4];
        S(1,0) = stress[5]; S(1,1) = stress[1]; S(1,2) = stress[3];
        S(2,0) = stress[4]; S(2,1) = stress[3]; S(2,2) = stress[2];

        // Principal stresses (sorted ascending by Eigen)
        Eigen::SelfAdjointEigenSolver<Mat3> solver(S, Eigen::EigenvaluesOnly);
        Vec3 p = solver.eigenvalues();  // p[0] ≤ p[1] ≤ p[2]

        // σ_o = (σ₁ + σ₂ + σ₃) / 3
        const double sigma_o = (p[0] + p[1] + p[2]) / 3.0;

        // Deviatoric principal stresses
        const double s1 = p[0] - sigma_o;
        const double s2 = p[1] - sigma_o;
        const double s3 = p[2] - sigma_o;

        // J₂ = (s₁² + s₂² + s₃²) / 2
        const double J2 = 0.5 * (s1*s1 + s2*s2 + s3*s3);

        // τ_o = √(2J₂/3), the octahedral shear stress that the fitted constants of G_s, σ_id
        // and the crack envelope assume.
        const double tau_o = std::sqrt(std::max(2.0 * J2 / 3.0, 0.0));

        // Lode angle: cos(3θ) = (3√3/2) · J₃ / J₂^(3/2)
        const double J3 = s1 * s2 * s3;
        double cos3theta = 0.0;
        if (J2 > atol * atol) {
            cos3theta = 1.5 * sqrt3 * J3 / std::pow(J2, 1.5);
            cos3theta = std::clamp(cos3theta, -1.0, 1.0);
        }

        return {sigma_o, tau_o, cos3theta};
    }

    /// Principal strains and directions of a strain.
    struct Principal {
        double eps1;     ///< ε₁, largest principal strain (most tensile) [-].
        double eps2;     ///< ε₂, middle principal strain [-].
        double eps3;     ///< ε₃, smallest principal strain (most compressive) [-].
        Mat3   V;        ///< Unit principal directions as rows, in the order of ε₁, ε₂, ε₃ [-].
    };

    /// Principal strains of a Voigt strain, sorted ε₁ ≥ ε₂ ≥ ε₃, and their directions.
    ///
    /// The rows of V are the principal directions, so V maps global components to principal
    /// ones and ε = Vᵀ·diag(ε₁, ε₂, ε₃)·V.
    ///
    /// \param strain Voigt strain with engineering shears [-].
    /// \return ε₁, ε₂, ε₃ [-] and V.
    [[nodiscard]] static Principal principal_strains_3d(const Vec6& strain) {
        // Build strain tensor (divide engineering shear by 2)
        Mat3 E;
        E(0,0) = strain[0];              E(0,1) = strain[5] / 2.0;  E(0,2) = strain[4] / 2.0;
        E(1,0) = strain[5] / 2.0;        E(1,1) = strain[1];        E(1,2) = strain[3] / 2.0;
        E(2,0) = strain[4] / 2.0;        E(2,1) = strain[3] / 2.0;  E(2,2) = strain[2];

        Eigen::SelfAdjointEigenSolver<Mat3> solver(E);
        // Eigenvalues sorted ascending: [0] ≤ [1] ≤ [2]
        Vec3 vals = solver.eigenvalues();
        Mat3 vecs = solver.eigenvectors();

        // Return sorted: eps1 ≥ eps2 ≥ eps3 (reverse Eigen's ascending order)
        // V rows = eigenvectors (principal directions), used as rotation global→principal
        Mat3 V;
        V.row(0) = vecs.col(2).transpose();  // eigenvector for eps1 (largest)
        V.row(1) = vecs.col(1).transpose();  // eigenvector for eps2 (middle)
        V.row(2) = vecs.col(0).transpose();  // eigenvector for eps3 (smallest)
        return {vals[2], vals[1], vals[0], V};
    }

    /// Elastic compression coordinates of the three surfaces.
    struct Coords {
        double ee1;   ///< (D₁ + D₂ + D₃)/√3, hydrostatic coordinate [-].
        double ee2;   ///< D₃ − D₁, deviatoric (uniaxial) coordinate [-].
        double ee3;   ///< (D₁ + D₂ + D₃)/2, biaxial coordinate [-].
    };

    /// Compression coordinates of three principal elastic strains ε₁ ≥ ε₂ ≥ ε₃
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// With the compressive magnitudes D_i = max(−ε_i, 0), so that D₃ ≥ D₂ ≥ D₁ ≥ 0:
    /// ee1 = I_D/√3, ee2 = D₃ − D₁ and ee3 = I_D/2, with I_D = D₁ + D₂ + D₃. These are the
    /// expressions of the plane-stress law with the third principal strain added to the sums
    /// and ee2 taken between the extreme magnitudes.
    ///
    /// \param eps1 ε₁ [-].
    /// \param eps2 ε₂ ≤ ε₁ [-].
    /// \param eps3 ε₃ ≤ ε₂ [-].
    /// \return ee1, ee2, ee3 [-].
    [[nodiscard]] static Coords compression_coords_3d(
        double eps1, double eps2, double eps3)
    {
        // Compressive magnitudes (positive in compression)
        // eps1 ≥ eps2 ≥ eps3, so D3 ≥ D2 ≥ D1
        const double D1 = std::max(-eps1, 0.0);
        const double D2 = std::max(-eps2, 0.0);
        const double D3 = std::max(-eps3, 0.0);

        const double I_D = D1 + D2 + D3;

        const double ee1 = I_D / sqrt3;
        const double ee2 = D3 - D1;    // max−min directly (matches 2D D₂−D₁)
        const double ee3 = I_D / 2.0;

        return {ee1, ee2, ee3};
    }

    /// Isotropic 3D matrix of a bulk modulus K and a shear modulus G.
    ///
    /// D = λ·1⊗1 + 2G·I with λ = K − 2G/3, in Voigt form with engineering shears, so the shear
    /// diagonal is G.
    ///
    /// \param K Bulk modulus [F/L²].
    /// \param G Shear modulus [F/L²].
    /// \return D [F/L²].
    [[nodiscard]] static Mat6 isotropic_3d_tangent(double K, double G) {
        const double lam = K - 2.0 * G / 3.0;
        const double c11 = lam + 2.0 * G;

        Mat6 C = Mat6::Zero();
        C(0,0) = c11;  C(0,1) = lam;  C(0,2) = lam;
        C(1,0) = lam;  C(1,1) = c11;  C(1,2) = lam;
        C(2,0) = lam;  C(2,1) = lam;  C(2,2) = c11;
        C(3,3) = G;
        C(4,4) = G;
        C(5,5) = G;
        return C;
    }

    /// Completes a unit normal to a right-handed orthonormal frame (n, t₁, t₂).
    ///
    /// t₁ = n × r/|n × r| with r = e_x, or r = e_y when |n_x| ≥ 0.9 so that r is not nearly
    /// parallel to n, and t₂ = n × t₁.
    ///
    /// \param n  Unit normal [-].
    /// \param t1 Receives t₁ [-].
    /// \param t2 Receives t₂ [-].
    /// \pre |n| = 1 (not checked).
    static void build_orthonormal_basis(const Vec3& n, Vec3& t1, Vec3& t2) {
        Vec3 ref = (std::abs(n[0]) < 0.9) ? Vec3(1, 0, 0) : Vec3(0, 1, 0);
        t1 = n.cross(ref).normalized();
        t2 = n.cross(t1).normalized();
    }

    /// Rotation Q of Mandel vectors for a rotation R of the physical space.
    ///
    /// Mandel vectors are (σ₁₁, σ₂₂, σ₃₃, √2σ₂₃, √2σ₁₃, √2σ₁₂). For R whose rows are the axes of
    /// the target frame, v' = Q·v, Q is orthogonal (Q⁻¹ = Qᵀ) and a Mandel matrix rotates as
    /// D' = Q·D·Qᵀ.
    ///
    /// \param R Rotation, rows the unit axes of the target frame [-].
    /// \return Q [-].
    [[nodiscard]] static Mat6 mandel_rotation(const Mat3& R) {
        Mat6 Q = Mat6::Zero();

        // Normal-Normal (3×3 upper-left)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                Q(i, j) = R(i, j) * R(i, j);

        // Normal-Shear (3×3 upper-right)
        for (int i = 0; i < 3; ++i) {
            Q(i, 3) = sqrt2 * R(i, 1) * R(i, 2);
            Q(i, 4) = sqrt2 * R(i, 0) * R(i, 2);
            Q(i, 5) = sqrt2 * R(i, 0) * R(i, 1);
        }

        // Shear-Normal (3×3 lower-left)
        // Shear indices: 3→(1,2), 4→(0,2), 5→(0,1)
        constexpr int si[3][2] = {{1,2}, {0,2}, {0,1}};
        for (int s = 0; s < 3; ++s) {
            int a = si[s][0], b = si[s][1];
            for (int j = 0; j < 3; ++j)
                Q(s + 3, j) = sqrt2 * R(a, j) * R(b, j);
        }

        // Shear-Shear (3×3 lower-right)
        for (int s = 0; s < 3; ++s) {
            int a = si[s][0], b = si[s][1];
            Q(s+3, 3) = R(a,1)*R(b,2) + R(a,2)*R(b,1);
            Q(s+3, 4) = R(a,0)*R(b,2) + R(a,2)*R(b,0);
            Q(s+3, 5) = R(a,0)*R(b,1) + R(a,1)*R(b,0);
        }

        return Q;
    }

    /// Mandel form of a matrix that maps engineering-shear strains to stresses.
    ///
    /// The normal–shear blocks scale by √2 and the shear–shear block by 2, so that the Mandel
    /// matrix maps (ε, √2·ε_ij) to (σ, √2·σ_ij) and rotates with mandel_rotation.
    ///
    /// \param C_eng Matrix with engineering shears [F/L²].
    /// \return The Mandel matrix [F/L²].
    [[nodiscard]] static Mat6 eng_to_mandel(const Mat6& C_eng) {
        Mat6 C = C_eng;
        for (int i = 0; i < 6; ++i)
            for (int j = 3; j < 6; ++j) {
                C(i, j) *= sqrt2;
                C(j, i) = C_eng(j, i) * sqrt2;  // handle both directions
            }
        // The shear-shear block takes (√2)² = 2, overwriting the passes above.
        for (int i = 3; i < 6; ++i)
            for (int j = 3; j < 6; ++j)
                C(i, j) = C_eng(i, j) * 2.0;
        return C;
    }

    /// Inverse of eng_to_mandel.
    ///
    /// \param C_m Mandel matrix [F/L²].
    /// \return The matrix with engineering shears [F/L²].
    [[nodiscard]] static Mat6 mandel_to_eng(const Mat6& C_m) {
        Mat6 C = C_m;
        for (int i = 0; i < 6; ++i)
            for (int j = 3; j < 6; ++j) {
                C(i, j) /= sqrt2;
                C(j, i) = C_m(j, i) / sqrt2;
            }
        for (int i = 3; i < 6; ++i)
            for (int j = 3; j < 6; ++j)
                C(i, j) = C_m(i, j) / 2.0;
        return C;
    }

    /// Secant and tangent fracturing moduli and the confinement stress of one octahedral state.
    struct FractureModuli {
        double Ks, Gs, Kc, Gc, sigma_id;  ///< K_s, G_s, K_c, G_c and σ_id [F/L²] in MPa.
    };

    /// Fracturing moduli and confinement stress at an octahedral state, with the laws, the floor
    /// and the known limitation of KoBathePlaneStress::fracture_moduli
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// \param sigma_o σ_o, in practice σ_o,peak [F/L²] in MPa.
    /// \param tau_o   τ_o, in practice τ_o,peak [F/L²] in MPa.
    /// \return K_s, G_s, K_c, G_c and σ_id [F/L²] in MPa.
    [[nodiscard]] FractureModuli fracture_moduli(double sigma_o,
                                                  double tau_o) const
    {
        const double fc = params_.fc;
        const double A  = params_.A;
        const double b  = params_.b;
        const double c  = params_.c;
        const double d  = params_.d;

        double Ks = params_.Ke, Kc = params_.Ke;
        if (sigma_o < -atol) {
            const double ratio_s = std::abs(sigma_o) / fc;
            if (ratio_s <= 2.0) {
                const double p_s = std::pow(ratio_s, b - 1.0);
                Ks = params_.Ke / (1.0 + A * p_s);
                Kc = params_.Ke / (1.0 + A * b * p_s);
            } else {
                const double Ab = A * b;
                const double bm1 = b - 1.0;
                const double two_bm1 = std::pow(2.0, bm1);
                Ks = params_.Ke / (1.0 + two_bm1 * Ab
                     + std::pow(2.0, b) * bm1 * A * std::pow(ratio_s, -1.0));
                Kc = params_.Ke / (1.0 + two_bm1 * Ab);
            }
        }

        double Gs = params_.Ge, Gc = params_.Ge;
        if (tau_o > atol) {
            const double ratio_t = tau_o / fc;
            const double p_t = std::pow(ratio_t, d - 1.0);
            Gs = params_.Ge / (1.0 + c * p_t);
            Gc = params_.Ge / (1.0 + c * d * p_t);
        }

        double sigma_id = 0.0;
        if (tau_o > atol && sigma_o < -atol) {
            const double ratio_s = std::abs(sigma_o) / fc;
            sigma_id = params_.k * fc * std::pow(tau_o / fc, params_.n)
                     / (1.0 + params_.l * std::pow(ratio_s, params_.m));
        }

        Ks = std::max(Ks, 0.01 * params_.Ke);
        Gs = std::max(Gs, 0.01 * params_.Ge);
        Kc = std::max(Kc, 0.01 * params_.Ke);
        Gc = std::max(Gc, 0.01 * params_.Ge);

        return {Ks, Gs, Kc, Gc, sigma_id};
    }

    /// Shape coefficients of the uniaxial and biaxial failure curves: m₂, c₂, m₃, c₃ [-].
    struct FailureCurve { double m2, c2, m3, c3; };

    /// Shape coefficients at a hydrostatic plastic strain, as
    /// KoBathePlaneStress::failure_coefficients [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// \param ep1 ê_p1 [-].
    /// \return m₂, c₂, m₃, c₃ [-].
    [[nodiscard]] FailureCurve failure_coefficients(double ep1) const {
        constexpr double eps_p2 = KoBatheParameters::eps_p2_ref;
        constexpr double eps_p3 = KoBatheParameters::eps_p3_ref;

        const double ecp2 = std::max(0.0, params_.Ke * ep1 - 0.45);
        const double ecp3 = std::max(0.0, params_.Ke * ep1 - 2.17);

        const double alpha2 = 1.0 + 0.575 * std::pow(ecp2 + atol, 0.315);
        const double beta2  = 1.0 + 8.4  * std::pow(ecp2 + atol, 0.25);
        const double alpha3 = 1.0 + 0.389 * std::pow(ecp3 + atol, 0.315);
        const double beta3  = 1.0 + 5.95  * std::pow(ecp3 + atol, 0.25);

        const double arg2 = std::sqrt(2.0 / 3.0) * alpha2 / (beta2 * eps_p2);
        const double m2 = 1.0 / std::log(std::max(arg2, 1.001));
        const double arg3 = 1.15 / sqrt2 * alpha3 / (beta3 * eps_p3);
        const double m3 = 1.0 / std::log(std::max(arg3, 1.001));

        const double c2 = (beta2 * eps_p2) * std::pow(m2, 1.0 / m2);
        const double c3 = (beta3 * eps_p3) * std::pow(m3, 1.0 / m3);

        return {m2, c2, m3, c3};
    }

    /// Hydrostatic failure curve f'c·fp₁(ê_p1) = f'c·cp1·(ê_p1/a)^(−s)·ê_p1; zero for ê_p1 ≤ 0.
    ///
    /// \param ep1 ê_p1 [-].
    /// \return f'c·fp₁ [F/L²] in MPa.
    [[nodiscard]] double fc_fp1(double ep1) const {
        if (ep1 <= 0.0) return 0.0;
        constexpr double a = KoBatheParameters::hydro_a;
        constexpr double s = KoBatheParameters::hydro_s;
        return params_.fc * KoBatheParameters::cp1 * std::pow(ep1 / a, -s) * ep1;
    }

    /// Uniaxial failure curve f'c·fp₂(ê_p2) = f'c·cp2·exp(−(ê_p2/c₂)^m₂)·ê_p2.
    ///
    /// Zero for ê_p2 < atol.
    ///
    /// \param ep2 ê_p2 [-].
    /// \param fcc Shape coefficients.
    /// \return f'c·fp₂ [F/L²] in MPa.
    [[nodiscard]] double fc_fp2(double ep2, const FailureCurve& fcc) const {
        if (ep2 < atol) return 0.0;
        const double r = ep2 / fcc.c2;
        return params_.fc * KoBatheParameters::cp2 * std::exp(-std::pow(r, fcc.m2)) * ep2;
    }

    /// Biaxial failure curve f'c·fp₃(ê_p3) = f'c·cp3·exp(−(ê_p3/c₃)^m₃)·ê_p3.
    ///
    /// Zero for ê_p3 < atol.
    ///
    /// \param ep3 ê_p3 [-].
    /// \param fcc Shape coefficients.
    /// \return f'c·fp₃ [F/L²] in MPa.
    [[nodiscard]] double fc_fp3(double ep3, const FailureCurve& fcc) const {
        if (ep3 < atol) return 0.0;
        const double r = ep3 / fcc.c3;
        return params_.fc * KoBatheParameters::cp3 * std::exp(-std::pow(r, fcc.m3)) * ep3;
    }

    /// Slope of the uniaxial failure curve, f'c·cp2·exp(−r^m₂)·(1 − m₂·r^m₂) with r = ê_p2/c₂;
    /// f'c·cp2 for ê_p2 < atol.
    ///
    /// \param ep2 ê_p2 [-].
    /// \param fcc Shape coefficients.
    /// \return d(f'c·fp₂)/dê_p2 [F/L²] in MPa.
    [[nodiscard]] double dfp2_dep(double ep2, const FailureCurve& fcc) const {
        if (ep2 < atol) return params_.fc * KoBatheParameters::cp2;
        const double r = ep2 / fcc.c2;
        const double rm = std::pow(r, fcc.m2);
        return params_.fc * KoBatheParameters::cp2 * std::exp(-rm) * (1.0 - fcc.m2 * rm);
    }

    /// Slope of the biaxial failure curve (as dfp2_dep with m₃, c₃ and cp3).
    ///
    /// \param ep3 ê_p3 [-].
    /// \param fcc Shape coefficients.
    /// \return d(f'c·fp₃)/dê_p3 [F/L²] in MPa.
    [[nodiscard]] double dfp3_dep(double ep3, const FailureCurve& fcc) const {
        if (ep3 < atol) return params_.fc * KoBatheParameters::cp3;
        const double r = ep3 / fcc.c3;
        const double rm = std::pow(r, fcc.m3);
        return params_.fc * KoBatheParameters::cp3 * std::exp(-rm) * (1.0 - fcc.m3 * rm);
    }

    /// Constants of the tension-softening band.
    struct TensionSoftening {
        double eps_tp, eps_tu, ft, Cts;  ///< ε_TP, ε_TU [-], f_t [F/L²] and C_TS > 0 [F/L²].
    };

    /// Tension-softening constants of the crack band, as KoBathePlaneStress::tension_softening
    /// [Ko-Bathe2026_NewConcreteMaterialModel, App. A].
    ///
    /// \return ε_TP = f_t/(K_e + 4G_e/3), ε_TU = 2G_f/(f_t·l_b), f_t = t_p·f'c and
    ///         C_TS = f_t/(ε_TU − ε_TP), or 0 for an empty band.
    [[nodiscard]] TensionSoftening tension_softening() const {
        const double ft = params_.tp * params_.fc;
        const double eps_tp = params_.fc * params_.tp
                            / (params_.Ke + 4.0 / 3.0 * params_.Ge);
        const double eps_tu = 2.0 * params_.Gf / (ft * params_.lb);
        double Cts = 0.0;
        if (eps_tu > eps_tp + atol) {
            Cts = -ft / (eps_tp - eps_tu);
        }
        return {eps_tp, eps_tu, ft, Cts};
    }

    /// Crack envelope g(σ_o, τ_o, θ) of [Ko-Bathe2026_NewConcreteMaterialModel] with the Lode
    /// angle of the stress; a crack forms where g > 0.
    ///
    /// θ = acos(cos 3θ)/3 ∈ [0, π/3], and g is the expression of KoBathePlaneStress::crack_function
    /// with that θ, including the return of −1 at or beyond the tensile vertex σ_o = f_t.
    ///
    /// \param sigma_o   σ_o [F/L²] in MPa.
    /// \param tau_o     τ_o [F/L²] in MPa.
    /// \param cos3theta cos 3θ [-].
    /// \return g [F/L²] in MPa, or −1.
    [[nodiscard]] double crack_function_3d(double sigma_o, double tau_o,
                                            double cos3theta) const
    {
        const double fc = params_.fc;
        const double tp = params_.tp;

        const double ratio = tp - sigma_o / fc;
        if (ratio <= atol) return -1.0;

        const double e = 0.670551 * std::pow(ratio, 0.133);

        // Lode angle: θ = (1/3)·acos(cos3θ)
        const double theta = std::acos(std::clamp(cos3theta, -1.0, 1.0)) / 3.0;
        const double cos_theta = std::cos(theta);

        // Elliptic function w(e)
        const double e2 = e * e;
        const double ct2 = cos_theta * cos_theta;
        const double num = 4.0 * (1.0 - e2) * ct2 + (2.0 * e - 1.0) * (2.0 * e - 1.0);
        const double disc = 4.0 * (1.0 - e2) * ct2 + 5.0 * e2 - 4.0 * e;
        const double den = 2.0 * (1.0 - e2) * cos_theta
                         + (2.0 * e - 1.0) * std::sqrt(std::max(disc, 0.0));
        const double w = (std::abs(den) > atol) ? num / den : 1.0;

        return tau_o - 0.944 * fc / w * std::pow(ratio, 0.724);
    }

    /// Reduces a 3D matrix across each crack of the state under the crack policy
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// For each crack, in the Mandel frame (n, t₁, t₂) of its normal (D' = Q·D·Qᵀ), with
    /// E₀ = D'_nn and e_nn = crack_strain:
    ///  - Open normal stiffness E_open. constant_slope: C_TS for ε_TP ≤ e_nn ≤ ε_TU, η_N·E₀
    ///    otherwise. damage_secant: with ê = max(crack_strain_max, ε_TP), the band
    ///    w_b = ε_TU − ε_TP and the nominal envelope σ_nom(e) = f_t·(ε_TU − e)/w_b (zero beyond
    ///    ε_TU), σ_env = σ_nom(ê) + (σ_anchor − σ_nom(e_form))·clamp(1 − (ê − e_form)/w_drop, 0, 1)
    ///    with e_form = max(anchor_strain, ε_TP) and w_drop = 0.5·w_b (the bridge applies when
    ///    σ_anchor > atol), σ_env ≥ 0, and E_open = min(max(σ_env, η_N·f_t)/ê, E₀).
    ///  - Damage index dmg = clamp((ê − ε_TP)/(0.15·w_b), 0, 1) for damage_secant, 1 for
    ///    constant_slope.
    ///  - Open fraction α = ½(1 + tanh(e_nn/δ_c)) with smooth_closure, else 1 for e_nn ≥ 0 and 0
    ///    below.
    ///  - D'_nn = (1 − α)·φ_c·E₀ + α·E_open, φ_c = KoBathe3DOptions::closure_stiffness_fraction.
    ///  - The couplings of the normal row and column scale by 1 − α·dmg (damage_secant) or 0
    ///    (constant_slope), and the shear stiffnesses D'_nt₁, D'_nt₂ by β_s = 1 − α·dmg·(1 − η_S).
    /// The matrix is rotated back with Qᵀ before the next crack applies. With an empty band the
    /// damage-secant law first lowers f_t to √(2G_f·E₀/l_b) (see Softening::damage_secant).
    ///
    /// \param C_intact Matrix before the cracks, engineering shears [F/L²].
    /// \param st       State that supplies the cracks, their strains and anchors.
    /// \return The cracked matrix, engineering shears [F/L²].
    [[nodiscard]] Mat6 cracked_tangent_3d(
        const Mat6& C_intact,
        const KoBatheState3D& st) const
    {
        if (st.num_cracks == 0) return C_intact;

        // Mandel form, in which the rotation is orthogonal.
        Mat6 C_m = eng_to_mandel(C_intact);

        for (int ic = 0; ic < st.num_cracks; ++ic) {
            const Vec3& n = st.crack_normals[ic];
            Vec3 t1, t2;
            build_orthonormal_basis(n, t1, t2);

            // Crack frame with rows (n, t1, t2).
            Mat3 R;
            R.row(0) = n.transpose();
            R.row(1) = t1.transpose();
            R.row(2) = t2.transpose();

            Mat6 Q = mandel_rotation(R);

            // C_local = Q · C · Q^T, in Mandel form.
            Mat6 C_local = Q * C_m * Q.transpose();

            // Normal stiffness of the open crack.
            double Enn_open = 0.0;
            // Normal damage index of the crack: 0 when just formed (secant near E₀, continuous
            // response), 1 at full opening. It grades the shear retention and the Poisson
            // decoupling, so that formation adds no jump of the shear or the lateral stresses.
            // The constant-slope law keeps dmg = 1.
            double dmg = 1.0;
            const auto ts = tension_softening();
            if (crack_stabilization_.softening
                == Softening::constant_slope) {
                // Constant slope: C_TS as a secant inside the band, η_N·E₀ outside it.
                if (st.crack_strain[ic] >= ts.eps_tp
                    && st.crack_strain[ic] <= ts.eps_tu
                    && std::abs(ts.Cts) > atol) {
                    Enn_open = ts.Cts;
                } else {
                    Enn_open = crack_stabilization_.eta_N * C_local(0, 0);
                }
            } else {
                // Damage secant driven by the ratcheted maximum crack strain.
                double eps_tp = ts.eps_tp;
                double eps_tu = ts.eps_tu;
                double ft = ts.ft;
                if (!(eps_tu > eps_tp + atol)) {
                    // Empty band (snap-back): lower the tensile strength so that the band still
                    // holds G_f/l_b, ½·f_t·ε_TU = G_f/l_b with ε_TU = f_t/E₀, hence
                    // f_t = √(2G_f·E₀/l_b) [BazantOh1983_CrackBandConcrete].
                    const double E0 = C_local(0, 0);
                    const double ft_eff = std::sqrt(std::max(
                        2.0 * params_.Gf * E0 / std::max(params_.lb, atol),
                        0.0));
                    ft = std::min(ft, ft_eff);
                    eps_tp = ft / std::max(E0, atol);
                    eps_tu = 2.0 * params_.Gf
                           / std::max(ft * params_.lb, atol);
                }
                // ê reads only crack_strain_max. Without the rate cap that ratchet already
                // holds max(committed, e_nn) ≥ crack_strain; reading crack_strain as well would
                // bring back the uncapped crack strain and cancel the delay-damage cap.
                const double e_hat =
                    std::max(st.crack_strain_max[ic], eps_tp);
                const double band = std::max(eps_tu - eps_tp, atol);
                // Nominal envelope from f_t with a continuity bridge. The octahedral criterion
                // fires above f_t (about 1.32·f_t in uniaxial tension); anchoring the whole
                // envelope at that overshoot sustains it along the tension chord and roughly
                // doubles the lateral stiffness of a column. The bridge adds
                // σ_anchor − σ_nom(e_form) and decays it to zero over the short window w_drop:
                // exact C0 continuity at formation, no sustained overstrength, and continuity
                // also for multiaxial formations below f_t. w_drop sets the slope of the
                // bridge: 0.5·w_b gives about −0.3·E₀, which the continuation of the solver
                // crosses; 0.15·w_b gives about −0.7·E₀ and a global snap-back it cannot cross.
                const double w_drop = std::max(0.50 * band, atol);
                double sigma_env =
                    e_hat < eps_tu ? ft * (eps_tu - e_hat) / band : 0.0;
                if (st.anchor_stress[ic] > atol) {
                    const double e_form =
                        std::max(st.anchor_strain[ic], eps_tp);
                    const double sigma_nom_form =
                        e_form < eps_tu ? ft * (eps_tu - e_form) / band : 0.0;
                    const double bridge_gain = std::clamp(
                        1.0 - (e_hat - e_form) / w_drop, 0.0, 1.0);
                    sigma_env += (st.anchor_stress[ic] - sigma_nom_form)
                               * bridge_gain;
                }
                sigma_env = std::max(sigma_env, 0.0);
                // Upper bound E₀: when the no-flow kinematics leaves ê below e_form (the
                // plastic redefinition shrinks the measured opening), the bridge would give a
                // secant above the intact modulus, a non-physical stiffness peak.
                // The residual bounds the stress, not the stiffness. A stiffness floor η_N·E₀
                // would transmit σ_nn = η_N·E₀·ê, which grows without bound as the crack opens,
                // keeps the neutral axis of a cracked section from moving and stiffens the
                // lateral response. With the stress floor η_N·f_t, σ_nn tends to η_N·f_t and
                // the secant decays as 1/ê, always positive for the conditioning of the tangent.
                const double sigma_floor = crack_stabilization_.eta_N * ft;
                const double sigma_eff = std::max(sigma_env, sigma_floor);
                Enn_open = std::min(
                    sigma_eff / std::max(e_hat, atol),
                    C_local(0, 0));
                // Shear retention and coupling fade over a short window after formation, 15 %
                // of the band (tens of micrometres of opening): a hairline crack keeps nearly
                // all its shear and coupling (C0 continuity), while aggregate interlock fades
                // long before the normal capacity [Walraven1981_AggregateInterlock]. A fade
                // over the whole band stiffens the global response about twofold and
                // concentrates τ_o at the crack front.
                const double w_ret =
                    std::max(0.15 * (eps_tu - eps_tp), atol);
                dmg = std::clamp((e_hat - eps_tp) / w_ret, 0.0, 1.0);
            }

            double alpha = st.crack_strain[ic] >= 0.0 ? 1.0 : 0.0;
            if (crack_stabilization_.smooth_closure
                && crack_stabilization_.closure_strain > atol) {
                const double delta =
                    crack_stabilization_.closure_strain;
                // Smooth transition: avoids a sharp tangent jump at e_nn = 0
                // without changing the crack-history evolution.
                alpha = 0.5
                      * (1.0 + std::tanh(st.crack_strain[ic] / delta));
            }
            // φ_c bounds the recovery of the normal stiffness when the crack closes. With
            // φ_c = 1 a closing crack (α → 0) recovers E₀ at once, and the multiple equilibria of
            // softening can make the unloading jump to a spurious high-force branch (a reversal
            // spike). φ_c < 1 damps that recovery at the cost of a softer closed crack in
            // compression; the opening branch (α = 1, E_open) does not change.
            const double closure_stiff_frac =
                options_.closure_stiffness_fraction;
            double Enn = (1.0 - alpha) * closure_stiff_frac * C_local(0, 0)
                       + alpha * Enn_open;

            // Shear retention graded by the normal damage: no jump at formation (dmg = 0 gives
            // β_s = 1) and η_S at full opening. With dmg = 1 (constant slope) it is
            // (1 − α) + α·η_S.
            const double beta_s =
                1.0 - alpha * dmg * (1.0 - crack_stabilization_.eta_S);
            // Poisson decoupling graded the same way; the constant-slope law removes the
            // coupling entirely.
            const double couple =
                crack_stabilization_.softening
                        == Softening::constant_slope
                    ? 0.0
                    : 1.0 - alpha * dmg;

            // Crack-frame Mandel stiffness.
            C_local(0, 0) = Enn;
            for (int j = 1; j < 6; ++j) {
                C_local(0, j) *= couple;
                C_local(j, 0) *= couple;
            }

            // Shear retention on the Mandel entries 4 (n–t₂) and 5 (n–t₁).
            C_local(4, 4) *= beta_s;
            C_local(5, 5) *= beta_s;

            // Rotation back, C = Qᵀ·C_local·Q.
            C_m = Q.transpose() * C_local * Q;
        }

        return mandel_to_eng(C_m);
    }

    /// Result of the no-flow update.
    struct NoFlowUpdate {
        Vec6 stress = Vec6::Zero();             ///< σ after the update [F/L²].
        Mat6 tangent = Mat6::Zero();            ///< No-flow matrix at the final crack state [F/L²].
        Vec6 eps_elastic_final = Vec6::Zero();  ///< ε^e = ε − ε^p after the update [-].
        Vec6 eps_plastic = Vec6::Zero();        ///< ε^p after the update [-].
        double coupling_update_norm{0.0};       ///< ‖ε^p − ε^p_start‖, plastic strain absorbed [-].
        double recovery_residual{0.0};          ///< ‖D·D⁺·σ − σ‖/‖σ‖ of the strain recovery [-].
        int stabilization_iterations{0};        ///< Iterations of the crack-state loop [-].
        int crack_state_switches{0};            ///< Iterations that switched the crack state [-].
        bool stabilized{true};                  ///< Whether an iteration switched no crack state.
        bool valid{false};                      ///< Whether every quantity is finite.
    };

    /// Matrix of a solution mode, reduced across the cracks of the state.
    ///
    /// Initial moduli K_e, G_e for tension and predictor, secant moduli K_s, G_s for compressive
    /// unloading and tangent moduli K_c, G_c for compressive flow, then cracked_tangent_3d.
    ///
    /// \param fm   Fracturing moduli of the evaluation.
    /// \param st   State that supplies the cracks.
    /// \param mode Solution mode.
    /// \return The matrix [F/L²].
    [[nodiscard]] Mat6 no_flow_tangent(
        const FractureModuli& fm,
        const KoBatheState3D& st,
        KoBathe3DSolutionMode mode) const
    {
        Mat6 C = Mat6::Zero();
        switch (mode) {
        case KoBathe3DSolutionMode::tension:
            C = isotropic_3d_tangent(params_.Ke, params_.Ge);
            break;
        case KoBathe3DSolutionMode::unloading:
            C = isotropic_3d_tangent(fm.Ks, fm.Gs);
            break;
        case KoBathe3DSolutionMode::flow:
            C = isotropic_3d_tangent(fm.Kc, fm.Gc);
            break;
        case KoBathe3DSolutionMode::predictor:
            C = isotropic_3d_tangent(params_.Ke, params_.Ge);
            break;
        }
        if (st.num_cracks > 0) {
            C = cracked_tangent_3d(C, st);
        }
        return C;
    }

    /// Whether two states differ in the number of cracks or in the closed flag of some crack.
    ///
    /// \param previous Reference state.
    /// \param current  State to compare.
    /// \return `true` when the crack state differs.
    [[nodiscard]] static bool cracks_changed(
        const KoBatheState3D& previous,
        const KoBatheState3D& current) noexcept
    {
        if (previous.num_cracks != current.num_cracks) {
            return true;
        }
        for (int ic = 0; ic < current.num_cracks; ++ic) {
            if (previous.crack_closed[ic] != current.crack_closed[ic]) {
                return true;
            }
        }
        return false;
    }

    /// Strain recovered from a stress.
    struct Recovery {
        Vec6 strain = Vec6::Zero();  ///< Recovered strain [-].
        bool valid{false};           ///< Whether the inputs and the strain are finite.
    };

    /// Strain that a matrix maps to a stress, by the SVD pseudo-inverse, ε = D⁺·σ.
    ///
    /// Singular values at or below max(10⁻¹²·s_max, 10⁻¹⁴) are dropped, so a matrix that the
    /// cracks make (nearly) singular still gives the minimum-norm strain.
    ///
    /// \param C     Matrix D [F/L²].
    /// \param sigma Stress σ [F/L²].
    /// \return The strain [-]; invalid when D or σ is not finite.
    [[nodiscard]] static Recovery
    recover_strain(const Mat6& C, const Vec6& sigma)
    {
        Recovery result;
        if (!is_finite_mat_(C) || !is_finite_vec_(sigma)) {
            return result;
        }

        Eigen::JacobiSVD<Mat6> svd(
            C, Eigen::ComputeFullU | Eigen::ComputeFullV);
        const auto singular_values = svd.singularValues();
        const double sigma_max = singular_values.maxCoeff();
        const double sv_tol = std::max(1.0e-12 * sigma_max, 1.0e-14);

        Vec6 scaled = svd.matrixU().transpose() * sigma;
        for (int i = 0; i < singular_values.size(); ++i) {
            if (singular_values[i] > sv_tol) {
                scaled[i] /= singular_values[i];
            } else {
                scaled[i] = 0.0;
            }
        }

        result.strain = svd.matrixV() * scaled;
        result.valid = is_finite_vec_(result.strain);
        return result;
    }

    /// No-flow update of tension and compressive unloading: stress integration without a plastic
    /// return, with the crack state iterated to a fixed point.
    ///
    /// Iteration k, with D the no-flow matrix (no_flow_tangent) of the iterate's crack state:
    ///  1. σ = σ_committed + D·(ε^e_trial − ε^e_committed) at k = 0 when the crack state equals
    ///     the committed one, an increment from the committed stress; σ = D·ε^e_trial otherwise.
    ///  2. ε^e = D⁺·σ (recover_strain); the difference ε^e_trial − ε^e moves into the plastic
    ///     strain, ε^p = ε^p_committed − ε^e + ε^e_trial.
    ///  3. The cracks update at ε − ε^p, and σ = D_k+1·(ε − ε^p) with the matrix of the updated
    ///     crack state.
    /// The loop ends when an iteration switches no crack state (stabilized), after the iteration
    /// cap (not stabilized, the last iterate kept), or at a non-finite value (not valid, `st`
    /// left as it was).
    ///
    /// \param eps_total                  ε, total strain [-].
    /// \param eps_elastic_predictor      ε^e_trial = ε − ε^p_committed [-].
    /// \param state                      Committed state at the start of the evaluation.
    /// \param st                         Trial state with the mode and cracks of the evaluation;
    ///                                   receives the updated plastic strain and cracks.
    /// \param fm                         Fracturing moduli of the evaluation.
    /// \param committed_crack_strain_max ê of each crack in the committed state [-].
    /// \return Stress, tangent, strains and the measures of the update.
    [[nodiscard]] NoFlowUpdate no_flow_update(
        const Vec6& eps_total,
        const Vec6& eps_elastic_predictor,
        const KoBatheState3D& state,
        KoBatheState3D& st,
        const FractureModuli& fm,
        const std::array<double, 3>& committed_crack_strain_max) const
    {
        NoFlowUpdate result;
        const Vec6 eps_elastic_old = state.eps_committed - state.eps_plastic;
        KoBatheState3D iter_state = st;
        const int max_iters = std::max(1, no_flow_stabilization_max_iterations_);

        for (int iter = 0; iter < max_iters; ++iter) {
            const bool state_changed_from_committed =
                cracks_changed(state, iter_state);
            Mat6 C_no_flow = no_flow_tangent(
                fm, iter_state, iter_state.last_branch);

            if (iter == 0 && !state_changed_from_committed) {
                const Vec6 sigma_increment =
                    C_no_flow * (eps_elastic_predictor - eps_elastic_old);
                result.stress = state.sigma_committed + sigma_increment;
            } else {
                result.stress = C_no_flow * eps_elastic_predictor;
            }
            result.tangent = C_no_flow;

            const auto recovered =
                recover_strain(C_no_flow, result.stress);
            if (!recovered.valid) {
                result.stabilization_iterations = iter + 1;
                result.stabilized = false;
                return result;
            }

            result.eps_elastic_final = recovered.strain;
            result.eps_plastic =
                state.eps_plastic - result.eps_elastic_final + eps_elastic_predictor;
            result.coupling_update_norm =
                (result.eps_plastic - state.eps_plastic).norm();
            const Vec6 stress_check = C_no_flow * result.eps_elastic_final;
            result.recovery_residual =
                (stress_check - result.stress).norm()
                / (result.stress.norm()
                   + std::numeric_limits<double>::epsilon());

            KoBatheState3D next_state = iter_state;
            next_state.eps_plastic = result.eps_plastic;
            const Vec6 final_elastic = eps_total - next_state.eps_plastic;
            update_cracks(
                next_state, final_elastic, committed_crack_strain_max);

            const bool crack_state_switched =
                cracks_changed(iter_state, next_state);
            if (crack_state_switched) {
                ++result.crack_state_switches;
            }

            result.stabilization_iterations = iter + 1;
            result.eps_elastic_final = final_elastic;
            result.tangent = no_flow_tangent(
                fm, next_state, next_state.last_branch);
            result.stress = result.tangent * final_elastic;
            result.valid =
                is_finite_mat_(result.tangent)
                && is_finite_vec_(result.stress)
                && is_finite_vec_(result.eps_plastic)
                && is_finite_vec_(result.eps_elastic_final)
                && std::isfinite(result.coupling_update_norm)
                && std::isfinite(result.recovery_residual);
            if (!result.valid) {
                result.stabilized = false;
                return result;
            }

            iter_state = next_state;
            if (!crack_state_switched) {
                result.stabilized = true;
                st = iter_state;
                return result;
            }
        }

        result.stabilized = false;
        st = iter_state;
        return result;
    }

    /// Crack strains, ratcheted maxima and closed flags of the cracks of a state at an elastic
    /// strain.
    ///
    /// e_nn = n·ε^e·n with the engineering shears. With ê_c the committed maximum, the ratchet
    /// target is max(ê_c, e_nn); the viscous ratchet relaxes toward it,
    /// ê = ê_c + β·(max(ê_c, e_nn) − ê_c) with β = KoBathe3DOptions::viscous_ratchet_beta, and
    /// with damage_rate_cap > 0, ê ≤ ê_c + cap. The closed flag is e_nn < 0.
    ///
    /// \param st                         State whose cracks are updated.
    /// \param eps_elastic                ε^e [-].
    /// \param committed_crack_strain_max ê_c of each crack [-].
    void update_cracks(
        KoBatheState3D& st,
        const Vec6& eps_elastic,
        const std::array<double, 3>& committed_crack_strain_max) const
    {
        for (int ic = 0; ic < st.num_cracks; ++ic) {
            const Vec3& n = st.crack_normals[ic];
            const double e_nn =
                eps_elastic[0] * n[0] * n[0]
                + eps_elastic[1] * n[1] * n[1]
                + eps_elastic[2] * n[2] * n[2]
                + eps_elastic[3] * n[1] * n[2]
                + eps_elastic[4] * n[0] * n[2]
                + eps_elastic[5] * n[0] * n[1];

            st.crack_strain[ic] = e_nn;
            double e_hat_new = std::max(committed_crack_strain_max[ic], e_nn);
            // Duvaut–Lions relaxation of the ratchet [SimoHughes1998_ComputationalInelasticity]:
            // instead of jumping to the trial maximum, ê relaxes toward it by the factor
            // β = 1 − exp(−Δp/τ_v) per step, with β = 1 the rate-independent ratchet. The
            // transient overstress smooths the C0 kinks of the crack evolution that cause
            // multiple equilibria at load reversal; β → 1 (vanishing viscosity) recovers the
            // rate-independent response. β is a material parameter of the instance, already
            // clamped to [0, 1] by the constructor.
            {
                const double viscous_beta = options_.viscous_ratchet_beta;
                if (viscous_beta < 1.0) {
                    e_hat_new =
                        committed_crack_strain_max[ic]
                        + viscous_beta
                              * (e_hat_new - committed_crack_strain_max[ic]);
                }
            }
            // Delay damage: cap the advance of the ratchet per step. The excess is not lost
            // from the state, since crack_strain keeps the full e_nn; only its effect on the
            // envelope is delayed, which gives the viscous overstress that stabilizes the
            // tangent. The next step starts from the committed ê and keeps advancing, so the
            // dissipated energy is preserved as the steps proceed.
            if (crack_stabilization_.damage_rate_cap > 0.0) {
                e_hat_new = std::min(
                    e_hat_new,
                    committed_crack_strain_max[ic]
                        + crack_stabilization_.damage_rate_cap);
            }
            st.crack_strain_max[ic] = e_hat_new;
            st.crack_closed[ic] = (e_nn < 0.0);
        }
    }

    /// Result of the 3D plastic correction.
    struct PlasticUpdate {
        Vec6 eps_plastic;                     ///< ε^p after the correction, Voigt order [-].
        double ep1{0.0}, ep2{0.0}, ep3{0.0};  ///< ê_p1, ê_p2, ê_p3 after the correction [-].
        bool plastic_active{false};           ///< Whether some multiplier reached atol.
        bool converged{true};                 ///< Whether the uniaxial and biaxial returns met tol.
    };

    /// Plastic correction of the 3D law: return to the three surfaces
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    /// As KoBathePlaneStress::plastic_correction with the coordinates of compression_coords_3d.
    /// The principal plastic strain increments Δε^p₁ = −(Δλ₁/√3 − Δλ₂/2), Δε^p₂ = −Δλ₁/√3 and
    /// Δε^p₃ = −(Δλ₁/√3 + Δλ₂/2), in the principal directions of ε^e, lower ee1 by Δλ₁ and ee2 by
    /// Δλ₂; they are rotated to the global frame as Vᵀ·diag(Δε^p)·V with engineering shears.
    /// Δλ₃ hardens ê_p3 without adding plastic strain.
    ///
    /// \param eps_elastic     ε^e = ε − ε^p before the correction [-].
    /// \param eps_plastic_old ε^p before the correction [-].
    /// \param st_in           State that supplies ê_p1, ê_p2, ê_p3.
    /// \return The corrected plastic strains and the flags.
    [[nodiscard]] PlasticUpdate plastic_correction_3d(
        const Vec6& eps_elastic,
        const Vec6& eps_plastic_old,
        const KoBatheState3D& st_in) const
    {
        auto pd = principal_strains_3d(eps_elastic);
        auto cc = compression_coords_3d(pd.eps1, pd.eps2, pd.eps3);

        double ep1 = st_in.ep1;
        double ep2 = st_in.ep2;
        double ep3 = st_in.ep3;

        const double ee1 = cc.ee1;
        const double ee2 = cc.ee2;
        const double ee3 = cc.ee3;

        auto fcc = failure_coefficients(ep1);

        double f1 = ee1 - fc_fp1(ep1);
        double f2 = ee2 - fc_fp2(ep2, fcc);
        double f3 = ee3 - fc_fp3(ep3, fcc);

        if (f1 <= atol && f2 <= atol && f3 <= atol) {
            return {eps_plastic_old, ep1, ep2, ep3, false};
        }

        constexpr int max_iter = 50;
        constexpr double sq23 = 0.816496580927726;  // √(2/3)

        double dlam1 = 0.0, dlam2 = 0.0, dlam3 = 0.0;

        // Surface 1: hydrostatic
        if (f1 > atol) {
            dlam1 = hydrostatic_multiplier(ee1, ep1, params_.fc, atol, max_iter);
        }

        const double ep1_new = ep1 + sq23 * dlam1;
        fcc = failure_coefficients(ep1_new);

        bool converged = true;

        // Surface 2: uniaxial
        if (f2 > atol) {
            const auto uniaxial = surface_multiplier(
                ee2, ep2,
                [&](double ep) { return fc_fp2(ep, fcc); },
                [&](double ep) { return dfp2_dep(ep, fcc); },
                atol, max_iter);
            dlam2 = uniaxial.dlam;
            converged = converged && uniaxial.converged;
        }

        // Surface 3: biaxial
        if (f3 > atol) {
            const auto biaxial = surface_multiplier(
                ee3, ep3,
                [&](double ep) { return fc_fp3(ep, fcc); },
                [&](double ep) { return dfp3_dep(ep, fcc); },
                atol, max_iter);
            dlam3 = biaxial.dlam;
            converged = converged && biaxial.converged;
        }

        if (dlam1 < atol && dlam2 < atol && dlam3 < atol) {
            return {eps_plastic_old, ep1, ep2, ep3, false, converged};
        }

        ep1 += sq23 * dlam1;
        ep2 += sq23 * dlam2;
        ep3 += sq23 * dlam3;

        // Plastic strain from the compression coordinates to the global frame. The
        // compressive plastic magnitudes grow by Δλ₁/√3 in each principal direction, so that
        // their sum, divided by √3, equals Δλ₁, and by ∓Δλ₂/2 in the extreme directions, so that
        // their difference equals Δλ₂. The biaxial surface only hardens ê_p3.

        const double vol_each = dlam1 / sqrt3;   // volumetric part per direction
        const double dev_half = dlam2 / 2.0;   // deviatoric split

        // Principal plastic strain increments, negative in compression.
        const double deps_p1 = -(vol_each - dev_half);   // eps1 ↔ D1 (least compressed)
        const double deps_p2 = -(vol_each);                // eps2 ↔ D2 (middle)
        const double deps_p3 = -(vol_each + dev_half);     // eps3 ↔ D3 (most compressed)

        // The rows of V are the principal directions; Vᵀ maps principal to global.
        const Mat3& V = pd.V;

        // Principal plastic strain increment tensor
        Mat3 deps_p_tensor = Mat3::Zero();
        deps_p_tensor(0, 0) = deps_p1;
        deps_p_tensor(1, 1) = deps_p2;
        deps_p_tensor(2, 2) = deps_p3;

        // Rotate to global: eps_global = V^T · eps_principal · V
        Mat3 deps_global = V.transpose() * deps_p_tensor * V;

        // Extract Voigt (engineering shear: γ = 2ε)
        Vec6 deps_p_voigt;
        deps_p_voigt[0] = deps_global(0, 0);
        deps_p_voigt[1] = deps_global(1, 1);
        deps_p_voigt[2] = deps_global(2, 2);
        deps_p_voigt[3] = 2.0 * deps_global(1, 2);
        deps_p_voigt[4] = 2.0 * deps_global(0, 2);
        deps_p_voigt[5] = 2.0 * deps_global(0, 1);

        return {eps_plastic_old + deps_p_voigt, ep1, ep2, ep3, true, converged};
    }

    // Finite-difference tangents. They differentiate the whole evaluation, with the
    // interaction of fracturing, plasticity and cracking and the plastic return correction
    // that the tangent moduli K_c, G_c of the evaluation leave out.

    /// Whether every component of a Voigt vector is finite.
    [[nodiscard]] static bool is_finite_vec_(const Vec6& v)
    {
        for (int i = 0; i < 6; ++i) {
            if (!std::isfinite(v[i])) {
                return false;
            }
        }
        return true;
    }

    /// Whether every entry of a Voigt matrix is finite.
    [[nodiscard]] static bool is_finite_mat_(const Mat6& m)
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                if (!std::isfinite(m(i, j))) {
                    return false;
                }
            }
        }
        return true;
    }

    /// Finite-difference step of one strain component.
    ///
    /// h = max(abs_step, rel_step·max(|ε_j|, 10⁻⁵)), so the step follows the size of the
    /// component and never drops below abs_step.
    ///
    /// \param component ε_j [-].
    /// \return h [-].
    [[nodiscard]] double fd_step(double component) const
    {
        return std::max(
            numerical_tangent_abs_step_,
            numerical_tangent_rel_step_ * std::max(std::abs(component), 1.0e-5));
    }

    /// One column of a finite-difference tangent.
    struct FdColumn {
        Vec6 column = Vec6::Zero();  ///< ∂σ/∂ε_j estimate [F/L²].
        bool valid{false};           ///< Whether both evaluations succeeded and it is finite.
    };

    /// Central-difference column (σ(ε + h·e_j) − σ(ε − h·e_j))/(2h).
    ///
    /// The perturbed evaluations run with check_new_cracks = false. A perturbed state whose
    /// plastic return did not converge, or a non-finite stress, gives no column.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \param component Index j of the perturbed component, 0 to 5.
    /// \param h         Step [-].
    /// \return The column and its validity.
    [[nodiscard]] FdColumn fd_column(
        const Vec6& eps_total,
        const KoBatheState3D& state,
        int component,
        double h) const
    {
        Vec6 eps_plus = eps_total;
        Vec6 eps_minus = eps_total;
        eps_plus[component] += h;
        eps_minus[component] -= h;

        // A perturbed state whose plastic return did not converge gives no
        // column, as a non-finite one does.
        const auto plus = evaluate(eps_plus, state, /*check_new_cracks=*/false);
        const auto minus = evaluate(eps_minus, state, /*check_new_cracks=*/false);
        if (!is_finite_vec_(plus.stress) || !is_finite_vec_(minus.stress)
            || !plus.plastic_return_converged || !minus.plastic_return_converged) {
            return {};
        }

        FdColumn estimate;
        estimate.column = (plus.stress - minus.stress) / (2.0 * h);
        estimate.valid = is_finite_vec_(estimate.column);
        return estimate;
    }

    /// One-sided finite-difference tangent, symmetrized (Tangent::forward_fd).
    ///
    /// Column j is (σ(ε + h·e_j) − σ(ε))/h with h = fd_step(ε_j); the result is ½(D + Dᵀ).
    /// The perturbed evaluations run with check_new_cracks = false and their convergence flags
    /// are not read.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \return D [F/L²].
    /// \throws fall_n::util::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 forward_fd_tangent(
        const Vec6& eps_total,
        const KoBatheState3D& state) const
    {
        auto base = evaluate_trial_(eps_total, state);
        Mat6 C;
        for (int j = 0; j < 6; ++j) {
            const double h = fd_step(eps_total[j]);
            Vec6 eps_pert = eps_total;
            eps_pert[j] += h;
            auto pert = evaluate(eps_pert, state, /*check_new_cracks=*/false);
            C.col(j) = (pert.stress - base.stress) / h;
        }
        // Symmetric part, which the global solver expects.
        return 0.5 * (C + C.transpose());
    }

    /// Central finite-difference tangent at the steps h and h/2, symmetrized
    /// (Tangent::central_fd and Tangent::central_fallback).
    ///
    /// Starts from the tangent of the trial evaluation. Without fallback, column j takes the
    /// h/2 estimate when valid, else the h estimate, else zero. With fallback, it takes the
    /// h/2 estimate only when both estimates are valid, their relative gap is at most the
    /// validation tolerance and the h/2 estimate lies within that tolerance of the evaluation's
    /// column; otherwise it keeps the evaluation's column. A non-finite result returns the
    /// evaluation's tangent; otherwise ½(D + Dᵀ).
    ///
    /// \param eps_total             ε [-].
    /// \param state                 History at the start of the step.
    /// \param allow_secant_fallback Whether the evaluation's column is kept unless confirmed.
    /// \return D [F/L²].
    /// \throws fall_n::util::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 central_fd_tangent(
        const Vec6& eps_total,
        const KoBatheState3D& state,
        bool allow_secant_fallback) const
    {
        const auto secant_eval = evaluate_trial_(eps_total, state);
        Mat6 C = secant_eval.tangent;

        for (int j = 0; j < 6; ++j) {
            const double h = fd_step(eps_total[j]);
            const auto coarse = fd_column(eps_total, state, j, h);
            const auto fine =
                fd_column(eps_total, state, j, 0.5 * h);

            if (!coarse.valid && !fine.valid) {
                if (!allow_secant_fallback) {
                    C.col(j).setZero();
                }
                continue;
            }

            if (allow_secant_fallback && (!coarse.valid || !fine.valid)) {
                continue;
            }

            if (coarse.valid && fine.valid) {
                const double denom =
                    std::max(fine.column.norm(), std::numeric_limits<double>::epsilon());
                const double rel_gap =
                    (coarse.column - fine.column).norm() / denom;
                const Vec6 secant_column = secant_eval.tangent.col(j);
                const double secant_denom =
                    std::max(secant_column.norm(), std::numeric_limits<double>::epsilon());
                const double secant_gap =
                    (fine.column - secant_column).norm() / secant_denom;
                if (rel_gap <= numerical_tangent_validation_tol_) {
                    if (!allow_secant_fallback
                        || secant_gap <= numerical_tangent_validation_tol_)
                    {
                        C.col(j) = fine.column;
                    }
                } else if (!allow_secant_fallback) {
                    C.col(j) = fine.column;
                }
                continue;
            }

            C.col(j) = fine.valid ? fine.column : coarse.column;
        }

        if (!is_finite_mat_(C)) {
            return secant_eval.tangent;
        }
        return 0.5 * (C + C.transpose());
    }

    /// Text label of a solution mode, as the diagnostics print it.
    ///
    /// \param mode Solution mode.
    /// \return Its label from labels(KoBathe3DSolutionMode).
    [[nodiscard]] static std::string_view to_string(
        KoBathe3DSolutionMode mode) noexcept
    {
        return fall_n::util::to_string(mode);
    }

    /// Tangent of the selected Tangent mode at a trial strain.
    ///
    /// \param eps_total ε [-].
    /// \param state     History at the start of the step.
    /// \return D [F/L²].
    /// \throws fall_n::util::DomainError when the plastic return at ε did not converge.
    [[nodiscard]] Mat6 tangent_at(
        const Vec6& eps_total,
        const KoBatheState3D& state) const
    {
        switch (material_tangent_mode_) {
        case Tangent::secant:
            return evaluate_trial_(eps_total, state).tangent;
        case Tangent::forward_fd:
            return forward_fd_tangent(eps_total, state);
        case Tangent::central_fd:
            return central_fd_tangent(
                eps_total, state, /*allow_secant_fallback=*/false);
        case Tangent::
            central_fallback:
            return central_fd_tangent(
                eps_total, state, /*allow_secant_fallback=*/true);
        }
        return evaluate_trial_(eps_total, state).tangent;
    }

    /// Stress, tangent and state of one evaluation.
struct Evaluation {
        Vec6    stress;                          ///< σ, Voigt order [F/L²] in MPa.
        Mat6    tangent;                         ///< Tangent of the evaluation [F/L²].
        KoBatheState3D state_new;                ///< History after the evaluation.
        bool    plastic_return_converged{true};  ///< Whether the plastic return converged.
    };

    /// Full evaluation of the 3D law at a total strain from a given state
    /// [Ko-Bathe2026_NewConcreteMaterialModel].
    ///
    ///  1. ε^e = ε − ε^p and the secant stress σ = D_s(K_s, G_s)·ε^e − σ_id·(1, 1, 1, 0, 0, 0)
    ///     with the moduli of the stored peaks; the peaks advance to its octahedral invariants
    ///     and the secant stress is recomputed with the moduli of the advanced peaks.
    ///  2. Solution mode from those trial invariants: flow when σ_o < −atol and τ_o exceeds the
    ///     committed τ_o,peak by atol, tension when σ_o ≥ −atol, unloading otherwise.
    ///  3. Crack formation, with fewer than three cracks and σ₁ > atol, when crack_function_3d
    ///     > 0 or, under damage_secant, σ₁ ≥ f_t. damage_secant forms cracks in every
    ///     evaluation; constant_slope only with check_new_cracks. The normal follows the major
    ///     principal stress (see KoBathe3DOptions::multi_crack_angle for cracks 2 and 3), and
    ///     the anchor stores the normal stress, clamped per KoBathe3DOptions::anchor_ft, and the
    ///     normal elastic strain.
    ///  4. Crack update (update_cracks), the cracked tangent of K_c, G_c and the cracked secant
    ///     stress.
    ///  5. Flow: plastic_correction_3d, then cracks, tangent and stress at the corrected ε^p.
    ///     Tension and unloading: no_flow_update, whose stress, tangent and ε^e replace those of
    ///     step 4 when valid.
    /// The returned state stores ε, σ and the diagnostics of the update, and
    /// last_evaluation_diagnostics() receives a copy.
    ///
    /// \param eps_total        ε, total strain, Voigt order [-].
    /// \param state            History at the start of the evaluation; not modified.
    /// \param check_new_cracks Whether the constant-slope law may form cracks.
    /// \return Stress, tangent, advanced state and the convergence flag of the plastic return.
    [[nodiscard]] Evaluation evaluate(
        const Vec6& eps_total,
        const KoBatheState3D& state,
        bool check_new_cracks = true) const
    {
        KoBatheState3D st = state;
        const auto committed_crack_strain_max = st.crack_strain_max;

        // Elastic strain.
        Vec6 eps_elastic = eps_total - st.eps_plastic;

        // Principal decomposition, not used by the steps below.
        [[maybe_unused]] auto pd = principal_strains_3d(eps_elastic);

        // Fracturing moduli of the stored peaks.
        auto fm = fracture_moduli(st.sigma_o_peak, st.tau_o_peak);

        // Secant stress with the confinement stress σ_id on the three normal components.
        Mat6 Cc_sec = isotropic_3d_tangent(fm.Ks, fm.Gs);
        Vec6 sigma = Cc_sec * eps_elastic;
        sigma[0] -= fm.sigma_id;
        sigma[1] -= fm.sigma_id;
        sigma[2] -= fm.sigma_id;

        // Octahedral peaks advanced by the secant stress, then the secant stress of the
        // advanced peaks.
        auto oct = octahedral_3d(sigma);
        st.sigma_o_peak = std::min(st.sigma_o_peak, oct.sigma_o);
        st.tau_o_peak   = std::max(st.tau_o_peak,   oct.tau_o);

        fm = fracture_moduli(st.sigma_o_peak, st.tau_o_peak);
        Cc_sec = isotropic_3d_tangent(fm.Ks, fm.Gs);
        sigma = Cc_sec * eps_elastic;
        sigma[0] -= fm.sigma_id;
        sigma[1] -= fm.sigma_id;
        sigma[2] -= fm.sigma_id;

        // Tangent moduli.
        Mat6 Cc_tan = isotropic_3d_tangent(fm.Kc, fm.Gc);

        // Solution mode from the trial invariants.
        auto oct2 = octahedral_3d(sigma);
        st.last_sigma_o = oct2.sigma_o;
        st.last_tau_o = oct2.tau_o;
        const bool tensile_state = oct2.sigma_o >= -atol;
        const bool compressive_loading =
            oct2.sigma_o < -atol && oct2.tau_o > state.tau_o_peak + atol;
        st.last_branch =
            compressive_loading
                ? KoBathe3DSolutionMode::flow
                : (tensile_state
                       ? KoBathe3DSolutionMode::tension
                       : KoBathe3DSolutionMode::unloading);

        {
            // Crack formation: major principal stress and its direction.
            Mat3 S;
            S(0,0) = sigma[0]; S(0,1) = sigma[5]; S(0,2) = sigma[4];
            S(1,0) = sigma[5]; S(1,1) = sigma[1]; S(1,2) = sigma[3];
            S(2,0) = sigma[4]; S(2,1) = sigma[3]; S(2,2) = sigma[2];

            Eigen::SelfAdjointEigenSolver<Mat3> solver(S);
            Vec3 evals = solver.eigenvalues();     // ascending
            Mat3 evecs = solver.eigenvectors();

            const double s1_max = evals[2];        // largest principal stress
            const Vec3 n1_dir  = evecs.col(2);     // corresponding direction

            // Crack formation depends on the softening law.
            //  - constant_slope: only with check_new_cracks, that is, at commit. This law jumps
            //    the normal stiffness at formation (from E₀ to C_TS or η_N·E₀), and forming
            //    cracks inside Newton iterations gives a two-cycle that does not converge.
            //  - damage_secant: also in trial evaluations. Its secant starts near the elastic
            //    modulus at ê ≈ ε_TP and decays smoothly, so the response is continuous in the
            //    strain, and trial formation avoids the shock of many points cracking at once at
            //    commit, which leaves a large initial residual in the next step.
            // Trial cracks live in the returned state only and persist through commit.
            const bool allow_formation =
                check_new_cracks
                || crack_stabilization_.softening
                       == Softening::damage_secant;
            if (allow_formation && st.num_cracks < 3 && s1_max > atol) {
                double g = crack_function_3d(oct2.sigma_o, oct2.tau_o, oct2.cos3theta);
                // Rankine gate of the damage-secant law. The octahedral criterion fires at
                // σ₁ ≈ 1.32·f_t in uniaxial tension, an overshoot the envelope cannot sustain:
                // unloading it within the step sets off chains of formations that the solver
                // does not cross, and anchoring it overloads the section (about twice the lateral
                // stiffness). Forming the crack when σ₁ reaches f_t aligns the anchor with the
                // nominal envelope, so formation unloads nothing and adds no overstrength.
                const bool rankine_fire =
                    crack_stabilization_.softening
                            == Softening::damage_secant
                        && s1_max >= tension_softening().ft;
                if (g > 0.0 || rankine_fire) {
                    Vec3 normal = n1_dir.normalized();
                    bool form_crack = true;

                    if (options_.multi_crack_angle) {
                        // Fixed multi-directional cracking (de Borst and Nauta): the forming
                        // crack takes the actual principal direction, and only when that
                        // direction is at least the threshold angle away from every existing
                        // crack. Forced orthogonality cannot follow a rotating principal
                        // direction, which locks tension well above f_t. cos_max is the
                        // alignment with the closest existing crack, 0 without cracks, so the
                        // first crack always forms; a direction within the threshold of an
                        // existing crack is already represented by it.
                        double cos_max = 0.0;
                        for (int k = 0; k < st.num_cracks; ++k)
                            cos_max = std::max(
                                cos_max,
                                std::abs(normal.dot(st.crack_normals[k])));
                        form_crack = (cos_max <= crack_angle_threshold_cos_);
                    } else {
                        // Orthogonality with the existing cracks.
                        if (st.num_cracks == 1) {
                            // Principal direction without its component along crack 1.
                            const Vec3& n0 = st.crack_normals[0];
                            normal = (normal - normal.dot(n0) * n0).normalized();
                        } else if (st.num_cracks == 2) {
                            // Third crack normal to both existing cracks.
                            normal = st.crack_normals[0].cross(st.crack_normals[1]).normalized();
                        }
                    }

                    if (form_crack && normal.norm() > 0.5) {  // a zero projection forms no crack
                        const int ic_new = st.num_cracks;
                        st.crack_normals[ic_new] = normal;
                        // Formation anchor on the final plane (possibly made orthogonal): the
                        // current normal stress and normal elastic strain, so that the
                        // damage-secant envelope starts where the intact response left off.
                        const double sig_n = normal.dot(S * normal);
                        Mat3 Em;
                        Em(0, 0) = eps_elastic[0];
                        Em(1, 1) = eps_elastic[1];
                        Em(2, 2) = eps_elastic[2];
                        Em(1, 2) = Em(2, 1) = 0.5 * eps_elastic[3];
                        Em(0, 2) = Em(2, 0) = 0.5 * eps_elastic[4];
                        Em(0, 1) = Em(1, 0) = 0.5 * eps_elastic[5];
                        const double eps_n = normal.dot(Em * normal);
                        // Formation-anchor cap: the anchor of the continuity bridge does not
                        // exceed anchor_cap_ratio·f_t. A finite step lets σ₁ pass the threshold
                        // before the crack forms (a single-point probe reached 1.48·f_t), and
                        // anchoring the bridge there sustains an overstrength that the nominal
                        // envelope lacks. The clamp keeps anchors below f_t (multiaxial
                        // formations) and trims the overshoot; KoBathe3DOptions::anchor_ft =
                        // false keeps the unclamped anchor for comparison.
                        st.anchor_stress[ic_new] =
                            options_.anchor_ft
                                ? std::clamp(sig_n, 0.0,
                                             options_.anchor_cap_ratio *
                                                 tension_softening().ft)
                                : std::max(sig_n, 0.0);
                        st.anchor_strain[ic_new] = std::max(eps_n, 0.0);
                        st.num_cracks++;
                    }
                }
            }
        }

        // Crack strains, ratchet and closed flags.
        update_cracks(st, eps_elastic, committed_crack_strain_max);

        // Cracked tangent and cracked secant stress.
        Mat6 C_tangent = cracked_tangent_3d(Cc_tan, st);

        if (st.num_cracks > 0) {
            Mat6 Cc_sec_cracked = cracked_tangent_3d(Cc_sec, st);
            sigma = Cc_sec_cracked * eps_elastic;
            sigma[0] -= fm.sigma_id;
            sigma[1] -= fm.sigma_id;
            sigma[2] -= fm.sigma_id;
        }

        st.last_update_norm = 0.0;
        st.last_residual = 0.0;
        st.last_num_iter = 0;
        st.last_num_switches = 0;
        st.last_stabilized = true;

        // Plastic return in compressive flow, no-flow update otherwise.
        bool plastic_return_converged = true;
        if (st.last_branch == KoBathe3DSolutionMode::flow) {
            auto pl = plastic_correction_3d(eps_elastic, st.eps_plastic, st);
            plastic_return_converged = pl.converged;
            if (pl.plastic_active) {
                st.eps_plastic = pl.eps_plastic;
                st.ep1 = pl.ep1;
                st.ep2 = pl.ep2;
                st.ep3 = pl.ep3;

                eps_elastic = eps_total - st.eps_plastic;
                update_cracks(
                    st, eps_elastic, committed_crack_strain_max);
                C_tangent = cracked_tangent_3d(Cc_tan, st);
                sigma = Cc_sec * eps_elastic;
                sigma[0] -= fm.sigma_id;
                sigma[1] -= fm.sigma_id;
                sigma[2] -= fm.sigma_id;
                if (st.num_cracks > 0) {
                    Mat6 Cc_sec_cracked2 = cracked_tangent_3d(Cc_sec, st);
                    sigma = Cc_sec_cracked2 * eps_elastic;
                    sigma[0] -= fm.sigma_id;
                    sigma[1] -= fm.sigma_id;
                    sigma[2] -= fm.sigma_id;
                }
            }
        } else {
            auto no_flow = no_flow_update(
                eps_total,
                eps_elastic,
                state,
                st,
                fm,
                committed_crack_strain_max);
            st.last_update_norm =
                no_flow.coupling_update_norm;
            st.last_residual =
                no_flow.recovery_residual;
            st.last_num_iter =
                no_flow.stabilization_iterations;
            st.last_num_switches =
                no_flow.crack_state_switches;
            st.last_stabilized = no_flow.stabilized;
            if (no_flow.valid) {
                eps_elastic = no_flow.eps_elastic_final;
                sigma = no_flow.stress;
                C_tangent = no_flow.tangent;
            }
        }

        st.eps_committed = eps_total;
        st.sigma_committed = sigma;
        last_evaluation_diagnostics_.solution_mode = st.last_branch;
        last_evaluation_diagnostics_.trial_sigma_o = st.last_sigma_o;
        last_evaluation_diagnostics_.trial_tau_o = st.last_tau_o;
        last_evaluation_diagnostics_.no_flow_coupling_update_norm =
            st.last_update_norm;
        last_evaluation_diagnostics_.no_flow_recovery_residual =
            st.last_residual;
        last_evaluation_diagnostics_.no_flow_stabilization_iterations =
            st.last_num_iter;
        last_evaluation_diagnostics_.no_flow_crack_state_switches =
            st.last_num_switches;
        last_evaluation_diagnostics_.no_flow_stabilized =
            st.last_stabilized;

        return {sigma, C_tangent, st, plastic_return_converged};
    }

    /// Evaluation of a trial state for the global solver, with check_new_cracks = false.
    ///
    /// commit calls evaluate directly, so a state already accepted is never refused.
    ///
    /// \param eps_total ε, total strain, Voigt order [-].
    /// \param state     History at the start of the evaluation.
    /// \return The result of evaluate.
    /// \throws fall_n::util::DomainError when the plastic return to the uniaxial or the biaxial
    ///         surface did not converge, so that the solver shortens the step instead of using
    ///         that stress.
    [[nodiscard]] Evaluation evaluate_trial_(
        const Vec6& eps_total,
        const KoBatheState3D& state) const
    {
        auto result = evaluate(eps_total, state, /*check_new_cracks=*/false);
        if (!result.plastic_return_converged) {
            throw fall_n::util::DomainError(
                "KoBatheConcrete3D: the plastic return to the uniaxial or "
                "biaxial surface did not converge");
        }
        return result;
    }


public:

    /// Stress at a trial strain from an explicit state; the state is not modified.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] stress_type stress(
        const strain_type& strain,
        const state_type& alpha) const
    {
        auto result = evaluate_trial_(strain.components(), alpha);
        stress_type stress;
        stress.set_components(result.stress);
        return stress;
    }

    /// Tangent of the selected Tangent mode at a trial strain from an explicit state.
    ///
    /// \param strain Total strain ε [-].
    /// \param alpha  History at the start of the step.
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] tangent_type tangent(
        const strain_type& strain,
        const state_type& alpha) const
    {
        return tangent_at(strain.components(), alpha);
    }

    /// Advances an explicit state to an accepted strain, with crack formation allowed for both
    /// softening laws; never refuses the state.
    ///
    /// \param alpha  History, replaced by the history at `strain`.
    /// \param strain Accepted total strain ε [-].
    void commit(state_type& alpha, const strain_type& strain) const {
        alpha = evaluate(strain.components(), alpha, /*check_new_cracks=*/true).state_new;
    }

    /// Stress at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return σ [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] stress_type stress(const strain_type& strain) const {
        auto result = evaluate_trial_(strain.components(), state_);
        stress_type stress;
        stress.set_components(result.stress);
        return stress;
    }

    /// Tangent of the selected Tangent mode at a trial strain from the owned state.
    ///
    /// \param strain Total strain ε [-].
    /// \return D [F/L²] in MPa.
    /// \throws fall_n::util::DomainError when the plastic return did not converge.
    [[nodiscard]] tangent_type tangent(const strain_type& strain) const {
        return tangent_at(strain.components(), state_);
    }

    /// Advances the owned state to an accepted strain, as commit(alpha, strain).
    ///
    /// \param strain Accepted total strain ε [-].
    void commit(const strain_type& strain) {
        state_ = evaluate(strain.components(), state_, /*check_new_cracks=*/true).state_new;
    }

    /// Owned state, as the last commit(strain) or set_state left it.
    [[nodiscard]] const state_type& state() const {
        return state_;
    }

    /// Replaces the owned state, for the injection of a history from another model (FE² state
    /// transfer); models mat::InjectableLaw.
    ///
    /// \param s State to copy.
    void set_state(const state_type& s) {
        state_ = s;
    }

    /// Coefficients fitted from f'c.
    [[nodiscard]] const KoBatheParameters& parameters() const noexcept {
        return params_;
    }
    /// Crack regularization policy.
    [[nodiscard]] const KoBathe3DCrackStabilization&
    crack_stabilization() const noexcept
    {
        return crack_stabilization_;
    }
    /// Options as stored, with viscous_ratchet_beta clamped to [0, 1].
    [[nodiscard]] const KoBathe3DOptions& options() const noexcept
    {
        return options_;
    }

    /// f'c, compressive strength [F/L²] in MPa.
    [[nodiscard]] double compressive_strength() const noexcept { return params_.fc; }
    /// Initial Young's modulus E [F/L²] in MPa.
    [[nodiscard]] double young_modulus() const noexcept { return params_.E; }
    /// Initial Poisson's ratio ν [-].
    [[nodiscard]] double poisson_ratio() const noexcept { return params_.nu; }

    /// Selects Tangent::central_fallback (true) or Tangent::secant (false).
    ///
    /// \param flag Whether the finite-difference tangent with fallback is wanted.
    void set_consistent_tangent(bool flag) noexcept
    {
        material_tangent_mode_ = flag
            ? Tangent::
                central_fallback
            : Tangent::secant;
    }
    /// Whether the selected tangent is a finite-difference one (any mode but Tangent::secant).
    [[nodiscard]] bool consistent_tangent() const noexcept
    {
        return material_tangent_mode_
            != Tangent::secant;
    }
    /// Selects the tangent that tangent() returns.
    ///
    /// \param mode Tangent mode.
    void set_material_tangent_mode(Tangent mode) noexcept
    {
        material_tangent_mode_ = mode;
    }
    /// Selected tangent mode.
    [[nodiscard]] Tangent material_tangent_mode() const noexcept
    {
        return material_tangent_mode_;
    }
    /// Sets the finite-difference steps (see fd_step).
    ///
    /// \param rel_step Relative step [-], floored at 10⁻¹².
    /// \param abs_step Smallest step [-], floored at 10⁻¹⁴.
    void set_numerical_tangent_steps(double rel_step, double abs_step) noexcept
    {
        numerical_tangent_rel_step_ = std::max(rel_step, 1.0e-12);
        numerical_tangent_abs_step_ = std::max(abs_step, 1.0e-14);
    }
    /// Sets the relative agreement required of central-difference columns.
    ///
    /// \param tol Tolerance [-], floored at 0.
    void set_numerical_tangent_validation_tolerance(double tol) noexcept
    {
        numerical_tangent_validation_tol_ = std::max(tol, 0.0);
    }
    /// Relative agreement required of central-difference columns [-].
    [[nodiscard]] double numerical_tangent_validation_tolerance() const noexcept
    {
        return numerical_tangent_validation_tol_;
    }
    /// Sets the cap of the no-flow crack-state iterations.
    ///
    /// \param max_iters Cap [-], floored at 1.
    void set_no_flow_stabilization_max_iterations(int max_iters) noexcept
    {
        no_flow_stabilization_max_iterations_ = std::max(1, max_iters);
    }
    /// Cap of the no-flow crack-state iterations [-].
    [[nodiscard]] int no_flow_stabilization_max_iterations() const noexcept
    {
        return no_flow_stabilization_max_iterations_;
    }
    /// Diagnostics of the last evaluation, trial and perturbed ones included.
    [[nodiscard]] const LastEvaluationDiagnostics&
    last_evaluation_diagnostics() const noexcept
    {
        return last_evaluation_diagnostics_;
    }

    /// Law with the given coefficients, crack policy and options, and a virgin state.
    ///
    /// \param params              Coefficients, usually KoBatheParameters(f'c, …).
    /// \param crack_stabilization Crack policy; the stabilized preset by default.
    /// \param options             Switches; viscous_ratchet_beta is clamped to [0, 1].
    explicit KoBathe3D(
        KoBatheParameters params,
        KoBathe3DCrackStabilization crack_stabilization =
            KoBathe3DCrackStabilization::stabilized_default(),
        KoBathe3DOptions options = {})
        : params_(std::move(params))
        , crack_stabilization_(crack_stabilization)
        , options_(normalized_options_(options))
        , crack_angle_threshold_cos_(crack_angle_cos(
              options_.crack_angle_threshold_deg))
    {}

    /// Law from f'c alone, with the default t_p, G_f and l_b of KoBatheParameters.
    ///
    /// \param fc_MPa              f'c, compressive strength, positive [F/L²] in MPa.
    /// \param crack_stabilization Crack policy; the stabilized preset by default.
    /// \param options             Switches.
    explicit KoBathe3D(
        double fc_MPa,
        KoBathe3DCrackStabilization crack_stabilization =
            KoBathe3DCrackStabilization::stabilized_default(),
        KoBathe3DOptions options = {})
        : KoBathe3D(
            KoBatheParameters(fc_MPa), crack_stabilization, options) {}

    /// Law for f'c = 30 MPa with the stabilized crack policy and the default options.
    KoBathe3D()
        : KoBathe3D(
            KoBatheParameters(30.0),
            KoBathe3DCrackStabilization::stabilized_default())
    {}

    ~KoBathe3D() = default;  ///< Defaulted; the law holds values only.
    /// Copies the coefficients, the crack policy, the options and the owned state.
    KoBathe3D(const KoBathe3D&)               = default;
    /// Moves the coefficients, the crack policy, the options and the owned state.
    KoBathe3D(KoBathe3D&&) noexcept            = default;
    /// Copies the coefficients, the crack policy, the options and the owned state.
    KoBathe3D& operator=(const KoBathe3D&)     = default;
    /// Moves the coefficients, the crack policy, the options and the owned state.
    KoBathe3D& operator=(KoBathe3D&&) noexcept = default;

    /// Prints f'c, the elastic constants, t_p with f_t, the crack policy, the crack count and
    /// the last solution mode of the owned state.
    ///
    /// \param os Stream to write to.
    /// \param m  Law to describe.
    /// \return `os`.
    friend std::ostream& operator<<(std::ostream& os, const KoBathe3D& m) {
        os << "KoBatheConcrete3D(f'c = " << m.params_.fc << " MPa)\n"
           << "  Ke = " << m.params_.Ke << " MPa,  Ge = " << m.params_.Ge << " MPa\n"
           << "  E  = " << m.params_.E << " MPa,  ν  = " << m.params_.nu << "\n"
           << "  tp = " << m.params_.tp << "  (ft = " << m.params_.tp * m.params_.fc << " MPa)\n"
           << "  crack_stab = {eta_N=" << m.crack_stabilization_.eta_N
           << ", eta_S=" << m.crack_stabilization_.eta_S
           << ", smooth=" << (m.crack_stabilization_.smooth_closure ? "yes" : "no")
           << ", delta=" << m.crack_stabilization_.closure_strain
           << "}\n"
           << "  Cracks: " << m.state_.num_cracks << "\n"
           << "  Last mode: "
           << KoBathe3D::to_string(m.state_.last_branch)
           << "  (trial sigma_o=" << m.state_.last_sigma_o
           << ", trial tau_o=" << m.state_.last_tau_o << ")\n";
        return os;
    }
};

// KoBathe3D models the constitutive concepts Law, InelasticLaw, DrivenLaw and InjectableLaw.
static_assert(
    Law<KoBathe3D>,
    "KoBatheConcrete3D must satisfy ConstitutiveRelation");

static_assert(
    InelasticLaw<KoBathe3D>,
    "KoBatheConcrete3D must satisfy InelasticConstitutiveRelation");

static_assert(
    DrivenLaw<KoBathe3D>,
    "KoBatheConcrete3D must satisfy ExternallyStateDrivenConstitutiveRelation");

static_assert(
    InjectableLaw<KoBathe3D>,
    "KoBatheConcrete3D must satisfy ExternallyStateInjectable");

}  // namespace fall_n::mat


#endif // FN_KO_BATHE_CONCRETE_3D_HH
