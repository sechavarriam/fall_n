#ifndef FALL_N_FRACTURE_CRACK_SHEAR_TRANSFER_LAW_HH
#define FALL_N_FRACTURE_CRACK_SHEAR_TRANSFER_LAW_HH

/// \file
/// Shear retention across a smeared or cohesive crack: the fraction β of the elastic shear
/// stiffness that a crack keeps as a function of its opening, its closure, the damage, the
/// transverse reinforcement and the compression of a crossing strut. Provides the law selector
/// mat::CrackShearTransferLawKind, its parameters mat::ShearRetention, its input
/// mat::CrackShearTransferInput and the functions admissible, opening_floor, retention_floor
/// and retention [RotsBlaauwendraad1989_CrackModels] [Walraven1981_AggregateInterlock].

#include <array>
#include <algorithm>
#include <cmath>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::mat {

/// Shape of the retention floor β_floor that retention_floor evaluates.
///
/// Every kind uses β₀ = ShearRetention::residual_ratio. The kinds other than `constant`
/// start from the opening floor β_o(w) of opening_floor.
enum class CrackShearTransferLawKind {
    /// β_floor = β₀, independent of the opening and of the closure.
    constant,
    /// β_floor = β_o(w), the exponential transition from β₀ to β_∞ as the crack opens.
    exponential,
    /// β_o(w) raised toward a closed-crack target while the normal strain across the crack
    /// is compressive (re-contact of the crack faces).
    closure_gated,
    /// β_o(w) plus a constant floor from the transverse reinforcement, capped at 1.
    stirrup_floor
};

/// Text label of each shear transfer law kind (see fall_n::util::Label).
///
/// \return One row per enumerator, in value order.
[[nodiscard]] constexpr std::array<fall_n::util::Label<CrackShearTransferLawKind>, 4> labels(CrackShearTransferLawKind) noexcept
{
    using enum CrackShearTransferLawKind;
    return {{{constant, "constant_residual"},
             {exponential, "opening_exponential"},
             {closure_gated, "compression_gated_opening"},
             {stirrup_floor, "stirrup_informed"}}};
}
static_assert(fall_n::util::is_complete(labels(CrackShearTransferLawKind{})));

/// Text label of a shear transfer law kind, as written to run manifests and output files.
///
/// \param kind Law kind to name.
/// \return The label of `kind` from labels(CrackShearTransferLawKind).
[[nodiscard]] constexpr std::string_view to_string(CrackShearTransferLawKind kind) noexcept
{
    return fall_n::util::to_string(kind);
}

/// Parameters of the crack shear retention law.
///
/// Every ratio is a fraction of the elastic shear modulus G. The quantities named "strain"
/// share the unit of CrackShearTransferInput: a strain [-] for a smeared crack band, a length
/// [L] when the caller passes a displacement jump (cohesive crack). admissible clamps every
/// field to its admissible range before use, so a caller may pass raw values.
struct ShearRetention {
    /// Shape of the floor; the default decays with the opening.
    CrackShearTransferLawKind kind{
        CrackShearTransferLawKind::exponential};
    /// β₀, retention at zero opening, and the constant floor of the `constant` kind [-].
    double residual_ratio{0.20};
    /// β_∞, retention that the opening floor approaches at large opening [-].
    double large_opening_ratio{0.20};
    /// w_d, opening at which β_o has covered 1 − 1/e of the way from β₀ to β_∞.
    double opening_decay_strain{1.0};
    /// g, fraction of the gap 1 − β_o that a fully closed crack recovers (`closure_gated`) [-].
    double closure_shear_gain{1.0};
    /// β_max, upper bound of the closed-crack target (`closure_gated`) [-].
    double max_closed_ratio{1.0};
    /// c, multiple of the cracking strain below which the closure reference stops shrinking
    /// with the opening (`closure_gated`) [-].
    double closure_scale{1.0};
    /// β_st, floor added by the transverse reinforcement (`stirrup_floor`) [-].
    ///
    /// Typically ρ_v·f_yv/τ_ref, with ρ_v the transverse reinforcement ratio, f_yv its yield
    /// stress and τ_ref a reference shear stress of the concrete. It does not decay with the
    /// opening, because the stirrups bridge the crack whether it is open or closed.
    double stirrup_floor_ratio{0.0};
    /// ε_sh, magnitude of the minimum principal strain at which the strut shield is fully
    /// engaged [-]. Zero disables the shield.
    ///
    /// The shield raises the retention while the current state is a compressed strut. It reads
    /// the minimum principal strain of the current state, not the strain across the stored
    /// crack normal, because under splitting that normal strain stays tensile and the
    /// `closure_gated` gate never opens. The cohesive crack law passes no strut strain, so the
    /// shield is inactive there, and its derivative
    /// fall_n::xfem::retained_crack_shear_ratio_differential does not contain the shield term.
    double shield_strain{0.0};
    /// β_sh, retention reached when the strut shield is fully engaged [-].
    double shield_ratio{1.0};
};

/// State of the crack at which the retention is evaluated.
///
/// The opening, normal and cracking measures share one unit: strains [-] for a smeared crack
/// band, lengths [L] for a cohesive crack whose caller passes the normal displacement jump.
struct CrackShearTransferInput {
    /// w, opening of the crack; negative values count as zero.
    double opening_strain{0.0};
    /// ε_n, signed normal measure across the crack, negative when the faces are pressed together.
    double normal_strain{0.0};
    /// d, scalar damage of the material point [-]; the retention never falls below 1 − d.
    double damage{0.0};
    /// ε_cr = f_t/E, strain at crack onset (f_t/K_n, a length, for a cohesive crack).
    double cracking_strain{0.0};
    /// ε_III, minimum principal strain of the current state [-], negative in a compressed
    /// strut. Only the strut shield reads it; zero leaves the retention unchanged.
    double strut_strain{0.0};
};

}  // namespace fall_n::mat

namespace fall_n::mat::detail {

/// Cubic smoothstep S(t) = 3t² − 2t³ of the value clamped to [0, 1].
///
/// S rises from 0 to 1 with zero slope at both ends, so a gate built on it is C¹.
///
/// \param value Argument t, any real number [-].
/// \return S(clamp(t, 0, 1)) in [0, 1].
[[nodiscard]] inline double smoothstep(double value) noexcept
{
    const double t = std::clamp(value, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

}  // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Clamps every parameter of the shear retention law to its admissible range.
///
/// The ratios β₀, β_∞, β_max and β_sh go to [10⁻⁸, 1], so that the retained shear modulus stays
/// positive. g and β_st go to [0, 1]. w_d and c get the lower bound 10⁻¹², which keeps the
/// divisions finite, and ε_sh gets the lower bound 0. `kind` is kept.
///
/// \param parameters Raw parameters, taken by value.
/// \return The clamped parameters.
[[nodiscard]] inline ShearRetention
admissible(
    ShearRetention parameters) noexcept
{
    parameters.residual_ratio =
        std::clamp(parameters.residual_ratio, 1.0e-8, 1.0);
    parameters.large_opening_ratio =
        std::clamp(parameters.large_opening_ratio, 1.0e-8, 1.0);
    parameters.opening_decay_strain =
        std::max(parameters.opening_decay_strain, 1.0e-12);
    parameters.closure_shear_gain =
        std::clamp(parameters.closure_shear_gain, 0.0, 1.0);
    parameters.max_closed_ratio =
        std::clamp(parameters.max_closed_ratio, 1.0e-8, 1.0);
    parameters.closure_scale =
        std::max(parameters.closure_scale, 1.0e-12);
    parameters.stirrup_floor_ratio =
        std::clamp(parameters.stirrup_floor_ratio, 0.0, 1.0);
    parameters.shield_strain =
        std::max(parameters.shield_strain, 0.0);
    parameters.shield_ratio =
        std::clamp(parameters.shield_ratio, 1.0e-8, 1.0);
    return parameters;
}

/// Opening floor β_o(w), the retention of an open crack as a function of its opening alone.
///
/// β_o(w) = β_∞ + (β₀ − β_∞)·exp(−w/w_d), with w = max(opening_strain, 0). The floor equals β₀
/// at w = 0 and tends to β_∞ as the crack opens, the decay of aggregate interlock with the
/// crack width [Walraven1981_AggregateInterlock]. It returns β₀ when w = 0 or when β_∞ and β₀
/// differ by at most 10⁻¹⁴. The kind is not read: callers that want the `constant` law use
/// retention_floor.
///
/// \param raw_parameters Law parameters, clamped by admissible before use.
/// \param input          Crack state; only opening_strain is read.
/// \return β_o in [10⁻⁸, 1] [-].
[[nodiscard]] inline double opening_floor(
    const ShearRetention& raw_parameters,
    const CrackShearTransferInput& input) noexcept
{
    const auto parameters =
        admissible(raw_parameters);
    const double opening = std::max(input.opening_strain, 0.0);
    if (opening <= 0.0 ||
        std::abs(parameters.large_opening_ratio -
                 parameters.residual_ratio) <= 1.0e-14) {
        return parameters.residual_ratio;
    }

    const double transition =
        std::exp(-opening / parameters.opening_decay_strain);
    return parameters.large_opening_ratio +
           (parameters.residual_ratio - parameters.large_opening_ratio) *
               transition;
}

/// Retention floor β_floor of the selected kind, before damage and the strut shield.
///
///  - `constant`: β_floor = β₀.
///  - `exponential`: β_floor = β_o(w).
///  - `stirrup_floor`: β_floor = min(1, β_o(w) + β_st), with no closure gate.
///  - `closure_gated`: β_floor = β_o(w) while ε_n ≥ 0. While ε_n < 0, with the reference
///    r = max(w, c·max(ε_cr, 10⁻¹⁴)), the closure s = S(−ε_n/r) and the closed target
///    β_c = min(β_max, β_o + g·(1 − β_o)), β_floor = β_o + (β_c − β_o)·s. The face contact
///    is complete once the compressive normal strain reaches the opening (or c·ε_cr for a
///    barely opened crack). S is detail::smoothstep.
///
/// \param raw_parameters Law parameters, clamped by admissible before use.
/// \param input          Crack state; strut_strain and damage are not read.
/// \return β_floor in [10⁻⁸, 1] [-].
[[nodiscard]] inline double retention_floor(
    const ShearRetention& raw_parameters,
    const CrackShearTransferInput& input) noexcept
{
    const auto parameters =
        admissible(raw_parameters);
    if (parameters.kind ==
        CrackShearTransferLawKind::constant) {
        return parameters.residual_ratio;
    }

    const double open_floor =
        opening_floor(parameters, input);
    if (parameters.kind == CrackShearTransferLawKind::stirrup_floor) {
        // The stirrups bridge the crack whether it is open or closed, so this kind has no
        // compression gate.
        return std::min(1.0,
                        open_floor + parameters.stirrup_floor_ratio);
    }
    if (parameters.kind !=
        CrackShearTransferLawKind::closure_gated) {
        return open_floor;
    }

    if (input.normal_strain >= 0.0) {
        return open_floor;
    }

    const double reference_strain = std::max(
        input.opening_strain,
        parameters.closure_scale *
            std::max(input.cracking_strain, 1.0e-14));
    if (reference_strain <= 1.0e-14) {
        return open_floor;
    }

    const double closure =
        detail::smoothstep((-input.normal_strain) / reference_strain);
    const double closed_target = std::min(
        parameters.max_closed_ratio,
        open_floor + parameters.closure_shear_gain * (1.0 - open_floor));
    return open_floor + (closed_target - open_floor) * closure;
}

/// Retained shear fraction β, the factor that multiplies the elastic shear modulus G.
///
/// β_b = max(β_floor, clamp(1 − d, 10⁻⁸, 1)): the floor of retention_floor bounds the loss
/// that the damage d alone would give. With the strut shield armed (ε_sh > 0) and a compressed
/// strut (ε_III < 0), the engagement e = S(−ε_III/ε_sh) moves β toward max(β_sh, β_b):
/// β = β_b + (max(β_sh, β_b) − β_b)·e. Otherwise β = β_b. The shield never lowers β.
///
/// \param raw_parameters Law parameters, clamped by admissible before use.
/// \param input          Crack state.
/// \return β in [10⁻⁸, 1] [-].
[[nodiscard]] inline double retention(
    const ShearRetention& raw_parameters,
    const CrackShearTransferInput& input) noexcept
{
    const auto parameters =
        admissible(raw_parameters);
    const double intact_ratio =
        std::clamp(1.0 - input.damage, 1.0e-8, 1.0);
    const double base = std::max(
        retention_floor(parameters, input),
        intact_ratio);
    if (parameters.shield_strain <= 0.0 ||
        input.strut_strain >= 0.0) {
        return base;
    }
    const double engagement = detail::smoothstep(
        -input.strut_strain /
        parameters.shield_strain);
    const double target =
        std::max(parameters.shield_ratio, base);
    return base + (target - base) * engagement;
}

}  // namespace fall_n::mat

#endif // FALL_N_FRACTURE_CRACK_SHEAR_TRANSFER_LAW_HH
