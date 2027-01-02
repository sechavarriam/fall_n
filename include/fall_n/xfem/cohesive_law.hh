// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Cohesive law of the XFEM crack surface: scalar damage in the effective separation with linear
/// or two-line softening, a contact penalty in closure, retained shear and a shear cap, with
/// secant, consistent or finite-difference tangents and the crack-band choice of the stiffness
/// [HillerborgModeerPetersson1976_FictitiousCrack], [Wells2001_StrongDiscontinuityCohesive],
/// [BazantOh1983_CrackBandConcrete].

#include <fall_n/Error.hh>
#include <fall_n/xfem/jump.hh>
#include <fall_n/mat/ShearRetention.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>

namespace fall_n::xfem {

/// Tangent that evaluate_cohesive_law returns in CohesiveResponse::tangent.
enum class CohesiveTangent {
    /// The secant matrix k_n n nᵀ + k_t (I − n nᵀ), with k_n and k_t as in
    /// evaluate_cohesive_law.
    secant,
    /// The closed-form derivative ∂t/∂⟦u⟧, with the derivatives of the damage on loading, of
    /// the retained shear ratio and of the shear cap.
    consistent,
    /// Central differences of the secant-mode traction with the fixed step
    /// h = max(10⁻⁹, 10⁻⁶ max(|⟦u⟧|, f_t/K_n, 10⁻⁹)) [L], kept even when not finite.
    fd,
    /// As fd, but the secant matrix replaces a difference quotient that is not finite.
    fd_fallback
};

/// Shape of the softening branch. For both shapes the area under the whole traction–separation
/// curve, elastic ramp included, is G_f.
enum class CohesiveSoftening {
    /// One line from f_t at δ₀ to zero at δ_f = 2 G_f / f_t
    /// [HillerborgModeerPetersson1976_FictitiousCrack].
    linear,
    /// Two lines with a kink at the separation kink_factor · G_f / f_t and the traction
    /// kink_ratio · f_t. With the default values it is the two-line softening curve of concrete
    /// of Petersson (1981), with the kink at f_t / 3 and 0.8 G_f / f_t and full separation at
    /// 3.6 G_f / f_t as δ₀ tends to zero.
    two_line
};

/// Parameters of the cohesive law, in consistent units (MN and m in the RC models).
///
/// The softening is linear or two-line (CohesiveSoftening).
/// validate_cohesive_law checks the parameters at every evaluation.
struct CohesiveParameters {
    /// K_n, initial normal stiffness [F/L³]. The separation at peak traction is δ₀ = f_t/K_n.
    double normal_stiffness{1.0};
    /// K_s, initial shear stiffness [F/L³].
    double shear_stiffness{1.0};
    /// f_t, tensile strength, the peak normal traction [F/L²].
    double tensile_strength{1.0};
    /// G_f, fracture energy, the area under the traction–separation curve [F/L].
    double fracture_energy{1.0};
    /// β, weight of the slip in δ_eff = √(⟨δ_n⟩² + β²|δ_t|²) [-], ≥ 0.
    double mode_mixity_weight{1.0};
    /// K_c, penalty stiffness of a negative opening, t_n = K_c δ_n [F/L³].
    double contact_stiffness{1.0};
    /// Floor of the retained shear ratio, in [0, 1] [-]. It raises the residual and
    /// large-opening ratios of shear_retention.
    double residual_shear{0.0};
    /// Cap on the norm of the tangential traction |t_t| [F/L²], infinite for none.
    double shear_cap{std::numeric_limits<double>::infinity()};
    /// Tangent returned by the law (default secant).
    CohesiveTangent tangent_mode{CohesiveTangent::secant};
    /// Retained shear ratio β_s of mat::retention, which multiplies K_s.
    ///
    /// The law passes the positive opening ⟨δ_n⟩ [L] as the opening strain, δ_n as the normal
    /// strain and δ₀ as the cracking strain, so the decay length w_d and the closure reference
    /// are lengths here. The default (exponential, with zero ratios) gives
    /// β_s = max(1 − d, residual_shear), floored at 10⁻⁸.
    mat::ShearRetention shear_retention{.kind = mat::RetentionKind::exponential,
                                        .residual_ratio = 0.0,
                                        .large_opening_ratio = 0.0,
                                        .opening_decay_strain = 1.0,
                                        .closure_shear_gain = 1.0,
                                        .max_closed_ratio = 1.0,
                                        .closure_scale = 1.0};
    /// Shape of the softening branch (default linear). Only two_line reads kink_ratio and
    /// kink_factor.
    CohesiveSoftening softening{CohesiveSoftening::linear};
    /// ψ, traction at the kink over f_t [-], in (0, 1) for two_line.
    double kink_ratio{1.0 / 3.0};
    /// Separation at the kink over G_f/f_t [-], so that δ_k = kink_factor · G_f/f_t.
    double kink_factor{0.8};
};

/// Corners of the traction–separation envelope: the peak f_t at δ₀, the kink ψ f_t at δ_k and
/// zero traction from δ_f on. For linear softening δ_k = δ_f and ψ = 0.
struct CohesiveEnvelope {
    /// δ₀ = f_t/K_n, separation at the peak traction [L].
    double delta_0{0.0};
    /// δ_k, separation at the kink [L].
    double delta_k{0.0};
    /// δ_f, separation at zero traction [L].
    double delta_f{0.0};
    /// ψ, traction at the kink over f_t [-], the same quantity as CohesiveParameters::kink_ratio.
    double kink_ratio{0.0};
};

/// Corners of the envelope of the law `p`.
///
/// Linear softening has δ_f = 2 G_f/f_t. For two_line, δ_k = kink_factor · G_f/f_t and δ_f
/// follows from the area of the envelope,
///     G_f = f_t/2 · (δ_k − ψ δ₀ + ψ δ_f).
///
/// \pre K_n > 0, f_t > 0 and, for two_line, ψ > 0 (not checked here,
///      validate_cohesive_law checks them)
[[nodiscard]] inline CohesiveEnvelope cohesive_envelope(const CohesiveParameters& p) noexcept
{
    const double delta0 = p.tensile_strength / p.normal_stiffness;
    if (p.softening == CohesiveSoftening::linear) {
        const double deltaf = 2.0 * p.fracture_energy / p.tensile_strength;
        return {.delta_0 = delta0, .delta_k = deltaf, .delta_f = deltaf, .kink_ratio = 0.0};
    }

    // The area under the envelope equals G_f, G_f = f_t/2 · (δ_k − ψ δ₀ + ψ δ_f), which gives
    // δ_f once the kink is fixed.
    const double psi = p.kink_ratio;
    const double delta_kink = p.kink_factor * p.fracture_energy / p.tensile_strength;
    const double deltaf =
        (2.0 * p.fracture_energy / p.tensile_strength - delta_kink + psi * delta0) / psi;
    return {.delta_0 = delta0, .delta_k = delta_kink, .delta_f = deltaf, .kink_ratio = psi};
}

/// History of a cohesive point.
struct CohesiveCrackVariables {
    /// κ, the largest effective separation δ_eff reached [L]. The damage is a function of κ.
    double max_separation{0.0};
};

/// Response of the cohesive law at one point: traction, secant, tangent, history and damage.
struct CohesiveResponse {
    /// t, cohesive traction in the global frame [F/L²].
    Eigen::Vector3d traction = Eigen::Vector3d::Zero();
    /// Secant matrix with t = secant · ⟦u⟧ [F/L³].
    Eigen::Matrix3d secant = Eigen::Matrix3d::Zero();
    /// Tangent of CohesiveParameters::tangent_mode [F/L³].
    Eigen::Matrix3d tangent = Eigen::Matrix3d::Zero();
    /// History after this evaluation, κ' = max(κ, δ_eff), stored only when the step commits.
    CohesiveCrackVariables variables{};
    /// δ_eff at the evaluated jump [L].
    double separation{0.0};
    /// d(κ') in [0, 1] [-].
    double damage{0.0};
};

/// Checks the parameters of the cohesive law.
///
/// \throws fall_n::Error of kind input when K_n, K_s, f_t, G_f or K_c is not positive, β < 0,
///         residual_shear is outside [0, 1] or shear_cap is not positive; for linear softening
///         when δ₀ ≥ δ_f; for two_line when ψ is outside (0, 1) or δ₀ < δ_k < δ_f fails
inline void validate_cohesive_law(const CohesiveParameters& p)
{
    if (p.normal_stiffness <= 0.0 || p.shear_stiffness <= 0.0 || p.tensile_strength <= 0.0 ||
        p.fracture_energy <= 0.0 || p.contact_stiffness <= 0.0 || p.mode_mixity_weight < 0.0 ||
        p.residual_shear < 0.0 || p.residual_shear > 1.0 || !(p.shear_cap > 0.0)) {
        throw Error{ErrorKind::input,
                    "fall_n::xfem::validate_cohesive_law: requires positive stiffness, "
                    "positive strength/energy, non-negative mode mixity, and a "
                    "residual shear fraction in [0,1]."};
    }

    if (p.softening == CohesiveSoftening::linear) {
        const double delta0 = p.tensile_strength / p.normal_stiffness;
        const double deltaf = 2.0 * p.fracture_energy / p.tensile_strength;
        if (!(delta0 < deltaf)) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::validate_cohesive_law: Linear cohesive softening needs "
                        "delta0 < deltaf. Increase fracture energy or reduce initial "
                        "stiffness/strength."};
        }
        return;
    }

    if (!(p.kink_ratio > 0.0 && p.kink_ratio < 1.0)) {
        throw Error{ErrorKind::input,
                    "fall_n::xfem::validate_cohesive_law: Two-line cohesive softening needs a "
                    "kink stress ratio strictly between 0 and 1."};
    }
    const auto envelope = cohesive_envelope(p);
    if (!(envelope.delta_0 < envelope.delta_k && envelope.delta_k < envelope.delta_f)) {
        throw Error{
            ErrorKind::input,
            "fall_n::xfem::validate_cohesive_law: Two-line cohesive softening needs "
            "delta0 < delta_kink < deltaf. Increase the initial stiffness or revise the kink "
            "opening factor."};
    }
}

/// Damage d(κ) of the envelope, written as t = (1 − d) K_n κ.
///
/// d = 0 for κ ≤ δ₀ and 1 for κ ≥ δ_f. In between, for linear softening
///     d = δ_f (κ − δ₀) / (κ (δ_f − δ₀)),
/// and for two_line d = 1 − r(κ) δ₀/κ, with r the envelope traction over f_t, linear on each
/// branch.
///
/// \param p      parameters of the law
/// \param kappa  κ, the largest effective separation [L]
/// \throws fall_n::Error of kind input for invalid parameters (validate_cohesive_law)
[[nodiscard]] inline double cohesive_damage(const CohesiveParameters& p, double kappa)
{
    validate_cohesive_law(p);

    const auto envelope = cohesive_envelope(p);
    const double delta0 = envelope.delta_0;
    const double deltaf = envelope.delta_f;
    if (kappa <= delta0) {
        return 0.0;
    }
    if (kappa >= deltaf) {
        return 1.0;
    }

    if (p.softening == CohesiveSoftening::linear) {
        // Scalar cohesive damage: t = (1 − d) K_n κ follows the linear softening
        // envelope from f_t at δ₀ to zero at δ_f.
        return deltaf * (kappa - delta0) / (kappa * (deltaf - delta0));
    }

    // Same damage form on the two-line envelope: (1 − d) K_n κ equals the envelope
    // traction r f_t.
    const double psi = envelope.kink_ratio;
    const double delta_kink = envelope.delta_k;
    const double traction_ratio = kappa <= delta_kink
                                      ? 1.0 - (1.0 - psi) * (kappa - delta0) / (delta_kink - delta0)
                                      : psi * (deltaf - kappa) / (deltaf - delta_kink);
    return 1.0 - traction_ratio * delta0 / kappa;
}

/// Derivative dd/dκ of cohesive_damage [1/L], zero outside (δ₀, δ_f).
///
/// \throws fall_n::Error of kind input for invalid parameters (validate_cohesive_law)
[[nodiscard]] inline double cohesive_damage_slope(const CohesiveParameters& p, double kappa)
{
    validate_cohesive_law(p);

    const auto envelope = cohesive_envelope(p);
    const double delta0 = envelope.delta_0;
    const double deltaf = envelope.delta_f;
    if (kappa <= delta0 || kappa >= deltaf) {
        return 0.0;
    }
    if (p.softening == CohesiveSoftening::linear) {
        return deltaf * delta0 / ((deltaf - delta0) * kappa * kappa);
    }

    // d = 1 − r(κ) δ₀/κ with r linear on each branch, so dd/dκ = δ₀ (r − κ r')/κ² and
    // r − κ r' is constant on each branch.
    const double psi = envelope.kink_ratio;
    const double delta_kink = envelope.delta_k;
    const double branch_constant = kappa <= delta_kink
                                       ? 1.0 + (1.0 - psi) * delta0 / (delta_kink - delta0)
                                       : psi * deltaf / (deltaf - delta_kink);
    return delta0 * branch_constant / (kappa * kappa);
}

/// Energy per unit area that the envelope has dissipated at a point with the history κ [F/L].
///
///     Γ(κ) = ∫₀^κ t(s) ds − ½ κ t(κ),
/// the work of the envelope t up to κ less the energy that an unloading along the secant to
/// the origin returns. Γ = 0 for κ ≤ δ₀ and Γ = G_f for κ ≥ δ_f. For linear softening
///     Γ = G_f (κ − δ₀) / (δ_f − δ₀),
/// and for two_line Γ = ½ (f_t κ − t δ₀) on the first branch and
/// ½ (f_t δ₀ + (1 + ψ) f_t (δ_k − δ₀) + ψ f_t (κ − δ_k) − t δ_k) on the second
/// [HillerborgModeerPetersson1976_FictitiousCrack].
///
/// It is the energy that the law has dissipated in an opening in mode I. In mixed mode it is
/// that energy when the shear follows the same damage, that is K_s = β² K_n with the default
/// shear_retention, residual_shear = 0 and no shear_cap; otherwise it is the part of the normal
/// envelope alone.
///
/// \param p      parameters of the law
/// \param kappa  κ, the largest effective separation reached [L]
/// \throws fall_n::Error of kind input for invalid parameters (validate_cohesive_law)
[[nodiscard]] inline double cohesive_dissipation(const CohesiveParameters& p, double kappa)
{
    validate_cohesive_law(p);

    const auto envelope = cohesive_envelope(p);
    const double delta0 = envelope.delta_0;
    const double deltaf = envelope.delta_f;
    if (kappa <= delta0) {
        return 0.0;
    }
    if (kappa >= deltaf) {
        return p.fracture_energy;
    }
    if (p.softening == CohesiveSoftening::linear) {
        return p.fracture_energy * ((kappa - delta0) / (deltaf - delta0));
    }

    // Two lines: the envelope traction t on the branch of κ, then the work of the envelope up
    // to κ, triangle and trapezoids, less ½ κ t.
    const double ft = p.tensile_strength;
    const double psi = envelope.kink_ratio;
    const double delta_kink = envelope.delta_k;
    if (kappa <= delta_kink) {
        const double t = ft * (1.0 - (1.0 - psi) * (kappa - delta0) / (delta_kink - delta0));
        return 0.5 * (ft * kappa - t * delta0);
    }
    const double t = psi * ft * (deltaf - kappa) / (deltaf - delta_kink);
    return 0.5 * (ft * delta0 + (1.0 + psi) * ft * (delta_kink - delta0) +
                  psi * ft * (kappa - delta_kink) - t * delta_kink);
}

/// Cohesive parameters whose initial stiffness is that of a band of width h of the bulk material.
///
/// K_n = s E/h, K_s = s G/h and K_c = s_c E/h, each floored at 10⁻¹², with
/// h = max(characteristic_length, 10⁻¹²) [BazantOh1983_CrackBandConcrete]. The other members
/// keep their defaults (linear softening, secant tangent, no shear cap).
///
/// \param elastic_modulus          E [F/L²]
/// \param shear_modulus            G [F/L²]
/// \param tensile_strength         f_t [F/L²]
/// \param fracture_energy          G_f [F/L]
/// \param characteristic_length    h, band width [L]
/// \param penalty_scale            s, factor of the normal and shear stiffness [-]
/// \param mode_mixity_weight       β [-]
/// \param compression_scale        s_c, factor of the contact stiffness [-]
/// \param residual_shear_fraction  floor of the retained shear ratio [-]
[[nodiscard]] inline CohesiveParameters make_crack_band(double elastic_modulus,
                                                        double shear_modulus,
                                                        double tensile_strength,
                                                        double fracture_energy,
                                                        double characteristic_length,
                                                        double penalty_scale = 1.0,
                                                        double mode_mixity_weight = 1.0,
                                                        double compression_scale = 1.0,
                                                        double residual_shear_fraction = 0.0)
{
    const double length = std::max(characteristic_length, 1.0e-12);
    return {
        .normal_stiffness = std::max(penalty_scale * elastic_modulus / length, 1.0e-12),
        .shear_stiffness = std::max(penalty_scale * shear_modulus / length, 1.0e-12),
        .tensile_strength = tensile_strength,
        .fracture_energy = fracture_energy,
        .mode_mixity_weight = mode_mixity_weight,
        .contact_stiffness = std::max(compression_scale * elastic_modulus / length, 1.0e-12),
        .residual_shear = residual_shear_fraction,
    };
}

} // namespace fall_n::xfem

namespace fall_n::xfem::detail {

/// Retained shear ratio β_s and its gradient with respect to the jump.
struct ShearSlope {
    /// β_s [-].
    double ratio{0.0};
    /// ∂β_s/∂⟦u⟧ [1/L].
    Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
};

/// β_s of mat::retention for the inputs the cohesive law passes, with its gradient ∂β_s/∂⟦u⟧.
///
/// It repeats retention for the opening ⟨δ_n⟩ as the opening strain, δ_n as the normal strain,
/// δ₀ as the cracking strain and no strut shield, and differentiates the active branch: the
/// exponential opening floor, the stirrup floor (flat once capped at 1), the closure-gated
/// smoothstep and the intact ratio 1 − d. β_s = max(floor, clamp(1 − d, 10⁻⁸, 1)), and the
/// gradient is the one of the larger term.
///
/// \param p                parameters of the law
/// \param split            the jump split along the unit normal
/// \param damage           d [-]
/// \param damage_gradient  ∂d/∂⟦u⟧ [1/L], zero off loading
[[nodiscard]] inline ShearSlope shear_slope(const CohesiveParameters& p,
                                            const Jump& split,
                                            double damage,
                                            const Eigen::Vector3d& damage_gradient)
{
    auto raw_retention = p.shear_retention;
    raw_retention.residual_ratio = std::max(raw_retention.residual_ratio, p.residual_shear);
    raw_retention.large_opening_ratio =
        std::max(raw_retention.large_opening_ratio, p.residual_shear);
    const auto parameters = mat::admissible(raw_retention);

    const Eigen::Vector3d& n = split.normal;
    const double opening = std::max(split.opening, 0.0);
    const Eigen::Vector3d opening_gradient = split.opening > 0.0 ? n : Eigen::Vector3d::Zero();

    double open_floor = parameters.residual_ratio;
    Eigen::Vector3d open_floor_grad = Eigen::Vector3d::Zero();
    if (parameters.kind != mat::RetentionKind::constant && opening > 0.0 &&
        std::abs(parameters.large_opening_ratio - parameters.residual_ratio) > 1.0e-14) {
        const double transition = std::exp(-opening / parameters.opening_decay_strain);
        open_floor = parameters.large_opening_ratio +
                     (parameters.residual_ratio - parameters.large_opening_ratio) * transition;
        open_floor_grad = (parameters.large_opening_ratio - parameters.residual_ratio) *
                          transition / parameters.opening_decay_strain * opening_gradient;
    }

    double floor = open_floor;
    Eigen::Vector3d floor_gradient = open_floor_grad;
    if (parameters.kind == mat::RetentionKind::stirrup_floor) {
        // The stirrup contribution is a constant added to the open floor
        // and the sum is capped at one. Below the cap the floor keeps the
        // slope of the open floor, and on the cap it is flat.
        const double stirrup_floor = open_floor + parameters.stirrup_floor_ratio;
        if (stirrup_floor > 1.0) {
            floor = 1.0;
            floor_gradient = Eigen::Vector3d::Zero();
        } else {
            floor = stirrup_floor;
        }
    }
    if (parameters.kind == mat::RetentionKind::closure_gated && split.opening < 0.0) {
        const double reference_floor =
            parameters.closure_scale *
            std::max(p.tensile_strength / std::max(p.normal_stiffness, 1.0e-12), 1.0e-14);
        const bool tracks_opening = opening > reference_floor;
        const double reference = tracks_opening ? opening : reference_floor;
        if (reference > 1.0e-14) {
            const Eigen::Vector3d reference_grad =
                tracks_opening ? opening_gradient : Eigen::Vector3d::Zero();
            const double q = (-split.opening) / reference;
            const double t = std::clamp(q, 0.0, 1.0);
            const double closure = t * t * (3.0 - 2.0 * t);
            Eigen::Vector3d closure_gradient = Eigen::Vector3d::Zero();
            if (q > 0.0 && q < 1.0) {
                const Eigen::Vector3d q_gradient =
                    -n / reference + split.opening * reference_grad / (reference * reference);
                closure_gradient = (6.0 * t - 6.0 * t * t) * q_gradient;
            }

            const double uncapped_target =
                open_floor + parameters.closure_shear_gain * (1.0 - open_floor);
            const bool target_capped = uncapped_target >= parameters.max_closed_ratio;
            const double closed_target =
                target_capped ? parameters.max_closed_ratio : uncapped_target;
            Eigen::Vector3d target_grad = Eigen::Vector3d::Zero();
            if (!target_capped) {
                target_grad = (1.0 - parameters.closure_shear_gain) * open_floor_grad;
            }
            floor = open_floor + (closed_target - open_floor) * closure;
            floor_gradient = open_floor_grad + (target_grad - open_floor_grad) * closure +
                             (closed_target - open_floor) * closure_gradient;
        }
    }

    const double intact_ratio = std::clamp(1.0 - damage, 1.0e-8, 1.0);
    Eigen::Vector3d intact_gradient = Eigen::Vector3d::Zero();
    if (1.0 - damage > 1.0e-8 && 1.0 - damage < 1.0) {
        intact_gradient = -damage_gradient;
    }
    if (floor >= intact_ratio) {
        return {.ratio = floor, .gradient = floor_gradient};
    }
    return {.ratio = intact_ratio, .gradient = intact_gradient};
}

} // namespace fall_n::xfem::detail

namespace fall_n::xfem {

/// Cohesive traction, secant and tangent at a jump, from the committed history `variables`.
///
/// With ⟦u⟧ = δ_n n + δ_t, δ_eff = √(⟨δ_n⟩² + β²|δ_t|²), κ' = max(κ, δ_eff) and d = d(κ'),
///     t = k_n δ_n n + k_t δ_t,
/// where k_n = (1 − d) K_n for δ_n ≥ 0 and K_c for δ_n < 0 (contact without damage), and
/// k_t = min(β_s K_s, τ_max/|δ_t|) with β_s from mat::retention and τ_max the shear cap
/// [HillerborgModeerPetersson1976_FictitiousCrack], [Wells2001_StrongDiscontinuityCohesive].
/// The tangent follows CohesiveParameters::tangent_mode. The consistent tangent differentiates
/// d along δ_eff only on loading (δ_eff + 10⁻¹⁴ max(κ', δ_eff, 1) ≥ κ).
///
/// \param p                parameters of the law
/// \param variables        committed history κ
/// \param crack_normal     n, of any non-zero length
/// \param normal_opening   δ_n [L]
/// \param tangential_jump  δ_t [L]. A component along n adds to the opening.
/// \throws fall_n::Error of kind input for invalid parameters or a normal of length ≤ 10⁻¹⁴
[[nodiscard]] inline CohesiveResponse evaluate_cohesive_law(const CohesiveParameters& p,
                                                            const CohesiveCrackVariables& variables,
                                                            const Eigen::Vector3d& crack_normal,
                                                            double normal_opening,
                                                            const Eigen::Vector3d& tangential_jump)
{
    validate_cohesive_law(p);
    const auto split = split_jump(crack_normal, normal_opening * detail::unit_normal(crack_normal) +
                                                    tangential_jump);
    const Eigen::Vector3d& n = split.normal;

    CohesiveResponse out{};
    out.separation = effective_separation(split.opening, split.slip, p.mode_mixity_weight);
    out.variables.max_separation = std::max(variables.max_separation, out.separation);
    out.damage = cohesive_damage(p, out.variables.max_separation);

    const double normal_scale =
        split.opening >= 0.0 ? (1.0 - out.damage) * p.normal_stiffness : p.contact_stiffness;
    auto shear_transfer = p.shear_retention;
    shear_transfer.residual_ratio = std::max(shear_transfer.residual_ratio, p.residual_shear);
    shear_transfer.large_opening_ratio =
        std::max(shear_transfer.large_opening_ratio, p.residual_shear);
    const double shear_ratio =
        mat::retention(shear_transfer, {.opening_strain = std::max(split.opening, 0.0),
                                        .normal_strain = split.opening,
                                        .damage = out.damage,
                                        .cracking_strain = p.tensile_strength /
                                                           std::max(p.normal_stiffness, 1.0e-12)});
    const double shear_scale = shear_ratio * p.shear_stiffness;
    const double slip = split.slip.norm();
    const double shear_cap_scale = std::isfinite(p.shear_cap) && slip > 1.0e-14
                                       ? std::min(shear_scale, p.shear_cap / slip)
                                       : shear_scale;

    out.traction = normal_scale * split.opening * n + shear_cap_scale * split.slip;
    out.secant = normal_scale * (n * n.transpose()) +
                 shear_cap_scale * (Eigen::Matrix3d::Identity() - n * n.transpose());
    out.tangent = out.secant;

    if (p.tangent_mode == CohesiveTangent::consistent) {
        const Eigen::Matrix3d P = Eigen::Matrix3d::Identity() - n * n.transpose();
        const double loading_tol =
            1.0e-14 * std::max({out.variables.max_separation, out.separation, 1.0});
        const bool damage_loading = out.separation + loading_tol >= variables.max_separation;
        Eigen::Vector3d damage_gradient = Eigen::Vector3d::Zero();
        if (damage_loading && out.separation > 1.0e-14) {
            const double positive_opening = std::max(split.opening, 0.0);
            const Eigen::Vector3d separation_grad =
                (positive_opening / out.separation) * n +
                (p.mode_mixity_weight * p.mode_mixity_weight / out.separation) * split.slip;
            damage_gradient =
                cohesive_damage_slope(p, out.variables.max_separation) * separation_grad;
        }

        if (split.opening >= 0.0) {
            const Eigen::Vector3d normal_grad =
                p.normal_stiffness * ((1.0 - out.damage) * n - split.opening * damage_gradient);
            out.tangent = n * normal_grad.transpose();
        } else {
            out.tangent = p.contact_stiffness * (n * n.transpose());
        }

        const bool shear_cap_active =
            std::isfinite(p.shear_cap) && slip > 1.0e-14 && p.shear_cap / slip < shear_scale;
        if (shear_cap_active) {
            out.tangent += (p.shear_cap / slip) * P - (p.shear_cap / (slip * slip * slip)) *
                                                          (split.slip * split.slip.transpose());
        } else {
            const auto slope = detail::shear_slope(p, split, out.damage, damage_gradient);
            out.tangent +=
                p.shear_stiffness * (slope.ratio * P + split.slip * slope.gradient.transpose());
        }
    } else if (p.tangent_mode != CohesiveTangent::secant) {
        auto p_secant = p;
        p_secant.tangent_mode = CohesiveTangent::secant;

        const Eigen::Vector3d jump = split.opening * n + split.slip;
        const double h = std::max(
            1.0e-9, 1.0e-6 * std::max({jump.norm(),
                                       p.tensile_strength / std::max(p.normal_stiffness, 1.0e-12),
                                       1.0e-9}));
        Eigen::Matrix3d K = Eigen::Matrix3d::Zero();
        bool finite = true;
        for (Eigen::Index column = 0; column < 3; ++column) {
            Eigen::Vector3d perturb = Eigen::Vector3d::Zero();
            perturb[column] = h;
            const auto plus_split = split_jump(crack_normal, jump + perturb);
            const auto minus_split = split_jump(crack_normal, jump - perturb);
            const auto plus = evaluate_cohesive_law(p_secant, variables, crack_normal,
                                                    plus_split.opening, plus_split.slip);
            const auto minus = evaluate_cohesive_law(p_secant, variables, crack_normal,
                                                     minus_split.opening, minus_split.slip);
            const Eigen::Vector3d derivative = (plus.traction - minus.traction) / (2.0 * h);
            finite = finite && derivative.allFinite();
            K.col(column) = derivative;
        }

        if (finite || p.tangent_mode == CohesiveTangent::fd) {
            out.tangent = K;
        }
    }
    return out;
}

/// History to store when the step commits, the variables of `response`.
[[nodiscard]] inline CohesiveCrackVariables
next_cohesive_variables(const CohesiveResponse& response) noexcept
{
    return response.variables;
}

} // namespace fall_n::xfem
