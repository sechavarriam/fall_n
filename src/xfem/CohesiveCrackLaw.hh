#ifndef FALL_N_XFEM_COHESIVE_CRACK_LAW_HH
#define FALL_N_XFEM_COHESIVE_CRACK_LAW_HH

#include "CrackKinematics.hh"
#include <fall_n/mat/ShearRetention.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fall_n::xfem {

enum class CohesiveTangent {
    secant,
    consistent,
    fd,
    fd_fallback
};

// Forma de la rama de ablandamiento. En las dos el area bajo la curva
// traccion-separacion completa, incluida la rampa elastica, es fracture_energy.
enum class CohesiveSoftening {
    // Una recta de f_t en delta0 a cero en deltaf = 2 Gf / f_t.
    linear,
    // Dos rectas con un quiebre en la separacion
    // softening_kink_opening_factor * Gf / f_t y la traccion
    // softening_kink_stress_ratio * f_t. Con los valores por defecto es la
    // curva de Petersson (1981): quiebre en f_t / 3 y 0.8 Gf / f_t, y
    // separacion completa en 3.6 Gf / f_t cuando delta0 tiende a cero.
    two_line
};

struct CohesiveParameters {
    double normal_stiffness{1.0};
    double shear_stiffness{1.0};
    double tensile_strength{1.0};
    double fracture_energy{1.0};
    double mode_mixity_weight{1.0};
    double contact_stiffness{1.0};
    double residual_shear{0.0};
    double shear_cap{std::numeric_limits<double>::infinity()};
    CohesiveTangent tangent_mode{
        CohesiveTangent::secant};
    mat::ShearRetention shear_retention{
        .kind = mat::CrackShearTransferLawKind::
            exponential,
        .residual_ratio = 0.0,
        .large_opening_ratio = 0.0,
        .opening_decay_strain = 1.0,
        .closure_shear_gain = 1.0,
        .max_closed_ratio = 1.0,
        .closure_scale = 1.0};
    // Los tres campos siguientes solo los lee la forma two_line. El valor
    // por defecto (linear) deja la ley historica bit a bit.
    CohesiveSoftening softening{CohesiveSoftening::linear};
    double kink_ratio{1.0 / 3.0};
    double kink_factor{0.8};
};

// Puntos de la envolvente traccion-separacion: pico en delta0, quiebre en
// delta_kink con traccion kink_stress_ratio * f_t y separacion completa en
// deltaf. En la forma linear el quiebre coincide con deltaf.
struct CohesiveSofteningEnvelope {
    double delta_0{0.0};
    double delta_k{0.0};
    double delta_f{0.0};
    double kink_ratio{0.0};
};

[[nodiscard]] inline CohesiveSofteningEnvelope cohesive_softening_envelope(
    const CohesiveParameters& p) noexcept
{
    const double delta0 = p.tensile_strength / p.normal_stiffness;
    if (p.softening == CohesiveSoftening::linear) {
        const double deltaf = 2.0 * p.fracture_energy / p.tensile_strength;
        return {.delta_0 = delta0,
                .delta_k = deltaf,
                .delta_f = deltaf,
                .kink_ratio = 0.0};
    }

    // Area bajo la envolvente igual a Gf:
    //   Gf = f_t / 2 * (delta_kink - psi * delta0 + psi * deltaf),
    // de donde sale deltaf una vez fijado el quiebre.
    const double psi = p.kink_ratio;
    const double delta_kink =
        p.kink_factor * p.fracture_energy /
        p.tensile_strength;
    const double deltaf =
        (2.0 * p.fracture_energy / p.tensile_strength - delta_kink +
         psi * delta0) /
        psi;
    return {.delta_0 = delta0,
            .delta_k = delta_kink,
            .delta_f = deltaf,
            .kink_ratio = psi};
}

struct CohesiveCrackState {
    double max_separation{0.0};
};

struct CohesiveCrackResponse {
    Eigen::Vector3d traction = Eigen::Vector3d::Zero();
    Eigen::Matrix3d secant = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d tangent = Eigen::Matrix3d::Zero();
    CohesiveCrackState state{};
    double separation{0.0};
    double damage{0.0};
};

inline void validate_bilinear_cohesive_law(
    const CohesiveParameters& p)
{
    if (p.normal_stiffness <= 0.0 || p.shear_stiffness <= 0.0 ||
        p.tensile_strength <= 0.0 || p.fracture_energy <= 0.0 ||
        p.contact_stiffness <= 0.0 || p.mode_mixity_weight < 0.0 ||
        p.residual_shear < 0.0 ||
        p.residual_shear > 1.0 ||
        !(p.shear_cap > 0.0)) {
        throw std::invalid_argument(
            "BilinearCohesiveLawParameters requires positive stiffness, "
            "positive strength/energy, non-negative mode mixity, and a "
            "residual shear fraction in [0,1].");
    }

    if (p.softening == CohesiveSoftening::linear) {
        const double delta0 = p.tensile_strength / p.normal_stiffness;
        const double deltaf = 2.0 * p.fracture_energy / p.tensile_strength;
        if (!(delta0 < deltaf)) {
            throw std::invalid_argument(
                "Bilinear cohesive law needs delta0 < deltaf. Increase "
                "fracture energy or reduce initial stiffness/strength.");
        }
        return;
    }

    if (!(p.kink_ratio > 0.0 &&
          p.kink_ratio < 1.0)) {
        throw std::invalid_argument(
            "Two-line cohesive softening needs a kink stress ratio strictly "
            "between 0 and 1.");
    }
    const auto envelope = cohesive_softening_envelope(p);
    if (!(envelope.delta_0 < envelope.delta_k &&
          envelope.delta_k < envelope.delta_f)) {
        throw std::invalid_argument(
            "Two-line cohesive softening needs delta0 < delta_kink < deltaf. "
            "Increase the initial stiffness or revise the kink opening "
            "factor.");
    }
}

[[nodiscard]] inline double cohesive_damage_from_history(
    const CohesiveParameters& p,
    double kappa)
{
    validate_bilinear_cohesive_law(p);

    const auto envelope = cohesive_softening_envelope(p);
    const double delta0 = envelope.delta_0;
    const double deltaf = envelope.delta_f;
    if (kappa <= delta0) {
        return 0.0;
    }
    if (kappa >= deltaf) {
        return 1.0;
    }

    if (p.softening == CohesiveSoftening::linear) {
        // Standard scalar cohesive damage: t = (1-d) K delta follows the
        // linear softening envelope from tensile_strength at delta0 to zero
        // at deltaf.
        return deltaf * (kappa - delta0) / (kappa * (deltaf - delta0));
    }

    // Same damage format on the two-line envelope: (1-d) K kappa equals the
    // envelope traction, written as a fraction of tensile_strength.
    const double psi = envelope.kink_ratio;
    const double delta_kink = envelope.delta_k;
    const double traction_ratio =
        kappa <= delta_kink
            ? 1.0 - (1.0 - psi) * (kappa - delta0) / (delta_kink - delta0)
            : psi * (deltaf - kappa) / (deltaf - delta_kink);
    return 1.0 - traction_ratio * delta0 / kappa;
}

[[nodiscard]] inline double cohesive_damage_history_derivative(
    const CohesiveParameters& p,
    double kappa)
{
    validate_bilinear_cohesive_law(p);

    const auto envelope = cohesive_softening_envelope(p);
    const double delta0 = envelope.delta_0;
    const double deltaf = envelope.delta_f;
    if (kappa <= delta0 || kappa >= deltaf) {
        return 0.0;
    }
    if (p.softening == CohesiveSoftening::linear) {
        return deltaf * delta0 / ((deltaf - delta0) * kappa * kappa);
    }

    // d = 1 - r(kappa) delta0 / kappa with r linear on each branch, so
    // dd/dkappa = delta0 (r - kappa r') / kappa^2 and r - kappa r' is
    // constant on each branch.
    const double psi = envelope.kink_ratio;
    const double delta_kink = envelope.delta_k;
    const double branch_constant =
        kappa <= delta_kink
            ? 1.0 + (1.0 - psi) * delta0 / (delta_kink - delta0)
            : psi * deltaf / (deltaf - delta_kink);
    return delta0 * branch_constant / (kappa * kappa);
}

[[nodiscard]] inline CohesiveParameters
make_crack_band_consistent_cohesive_law(
    double elastic_modulus,
    double shear_modulus,
    double tensile_strength,
    double fracture_energy,
    double characteristic_length,
    double penalty_scale = 1.0,
    double mode_mixity_weight = 1.0,
    double compression_stiffness_scale = 1.0,
    double residual_shear_fraction = 0.0)
{
    const double length = std::max(characteristic_length, 1.0e-12);
    return {
        .normal_stiffness =
            std::max(penalty_scale * elastic_modulus / length, 1.0e-12),
        .shear_stiffness =
            std::max(penalty_scale * shear_modulus / length, 1.0e-12),
        .tensile_strength = tensile_strength,
        .fracture_energy = fracture_energy,
        .mode_mixity_weight = mode_mixity_weight,
        .contact_stiffness = std::max(
            compression_stiffness_scale * elastic_modulus / length,
            1.0e-12),
        .residual_shear = residual_shear_fraction,
    };
}

[[nodiscard]] inline double n_per_mm_to_mn_per_m(double value) noexcept
{
    return 1.0e-3 * value;
}

[[nodiscard]] inline CohesiveParameters
make_metre_jump_crack_band_consistent_cohesive_law_from_mpa_n_per_mm(
    double elastic_modulus_mpa,
    double shear_modulus_mpa,
    double tensile_strength_mpa,
    double fracture_energy_n_per_mm,
    double characteristic_length_m,
    double penalty_scale = 1.0,
    double mode_mixity_weight = 1.0,
    double compression_stiffness_scale = 1.0,
    double residual_shear_fraction = 0.0)
{
    // Global solid models in fall_n use coordinates and displacement jumps in
    // metres while retaining MPa as MN/m^2 for stresses. Therefore Gf must be
    // converted from the concrete-literature convention N/mm to MN/m. This
    // keeps delta_f = 2 Gf / f_t in metres and prevents an accidental 1000x
    // ductility/stiffness shift in XFEM interface laws.
    return make_crack_band_consistent_cohesive_law(
        elastic_modulus_mpa,
        shear_modulus_mpa,
        tensile_strength_mpa,
        n_per_mm_to_mn_per_m(fracture_energy_n_per_mm),
        characteristic_length_m,
        penalty_scale,
        mode_mixity_weight,
        compression_stiffness_scale,
        residual_shear_fraction);
}

}  // namespace fall_n::xfem

namespace fall_n::xfem::detail {

struct ShearSlope {
    double ratio{0.0};
    Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
};

[[nodiscard]] inline ShearSlope
shear_slope(
    const CohesiveParameters& p,
    const Jump& split,
    double damage,
    const Eigen::Vector3d& damage_gradient)
{
    auto raw_shear_transfer = p.shear_retention;
    raw_shear_transfer.residual_ratio =
        std::max(raw_shear_transfer.residual_ratio, p.residual_shear);
    raw_shear_transfer.large_opening_ratio = std::max(
        raw_shear_transfer.large_opening_ratio,
        p.residual_shear);
    const auto parameters =
        mat::admissible(
            raw_shear_transfer);

    const Eigen::Vector3d& n = split.normal;
    const double opening = std::max(split.opening, 0.0);
    const Eigen::Vector3d opening_gradient =
        split.opening > 0.0 ? n : Eigen::Vector3d::Zero();

    double open_floor = parameters.residual_ratio;
    Eigen::Vector3d open_floor_gradient = Eigen::Vector3d::Zero();
    if (parameters.kind !=
        mat::CrackShearTransferLawKind::constant &&
        opening > 0.0 &&
        std::abs(parameters.large_opening_ratio -
                 parameters.residual_ratio) > 1.0e-14) {
        const double transition =
            std::exp(-opening / parameters.opening_decay_strain);
        open_floor =
            parameters.large_opening_ratio +
            (parameters.residual_ratio - parameters.large_opening_ratio) *
                transition;
        open_floor_gradient =
            (parameters.large_opening_ratio - parameters.residual_ratio) *
            transition / parameters.opening_decay_strain *
            opening_gradient;
    }

    double floor = open_floor;
    Eigen::Vector3d floor_gradient = open_floor_gradient;
    if (parameters.kind ==
        mat::CrackShearTransferLawKind::stirrup_floor) {
        // The stirrup contribution is a constant added to the open floor
        // and the sum is capped at one. Below the cap the floor keeps the
        // slope of the open floor, and on the cap it is flat.
        const double stirrup_floor =
            open_floor + parameters.stirrup_floor_ratio;
        if (stirrup_floor > 1.0) {
            floor = 1.0;
            floor_gradient = Eigen::Vector3d::Zero();
        } else {
            floor = stirrup_floor;
        }
    }
    if (parameters.kind ==
            mat::CrackShearTransferLawKind::
                closure_gated &&
        split.opening < 0.0) {
        const double reference_floor =
            parameters.closure_scale *
            std::max(
                p.tensile_strength /
                    std::max(p.normal_stiffness, 1.0e-12),
                1.0e-14);
        const bool reference_tracks_opening = opening > reference_floor;
        const double reference =
            reference_tracks_opening ? opening : reference_floor;
        if (reference > 1.0e-14) {
            const Eigen::Vector3d reference_gradient =
                reference_tracks_opening ? opening_gradient
                                         : Eigen::Vector3d::Zero();
            const double q = (-split.opening) / reference;
            const double t = std::clamp(q, 0.0, 1.0);
            const double closure = t * t * (3.0 - 2.0 * t);
            Eigen::Vector3d closure_gradient = Eigen::Vector3d::Zero();
            if (q > 0.0 && q < 1.0) {
                const Eigen::Vector3d q_gradient =
                    -n / reference +
                    split.opening * reference_gradient /
                        (reference * reference);
                closure_gradient = (6.0 * t - 6.0 * t * t) * q_gradient;
            }

            const double uncapped_closed_target =
                open_floor +
                parameters.closure_shear_gain * (1.0 - open_floor);
            const bool target_capped =
                uncapped_closed_target >= parameters.max_closed_ratio;
            const double closed_target =
                target_capped ? parameters.max_closed_ratio
                              : uncapped_closed_target;
            Eigen::Vector3d closed_target_gradient =
                Eigen::Vector3d::Zero();
            if (!target_capped) {
                closed_target_gradient =
                    (1.0 - parameters.closure_shear_gain) *
                    open_floor_gradient;
            }
            floor =
                open_floor + (closed_target - open_floor) * closure;
            floor_gradient =
                open_floor_gradient +
                (closed_target_gradient - open_floor_gradient) * closure +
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

}  // namespace fall_n::xfem::detail

namespace fall_n::xfem {

[[nodiscard]] inline CohesiveCrackResponse evaluate_bilinear_cohesive_law(
    const CohesiveParameters& p,
    const CohesiveCrackState& state,
    const Eigen::Vector3d& crack_normal,
    double normal_opening,
    const Eigen::Vector3d& tangential_jump)
{
    validate_bilinear_cohesive_law(p);
    const auto split = split_jump(
        crack_normal,
        normal_opening * detail::unit_normal(crack_normal) +
            tangential_jump);
    const Eigen::Vector3d& n = split.normal;

    CohesiveCrackResponse out{};
    out.separation = effective_separation(
        split.opening,
        split.slip,
        p.mode_mixity_weight);
    out.state.max_separation = std::max(
        state.max_separation,
        out.separation);
    out.damage = cohesive_damage_from_history(
        p,
        out.state.max_separation);

    const double normal_scale =
        split.opening >= 0.0 ? (1.0 - out.damage) * p.normal_stiffness
                                    : p.contact_stiffness;
    auto shear_transfer = p.shear_retention;
    shear_transfer.residual_ratio =
        std::max(shear_transfer.residual_ratio, p.residual_shear);
    shear_transfer.large_opening_ratio = std::max(
        shear_transfer.large_opening_ratio,
        p.residual_shear);
    const double shear_ratio =
        mat::retention(
            shear_transfer,
            {.opening_strain = std::max(split.opening, 0.0),
             .normal_strain = split.opening,
             .damage = out.damage,
             .cracking_strain =
                 p.tensile_strength / std::max(p.normal_stiffness, 1.0e-12)});
    const double shear_scale = shear_ratio * p.shear_stiffness;
    const double slip = split.slip.norm();
    const double shear_cap_scale =
        std::isfinite(p.shear_cap) && slip > 1.0e-14
            ? std::min(shear_scale, p.shear_cap / slip)
            : shear_scale;

    out.traction =
        normal_scale * split.opening * n +
        shear_cap_scale * split.slip;
    out.secant =
        normal_scale * (n * n.transpose()) +
        shear_cap_scale *
            (Eigen::Matrix3d::Identity() - n * n.transpose());
    out.tangent = out.secant;

    if (p.tangent_mode == CohesiveTangent::consistent) {
        const Eigen::Matrix3d P =
            Eigen::Matrix3d::Identity() - n * n.transpose();
        const double loading_tol = 1.0e-14 * std::max(
            {out.state.max_separation,
             out.separation,
             1.0});
        const bool damage_loading =
            out.separation + loading_tol >=
            state.max_separation;
        Eigen::Vector3d damage_gradient = Eigen::Vector3d::Zero();
        if (damage_loading && out.separation > 1.0e-14) {
            const double positive_opening =
                std::max(split.opening, 0.0);
            const Eigen::Vector3d separation_gradient =
                (positive_opening / out.separation) * n +
                (p.mode_mixity_weight * p.mode_mixity_weight /
                 out.separation) *
                    split.slip;
            damage_gradient =
                cohesive_damage_history_derivative(
                    p,
                    out.state.max_separation) *
                separation_gradient;
        }

        if (split.opening >= 0.0) {
            const Eigen::Vector3d normal_scalar_gradient =
                p.normal_stiffness *
                ((1.0 - out.damage) * n -
                 split.opening * damage_gradient);
            out.tangent =
                n * normal_scalar_gradient.transpose();
        } else {
            out.tangent =
                p.contact_stiffness * (n * n.transpose());
        }

        const bool shear_cap_active =
            std::isfinite(p.shear_cap) &&
            slip > 1.0e-14 &&
            p.shear_cap / slip < shear_scale;
        if (shear_cap_active) {
            out.tangent +=
                (p.shear_cap / slip) * P -
                (p.shear_cap / (slip * slip * slip)) *
                    (split.slip *
                     split.slip.transpose());
        } else {
            const auto shear_differential =
                detail::shear_slope(
                    p,
                    split,
                    out.damage,
                    damage_gradient);
            out.tangent +=
                p.shear_stiffness *
                (shear_differential.ratio * P +
                 split.slip *
                     shear_differential.gradient.transpose());
        }
    } else if (p.tangent_mode != CohesiveTangent::secant) {
        auto secant_parameters = p;
        secant_parameters.tangent_mode =
            CohesiveTangent::secant;

        const Eigen::Vector3d jump =
            split.opening * n + split.slip;
        const double h = std::max(
            1.0e-9,
            1.0e-6 * std::max(
                {jump.norm(),
                 p.tensile_strength /
                     std::max(p.normal_stiffness, 1.0e-12),
                 1.0e-9}));
        Eigen::Matrix3d K = Eigen::Matrix3d::Zero();
        bool finite = true;
        for (Eigen::Index column = 0; column < 3; ++column) {
            Eigen::Vector3d perturb = Eigen::Vector3d::Zero();
            perturb[column] = h;
            const auto plus_split =
                split_jump(crack_normal, jump + perturb);
            const auto minus_split =
                split_jump(crack_normal, jump - perturb);
            const auto plus = evaluate_bilinear_cohesive_law(
                secant_parameters,
                state,
                crack_normal,
                plus_split.opening,
                plus_split.slip);
            const auto minus = evaluate_bilinear_cohesive_law(
                secant_parameters,
                state,
                crack_normal,
                minus_split.opening,
                minus_split.slip);
            const Eigen::Vector3d derivative =
                (plus.traction - minus.traction) / (2.0 * h);
            finite = finite && derivative.allFinite();
            K.col(column) = derivative;
        }

        if (finite ||
            p.tangent_mode ==
                CohesiveTangent::fd) {
            out.tangent = K;
        }
    }
    return out;
}

[[nodiscard]] inline CohesiveCrackState advance_bilinear_cohesive_state(
    const CohesiveCrackResponse& response) noexcept
{
    return response.state;
}

} // namespace fall_n::xfem

#endif // FALL_N_XFEM_COHESIVE_CRACK_LAW_HH
