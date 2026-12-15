#ifndef FALL_N_FRACTURE_CRACK_SHEAR_TRANSFER_LAW_HH
#define FALL_N_FRACTURE_CRACK_SHEAR_TRANSFER_LAW_HH

#include <array>
#include <algorithm>
#include <cmath>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::mat {

enum class CrackShearTransferLawKind {
    constant,
    exponential,
    closure_gated,
    stirrup_floor
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<CrackShearTransferLawKind>, 4> labels(CrackShearTransferLawKind) noexcept
{
    using enum CrackShearTransferLawKind;
    return {{{constant, "constant_residual"},
             {exponential, "opening_exponential"},
             {closure_gated, "compression_gated_opening"},
             {stirrup_floor, "stirrup_informed"}}};
}
static_assert(fall_n::util::is_complete(labels(CrackShearTransferLawKind{})));

[[nodiscard]] constexpr std::string_view to_string(CrackShearTransferLawKind kind) noexcept
{
    return fall_n::util::to_string(kind);
}

struct ShearRetention {
    CrackShearTransferLawKind kind{
        CrackShearTransferLawKind::exponential};
    double residual_ratio{0.20};
    double large_opening_ratio{0.20};
    double opening_decay_strain{1.0};
    double closure_shear_gain{1.0};
    double max_closed_ratio{1.0};
    double closure_scale{1.0};
    // Contribucion de celosia del refuerzo transversal (stirrup_informed):
    // piso adicional adimensional, tipicamente rho_v*fy_v/tau_ref,
    // independiente de la apertura (el acero no decae con ella).
    double stirrup_floor_ratio{0.0};
    // Escudo de puntal comprimido (fase 4 CAMP-F5.1): si > 0, la retencion
    // se recupera hacia strut_shield_max_ratio cuando la deformacion
    // principal MINIMA del estado actual es compresion franca —
    // independiente de la normal de fisura almacenada (que bajo splitting
    // permanece en expansion y derrota a compression_gated_opening).
    // Cero (default) = inactivo, bit-identico.
    // ADVERTENCIA: retained_crack_shear_ratio_differential (la tangente
    // active-set de CohesiveCrackLaw) NO incluye el termino del escudo;
    // no armar estos campos en parametros de leyes cohesivas.
    double shield_strain{0.0};
    double shield_ratio{1.0};
};

struct CrackShearTransferInput {
    double opening_strain{0.0};
    double normal_strain{0.0};
    double damage{0.0};
    double cracking_strain{0.0};
    // Deformacion principal minima del estado ACTUAL (<= 0 en un puntal
    // comprimido). Solo la consume el escudo de puntal; 0 = neutro.
    double strut_strain{0.0};
};

}  // namespace fall_n::mat

namespace fall_n::mat::detail {

[[nodiscard]] inline double smoothstep(double value) noexcept
{
    const double t = std::clamp(value, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

}  // namespace fall_n::mat::detail

namespace fall_n::mat {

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
        // Celosia de estribos sobre el piso de apertura, sin compuerta de
        // compresion (la armadura cose la fisura este abierta o cerrada).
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
