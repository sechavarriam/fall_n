#pragma once

/// \file
/// Scaled gaps between two section operators (6×6 tangents D) or two section force vectors of a
/// two-scale site: the weights fe2::GapScales built by fe2::make_scales for a fe2::Norm, the
/// scaling fe2::rescale, and the relative Frobenius gaps fe2::measure_gap with their results
/// fe2::MatrixGap and fe2::VectorGap. The analysis uses them for the coupling residuals, the
/// force-jump limiter and the check of a condensed tangent against a finite-difference one.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>

namespace fall_n::fe2 {

/// Row, column and vector weights of a scaled gap of rectangular-section quantities.
///
/// Components follow the generalized strain [ε₀, κ_y, κ_z, γ_y, γ_z, θ_x′] and the resultants
/// [N, M_y, M_z, V_y, V_z, T]. A matrix gap scales entry (i, j) by row[i] · column[j], a vector
/// gap scales component i by vector[i]. All weights are 1 for Norm::relative and when the
/// geometry is invalid.
struct GapScales {
    /// Norm that the weights implement.
    Norm norm{
        Norm::state_weighted};
    double width{0.0};    ///< width b of the section [L]
    double height{0.0};   ///< height h of the section [L]
    double area{0.0};     ///< area b h [L²]; 0 when the geometry is invalid
    double radius_y{1.0};  ///< lever arm h/2 paired with κ_y and M_y [L]; 1 by default
    double radius_z{1.0};  ///< lever arm b/2 paired with κ_z and M_z [L]; 1 by default
    double radius_t{1.0};  ///< half diagonal ½√(b² + h²) paired with θ_x′ and T [L]; 1 by default
    /// True when width and height are finite and positive.
    bool has_geometry{false};
    /// Weights of the rows (resultant components) of a matrix gap.
    std::array<double, 6> row{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Weights of the columns (strain components) of a matrix gap [-], in [10⁻³, 1].
    std::array<double, 6> column{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Weights of the components of a vector gap.
    std::array<double, 6> vector{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
};

/// Scaled gap between two 6×6 section operators (measure_gap).
struct MatrixGap {
    /// Norm of the weights used.
    Norm norm{
        Norm::state_weighted};
    /// Relative Frobenius gap ‖L̃ − R̃‖_F / max(1, ‖L̃‖_F, ‖R̃‖_F) of the scaled operators [-].
    double gap{0.0};
    /// Largest of column_gaps [-].
    double max_gap{0.0};
    /// Relative gap of each scaled column j, ‖L̃_j − R̃_j‖ / max(1, ‖L̃_j‖, ‖R̃_j‖) [-].
    std::array<double, 6> column_gaps{};
    /// Row weights used (GapScales::row).
    std::array<double, 6> row_scales{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Column weights used (GapScales::column) [-].
    std::array<double, 6> column_scales{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
};

/// Scaled gap between two section force vectors (measure_gap).
struct VectorGap {
    /// Norm of the weights used.
    Norm norm{
        Norm::state_weighted};
    /// Relative gap ‖l̃ − r̃‖ / max(1, ‖l̃‖, ‖r̃‖) of the scaled vectors [-].
    double gap{0.0};
    /// Largest of component_gaps [-].
    double max_gap{0.0};
    /// Relative gap of each scaled component, |l̃_i − r̃_i| / max(1, |l̃_i|, |r̃_i|) [-].
    std::array<double, 6> component_gaps{};
    /// Component weights used (GapScales::vector).
    std::array<double, 6> component_scales{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Row weights of the same scales (GapScales::row).
    std::array<double, 6> row_scales{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
    /// Column weights of the same scales (GapScales::column) [-].
    std::array<double, 6> column_scales{{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
};

/// Weights of a scaled gap for a norm, a rectangular section and a reference state.
///
/// Norm::relative, or a width or height that is not finite and positive, gives unit weights.
/// Otherwise, with lever arms r = (1, h/2, b/2, 1, 1, ½√(b² + h²)), each floored at machine
/// epsilon, the reference state is made dimensionless as s_j = r_j |q_j| and
///   column_j = max(s_j / max(10⁻⁶, max_k s_k), 10⁻³),
/// the share of strain j in the reference state, floored so that an idle component keeps a
/// weight. Then, by norm:
/// - Norm::state_weighted: row = 1, vector = column.
/// - Norm::power_scaled: row_i = 1/r_i, which turns moments into forces, vector = row ∘ column.
/// - Norm::dual_energy: with f_i = |Q_i|, f_max = max(10⁻⁶, max_k f_k) and
///   P = max(Σ_i max(f_i, 10⁻³ f_max) max(s_i, 10⁻³), 10⁻³ f_max),
///   row_i = vector_i = f_max max(s_i, 10⁻³) / P; the column weights stay.
/// The floors 10⁻⁶ and 10⁻³ keep the weights finite at a zero reference state. Known
/// limitations: the columns are activity weights and do not carry the lever arms, so the scaled
/// entries of D keep mixed units ([F] and [F·L]); the sum P mixes [F] and [F·L] terms; and the
/// arm of κ_y is h/2 and that of κ_z is b/2, while in a block placed by mesh::BoxSpec::along the
/// fiber strain z κ_y varies across the width b (see fe2::SectionKinematics).
///
/// \param norm                         norm of the gap
/// \param width                        width b of the section [L]
/// \param height                       height h of the section [L]
/// \param reference_generalized_state  reference strain q = [ε₀, κ_y, κ_z, γ_y, γ_z, θ_x′]
///                                     [-, 1/L]
/// \param reference_generalized_force  reference resultants Q = [N, M_y, M_z, V_y, V_z, T]
///                                     [F, F·L]; read only by Norm::dual_energy
/// \return the weights
[[nodiscard]] inline GapScales
make_scales(Norm norm,
                                        double width,
                                        double height,
                                        const Eigen::Vector<double, 6>&
                                            reference_generalized_state =
                                                Eigen::Vector<double, 6>::Zero(),
                                        const Eigen::Vector<double, 6>&
                                            reference_generalized_force =
                                                Eigen::Vector<double, 6>::Zero())
{
    GapScales scales;
    scales.norm = norm;
    scales.width = width;
    scales.height = height;

    if (!(std::isfinite(width) && std::isfinite(height))
        || width <= 0.0
        || height <= 0.0)
    {
        return scales;
    }

    scales.area = width * height;
    scales.has_geometry = true;

    if (norm == Norm::relative) {
        return scales;
    }

    scales.radius_y = std::max(0.5 * height,
                               std::numeric_limits<double>::epsilon());
    scales.radius_z = std::max(0.5 * width,
                               std::numeric_limits<double>::epsilon());
    scales.radius_t =
        std::max(0.5 * std::sqrt(width * width + height * height),
                 std::numeric_limits<double>::epsilon());

    scales.row = {{
        1.0,
        1.0 / scales.radius_y,
        1.0 / scales.radius_z,
        1.0,
        1.0,
        1.0 / scales.radius_t,
    }};

    const std::array<double, 6> scaled_state{{
        std::abs(reference_generalized_state[0]),
        scales.radius_y * std::abs(reference_generalized_state[1]),
        scales.radius_z * std::abs(reference_generalized_state[2]),
        std::abs(reference_generalized_state[3]),
        std::abs(reference_generalized_state[4]),
        scales.radius_t * std::abs(reference_generalized_state[5]),
    }};
    const double max_scaled_state = std::max(
        {1.0e-6,
         scaled_state[0],
         scaled_state[1],
         scaled_state[2],
         scaled_state[3],
         scaled_state[4],
         scaled_state[5]});
    const double state_floor = 1.0e-3;

    for (std::size_t j = 0; j < scales.column.size(); ++j) {
        scales.column[j] = std::max(
            scaled_state[j] / max_scaled_state,
            state_floor);
    }
    for (std::size_t i = 0; i < scales.vector.size(); ++i) {
        scales.vector[i] = scales.row[i] * scales.column[i];
    }

    if (norm == Norm::state_weighted) {
        scales.row = {{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
        for (std::size_t i = 0; i < scales.vector.size(); ++i) {
            scales.vector[i] = scales.column[i];
        }
        return scales;
    }

    if (norm == Norm::dual_energy) {
        const std::array<double, 6> force_state{{
            std::abs(reference_generalized_force[0]),
            std::abs(reference_generalized_force[1]),
            std::abs(reference_generalized_force[2]),
            std::abs(reference_generalized_force[3]),
            std::abs(reference_generalized_force[4]),
            std::abs(reference_generalized_force[5]),
        }};
        const double max_force_state = std::max(
            {1.0e-6,
             force_state[0],
             force_state[1],
             force_state[2],
             force_state[3],
             force_state[4],
             force_state[5]});
        const double force_floor = 1.0e-3 * max_force_state;
        double power_scale = 0.0;
        for (std::size_t i = 0; i < scales.column.size(); ++i) {
            power_scale += std::max(force_state[i], force_floor)
                         * std::max(scaled_state[i], state_floor);
        }
        power_scale = std::max(power_scale, max_force_state * state_floor);
        for (std::size_t i = 0; i < scales.row.size(); ++i) {
            const double activity =
                std::max(scaled_state[i], state_floor);
            scales.row[i] = (max_force_state * activity) / power_scale;
            scales.vector[i] = scales.row[i];
        }
        return scales;
    }
    // Norm::power_scaled keeps the geometric rows and vector = row ∘ column.
    return scales;
}

/// Operator with entry (i, j) multiplied by scales.row[i] · scales.column[j].
///
/// \param op      section operator, such as a tangent D = ∂Q/∂q
/// \param scales  weights
/// \return the scaled operator
[[nodiscard]] inline Eigen::Matrix<double, 6, 6>
rescale(
    const Eigen::Matrix<double, 6, 6>& op,
    const GapScales& scales)
{
    Eigen::Matrix<double, 6, 6> scaled = op;
    for (int i = 0; i < 6; ++i) {
        const double row_scale =
            scales.row[static_cast<std::size_t>(i)];
        for (int j = 0; j < 6; ++j) {
            const double column_weight =
                scales.column[static_cast<std::size_t>(j)];
            scaled(i, j) *= row_scale * column_weight;
        }
    }
    return scaled;
}

/// Vector with component i multiplied by scales.vector[i].
///
/// \param vec     section vector, such as the resultants Q
/// \param scales  weights
/// \return the scaled vector
[[nodiscard]] inline Eigen::Vector<double, 6>
rescale(
    const Eigen::Vector<double, 6>& vec,
    const GapScales& scales)
{
    Eigen::Vector<double, 6> scaled = vec;
    for (int i = 0; i < 6; ++i) {
        const auto index = static_cast<std::size_t>(i);
        scaled[i] *= scales.vector[index];
    }
    return scaled;
}

/// Scaled relative gap between two section operators, overall and by column.
///
///   gap = ‖L̃ − R̃‖_F / max(1, ‖L̃‖_F, ‖R̃‖_F),  L̃ = rescale(lhs), R̃ = rescale(rhs)
///
/// The floor 1 of the denominators is absolute, in the units of the scaled entries, so gaps of
/// operators with entries well below 1 are measured in absolute terms.
///
/// \param lhs     first operator
/// \param rhs     second operator
/// \param scales  weights (make_scales)
/// \return the overall gap, the gap of each column and its maximum
[[nodiscard]] inline MatrixGap
measure_gap(
    const Eigen::Matrix<double, 6, 6>& lhs,
    const Eigen::Matrix<double, 6, 6>& rhs,
    const GapScales& scales)
{
    MatrixGap metrics;
    metrics.norm = scales.norm;
    metrics.row_scales = scales.row;
    metrics.column_scales = scales.column;

    const auto lhs_scaled =
        rescale(lhs, scales);
    const auto rhs_scaled =
        rescale(rhs, scales);

    const double denom = std::max(
        {1.0, lhs_scaled.norm(), rhs_scaled.norm()});
    metrics.gap = (lhs_scaled - rhs_scaled).norm() / denom;

    for (int j = 0; j < 6; ++j) {
        const double column_denom = std::max(
            {1.0, lhs_scaled.col(j).norm(), rhs_scaled.col(j).norm()});
        metrics.column_gaps[static_cast<std::size_t>(j)] =
            (lhs_scaled.col(j) - rhs_scaled.col(j)).norm() / column_denom;
    }

    metrics.max_gap =
        *std::max_element(metrics.column_gaps.begin(),
                          metrics.column_gaps.end());
    return metrics;
}

/// Scaled relative gap between two section vectors, overall and by component.
///
///   gap = ‖l̃ − r̃‖ / max(1, ‖l̃‖, ‖r̃‖),  l̃ = rescale(lhs), r̃ = rescale(rhs)
///
/// The floor 1 of the denominators is absolute, as in the matrix overload.
///
/// \param lhs     first vector
/// \param rhs     second vector
/// \param scales  weights (make_scales)
/// \return the overall gap, the gap of each component and its maximum
[[nodiscard]] inline VectorGap
measure_gap(
    const Eigen::Vector<double, 6>& lhs,
    const Eigen::Vector<double, 6>& rhs,
    const GapScales& scales)
{
    VectorGap metrics;
    metrics.norm = scales.norm;
    metrics.row_scales = scales.row;
    metrics.column_scales = scales.column;

    for (std::size_t i = 0; i < metrics.component_scales.size(); ++i) {
        metrics.component_scales[i] = scales.vector[i];
    }

    const auto lhs_scaled =
        rescale(lhs, scales);
    const auto rhs_scaled =
        rescale(rhs, scales);

    const double denom = std::max(
        {1.0, lhs_scaled.norm(), rhs_scaled.norm()});
    metrics.gap = (lhs_scaled - rhs_scaled).norm() / denom;

    for (std::size_t i = 0; i < metrics.component_gaps.size(); ++i) {
        const double component_denom = std::max(
            {1.0,
             std::abs(lhs_scaled[static_cast<Eigen::Index>(i)]),
             std::abs(rhs_scaled[static_cast<Eigen::Index>(i)])});
        metrics.component_gaps[i] =
            std::abs(lhs_scaled[static_cast<Eigen::Index>(i)]
                     - rhs_scaled[static_cast<Eigen::Index>(i)])
            / component_denom;
    }
    metrics.max_gap =
        *std::max_element(metrics.component_gaps.begin(),
                          metrics.component_gaps.end());
    return metrics;
}

}  // namespace fall_n::fe2
