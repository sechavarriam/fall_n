#pragma once

/// \file
/// Options of the section tangent of a local model (FdScheme, FdTangentOptions, and the request
/// of the coupling, TangentOptions), the step rule select_fd_step, and the relative gaps
/// relative_gap and max_column_gap with which check_tangent compares a section tangent with a
/// reference and records the verdict in a SectionResponse. The local models own the perturbed
/// solves; this header fixes only the step rule and the acceptance test
/// [NocedalWright2006_NumericalOptimization].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>

namespace fall_n::fe2 {

/// Difference formula of a column of a finite-difference section tangent.
///
/// For control component j with step h and unit vector u_j, the column D_{:,j} approximates
/// ∂s/∂e_j [NocedalWright2006_NumericalOptimization].
enum class FdScheme {
    /// D_{:,j} = (s(e + h u_j) − s(e)) / h: one perturbed solve per column, error O(h).
    forward,
    /// D_{:,j} = (s(e + h u_j) − s(e − h u_j)) / (2h): two perturbed solves per column,
    /// error O(h²).
    central
};

/// Step rule and acceptance tolerances of a finite-difference section tangent.
///
/// The step of a control x is h = min(max(h_rel · max(1, |x|), min_h), max(min_h, max_h))
/// (select_fd_step), in the units of x: [-] for the axial and shear strains, [1/L] for the
/// curvatures and the twist rate. The tolerances are read by check_tangent.
struct FdTangentOptions {
    /// Difference formula of every column.
    FdScheme scheme{
        FdScheme::central};
    /// Step relative to max(1, |x|) [-].
    double h_rel{1.0e-5};
    /// Smallest step, in the units of the control ([-] or [1/L]).
    double min_h{1.0e-8};
    /// Largest step, in the units of the control; a value below min_h gives min_h.
    double max_h{1.0e-3};
    /// Largest accepted relative Frobenius gap ‖D − D_ref‖_F / max(‖D‖_F, ‖D_ref‖_F) [-].
    double check_rtol{5.0e-2};
    /// Largest accepted relative gap of any single column of D against D_ref [-].
    double column_rtol{1.0e-1};
    /// Largest relative change ‖x − x_c‖ / max(1, ‖x‖, ‖x_c‖) of the control vector for which a
    /// local model that caches its finite-difference tangent reuses the tangent computed at
    /// x_c within the same step [-]. Zero reuses it only for an identical control. A reused
    /// tangent keeps the perturbation sizes of the evaluation that produced it, so the reuse
    /// stays visible in the response.
    double reuse_rtol{0.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const FdTangentOptions&) const = default;
};

/// Section tangent that fe2::Analysis requests from its local models (the tangent group of
/// AnalysisOptions).
///
/// Before every local solve the analysis passes `mode` to a local model that models
/// TangentSelectable and `fd` to one that models FdTangentSettable, and it asks every local model
/// for its response with the step `h`. The fields follow that order of use.
struct TangentOptions {
    /// How the local model computes the section tangent; TangentMode::condensed by default.
    TangentMode mode{TangentMode::condensed};
    /// Step rule and tolerances of a finite-difference tangent; FdTangentOptions{} by default.
    FdTangentOptions fd{};
    /// Finite-difference step h [-] of LocalModel::response (SectionRequest::h): a perturbed face
    /// degree of freedom moves by at least h times the length of the local model; 10⁻⁶ by
    /// default.
    double h{1.0e-6};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const TangentOptions&) const = default;
};

/// Finite-difference step for one control of value x.
///
/// h = min(max(h_rel · max(1, |x|), min_h), max(min_h, max_h)). The factor max(1, |x|) makes the
/// step relative for |x| > 1 and absolute below. The 1 is taken in the units of x, so for a
/// curvature or a twist rate the switch point depends on the unit of length.
///
/// \param value     control x ([-] or [1/L])
/// \param settings  step rule (h_rel, min_h, max_h)
/// \return h, in the units of x
/// \pre settings.min_h > 0, for a positive step (not checked)
[[nodiscard]] inline double select_fd_step(
    double value,
    const FdTangentOptions& settings) noexcept
{
    const double scale = std::max(1.0, std::abs(value));
    const double h = std::max(settings.min_h,
                              settings.h_rel * scale);
    return std::min(std::max(h, settings.min_h),
                    std::max(settings.min_h,
                             settings.max_h));
}

/// Finite-difference step of every component of a control vector: h_i = select_fd_step(x_i).
///
/// \param control   control vector x, ordered [ε, κ_y, κ_z, γ_y, γ_z, φ'] ([-] or [1/L])
/// \param settings  step rule (h_rel, min_h, max_h)
/// \return the six steps, each in the units of its component
/// \pre settings.min_h > 0, for positive steps (not checked)
[[nodiscard]] inline std::array<double, 6>
select_fd_step(
    const Eigen::Vector<double, 6>& control,
    const FdTangentOptions& settings) noexcept
{
    std::array<double, 6> out{};
    for (int i = 0; i < 6; ++i) {
        out[static_cast<std::size_t>(i)] =
            select_fd_step(control[i], settings);
    }
    return out;
}

/// Relative Frobenius gap ‖A − B‖_F / max(‖A‖_F, ‖B‖_F, floor) of two 6 × 6 matrices.
///
/// The gap is unweighted: entries of different units (a section tangent mixes [F], [F·L] and
/// [F·L²]) enter as plain numbers, so the largest entries dominate it.
///
/// \param a      first matrix A
/// \param b      second matrix B, in the units of A
/// \param floor  lower bound of the denominator, in the units of the entries; it keeps the gap
///               finite when both matrices vanish
/// \return the gap [-], zero for A = B
[[nodiscard]] inline double relative_gap(
    const Eigen::Matrix<double, 6, 6>& a,
    const Eigen::Matrix<double, 6, 6>& b,
    double floor = 1.0e-12) noexcept
{
    const double scale = std::max({a.norm(), b.norm(), floor});
    return (a - b).norm() / scale;
}

/// Largest relative column gap max_j ‖a_j − b_j‖ / max(‖a_j‖, ‖b_j‖, floor) of two 6 × 6 matrices.
///
/// Each column is compared on its own scale, so a soft column is not hidden behind a stiff one.
///
/// \param a            first matrix A, columns a_j
/// \param b            second matrix B, columns b_j, in the units of A
/// \param column_gaps  optional output (not owned): the six column gaps [-]; ignored if null
/// \param floor        lower bound of each denominator, in the units of the entries
/// \return the largest column gap [-]
[[nodiscard]] inline double max_column_gap(
    const Eigen::Matrix<double, 6, 6>& a,
    const Eigen::Matrix<double, 6, 6>& b,
    std::array<double, 6>* column_gaps = nullptr,
    double floor = 1.0e-12) noexcept
{
    double max_gap = 0.0;
    for (int j = 0; j < 6; ++j) {
        const double scale =
            std::max({a.col(j).norm(), b.col(j).norm(), floor});
        const double gap = (a.col(j) - b.col(j)).norm() / scale;
        if (column_gaps != nullptr) {
            (*column_gaps)[static_cast<std::size_t>(j)] = gap;
        }
        max_gap = std::max(max_gap, gap);
    }
    return max_gap;
}

/// Compares response.tangent with a reference tangent and records the verdict in `response`.
///
/// Sets tangent_validation_status to CheckStatus::rejected when
/// relative_gap(D, D_ref) > check_rtol or max_column_gap(D, D_ref) > column_rtol, and to
/// CheckStatus::accepted otherwise. Writes both gaps, the six column gaps and the two
/// tolerances. The gaps are the unweighted gaps of relative_gap and max_column_gap whatever
/// `norm` says: `norm` is only copied into tangent_validation_norm. The tangent and the forces
/// of `response` are not changed.
///
/// \param response   section response whose tangent D is checked; its check fields are written
/// \param reference  reference tangent D_ref, in the units of D
/// \param settings   tolerances check_rtol and column_rtol
/// \param norm       label recorded in tangent_validation_norm; it does not change the gaps
inline void check_tangent(
    SectionResponse& response,
    const Eigen::Matrix<double, 6, 6>& reference,
    const FdTangentOptions& settings,
    Norm norm =
        Norm::state_weighted)
{
    response.tangent_validation_status = CheckStatus::accepted;
    response.tangent_validation_norm = norm;
    response.tangent_validation_relative_tolerance =
        settings.check_rtol;
    response.tangent_validation_max_column_tolerance =
        settings.column_rtol;
    response.tangent_validation_relative_gap =
        relative_gap(response.tangent, reference);
    response.tangent_validation_max_column_gap =
        max_column_gap(response.tangent,
                                reference,
                                &response.tangent_validation_column_gaps);
    if (response.tangent_validation_relative_gap >
            settings.check_rtol ||
        response.tangent_validation_max_column_gap >
            settings.column_rtol) {
        response.tangent_validation_status = CheckStatus::rejected;
    }
}

}  // namespace fall_n::fe2
