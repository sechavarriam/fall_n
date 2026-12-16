#pragma once

/// \file
/// Crack records of a local model, for output and for the summary of each step: mat::CrackRecord
/// holds the cracks at one material point or cohesive surface point, mat::CrackReport aggregates
/// them over a local model, and fe2::CrackSnapshot carries both. Producers are the smeared-crack
/// collector of the continuum local models and the XFEM shifted-Heaviside element. An opening
/// is a crack strain [-] at a smeared-crack point and a normal displacement jump [L] at a
/// cohesive surface point.

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Dense>

namespace fall_n::mat {

/// Cracks at one point of a local model: position, up to three crack planes and fracture history.
///
/// Fields with suffix _1, _2 and _3 describe the crack of that index and are meaningful only
/// for index ≤ num_cracks.
struct CrackRecord {
    /// Position of the point in the global frame [L]: a Gauss point of a continuum element or a
    /// quadrature point of an XFEM crack surface.
    Eigen::Vector3d position;
    /// Displacement at a Gauss point, interpolated from the nodes [L]; displacement jump across
    /// the crack at an XFEM surface point [L].
    Eigen::Vector3d displacement{Eigen::Vector3d::Zero()};
    /// Identifier of the XFEM crack plane [-]; 0 at a smeared-crack point.
    int             plane{0};
    /// Sequence number of the XFEM crack plane in its activation order [-]; 0 when unset.
    int             sequence{0};
    /// Analysis step at which the XFEM crack plane became active [-].
    int             activation_step{0};
    /// Pseudo-time of the analysis at which the XFEM crack plane became active.
    double          activation_time{0.0};
    /// Integer value of the xfem::PlaneSource of the plane [-]; 0 when unset.
    int             source{0};
    /// Number of cracks at the point [-]: 0 to 3 for a smeared crack, 1 for an XFEM point.
    int             num_cracks{0};
    /// Unit normal of crack 1 in the global frame [-].
    Eigen::Vector3d normal_1{Eigen::Vector3d::Zero()};
    /// Unit normal of crack 2 in the global frame [-].
    Eigen::Vector3d normal_2{Eigen::Vector3d::Zero()};
    /// Unit normal of crack 3 in the global frame [-].
    Eigen::Vector3d normal_3{Eigen::Vector3d::Zero()};
    /// Current opening of crack 1, crack strain [-] or normal jump [L], negative when closing.
    double          opening_1{0};
    /// Current opening of crack 2 (unit as opening_1).
    double          opening_2{0};
    /// Current opening of crack 3 (unit as opening_1).
    double          opening_3{0};
    /// Largest opening of crack 1: the maximum crack strain reached at a smeared-crack point,
    /// the magnitude |δ_n| of the current normal jump at an XFEM point.
    double          opening_max_1{0};
    /// Largest opening of crack 2 (as opening_max_1).
    double          opening_max_2{0};
    /// Largest opening of crack 3 (as opening_max_1).
    double          opening_max_3{0};
    /// Whether crack 1 is closed, that is, its normal opening is negative (XFEM: ≤ 0).
    bool            closed_1{true};
    /// Whether crack 2 is closed (as closed_1).
    bool            closed_2{true};
    /// Whether crack 3 is closed (as closed_1).
    bool            closed_3{true};
    /// Scalar damage of the point [-], meaningful when damage_scalar_available.
    double          damage{0};
    /// Whether the law at the point defines a scalar damage.
    bool            damage_scalar_available{false};
    /// Whether peak_normal and peak_shear carry a fracture history.
    bool            fracture_history_available{false};
    /// Normal member of the fracture history pair [F/L²].
    ///
    /// At a smeared-crack point it is the law's peak normal measure, whose meaning
    /// mat::PeakMeasure states (Ko–Bathe: the most compressive octahedral normal stress
    /// reached). At an XFEM point it is the current normal cohesive traction.
    double          peak_normal{0.0};
    /// Shear member of the fracture history pair [F/L²].
    ///
    /// At a smeared-crack point it is the law's peak shear measure (Ko–Bathe: the largest
    /// octahedral shear stress reached). At an XFEM point it is the magnitude of the current
    /// tangential cohesive traction.
    double          peak_shear{0.0};
};

/// Summary of the cracks of a local model at one step, aggregated over its points.
///
/// The continuum collector counts a point whose largest opening exceeds the visibility
/// threshold of the run; the XFEM collector counts every point with num_cracks > 0.
struct CrackReport {
    /// Number of points counted as cracked [-].
    int    num_cracked_points{0};
    /// Sum of num_cracks over the counted points [-].
    int    num_cracks{0};
    /// Whether at least one counted point defines a scalar damage.
    bool   damage_scalar_available{false};
    /// Largest scalar damage over the counted points [-]; NaN when none defines one.
    double max_damage_scalar{std::numeric_limits<double>::quiet_NaN()};
    /// Whether at least one counted point carries a fracture history.
    bool   fracture_history_available{false};
    /// Minimum of CrackRecord::peak_normal over the counted points [F/L²], the most compressive
    /// normal peak for a Ko–Bathe law.
    double most_compressive_sigma_o_max{0.0};
    /// Maximum of CrackRecord::peak_shear over the counted points [F/L²].
    double max_tau_o_max{0.0};
    /// Largest current opening over the counted points (unit of CrackRecord::opening_1).
    double max_current_opening{0.0};
    /// Largest opening reached over the counted points (unit of CrackRecord::opening_1), the
    /// maximum of opening_i and opening_max_i. XFEM records carry the current opening in both.
    double max_opening{0.0};
};

/// Adds one cracked point to a report.
///
/// Counts the point and its cracks, takes the maxima of its openings, and takes its damage and
/// its fracture history where the record says that it carries them. A record without cracks
/// changes nothing.
///
/// \param report Report to extend.
/// \param record Cracks of the point.
inline void accumulate(CrackReport& report, const CrackRecord& record)
{
    if (record.num_cracks <= 0) {
        return;
    }
    ++report.num_cracked_points;
    report.num_cracks += record.num_cracks;

    const std::array<double, 3> openings{record.opening_1, record.opening_2, record.opening_3};
    const std::array<double, 3> reached{
        record.opening_max_1, record.opening_max_2, record.opening_max_3};
    for (int i = 0; i < std::min(record.num_cracks, 3); ++i) {
        const double current = std::abs(openings[i]);
        report.max_current_opening = std::max(report.max_current_opening, current);
        report.max_opening = std::max({report.max_opening, current, std::abs(reached[i])});
    }

    if (record.damage_scalar_available) {
        report.max_damage_scalar = report.damage_scalar_available
                                       ? std::max(report.max_damage_scalar, record.damage)
                                       : record.damage;
        report.damage_scalar_available = true;
    }
    if (record.fracture_history_available) {
        report.most_compressive_sigma_o_max =
            report.fracture_history_available
                ? std::min(report.most_compressive_sigma_o_max, record.peak_normal)
                : record.peak_normal;
        report.max_tau_o_max = std::max(report.max_tau_o_max, record.peak_shear);
        report.fracture_history_available = true;
    }
}

}  // namespace fall_n::mat

namespace fall_n::fe2 {

/// Cracks of one local model of a two-scale (FE²) site at one step.
struct CrackSnapshot {
    /// Per-point crack records; empty when the collector does not retain the detail.
    std::vector<mat::CrackRecord> cracks{};
    /// Summary over the points of the local model.
    mat::CrackReport report{};
};

}  // namespace fall_n::fe2
