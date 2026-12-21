// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Planar crack geometry of the XFEM solid: the signed Heaviside function, xfem::PlaneLevelSet
/// (signed distance to a plane), xfem::CrackPlane (a plane with its identity and activation
/// data), xfem::Enrichment (the shifted enrichment ψ_I) and the cut tests is_cut and
/// mark_enriched [XFEM_Original_Moes1999], [ChessaBelytschko2004_LevelSetXFEM],
/// [FriesBelytschko2010_XFEMreview].

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::xfem {

/// Side of a crack plane on which a point lies, by the sign of its level-set value φ.
enum class Side {
    negative = -1,    ///< φ < −tolerance.
    on_interface = 0, ///< |φ| ≤ tolerance: the point is taken as lying on the plane.
    positive = 1      ///< φ > tolerance: the side the plane normal points to.
};

/// Signed Heaviside function H(φ) ∈ {−1, 0, +1}, with a band of half-width `tolerance` at 0.
///
/// H = +1 for φ > tolerance, −1 for φ < −tolerance and 0 inside the band. It returns the sign
/// of φ, not the 0/1 step: H jumps by 2 across the plane, so the displacement jump of the
/// shifted enrichment is ⟦u⟧ = 2 Σ_I N_I a_I [XFEM_Original_Moes1999].
///
/// \param phi        level-set value φ, a signed distance [L]
/// \param tolerance  half-width of the band taken as the plane [L], ≥ 0 (not checked)
/// \return H(φ) [-]
[[nodiscard]] constexpr double heaviside(double phi, double tolerance = 1.0e-12) noexcept
{
    if (phi > tolerance) {
        return 1.0;
    }
    if (phi < -tolerance) {
        return -1.0;
    }
    return 0.0;
}

} // namespace fall_n::xfem

namespace fall_n::xfem::detail {

/// Side of a plane for the level-set value φ, with the band |φ| ≤ tolerance [L] as the plane.
///
/// It classifies as heaviside does, and PlaneLevelSet::side calls it.
[[nodiscard]] constexpr Side side_of(double phi, double tolerance = 1.0e-12) noexcept
{
    if (phi > tolerance) {
        return Side::positive;
    }
    if (phi < -tolerance) {
        return Side::negative;
    }
    return Side::on_interface;
}

} // namespace fall_n::xfem::detail

namespace fall_n::xfem {

/// Signed-distance level set φ(x) = n · (x − x₀) of a planar crack
/// [ChessaBelytschko2004_LevelSetXFEM].
///
/// The plane passes through x₀ = `point` with the unit normal n = `normal`, and φ > 0 on the
/// side that n points to. The constructor normalizes the normal. The default object is the plane
/// x = 0 with normal e_x.
struct PlaneLevelSet {
    /// x₀, a point of the plane in the global frame [L].
    Eigen::Vector3d point = Eigen::Vector3d::Zero();
    /// n, unit normal of the plane [-], which sets the positive side.
    Eigen::Vector3d normal = Eigen::Vector3d::UnitX();

    /// Plane x = 0 with normal e_x.
    PlaneLevelSet() = default;

    /// Plane through `point_on_crack` with the normal crack_normal/|crack_normal|.
    ///
    /// \param point_on_crack  x₀ [L]
    /// \param crack_normal    normal direction, of any non-zero length
    /// \throws fall_n::Error of kind input when |crack_normal| ≤ 10⁻¹⁴
    PlaneLevelSet(Eigen::Vector3d point_on_crack, Eigen::Vector3d crack_normal)
        : point{std::move(point_on_crack)}
    {
        const double n = crack_normal.norm();
        if (n <= 1.0e-14) {
            throw Error{ErrorKind::input,
                        "fall_n::xfem::PlaneLevelSet: requires a non-zero crack normal."};
        }
        normal = crack_normal / n;
    }

    /// φ(x) = n · (x − x₀), the signed distance of x to the plane [L].
    [[nodiscard]] double signed_distance(const Eigen::Vector3d& x) const noexcept
    {
        return normal.dot(x - point);
    }

    /// Side of the plane on which x [L] lies, with |φ(x)| ≤ tolerance [L] taken as the plane.
    [[nodiscard]] Side side(const Eigen::Vector3d& x, double tolerance = 1.0e-12) const noexcept
    {
        return detail::side_of(signed_distance(x), tolerance);
    }
};

/// Origin of a crack plane, written to the crack records as an integer by source_id.
enum class PlaneSource {
    /// No declared origin: the plane was given as a plain level set.
    unspecified = 0,
    /// Given by the input of the analysis.
    prescribed = 1,
    /// Activated during the solve from the strain state of the local model.
    automatic = 2,
    /// Inferred from the state of the macroscale model.
    macro_inferred = 3
};

/// Text labels of PlaneSource, as written to output files.
[[nodiscard]] constexpr std::array<util::Label<PlaneSource>, 4> labels(PlaneSource) noexcept
{
    using enum PlaneSource;
    return {{{unspecified, "unspecified"},
             {prescribed, "prescribed"},
             {automatic, "automatic"},
             {macro_inferred, "macro_inferred"}}};
}
static_assert(util::is_complete(labels(PlaneSource{})));

/// Text label of `source`.
[[nodiscard]] constexpr std::string_view to_string(PlaneSource source) noexcept
{
    return util::to_string(source);
}

/// Integer code of `source`, 0 to 3, the value of mat::CrackRecord::source.
[[nodiscard]] constexpr int source_id(PlaneSource source) noexcept
{
    return static_cast<int>(source);
}

/// Crack plane of an XFEM element: its level set, its identity and its activation data.
///
/// `id` identifies the plane in the crack records and across checkpoints (Continuum::restore
/// matches cohesive states by id), and `sequence` orders the planes by activation. The element
/// replaces an id ≤ 0 by the position of the plane + 1 and a sequence ≤ 0 by the id.
struct CrackPlane {
    /// Level set φ of the plane.
    PlaneLevelSet level_set{};
    /// Persistent identifier of the plane [-], ≥ 1 once an element owns it.
    int id{1};
    /// Activation order of the plane among the planes of its element [-].
    int sequence{1};
    /// Origin of the plane.
    PlaneSource source{PlaneSource::unspecified};
    /// Analysis step at which the plane became active [-].
    int activation_step{0};
    /// Pseudo-time of the analysis at which the plane became active.
    double activation_time{0.0};
    /// Whether the plane takes part in the discretization. An inactive plane enriches no node.
    bool active{true};

    /// Plane x = 0 with id 1, sequence 1, unspecified source, active.
    CrackPlane() = default;

    /// Plane descriptor from its level set, identity and activation data.
    ///
    /// \param plane         level set of the plane
    /// \param id            persistent identifier [-]
    /// \param sequence      activation order [-]
    /// \param plane_source  origin of the plane (default prescribed)
    /// \param step          activation step [-]
    /// \param time          activation pseudo-time
    /// \param is_active     whether the plane is active
    CrackPlane(PlaneLevelSet plane,
               int id,
               int sequence,
               PlaneSource plane_source = PlaneSource::prescribed,
               int step = 0,
               double time = 0.0,
               bool is_active = true)
        : level_set{std::move(plane)},
          id{id},
          sequence{sequence},
          source{plane_source},
          activation_step{step},
          activation_time{time},
          active{is_active}
    {
    }
};

/// Shifted Heaviside enrichment ψ_I(x) = H(φ(x)) − H(φ(x_I)) of one plane
/// [FriesBelytschko2010_XFEMreview].
///
/// The shift by the nodal value gives ψ_I(x_I) = 0, so the enriched term vanishes at the nodes
/// and the standard DOFs keep their nodal meaning, u_h(x_I) = u_I.
struct Enrichment {
    /// Level set φ of the plane.
    PlaneLevelSet level_set{};
    /// Half-width of the band |φ| ≤ atol where H = 0 [L], an absolute tolerance on φ.
    double atol{1.0e-12};

    /// ψ_I(x) [-], a value in {−2, −1, 0, 1, 2}.
    ///
    /// \param x                       evaluation point [L]
    /// \param enriched_node_position  x_I, position of the enriched node [L]
    [[nodiscard]] double operator()(const Eigen::Vector3d& x,
                                    const Eigen::Vector3d& enriched_node_position) const noexcept
    {
        return heaviside(level_set.signed_distance(x), atol) -
               heaviside(level_set.signed_distance(enriched_node_position), atol);
    }
};

namespace detail {

/// True when the plane cuts a cell of n nodes whose node i lies at position(i), by the rule of
/// is_cut.
///
/// \param n          number of nodes of the cell
/// \param position   callable that returns the coordinates of node i [L]
/// \param crack      level set of the plane
/// \param tolerance  half-width of the band taken as the plane [L]
template <typename Position>
[[nodiscard]] bool
cuts_cell(std::size_t n, Position&& position, const PlaneLevelSet& crack, double tolerance)
{
    bool has_positive = false;
    bool has_negative = false;
    bool has_interface = false;

    for (std::size_t i = 0; i < n; ++i) {
        switch (crack.side(position(i), tolerance)) {
        case Side::positive:
            has_positive = true;
            break;
        case Side::negative:
            has_negative = true;
            break;
        case Side::on_interface:
            has_interface = true;
            break;
        }
    }

    return (has_positive && has_negative) || (has_interface && (has_positive || has_negative));
}

} // namespace detail

/// True when the plane cuts the cell: nodes on both sides, or nodes on the plane and off it.
///
/// A cell with all its nodes on one side is not cut. A cell with some nodes in the band
/// |φ| ≤ tolerance and the others on one side counts as cut, so the nodes of a cell face that
/// lies on the plane get enriched.
///
/// \param nodes         coordinates of the mesh nodes [L]
/// \param connectivity  indices of the cell nodes into `nodes`
/// \param crack         level set of the plane
/// \param tolerance     half-width of the band taken as the plane [L]
/// \throws fall_n::Error of kind usage when an index of `connectivity` is not < nodes.size()
[[nodiscard]] inline bool is_cut(std::span<const Eigen::Vector3d> nodes,
                                 std::span<const std::size_t> connectivity,
                                 const PlaneLevelSet& crack,
                                 double tolerance = 1.0e-12)
{
    const auto position = [&](std::size_t i) -> const Eigen::Vector3d& {
        const std::size_t node_id = connectivity[i];
        if (node_id >= nodes.size()) {
            throw Error{
                ErrorKind::usage,
                "fall_n::xfem::is_cut: XFEM connectivity references a node outside the coordinate "
                "array."};
        }
        return nodes[node_id];
    };
    return detail::cuts_cell(connectivity.size(), position, crack, tolerance);
}

/// Enrichment mask of the mesh nodes for one plane: true for every node of a cell it cuts.
///
/// \param nodes                 coordinates of the mesh nodes [L]
/// \param element_connectivity  node indices of every cell
/// \param crack                 level set of the plane
/// \param tolerance             half-width of the band taken as the plane [L] (see is_cut)
/// \return one flag per entry of `nodes`
/// \throws fall_n::Error of kind usage when a cell references a node not in `nodes`
[[nodiscard]] inline std::vector<bool>
mark_enriched(std::span<const Eigen::Vector3d> nodes,
              std::span<const std::vector<std::size_t>> element_connectivity,
              const PlaneLevelSet& crack,
              double tolerance = 1.0e-12)
{
    std::vector<bool> enriched(nodes.size(), false);

    for (const auto& element : element_connectivity) {
        if (!is_cut(nodes, std::span<const std::size_t>{element.data(), element.size()}, crack,
                    tolerance)) {
            continue;
        }
        for (const std::size_t node_id : element) {
            if (node_id >= enriched.size()) {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::xfem::mark_enriched: XFEM connectivity references a node outside the "
                    "enrichment mask."};
            }
            enriched[node_id] = true;
        }
    }

    return enriched;
}

} // namespace fall_n::xfem
