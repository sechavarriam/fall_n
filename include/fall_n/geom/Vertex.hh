// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// geom::Vertex, a geometric node of a mesh: a geom::Point with a tag. A Vertex carries no degrees
/// of freedom or constraints, which belong to Node, so Domain owns the geometry and topology of
/// a mesh without the analysis layer. Domain stores every geometric node of a mesh as a Vertex,
/// the mid-edge and interior nodes of quadratic cells included.

#include <concepts>
#include <cstddef>
#include <array>

#include <fall_n/geom/Point.hh>
#include <fall_n/math/Embeddable.hh>

namespace fall_n::geom {

/// Geometric node of a mesh: a geom::Point plus the tag id() that identifies it in a Domain.
///
/// Three types of the mesh carry a position. Point holds the coordinates of a point of the affine
/// space. Vertex adds to Point the identity of a node of the mesh geometry. Node also derives from
/// Point, not from Vertex, and adds an id, the degrees of freedom, the constraints and the PETSc
/// indices of the analysis.
///
/// Vertex names any geometric node of the mesh, not only a corner of a cell. The mid-edge nodes
/// of a Hex20 and the face and center nodes of a Hex27 are vertices too. Vertex models
/// AffinePoint and MutablePoint through its base class.
///
/// \tparam Dim  dimension of the physical space, 1 ≤ Dim ≤ 3 (models math::Embeddable)
template <std::size_t Dim>
    requires fall_n::math::Embeddable<Dim>
class Vertex : public Point<Dim> {
    /// Tag of the node, the key under which Domain looks the vertex up. 0 by default.
    std::size_t id_{};

public:
    /// Dimension of the physical space, equal to Dim and to Point<Dim>::dim.
    static constexpr std::size_t dim = Dim;

    /// Tag of the node, as given to the constructor or to set_id.
    [[nodiscard]] constexpr std::size_t id() const noexcept { return id_; }
    /// Sets the tag of the node.
    ///
    /// Domain indexes a direct-address table by this tag, so the tags of one Domain must be
    /// unique. Vertex does not check it.
    ///
    /// \param id  new tag
    constexpr void set_id(std::size_t id) noexcept { id_ = id; }

    /// Vertex at the origin with tag 0.
    constexpr Vertex() = default;

    /// Vertex with a tag and a coordinate array.
    ///
    /// \param tag     tag of the node
    /// \param coords  Cartesian coordinates [L], in axis order
    constexpr Vertex(std::size_t tag, const std::array<double, Dim>& coords) noexcept
        : Point<Dim>(coords), id_{tag}
    {
    }

    /// Vertex with a tag of any integral type and one floating-point coordinate per axis.
    ///
    /// \tparam Args  exactly Dim floating-point types (std::floating_point)
    /// \param  tag   tag of the node, converted to std::size_t
    /// \param  args  Cartesian coordinates [L], in axis order
    /// \pre    tag ≥ 0 (assumed, not checked). A negative tag wraps to a large unsigned value.
    template <std::floating_point... Args>
        requires(sizeof...(Args) == Dim)
    constexpr Vertex(std::integral auto tag, Args... args) noexcept
        : Point<Dim>(args...), id_{static_cast<std::size_t>(tag)}
    {
    }

    /// Vertex with a std::size_t tag and one floating-point coordinate per axis.
    ///
    /// Overload resolution prefers it to the integral-tag overload when the tag is std::size_t.
    ///
    /// \tparam Args  exactly Dim floating-point types (std::floating_point)
    /// \param  tag   tag of the node
    /// \param  args  Cartesian coordinates [L], in axis order
    template <std::floating_point... Args>
        requires(sizeof...(Args) == Dim)
    constexpr Vertex(std::size_t tag, Args... args) noexcept : Point<Dim>(args...), id_{tag}
    {
    }
};

} // namespace fall_n::geom
