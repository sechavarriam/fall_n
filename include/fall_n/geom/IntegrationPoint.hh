// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// geom::IntegrationPoint, an integration point of a cell: the physical position x_g = Φ_e(ξ_g)
/// of quadrature node g, the weight w_g of the rule on the reference cell and an index.
/// The views of the material points and sections of an element (elem::HostedPoint,
/// elem::HostedSection) refer to it. It models geom::AffinePoint and not geom::MutablePoint.

#include <algorithm>
#include <concepts>
#include <initializer_list>
#include <iostream>
#include <array>

#include <vtkType.h>

#include <fall_n/math/Embeddable.hh>

namespace fall_n::geom {

/// Integration point of a cell: physical position x_g = Φ_e(ξ_g), rule weight w_g and an index.
///
/// A quadrature rule on the reference cell Ω̂ is a set of nodes ξ_g with weights w_g. Through the
/// cell map Φ_e : Ω̂ → Ω_e it gives ∫_{Ω_e} f dx ≈ Σ_g w_g J_e(ξ_g) f(Φ_e(ξ_g)), where J_e is
/// |det ∂x/∂ξ| for a cell of full dimension and the length or area factor of a curve or surface
/// cell [Hughes2000_FEMlinearStaticDynamic]. Each term is an atom of a discrete measure, placed at
/// x_g = Φ_e(ξ_g) with mass w_g J_e(ξ_g). The integration point is that atom and the site where
/// the constitutive history lives.
///
/// mesh::Cell::setup_integration_points fills the object with
/// - coord(): the physical position x_g ∈ ℝ^Dim [L]. The natural coordinates ξ_g are not
///   stored; mesh::Cell::xi(g) returns them;
/// - reference_weight(): the weight w_g [-] of the rule on Ω̂, not the mass w_g J_e(ξ_g). A
///   client multiplies it by mesh::Cell::measure_density(ξ_g) to integrate over Ω_e;
/// - id(): the index of the point, consecutive over the cells of a Domain.
///
/// An integration point is not a node, even where both sit at the same position, as at the end
/// points of a Gauss–Lobatto rule. A node is a site of interpolation and an integration point a
/// sample site of an integral. The class does not derive from Point. It models AffinePoint, and
/// not MutablePoint because it has no set_coord(i, value).
///
/// \tparam Dim  dimension of the physical space of the cell. Unlike Point and Vertex, the class
///              does not constrain it with math::Embeddable.
template <std::size_t Dim>
class IntegrationPoint {

    /// Coordinate array type, std::array<double, Dim>.
    using coord_type = std::array<double, Dim>;

    /// Index of the point. 0 until set_id.
    vtkIdType id_{0};
    /// Physical position x_g [L]. Zero until set_coord.
    coord_type coord_{};
    /// Weight w_g [-] of the rule on the reference cell. 0 until set_reference_weight.
    double reference_weight_{0.0};

public:
    /// Dimension of the physical space, equal to Dim.
    static constexpr std::size_t dim = Dim;

    /// Index of the point, as a vtkIdType.
    ///
    /// Domain numbers the integration points of all its cells consecutively from 0. A cell set
    /// up on its own numbers its points from the offset it receives.
    inline constexpr auto id() const noexcept { return id_; };
    /// Sets the index of the point.
    ///
    /// No constructor takes the index, so the owner sets it after construction.
    /// mesh::Cell::setup_integration_points calls it with a running offset.
    ///
    /// \param id  index, converted to vtkIdType
    inline constexpr auto set_id(const std::size_t id) noexcept { id_ = id; };

    /// Physical position x_g, all Dim coordinates [L] by const reference.
    inline constexpr const coord_type& coord() const noexcept { return coord_; };
    /// Coordinate i of the physical position x_g [L].
    ///
    /// \param i  axis index
    /// \pre   i < Dim (assumed, not checked)
    inline constexpr double coord(const std::size_t i) const noexcept { return coord_[i]; };
    /// Read-only pointer to the Dim contiguous coordinates of x_g, valid while the point lives.
    inline constexpr const double* data() const noexcept { return coord_.data(); }
    /// Pointer to the Dim contiguous coordinates of x_g. Writing through it moves the point.
    inline constexpr double* data() noexcept { return coord_.data(); }
    /// Weight w_g [-] of the rule on the reference cell, without the measure density J_e(ξ_g).
    ///
    /// It is the reference weight w_g and not w_g det J: the integrand still needs the factor
    /// J_e(ξ_g) of mesh::Cell::measure_density. set_reference_weight stores it.
    inline constexpr auto reference_weight() const noexcept { return reference_weight_; }

    /// Sets the physical position x_g from one coordinate per axis.
    ///
    /// Known limitation: the parameters are lvalue references, so literals and temporaries do
    /// not bind. set_coord(x, y) with variables compiles and set_coord(1.0, 2.0) does not.
    ///
    /// \param coord  exactly Dim floating-point lvalues, the coordinates of x_g [L] in axis order
    inline constexpr void set_coord(std::floating_point auto&... coord) noexcept
        requires(sizeof...(coord) == Dim)
    {
        coord_ = {coord...};
    }

    /// Sets the physical position x_g from a coordinate array.
    ///
    /// \param coord  coordinates of x_g [L], in axis order
    inline constexpr void set_coord(const coord_type& coord) noexcept { coord_ = coord; }

    /// Sets the physical position x_g from Dim contiguous values.
    ///
    /// \param coord  pointer to the coordinates of x_g [L]. They are copied; the pointer is
    ///               neither stored nor owned.
    /// \pre   coord points to at least Dim doubles (assumed, not checked)
    inline constexpr void set_coord(const double* coord) noexcept
    {
        std::copy(coord, coord + Dim, coord_.begin());
    }

    /// Sets the weight w_g [-] of the rule on the reference cell.
    ///
    /// \param weight  w_g, without the measure density J_e(ξ_g)
    inline constexpr void set_reference_weight(const double weight) noexcept
    {
        reference_weight_ = weight;
    }

    /// Point with index 0, position at the origin and weight 0. The owning cell fills it.
    IntegrationPoint() = default;

    /// Destroys the point. It owns no resources.
    ~IntegrationPoint() = default;
};

} // namespace fall_n::geom
