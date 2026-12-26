// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Views of the material points of an element at one of its displacements. An element keeps
/// the internal variables of its points and not their strains: the strain of a point is the
/// kinematics of the displacement of the element, so a reader asks for the points with a
/// displacement. elem::HostedPoint is one point and elem::HostedPoints the range of them.

#include <array>
#include <cstddef>
#include <utility>

#include <Eigen/Dense>

#include <fall_n/geom/IntegrationPoint.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/detail/point_reads.hh>

namespace fall_n::elem {

/// One material point of an element, read at a displacement of the element.
///
/// It owns nothing. It refers to the points of the element, which keep the internal variables,
/// and carries the strain that the element computed for this point from the displacement. A
/// copy is the same point. It is valid while the element lives and its points are not replaced.
///
/// \tparam PointsType  type of the points of the element, a model of mat::MaterialPoints
/// \tparam PlaceDim    spatial dimension of the integration point where the point sits: the
///                     dimension of the space by default, and the one of the cell for a bar,
///                     whose space is uniaxial
template <class PointsType, std::size_t PlaceDim = PointsType::space_type::dim>
class HostedPoint {
public:
    /// Constitutive space of the point.
    using space_type = typename PointsType::space_type;
    /// Strain K.
    using strain_type = typename space_type::strain_type;
    /// Stress T.
    using stress_type = typename space_type::stress_type;
    /// Tangent D.
    using tangent_type = fall_n::mat::SpaceTangent<space_type>;
    /// Spatial dimension of the place of the point, PlaceDim.
    static constexpr std::size_t dim = PlaceDim;

    /// The view of point i of some points.
    ///
    /// \param points  points of the element
    /// \param i       index of the point
    /// \param place   integration point of the cell where the point sits
    /// \param strain  strain of the point at the displacement that the reader gave
    HostedPoint(const PointsType& points,
                std::size_t i,
                const fall_n::geom::IntegrationPoint<dim>& place,
                const strain_type& strain) noexcept
        : points_{&points}, index_{i}, place_{&place}, strain_{strain}
    {
    }

    /// Index of the point in its element, in the order of the quadrature rule.
    [[nodiscard]] std::size_t index() const noexcept { return index_; }

    /// Strain of the point at the displacement that the reader gave.
    [[nodiscard]] const strain_type& strain() const noexcept { return strain_; }

    /// Stress at k from the committed internal variables. Nothing changes.
    ///
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] stress_type stress(const fall_n::mat::LawCause<space_type>& k) const
    {
        return points_->stress(index_, k);
    }

    /// Tangent at k from the committed internal variables. Nothing changes.
    ///
    /// \throws fall_n::DomainError when the law has no solution at k
    [[nodiscard]] tangent_type tangent(const fall_n::mat::LawCause<space_type>& k) const
    {
        return points_->tangent(index_, k);
    }

    /// Tangent D₀ of the virgin material of the point.
    [[nodiscard]] tangent_type tangent() const
    {
        return fall_n::mat::detail::point_initial_tangent(*points_, index_);
    }

    /// Committed internal variables of the point, empty for a law without memory. The
    /// reference is valid until the point commits or takes other variables.
    [[nodiscard]] fall_n::mat::AnyRef variables() const { return points_->variables_ref(index_); }

    /// Whether the point takes internal variables through the set_variables of its element.
    [[nodiscard]] bool takes_variables() const
    {
        return fall_n::mat::detail::point_takes_variables(*points_, index_);
    }

    /// The named record of the fields of the point, by value.
    [[nodiscard]] fall_n::mat::FieldSnapshot snapshot() const
    {
        return fall_n::mat::detail::point_named_fields(*points_, index_);
    }

    /// Writes the fields that the point exports.
    ///
    /// \param out  sink that receives the fields
    void fields(fall_n::mat::FieldSink& out) const { points_->fields(index_, out); }

    /// Position of the point in the reference configuration [L].
    [[nodiscard]] const std::array<double, dim>& coord() const noexcept { return place_->coord(); }
    /// Coordinate i of that position [L].
    [[nodiscard]] double coord(std::size_t i) const noexcept { return place_->coord(i); }
    /// Weight of the point in the quadrature rule of the reference cell.
    [[nodiscard]] double weight() const noexcept { return place_->reference_weight(); }
    /// Integration point of the cell where the point sits.
    [[nodiscard]] const fall_n::geom::IntegrationPoint<dim>& integration_point() const noexcept
    {
        return *place_;
    }

private:
    const PointsType* points_;
    std::size_t index_;
    const fall_n::geom::IntegrationPoint<dim>* place_;
    strain_type strain_;
};

/// The material points of an element at one of its displacements, in the order of its rule.
///
/// The range keeps the displacement and makes the view of a point when the point is asked for,
/// so the strain of a point that nobody reads is never computed. It is valid while the element
/// lives. The element gives material_point(i, u_e) and num_points().
///
/// \tparam ElementType  type of the element
template <class ElementType>
class HostedPoints {
public:
    /// The points of an element at a displacement.
    ///
    /// \param element  the element
    /// \param u_e      displacements of the nodes of the element, in its order
    HostedPoints(const ElementType& element, Eigen::VectorXd u_e)
        : element_{&element}, u_e_{std::move(u_e)}
    {
    }

    /// Position in the range, which gives a view when dereferenced. It serves a range-based
    /// for and is not an iterator of the standard library.
    class Iterator {
    public:
        /// What it gives, by value.
        using value_type = decltype(std::declval<const ElementType&>().material_point(
            std::size_t{}, std::declval<const Eigen::VectorXd&>()));
        /// Distance between two positions.
        using difference_type = std::ptrdiff_t;

        /// Position i of a range.
        Iterator(const HostedPoints& range, std::size_t i) noexcept : range_{&range}, index_{i} {}

        /// The view of the point at this position.
        [[nodiscard]] value_type operator*() const { return (*range_)[index_]; }
        /// Moves to the next point.
        Iterator& operator++() noexcept
        {
            ++index_;
            return *this;
        }
        /// Whether two positions of one range are the same.
        [[nodiscard]] bool operator==(const Iterator& other) const noexcept
        {
            return index_ == other.index_;
        }

    private:
        const HostedPoints* range_;
        std::size_t index_;
    };

    /// Number of points.
    [[nodiscard]] std::size_t size() const noexcept { return element_->num_points(); }
    /// Whether the element has no points.
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
    /// The view of point i.
    [[nodiscard]] auto operator[](std::size_t i) const { return element_->material_point(i, u_e_); }
    /// The view of the first point.
    [[nodiscard]] auto front() const { return (*this)[0]; }
    /// The view of the last point.
    [[nodiscard]] auto back() const { return (*this)[size() - 1]; }
    /// First position.
    [[nodiscard]] Iterator begin() const noexcept { return {*this, 0}; }
    /// Position after the last point.
    [[nodiscard]] Iterator end() const noexcept { return {*this, size()}; }

private:
    const ElementType* element_;
    Eigen::VectorXd u_e_;
};

} // namespace fall_n::elem
