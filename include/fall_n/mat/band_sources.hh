// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Sources of a mat::BandLength from the mesh cell that hosts the point: mat::LargestSideBand,
/// mat::EquivalentSideBand and mat::AxisBand. Each applies one length of <fall_n/mesh/cell_size.hh>
/// and the factor from the length unit of the mesh to the one of the law. A material takes one
/// next to its law, Material{law, source}.

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

#include <fall_n/Error.hh>
#include <fall_n/mat/BandLength.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/cell_size.hh>

namespace fall_n::mat {

namespace detail {

/// The factor of a band source, checked.
///
/// \param mesh_unit  length of one length unit of the mesh in the length unit of the law
/// \param source     name of the source, for the message
/// \throws fall_n::Error of kind usage when the factor is not positive and finite
[[nodiscard]] inline double checked_mesh_unit(double mesh_unit, std::string_view source)
{
    if (!(mesh_unit > 0.0) || !std::isfinite(mesh_unit)) {
        throw Error{ErrorKind::usage, "fall_n::mat::" + std::string{source} +
                                          ": the length of a mesh unit in the unit of the law "
                                          "must be positive and finite."};
    }
    return mesh_unit;
}

/// measure(cell) for the cell that hosts a point, of spatial dimension 3 or 2.
///
/// \param at       the point as its host shows it
/// \param source   name of the source, for the message
/// \param measure  callable on a mesh::Cell<3> and on a mesh::Cell<2>
/// \throws fall_n::Error of kind usage when the host is not a mesh::Cell of dimension 3 or 2
template <class Measure>
[[nodiscard]] double of_host_cell(const HostPoint& at, std::string_view source, Measure&& measure)
{
    if (const auto* const solid = at.find_host<mesh::Cell<3>>()) {
        return measure(*solid);
    }
    if (const auto* const plane = at.find_host<mesh::Cell<2>>()) {
        return measure(*plane);
    }
    throw Error{ErrorKind::usage, "fall_n::mat::" + std::string{source} +
                                      ": the host of the point is not a mesh::Cell of spatial "
                                      "dimension 2 or 3."};
}

} // namespace detail

/// Source of a band length: the largest side of the cell at the point, mesh::largest_side.
///
/// It is the rule of the crack band for a brick, the side of the cell and not the cube root of
/// its volume [BazantOh1983_CrackBandConcrete].
///
/// \code
/// // A mesh in m and a law in mm.
/// const Material concrete{mat::KoBathe3D{30.0}, mat::LargestSideBand{1.0e3}};
/// \endcode
/// \ingroup band_sources
class LargestSideBand {
public:
    /// \param mesh_unit  length of one length unit of the mesh in the length unit of the law [-],
    ///                   for example 1.0e3 for a mesh in m and a law in mm
    /// \throws fall_n::Error of kind usage when mesh_unit is not positive and finite
    explicit LargestSideBand(double mesh_unit)
        : mesh_unit_{detail::checked_mesh_unit(mesh_unit, "LargestSideBand")}
    {
    }

    /// Band length of a point.
    ///
    /// \param at  the point as its host shows it
    /// \throws fall_n::Error of kind usage when the host is not a mesh::Cell of dimension 3 or 2
    [[nodiscard]] BandLength operator()(const HostPoint& at) const
    {
        return {mesh_unit_ * detail::of_host_cell(at, "LargestSideBand", [&at](const auto& cell) {
                    return mesh::largest_side(cell, at.index());
                })};
    }

private:
    double mesh_unit_;
};

/// Source of a band length: the side of the cube with the measure of the cell,
/// mesh::equivalent_side. The same for every point of a cell.
///
/// \code
/// const Material concrete{mat::CyclicCrackBand3D{parameters}, mat::EquivalentSideBand{1.0}};
/// \endcode
/// \ingroup band_sources
class EquivalentSideBand {
public:
    /// \param mesh_unit  length of one length unit of the mesh in the length unit of the law [-],
    ///                   for example 1.0e3 for a mesh in m and a law in mm
    /// \throws fall_n::Error of kind usage when mesh_unit is not positive and finite
    explicit EquivalentSideBand(double mesh_unit)
        : mesh_unit_{detail::checked_mesh_unit(mesh_unit, "EquivalentSideBand")}
    {
    }

    /// Band length of a point.
    ///
    /// \param at  the point as its host shows it
    /// \throws fall_n::Error of kind usage when the host is not a mesh::Cell of dimension 3 or 2
    [[nodiscard]] BandLength operator()(const HostPoint& at) const
    {
        return {mesh_unit_ * detail::of_host_cell(at, "EquivalentSideBand", [](const auto& cell) {
                    return mesh::equivalent_side(cell);
                })};
    }

private:
    double mesh_unit_;
};

/// Source of a band length: the extension of the cell along a fixed direction,
/// mesh::extent_along, such as the axis of a member. The same for every point of a cell.
///
/// \code
/// // The band along the axis z of a column, mesh in m and law in mm.
/// const mat::AxisBand along_column{{0.0, 0.0, 1.0}, 1.0e3};
/// \endcode
/// \ingroup band_sources
class AxisBand {
public:
    /// \param axis       direction of the band, of any length but zero [-]. A cell of spatial
    ///                   dimension 2 reads its first two components
    /// \param mesh_unit  length of one length unit of the mesh in the length unit of the law [-],
    ///                   for example 1.0e3 for a mesh in m and a law in mm
    /// \throws fall_n::Error of kind usage when mesh_unit is not positive and finite
    AxisBand(const std::array<double, 3>& axis, double mesh_unit)
        : axis_{axis}, mesh_unit_{detail::checked_mesh_unit(mesh_unit, "AxisBand")}
    {
    }

    /// Band length of a point.
    ///
    /// \param at  the point as its host shows it
    /// \throws fall_n::Error of kind usage when the host is not a mesh::Cell of dimension 3 or 2,
    ///         or when the axis is zero in the dimensions of the cell
    [[nodiscard]] BandLength operator()(const HostPoint& at) const
    {
        return {mesh_unit_ * detail::of_host_cell(
                                 at, "AxisBand", [this](const auto& cell) { return along(cell); })};
    }

private:
    template <std::size_t dim>
    [[nodiscard]] double along(const mesh::Cell<dim>& cell) const
    {
        std::array<double, dim> direction{};
        for (std::size_t d = 0; d < dim; ++d) {
            direction[d] = axis_[d];
        }
        return mesh::extent_along(cell, direction);
    }

    std::array<double, 3> axis_;
    double mesh_unit_;
};

} // namespace fall_n::mat
