// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Structured hexahedral mesh of a box, such as the volume of a beam segment: the input
/// mesh::BoxSpec, the builder mesh::make_box, for the cell kinds of mesh::Hex (Hex8, Hex20,
/// Hex27) and for any cell type with a lattice of nodes, the grid description mesh::BoxGrid of
/// its result, the grading end mesh::BiasEnd, the
/// faces mesh::BoxFace, and the axis helpers bias_axis, split_axis, check_axis, refine_axis
/// and find_interval with its result mesh::AxisLocation.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <concepts>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/Domain.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::mesh {

/// Kind of hexahedral cell of a box mesh.
///
/// hex20 and hex27 are both quadratic; only hex27 has face-centre and body-centre nodes
/// [Hughes2000_FEMlinearStaticDynamic]. The comments give the cell type and the
/// Gauss–Legendre rule that make_box uses for each kind.
enum class Hex {
    hex8,  ///< 8-node trilinear Lagrange cell: mesh::Lagrange<3, 2, 2, 2>, 2 × 2 × 2 points
    hex20, ///< 20-node quadratic serendipity cell: mesh::Serendipity<3, 3, 2>, 3 × 3 × 3 points
    hex27  ///< 27-node triquadratic Lagrange cell: mesh::Lagrange<3, 3, 3, 3>, 3 × 3 × 3 points
};

/// End of the local z axis of a box toward which bias_axis clusters the corner levels.
///
/// The label texts name the ends as in a column clamped at its base: "fixed_end" for z = 0
/// and "loaded_end" for z = length. They are what util::to_string writes and
/// util::from_string reads, and they differ from the enumerator names.
enum class BiasEnd {
    z_min, ///< cluster toward z = 0, the face z_min (label "fixed_end")
    z_max, ///< cluster toward z = length, the face z_max (label "loaded_end")
    both   ///< cluster toward both ends, symmetric about z = length/2 (label "both_ends")
};

/// Label table of BiasEnd, found by argument-dependent lookup (see util::Label).
///
/// \return the rows {z_min, "fixed_end"}, {z_max, "loaded_end"} and {both, "both_ends"}
[[nodiscard]] constexpr std::array<fall_n::util::Label<BiasEnd>, 3> labels(BiasEnd) noexcept
{
    using enum BiasEnd;
    return {{{z_min, "fixed_end"}, {z_max, "loaded_end"}, {both, "both_ends"}}};
}
static_assert(fall_n::util::is_complete(labels(BiasEnd{})));

/// Face of a box, named by the local axis normal to it and its side.
///
/// x_min and x_max are the faces at the first and last x grid line (local x = −width/2 and
/// +width/2 with the default levels), y_min and y_max likewise across the height, z_min the
/// face z = 0 at the origin of the box and z_max the face z = length.
enum class BoxFace { x_min, x_max, y_min, y_max, z_min, z_max };

/// Grid indices, node ids and local node coordinates of a box mesh made by make_box.
///
/// The nodes sit on a structured grid of num_nodes_x() × num_nodes_y() × num_nodes_z()
/// positions with indices (ix, iy, iz). For hex8 the grid lines are the cell corners (step 1).
/// For hex20 and hex27 the grid also has the mid-planes of every cell (step 2), and for a cell
/// type with n nodes per axis it has the n − 2 planes of its interior nodes (step n − 1). Cell
/// (ex, ey, ez) spans the indices step·ex … step·(ex + 1) along x, and likewise along y and z.
///
/// Every grid position is a node of the Domain, hex20 included: there the face-centre and
/// body-centre positions are nodes that no cell uses, and is_active() is false for them.
/// node_id() gives the id of any position; face_nodes() returns the active ones only.
///
/// Coordinates are local to the frame of the BoxSpec: x across the width, y across the height,
/// z along the length from 0 at the face z_min.
struct BoxGrid {
    ///@{
    /// Number of cells along local x, y and z [-]; num_nodes_x(), num_nodes_y() and
    /// num_nodes_z() count the grid positions.
    int num_cells_x, num_cells_y, num_cells_z;
    ///@}
    /// Grid index stride between the corners of a cell [-]: 1 for hex8, 2 for hex20 and hex27,
    /// n − 1 for a cell type with n nodes per axis.
    int step;
    ///@{
    /// Nominal cell sizes width/num_cells_x, height/num_cells_y and length/num_cells_z [L]. The
    /// actual sizes differ when levels are given or the z axis is graded; x(), y() and z() use
    /// them only as a fallback.
    double dx, dy, dz;
    ///@}
    ///@{
    /// Extents of the box along local x, y and z [L].
    double width, height, length;
    ///@}
    /// Kind of hexahedral cell of the mesh. Empty for a mesh of another cell type, made by
    /// make_box<BoxCell>.
    std::optional<Hex> hex;
    double bias_power{1.0}; ///< exponent p of the grading of the z levels [-]
    /// End of the z axis toward which the z levels cluster.
    BiasEnd bias_end{BiasEnd::z_min};
    /// Local x of every grid line [L], num_nodes_x() ascending values; make_box fills it. Empty
    /// makes x() use the uniform formula.
    std::vector<double> x_coordinates{};
    /// Local y of every grid line [L], num_nodes_y() ascending values; empty makes y() uniform.
    std::vector<double> y_coordinates{};
    /// Local z of every grid line [L], num_nodes_z() ascending values; empty makes z() uniform.
    std::vector<double> z_coordinates{};

    /// Number of grid positions along x, step · num_cells_x + 1 [-].
    int num_nodes_x() const noexcept { return step * num_cells_x + 1; }
    /// Number of grid positions along y, step · num_cells_y + 1 [-].
    int num_nodes_y() const noexcept { return step * num_cells_y + 1; }
    /// Number of grid positions along z, step · num_cells_z + 1 [-].
    int num_nodes_z() const noexcept { return step * num_cells_z + 1; }
    /// Number of grid positions, num_nodes_x() · num_nodes_y() · num_nodes_z() [-]. It equals the
    /// number of nodes make_box creates, the unused hex20 positions included.
    int num_nodes() const noexcept { return num_nodes_x() * num_nodes_y() * num_nodes_z(); }
    /// Number of cells, num_cells_x · num_cells_y · num_cells_z [-].
    int num_cells() const noexcept { return num_cells_x * num_cells_y * num_cells_z; }

    /// Local x coordinate of grid line ix [L].
    ///
    /// Returns x_coordinates[ix] when that entry exists. Otherwise it returns the uniform value
    /// −width/2 + ix · dx/step, which also extends the grid past its ends without an error.
    ///
    /// \param ix  grid index along x, 0 … num_nodes_x() − 1 inside the grid
    double x(int ix) const noexcept
    {
        if (!x_coordinates.empty() && ix >= 0 && ix < static_cast<int>(x_coordinates.size())) {
            return x_coordinates[static_cast<std::size_t>(ix)];
        }
        return -0.5 * width + static_cast<double>(ix) * (dx / static_cast<double>(step));
    }

    /// Local y coordinate of grid line iy [L]: y_coordinates[iy] when that entry exists,
    /// otherwise −height/2 + iy · dy/step.
    ///
    /// \param iy  grid index along y, 0 … num_nodes_y() − 1 inside the grid
    double y(int iy) const noexcept
    {
        if (!y_coordinates.empty() && iy >= 0 && iy < static_cast<int>(y_coordinates.size())) {
            return y_coordinates[static_cast<std::size_t>(iy)];
        }
        return -0.5 * height + static_cast<double>(iy) * (dy / static_cast<double>(step));
    }

    /// Local z coordinate of grid line iz [L]: z_coordinates[iz] when that entry exists,
    /// otherwise iz · dz/step, measured from the face z_min.
    ///
    /// \param iz  grid index along z, 0 … num_nodes_z() − 1 inside the grid
    double z(int iz) const noexcept
    {
        if (!z_coordinates.empty() && iz >= 0 && iz < static_cast<int>(z_coordinates.size())) {
            return z_coordinates[static_cast<std::size_t>(iz)];
        }
        return static_cast<double>(iz) * (dz / static_cast<double>(step));
    }

    /// Id of the node at grid position (ix, iy, iz), with x running fastest:
    /// id = ix + N_x (iy + N_y iz), N_x = num_nodes_x(), N_y = num_nodes_y().
    ///
    /// Ids run from 0 to num_nodes() − 1 over every position, active or not.
    ///
    /// \param ix, iy, iz  grid indices; 0 ≤ ix ≤ step · num_cells_x, and likewise for iy and iz
    ///                    (not checked)
    PetscInt node_id(int ix, int iy, int iz) const noexcept
    {
        return static_cast<PetscInt>(iz * num_nodes_x() * num_nodes_y() + iy * num_nodes_x() + ix);
    }

    /// Tells whether some cell of the mesh uses the node at grid position (ix, iy, iz).
    ///
    /// Every position is active, except for hex20. There a position is active when at
    /// most one of its indices is odd: all even is a cell corner and one odd an edge midpoint,
    /// while two odd is a face centre and three odd a body centre, which hex20 cells lack.
    /// Only the parity is tested; indices outside the grid are not rejected.
    [[nodiscard]] bool is_active(int ix, int iy, int iz) const noexcept
    {
        if (hex != Hex::hex20) {
            return true;
        }

        // Hex20 cells use corners and edge midpoints only. The grid keeps the face-centre and
        // body-centre positions of the quadratic grid as nodes, but no cell uses them, so
        // they get no degrees of freedom.
        const int odd_count = (std::abs(ix) % 2) + (std::abs(iy) % 2) + (std::abs(iz) % 2);
        return odd_count <= 1;
    }

    /// Ids of the active nodes on a face of the box.
    ///
    /// For hex8 these are the cell corners on the face, for hex27 every grid position on it,
    /// and for hex20 the corners and edge midpoints, without the face centres (see is_active).
    /// Order: on the x faces iz is the outer and iy the inner loop, on the y faces iz and ix,
    /// on the z faces iy and ix, so the lower axis index runs fastest.
    ///
    /// \param face  the face of the box
    /// \return the node ids, ready for boundary conditions on that face
    std::vector<PetscInt> face_nodes(BoxFace face) const
    {
        std::vector<PetscInt> ids;
        const auto push_if_active = [&](int ix, int iy, int iz) {
            if (is_active(ix, iy, iz)) {
                ids.push_back(node_id(ix, iy, iz));
            }
        };
        const int gnx = num_nodes_x() - 1; // max index in x
        const int gny = num_nodes_y() - 1;
        const int gnz = num_nodes_z() - 1;
        switch (face) {
        case BoxFace::x_min:
            ids.reserve(static_cast<std::size_t>(num_nodes_y() * num_nodes_z()));
            for (int iz = 0; iz <= gnz; ++iz)
                for (int iy = 0; iy <= gny; ++iy)
                    push_if_active(0, iy, iz);
            break;
        case BoxFace::x_max:
            ids.reserve(static_cast<std::size_t>(num_nodes_y() * num_nodes_z()));
            for (int iz = 0; iz <= gnz; ++iz)
                for (int iy = 0; iy <= gny; ++iy)
                    push_if_active(gnx, iy, iz);
            break;
        case BoxFace::y_min:
            ids.reserve(static_cast<std::size_t>(num_nodes_x() * num_nodes_z()));
            for (int iz = 0; iz <= gnz; ++iz)
                for (int ix = 0; ix <= gnx; ++ix)
                    push_if_active(ix, 0, iz);
            break;
        case BoxFace::y_max:
            ids.reserve(static_cast<std::size_t>(num_nodes_x() * num_nodes_z()));
            for (int iz = 0; iz <= gnz; ++iz)
                for (int ix = 0; ix <= gnx; ++ix)
                    push_if_active(ix, gny, iz);
            break;
        case BoxFace::z_min:
            ids.reserve(static_cast<std::size_t>(num_nodes_x() * num_nodes_y()));
            for (int iy = 0; iy <= gny; ++iy)
                for (int ix = 0; ix <= gnx; ++ix)
                    push_if_active(ix, iy, 0);
            break;
        case BoxFace::z_max:
            ids.reserve(static_cast<std::size_t>(num_nodes_x() * num_nodes_y()));
            for (int iy = 0; iy <= gny; ++iy)
                for (int ix = 0; ix <= gnx; ++ix)
                    push_if_active(ix, iy, gnz);
            break;
        }
        return ids;
    }
};

/// Input of make_box: size, divisions, cell kind, grading, placement and group of a box mesh.
///
/// In its local frame the box spans x ∈ [−width/2, width/2] across the width,
/// y ∈ [−height/2, height/2] across the height and z ∈ [0, length] along its axis; x_levels and
/// y_levels replace the first two ranges when given. The node at local (x, y, z) is placed at
/// origin + x e_x + y e_y + z e_z, so with the default levels origin is the centre of the face
/// z_min. BoxSpec::along places a box on the axis of a beam element.
///
/// e_x, e_y and e_z are the local axes in global components, the columns of the rotation from
/// the local to the global frame, and the identity by default. They must be orthonormal and
/// right-handed (not checked): make_box uses them as given, so other values shear or scale the
/// box, and a left-handed frame inverts the cells.
///
/// BoxSpec is an aggregate. Designated initializers name its fields in declaration order:
/// \code
/// const fall_n::mesh::BoxSpec spec{.width = 0.40, .height = 0.60, .length = 3.20,
///                                  .num_cells_x = 4, .num_cells_y = 6, .num_cells_z = 8,
///                                  .hex = fall_n::mesh::Hex::hex20};
/// \endcode
struct BoxSpec {
    double width;  ///< extent along local x [L]; checked positive only when x_levels is empty
    double height; ///< extent along local y [L]; checked positive only when y_levels is empty
    /// Extent along local z, the beam axis [L]. Set it, or let BoxSpec::along set it; make_box
    /// rejects a length that is not positive.
    double length = 0.0;
    int num_cells_x; ///< number of cells along local x [-], positive (checked by make_box)
    int num_cells_y; ///< number of cells along local y [-], positive (checked by make_box)
    int num_cells_z; ///< number of cells along local z [-], positive (checked by make_box)

    /// Kind of hexahedral cell, hex8 by default.
    Hex hex = Hex::hex8;

    /// Exponent p of the grading of the z levels [-], positive (checked by make_box).
    ///
    /// 1 gives uniform levels; p > 1 clusters them toward bias_end and
    /// 0 < p < 1 away from it (see bias_axis). The connectivity does not change.
    double bias_power = 1.0;
    /// End of the z axis toward which the levels cluster when bias_power > 1.
    BiasEnd bias_end = BiasEnd::z_min;

    /// Corner levels along local x [L], the cell boundaries across the width.
    ///
    /// Either empty, which gives num_cells_x equal cells on [−width/2, width/2], or
    /// num_cells_x + 1 strictly increasing values (checked by make_box). They need not be
    /// centred on x = 0.
    std::vector<double> x_levels{};
    /// Corner levels along local y [L]; empty gives num_cells_y equal cells on
    /// [−height/2, height/2], otherwise num_cells_y + 1 strictly increasing values (checked by
    /// make_box).
    std::vector<double> y_levels{};

    /// Global position of the local origin (0, 0, 0) of the box [L].
    std::array<double, 3> origin = {0.0, 0.0, 0.0};

    std::array<double, 3> e_x = {1.0, 0.0, 0.0}; ///< local x axis (width) in global components [-]
    std::array<double, 3> e_y = {0.0, 1.0, 0.0}; ///< local y axis (height) in global components [-]
    std::array<double, 3> e_z = {0.0, 0.0, 1.0}; ///< local z axis (length) in global components [-]

    /// Physical group name given to every cell (mesh::Cell::set_group).
    std::string group = "solid";

    /// Global position origin + x e_x + y e_y + z e_z of a point given in the local frame.
    ///
    /// \param local  local coordinates (x, y, z) [L]
    /// \return global coordinates [L]
    [[nodiscard]] std::array<double, 3> to_global(const std::array<double, 3>& local) const noexcept
    {
        return {
            origin[0] + local[0] * e_x[0] + local[1] * e_y[0] + local[2] * e_z[0],
            origin[1] + local[0] * e_x[1] + local[1] * e_y[1] + local[2] * e_z[1],
            origin[2] + local[0] * e_x[2] + local[1] * e_y[2] + local[2] * e_z[2],
        };
    }

    /// The box `cross` laid along the segment from `a` to `b`, the axis of a beam element.
    ///
    /// The result keeps every field of `cross` (width along e_x, height along e_y,
    /// divisions, cell type, bias, corner levels, group) and replaces the placement:
    ///
    ///     e_z = (b − a) / |b − a|            beam axis
    ///     e_x = (up × e_z) / |up × e_z|      weak axis
    ///     e_y = e_z × e_x                     strong axis, the part of `up` normal to e_z
    ///     length = |b − a|,  origin = a
    ///
    /// The origin is the end `a` and not the midpoint, because the box spans local
    /// z in [0, length] from the face z_min.
    ///
    /// \param a, b   end points of the axis [L], distinct
    /// \param up     reference direction of the strong axis, not parallel to b − a
    /// \param cross  section and mesh of the box; its length, origin and frame are ignored
    /// \return the placed box
    /// \throws fall_n::Error of kind input if a = b or `up` is parallel to b − a
    [[nodiscard]] static BoxSpec along(const std::array<double, 3>& a,
                                       const std::array<double, 3>& b,
                                       const std::array<double, 3>& up,
                                       BoxSpec cross)
    {
        const std::array<double, 3> ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const double L = std::sqrt(ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]);
        if (!(L > 0.0))
            throw Error{ErrorKind::input, "fall_n::mesh::BoxSpec::along: the end points coincide"};
        const std::array<double, 3> ez{ab[0] / L, ab[1] / L, ab[2] / L};

        std::array<double, 3> ex{up[1] * ez[2] - up[2] * ez[1], up[2] * ez[0] - up[0] * ez[2],
                                 up[0] * ez[1] - up[1] * ez[0]};
        const double norm_x = std::sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
        if (!(norm_x > 0.0))
            throw Error{ErrorKind::input,
                        "fall_n::mesh::BoxSpec::along: `up` is parallel to the axis"};
        ex = {ex[0] / norm_x, ex[1] / norm_x, ex[2] / norm_x};

        const std::array<double, 3> ey{ez[1] * ex[2] - ez[2] * ex[1], ez[2] * ex[0] - ez[0] * ex[2],
                                       ez[0] * ex[1] - ez[1] * ex[0]};

        cross.length = L;
        cross.origin = a;
        cross.e_x = ex;
        cross.e_y = ey;
        cross.e_z = ez;
        return cross;
    }
};

/// Corner levels of the longitudinal axis z ∈ [0, length], graded by a power law.
///
/// With n = subdivisions, s_i = i/n and p = bias_power, level i is z_i = length · g(s_i), where
///
///     g(s) = s^p                                         for BiasEnd::z_min,
///     g(s) = 1 − (1 − s)^p                               for BiasEnd::z_max,
///     g(s) = ½ (2s)^p if s ≤ ½, else 1 − ½ (2(1 − s))^p  for BiasEnd::both.
///
/// g increases strictly from g(0) = 0 to g(1) = 1, so the levels increase strictly, and the end
/// levels are set to exactly 0 and length. p = 1 gives equal cells. For p > 1 the cells shrink
/// toward the chosen end; with z_min the first cell is length · n^(−p) long.
///
/// \param length         length of the axis [L], positive
/// \param subdivisions   number of cells n [-], positive
/// \param bias_power     exponent p [-], positive
/// \param bias_location  end toward which the levels cluster when p > 1
/// \return the n + 1 corner levels [L], ascending
/// \throws fall_n::Error of kind input if subdivisions ≤ 0, or if length or bias_power is not
///         positive (NaN included)
inline std::vector<double> bias_axis(double length,
                                     int subdivisions,
                                     double bias_power,
                                     BiasEnd bias_location = BiasEnd::z_min)
{
    if (subdivisions <= 0) {
        throw Error{ErrorKind::input,
                    "fall_n::mesh::bias_axis: requires positive longitudinal subdivisions."};
    }
    if (!(length > 0.0)) {
        throw Error{ErrorKind::input, "fall_n::mesh::bias_axis: requires a positive length."};
    }
    if (!(bias_power > 0.0)) {
        throw Error{ErrorKind::input, "fall_n::mesh::bias_axis: requires bias_power > 0."};
    }

    std::vector<double> levels(static_cast<std::size_t>(subdivisions + 1), 0.0);
    for (int i = 0; i <= subdivisions; ++i) {
        const double s = static_cast<double>(i) / static_cast<double>(subdivisions);
        double biased_s = s;
        switch (bias_location) {
        case BiasEnd::z_min:
            biased_s = std::pow(s, bias_power);
            break;
        case BiasEnd::z_max:
            biased_s = 1.0 - std::pow(1.0 - s, bias_power);
            break;
        case BiasEnd::both:
            biased_s = s <= 0.5 ? 0.5 * std::pow(2.0 * s, bias_power)
                                : 1.0 - 0.5 * std::pow(2.0 * (1.0 - s), bias_power);
            break;
        }
        levels[static_cast<std::size_t>(i)] = length * biased_s;
    }
    levels.front() = 0.0;
    levels.back() = length;
    return levels;
}

/// Corner levels of n equal cells on [min_value, max_value].
///
/// Level i is min_value + i (max_value − min_value)/n, and the end levels are set to exactly
/// min_value and max_value.
///
/// \param min_value     first level [L]
/// \param max_value     last level [L], greater than min_value
/// \param subdivisions  number of cells n [-], positive
/// \return the n + 1 corner levels [L], ascending
/// \throws fall_n::Error of kind input if subdivisions ≤ 0 or max_value is not greater than
///         min_value (NaN included)
inline std::vector<double> split_axis(double min_value, double max_value, int subdivisions)
{
    if (subdivisions <= 0) {
        throw Error{ErrorKind::input, "fall_n::mesh::split_axis: requires positive subdivisions."};
    }
    if (!(max_value > min_value)) {
        throw Error{ErrorKind::input, "fall_n::mesh::split_axis: requires increasing axis bounds."};
    }

    std::vector<double> levels(static_cast<std::size_t>(subdivisions + 1), 0.0);
    const double delta = (max_value - min_value) / static_cast<double>(subdivisions);
    for (int i = 0; i <= subdivisions; ++i) {
        levels[static_cast<std::size_t>(i)] = min_value + delta * static_cast<double>(i);
    }
    levels.front() = min_value;
    levels.back() = max_value;
    return levels;
}

/// Checks that corner levels fit n cells: n + 1 strictly increasing values.
///
/// \param levels        corner levels [L]
/// \param subdivisions  number of cells n [-]
/// \param axis_name     name of the axis, used in the error message
/// \throws fall_n::Error of kind input if levels.size() ≠ n + 1 or some level does not exceed the
///         one before it
inline void
check_axis(const std::vector<double>& levels, int subdivisions, std::string_view axis_name)
{
    if (levels.size() != static_cast<std::size_t>(subdivisions + 1)) {
        throw Error{ErrorKind::input, std::string{"fall_n::mesh::check_axis: requires "} +
                                          std::string{axis_name} +
                                          " corner levels to match the number of elements + 1."};
    }
    for (std::size_t i = 1; i < levels.size(); ++i) {
        if (!(levels[i] > levels[i - 1])) {
            throw Error{ErrorKind::input,
                        std::string{"fall_n::mesh::check_axis: requires strictly "} +
                            "increasing " + std::string{axis_name} + " corner levels."};
        }
    }
}

/// Node levels of one axis from its corner levels.
///
/// step 1 (hex8) returns the corner levels. step 2 (hex20, hex27) inserts the midpoint of every
/// interval, which gives 2n + 1 levels: the mid-plane nodes of quadratic cells sit halfway
/// between corners, so the cells map their natural coordinate affinely along the axis.
///
/// \param corner_levels  n + 1 corner levels [L], ascending (not checked)
/// \param step           grid index stride between cell corners, 1 or 2
/// \return the n · step + 1 node levels [L]
/// \throws fall_n::Error of kind input if corner_levels has fewer than two values, and of kind
///         unsupported if step is not 1 or 2.
inline std::vector<double> refine_axis(const std::vector<double>& corner_levels, int step)
{
    if (corner_levels.size() < 2) {
        throw Error{ErrorKind::input,
                    "fall_n::mesh::refine_axis: requires at least two corner levels."};
    }
    if (step != 1 && step != 2) {
        throw Error{ErrorKind::unsupported,
                    "fall_n::mesh::refine_axis: supports only step 1 (linear) or 2 (quadratic)."};
    }

    if (step == 1) {
        return corner_levels;
    }

    const auto element_count = corner_levels.size() - 1;
    std::vector<double> levels(2 * element_count + 1, 0.0);
    for (std::size_t e = 0; e < element_count; ++e) {
        const auto i0 = static_cast<std::size_t>(2 * e);
        const auto i1 = i0 + 1;
        const auto i2 = i0 + 2;
        levels[i0] = corner_levels[e];
        levels[i1] = 0.5 * (corner_levels[e] + corner_levels[e + 1]);
        levels[i2] = corner_levels[e + 1];
    }
    levels.back() = corner_levels.back();
    return levels;
}

/// Location of a coordinate along one box axis: its cell layer and its natural coordinate in it.
///
/// It is a parametric location, not a point: it has no coordinates in space.
struct AxisLocation {
    int cell{0}; ///< index e of the corner interval [c_e, c_{e+1}] holding the coordinate, 0-based
    double xi{
        0.0}; ///< natural coordinate ξ ∈ [−1, 1] in that interval: −1 at c_e, +1 at c_{e+1} [-]
};

/// Locates a coordinate among the corner levels of an axis: its cell layer and natural coordinate.
///
/// For c_e ≤ c < c_{e+1} the result is cell = e and ξ = 2 (c − c_e)/(c_{e+1} − c_e) − 1, so a
/// coordinate on an interior level c_e belongs to interval e with ξ = −1. A coordinate outside
/// the levels is clamped: c ≤ c_0 gives (0, −1) and c ≥ c_n gives (n − 1, +1). The cells of a
/// box map ξ affinely along each axis (see refine_axis), so ξ is the exact natural coordinate
/// inside a hex8, hex20 or hex27 cell. rc::make_reinforced_box uses it to place
/// embedded bar nodes in their host cells.
///
/// \param corner_levels  n + 1 corner levels [L], strictly increasing (not checked)
/// \param coordinate     coordinate along the same axis [L]
/// \return the location, with cell ∈ [0, n − 1] and xi ∈ [−1, 1]
/// \throws fall_n::Error of kind input if corner_levels has fewer than two values
inline AxisLocation find_interval(const std::vector<double>& corner_levels, double coordinate)
{
    if (corner_levels.size() < 2) {
        throw Error{ErrorKind::input,
                    "fall_n::mesh::find_interval: requires at least two axis levels."};
    }

    if (coordinate <= corner_levels.front()) {
        return {0, -1.0};
    }
    if (coordinate >= corner_levels.back()) {
        return {static_cast<int>(corner_levels.size()) - 2, 1.0};
    }

    const auto upper = std::upper_bound(corner_levels.begin(), corner_levels.end(), coordinate);
    const auto element_index = static_cast<int>(std::distance(corner_levels.begin(), upper) - 1);
    const double x0 = corner_levels[static_cast<std::size_t>(element_index)];
    const double x1 = corner_levels[static_cast<std::size_t>(element_index + 1)];
    const double local = (coordinate - x0) / (x1 - x0);
    return {
        element_index,
        std::clamp(2.0 * local - 1.0, -1.0, 1.0),
    };
}

} // namespace fall_n::mesh

namespace fall_n::mesh::detail {

/// Corner levels of the three axes of a box, the boundaries of its cells [L].
struct BoxLevels {
    std::vector<double> x; ///< num_cells_x + 1 levels across the width
    std::vector<double> y; ///< num_cells_y + 1 levels across the height
    std::vector<double> z; ///< num_cells_z + 1 levels along the length
};

/// Corner levels of a box: those of the spec or equal cells across the section, graded by
/// bias_axis along z.
///
/// \throws fall_n::Error of kind input on the conditions of make_box
inline BoxLevels box_levels(const BoxSpec& spec)
{
    BoxLevels levels;
    levels.x = spec.x_levels.empty()
                   ? split_axis(-0.5 * spec.width, 0.5 * spec.width, spec.num_cells_x)
                   : spec.x_levels;
    check_axis(levels.x, spec.num_cells_x, "x");
    levels.y = spec.y_levels.empty()
                   ? split_axis(-0.5 * spec.height, 0.5 * spec.height, spec.num_cells_y)
                   : spec.y_levels;
    check_axis(levels.y, spec.num_cells_y, "y");
    levels.z = bias_axis(spec.length, spec.num_cells_z, spec.bias_power, spec.bias_end);
    return levels;
}

/// Adds one node per position of the grid, with id BoxGrid::node_id, at its global position
/// origin + x e_x + y e_y + z e_z.
inline void add_box_nodes(Domain<3>& domain, const BoxGrid& grid, const BoxSpec& spec)
{
    domain.reserve_nodes(static_cast<std::size_t>(grid.num_nodes()));
    for (int iz = 0; iz < grid.num_nodes_z(); ++iz) {
        for (int iy = 0; iy < grid.num_nodes_y(); ++iy) {
            for (int ix = 0; ix < grid.num_nodes_x(); ++ix) {
                const std::array<double, 3> x =
                    spec.to_global({grid.x(ix), grid.y(iy), grid.z(iz)});
                domain.add_node(grid.node_id(ix, iy, iz), x[0], x[1], x[2]);
            }
        }
    }
}

} // namespace fall_n::mesh::detail

namespace fall_n::mesh {

/// Builds the Domain<3> of a structured hexahedral box mesh and the grid that indexes its nodes.
/// \ingroup box_builders
///
/// Steps: the corner levels across the section (x_levels and y_levels, or equal cells), the
/// graded corner levels along z (bias_axis), the node levels (refine_axis); one node per grid
/// position, with id BoxGrid::node_id and global position origin + x e_x + y e_y + z e_z,
/// hex20 included, where the face-centre and body-centre positions become nodes that no cell
/// uses; one cell per (ex, ey, ez), x fastest, with ids 0, 1, … and the group spec.group; then
/// Domain::build. The cell types and rules are those listed at mesh::Hex.
///
/// \code
/// auto [domain, grid] = fall_n::mesh::make_box({.width = 0.40, .height = 0.60, .length = 3.20,
///                                               .num_cells_x = 4, .num_cells_y = 6,
///                                               .num_cells_z = 8,
///                                               .hex = fall_n::mesh::Hex::hex20});
/// const auto base_nodes = grid.face_nodes(fall_n::mesh::BoxFace::z_min);
/// \endcode
///
/// \param spec  the box; read only
/// \param comm  communicator of the domain; each of its ranks keeps a part of the mesh, and the
///              grid describes the whole of it on every rank
/// \return the built domain and the grid of its nodes
/// \pre PetscInitialize has run, since Domain::build creates the DMPlex (not checked)
/// \pre spec.e_x, spec.e_y and spec.e_z are orthonormal and right-handed (not checked)
/// \throws fall_n::Error of kind input if num_cells_x, num_cells_y or num_cells_z is not positive,
///         if length or bias_power is not positive, if width or height is not
///         positive while its levels are empty, or if x_levels or y_levels does not hold n + 1
///         strictly increasing values
inline std::pair<Domain<3>, BoxGrid> make_box(const BoxSpec& spec, MPI_Comm comm = PETSC_COMM_SELF)
{
    const int step = (spec.hex == Hex::hex8) ? 1 : 2;
    const double dx = spec.width / static_cast<double>(spec.num_cells_x);
    const double dy = spec.height / static_cast<double>(spec.num_cells_y);
    const double dz = spec.length / static_cast<double>(spec.num_cells_z);
    const detail::BoxLevels corners = detail::box_levels(spec);

    BoxGrid grid{spec.num_cells_x,
                 spec.num_cells_y,
                 spec.num_cells_z,
                 step,
                 dx,
                 dy,
                 dz,
                 spec.width,
                 spec.height,
                 spec.length,
                 spec.hex,
                 spec.bias_power,
                 spec.bias_end,
                 refine_axis(corners.x, step),
                 refine_axis(corners.y, step),
                 refine_axis(corners.z, step)};

    Domain<3> domain{comm};

    // Nodes: (n_x + 1)(n_y + 1)(n_z + 1) for hex8 and (2 n_x + 1)(2 n_y + 1)(2 n_z + 1) for
    // hex20 and hex27, with n_x = num_cells_x and likewise along y and z.
    // Every grid position becomes a node, also for hex20, whose face-centre and body-centre
    // nodes belong to no cell and get no degrees of freedom.
    detail::add_box_nodes(domain, grid, spec);

    // Cells, x fastest, with ids 0, 1, ...
    std::size_t tag = 0;

    if (spec.hex == Hex::hex8) {
        // Hex8, mesh::Lagrange<3, 2, 2, 2>: corners in the node order of geom::LagrangeCell,
        // first index fastest.
        for (int iz = 0; iz < spec.num_cells_z; ++iz) {
            for (int iy = 0; iy < spec.num_cells_y; ++iy) {
                for (int ix = 0; ix < spec.num_cells_x; ++ix) {
                    PetscInt conn[8] = {
                        grid.node_id(ix, iy, iz),         grid.node_id(ix + 1, iy, iz),
                        grid.node_id(ix, iy + 1, iz),     grid.node_id(ix + 1, iy + 1, iz),
                        grid.node_id(ix, iy, iz + 1),     grid.node_id(ix + 1, iy, iz + 1),
                        grid.node_id(ix, iy + 1, iz + 1), grid.node_id(ix + 1, iy + 1, iz + 1),
                    };
                    auto& geom = domain.add_cell<Lagrange<3, 2, 2, 2>>(gauss::Legendre<2, 2, 2>{},
                                                                       tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    } else if (spec.hex == Hex::hex20) {
        // Hex20, mesh::Serendipity<3, 3, 2>, in the node order of geom::SerendipityCell<3, 2>
        // (natural coordinates of each node on the right):
        //    0–7   : corners, all grid indices even
        //    8–11  : edge midpoints of the face ζ = −1
        //    12–15 : edge midpoints of the face ζ = +1
        //    16–19 : midpoints of the edges along ζ
        for (int iz = 0; iz < spec.num_cells_z; ++iz) {
            for (int iy = 0; iy < spec.num_cells_y; ++iy) {
                for (int ix = 0; ix < spec.num_cells_x; ++ix) {
                    const int bx = 2 * ix, by = 2 * iy, bz = 2 * iz;
                    PetscInt conn[20] = {
                        grid.node_id(bx, by, bz),             //  0 (-1,-1,-1)
                        grid.node_id(bx + 2, by, bz),         //  1 (+1,-1,-1)
                        grid.node_id(bx + 2, by + 2, bz),     //  2 (+1,+1,-1)
                        grid.node_id(bx, by + 2, bz),         //  3 (-1,+1,-1)
                        grid.node_id(bx, by, bz + 2),         //  4 (-1,-1,+1)
                        grid.node_id(bx + 2, by, bz + 2),     //  5 (+1,-1,+1)
                        grid.node_id(bx + 2, by + 2, bz + 2), //  6 (+1,+1,+1)
                        grid.node_id(bx, by + 2, bz + 2),     //  7 (-1,+1,+1)
                        grid.node_id(bx + 1, by, bz),         //  8 ( 0,-1,-1)
                        grid.node_id(bx + 2, by + 1, bz),     //  9 (+1, 0,-1)
                        grid.node_id(bx + 1, by + 2, bz),     // 10 ( 0,+1,-1)
                        grid.node_id(bx, by + 1, bz),         // 11 (-1, 0,-1)
                        grid.node_id(bx + 1, by, bz + 2),     // 12 ( 0,-1,+1)
                        grid.node_id(bx + 2, by + 1, bz + 2), // 13 (+1, 0,+1)
                        grid.node_id(bx + 1, by + 2, bz + 2), // 14 ( 0,+1,+1)
                        grid.node_id(bx, by + 1, bz + 2),     // 15 (-1, 0,+1)
                        grid.node_id(bx, by, bz + 1),         // 16 (-1,-1, 0)
                        grid.node_id(bx + 2, by, bz + 1),     // 17 (+1,-1, 0)
                        grid.node_id(bx + 2, by + 2, bz + 1), // 18 (+1,+1, 0)
                        grid.node_id(bx, by + 2, bz + 1),     // 19 (-1,+1, 0)
                    };
                    auto& geom = domain.add_cell<Serendipity<3, 3, 2>>(gauss::Legendre<3, 3, 3>{},
                                                                       tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    } else {
        // Hex27, mesh::Lagrange<3, 3, 3, 3>: conn[i0 + 3·i1 + 9·i2], first index fastest, the
        // node order of geom::LagrangeCell.
        for (int iz = 0; iz < spec.num_cells_z; ++iz) {
            for (int iy = 0; iy < spec.num_cells_y; ++iy) {
                for (int ix = 0; ix < spec.num_cells_x; ++ix) {
                    const int bx = 2 * ix, by = 2 * iy, bz = 2 * iz;
                    PetscInt conn[27];
                    for (int i2 = 0; i2 < 3; ++i2)
                        for (int i1 = 0; i1 < 3; ++i1)
                            for (int i0 = 0; i0 < 3; ++i0)
                                conn[i0 + 3 * i1 + 9 * i2] =
                                    grid.node_id(bx + i0, by + i1, bz + i2);
                    auto& geom = domain.add_cell<Lagrange<3, 3, 3, 3>>(gauss::Legendre<3, 3, 3>{},
                                                                       tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    }

    domain.build();

    return {std::move(domain), std::move(grid)};
}

/// Hexahedral cell type that make_box<BoxCell> places: a bound cell of three axes in space with
/// the same number of nodes on each, on a lattice, and with a rule of its own.
///
/// mesh::Lagrange<3, n, n, n> and mesh::Spectral<3, n, n, n> model it.
///
/// \tparam C  bound cell type
template <typename C>
concept BoxCell = Latticed<C> && C::dim == 3 && C::tdim == 3 && C::cell_type::extents[0] >= 2 &&
                  C::cell_type::extents[0] == C::cell_type::extents[1] &&
                  C::cell_type::extents[1] == C::cell_type::extents[2] &&
                  fall_n::gauss::Rule<typename C::rule_type>;

/// Builds the structured mesh of a box with the cells of a given type, such as mesh::Spectral.
/// \ingroup box_builders
///
/// The box, its levels, the numbering of nodes and cells and the group are those of
/// make_box(spec). Each cell interval holds the nodes of the cell type, at the image of the
/// coordinates of its reference nodes on that axis, and each cell takes the rule C::rule_type.
/// The kind of cell is C, so spec.hex keeps its default.
///
/// \code
/// using Cell = fall_n::mesh::Spectral<3, 5, 5, 5>;
/// auto [domain, grid] = fall_n::mesh::make_box<Cell>({.width = 1.0, .height = 1.0,
///                                                     .length = 10.0, .num_cells_x = 1,
///                                                     .num_cells_y = 1, .num_cells_z = 10});
/// \endcode
///
/// \tparam C     bound cell type; models BoxCell
/// \param  spec  the box; read only
/// \param  comm  communicator of the domain, as in make_box(spec)
/// \return the built domain and the grid of its nodes, with step n − 1. The kind BoxGrid::hex is
///         set for mesh::Lagrange with 2 or 3 nodes per axis, and empty for any other type
/// \pre PetscInitialize has run, since Domain::build creates the DMPlex (not checked)
/// \throws fall_n::Error of kind input on the conditions of make_box(spec), and of kind usage when
///         spec.hex names another kind of cell
template <BoxCell C>
std::pair<Domain<3>, BoxGrid> make_box(const BoxSpec& spec, MPI_Comm comm = PETSC_COMM_SELF)
{
    constexpr std::size_t n = C::cell_type::extents[0];
    constexpr int step = static_cast<int>(n) - 1;
    constexpr std::optional<Hex> kind =
        std::same_as<C, Lagrange<3, 2, 2, 2>>   ? std::optional{Hex::hex8}
        : std::same_as<C, Lagrange<3, 3, 3, 3>> ? std::optional{Hex::hex27}
                                                : std::nullopt;
    if (spec.hex != Hex::hex8 && spec.hex != kind)
        throw Error{ErrorKind::usage,
                    "fall_n::mesh::make_box: the cell type is a template argument here; leave "
                    "BoxSpec::hex at its default."};

    // Node levels of one axis: node j of a cell at (1 + ξ_j)/2 of its interval.
    const auto place_nodes = [](const std::vector<double>& corners) {
        std::vector<double> levels;
        levels.reserve((corners.size() - 1) * (n - 1) + 1);
        for (std::size_t e = 0; e + 1 < corners.size(); ++e) {
            levels.push_back(corners[e]);
            for (std::size_t j = 1; j + 1 < n; ++j) {
                const double xi = C::cell_type::reference_nodes[j].coord(0);
                levels.push_back(0.5 * ((1.0 - xi) * corners[e] + (1.0 + xi) * corners[e + 1]));
            }
        }
        levels.push_back(corners.back());
        return levels;
    };

    const detail::BoxLevels corners = detail::box_levels(spec);
    BoxGrid grid{spec.num_cells_x,
                 spec.num_cells_y,
                 spec.num_cells_z,
                 step,
                 spec.width / static_cast<double>(spec.num_cells_x),
                 spec.height / static_cast<double>(spec.num_cells_y),
                 spec.length / static_cast<double>(spec.num_cells_z),
                 spec.width,
                 spec.height,
                 spec.length,
                 kind,
                 spec.bias_power,
                 spec.bias_end,
                 place_nodes(corners.x),
                 place_nodes(corners.y),
                 place_nodes(corners.z)};

    Domain<3> domain{comm};
    detail::add_box_nodes(domain, grid, spec);

    std::size_t tag = 0;
    std::array<PetscInt, C::num_nodes> conn{};
    for (int ez = 0; ez < spec.num_cells_z; ++ez) {
        for (int ey = 0; ey < spec.num_cells_y; ++ey) {
            for (int ex = 0; ex < spec.num_cells_x; ++ex) {
                std::size_t a = 0; // Local node, first axis fastest.
                for (int iz = 0; iz <= step; ++iz)
                    for (int iy = 0; iy <= step; ++iy)
                        for (int ix = 0; ix <= step; ++ix)
                            conn[a++] =
                                grid.node_id(step * ex + ix, step * ey + iy, step * ez + iz);
                domain.template add_cell<C>(typename C::rule_type{}, tag++, conn.data())
                    .set_group(spec.group);
            }
        }
    }
    domain.build();

    return {std::move(domain), std::move(grid)};
}

} // namespace fall_n::mesh
