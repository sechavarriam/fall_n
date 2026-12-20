#pragma once

/// \file
/// Box mesh of hexahedral cells with embedded reinforcement. rc::make_reinforced_box adds the
/// longitudinal bars (rc::Bar, rc::LongitudinalBars) and the transverse paths (rc::BarPath,
/// rc::TransverseSpec) as line cells at their exact positions, locates every bar node in its
/// host cell (rc::Embedding) and returns rc::ReinforcedBox. The bars keep nodes of their own,
/// unlike the embedded reinforcement of [ElwiHrudey1989_CurvedEmbeddedReinforcement].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/mesh/box.hh>

namespace fall_n::rc {

/// One longitudinal bar of a reinforced box, at its exact position in the cross-section.
///
/// The bar runs along the box axis at the section coordinates (y, z), which lie along the local
/// x and y axes of the box (e_x and e_y). Its nodes are not snapped to the host grid. Each node
/// lies inside a host cell, and an Embedding records the cell and the natural coordinates.
struct Bar {
    double y{0};         ///< section coordinate y, along the local x axis (width) of the box [L]
    double z{0};         ///< section coordinate z, along the local y axis (height) of the box [L]
    double area{0};      ///< cross-sectional area of the bar [L²]
    double diameter{0};  ///< bar diameter [L], passed to ReinforcedBox::diameters for output
    std::string group = "rebar";  ///< group of the bar cells in the domain
};

/// Host cell and natural coordinates of one embedded node in a box mesh.
///
/// The host displacement at the node is u = Σ_a N_a(ξ, η, ζ) u_a over the nodes a of the host
/// cell, and rc::RebarTie ties the node to it.
struct Embedding {
    PetscInt  node{-1};         ///< node id in the Domain; −1 until set
    int       host_elem_ix{0};  ///< index of the host cell along the local x axis of the box [-]
    int       host_elem_iy{0};  ///< index of the host cell along the local y axis of the box [-]
    int       host_elem_iz{0};  ///< index of the host cell along the local z axis of the box [-]
    double    xi{0};            ///< natural coordinate ξ ∈ [−1, 1] in the host cell, along x [-]
    double    eta{0};           ///< natural coordinate η ∈ [−1, 1] in the host cell, along y [-]
    double    zeta{0};          ///< natural coordinate ζ ∈ [−1, 1] in the host cell, along z [-]
};

/// Longitudinal bars of a reinforced box.
struct LongitudinalBars {
    std::vector<Bar> bars;  ///< the bars, in the order of ReinforcedBox::diameters and embeddings
};

/// Embedded path of reinforcement: a polyline whose points become nodes at exact positions.
///
/// It covers what the longitudinal bars do not: ties, stirrup legs, boundary bars and any other
/// embedded bar. Every point becomes a node located in its host cell, and every segment a
/// two-node line cell with the group of the path.
struct BarPath {
    /// Points in the local frame of the box (x, y, z) [L], at least two.
    std::vector<std::array<double, 3>> points{};
    bool closed{false};      ///< true adds the segment from the final point back to the first
    double area{0.0};        ///< cross-sectional area [L²], positive
    double diameter{0.0};    ///< diameter [L]
    std::string group{"embedded_rebar"};  ///< group of the path cells in the domain
    /// Gauss points per segment [-]. 1 gives one station, which the two-node Timoshenko beam
    /// TimoshenkoBeamN<2> needs when the path is modeled with beams. Any other value gives 2,
    /// as for a truss.
    std::size_t num_points{2};
};

/// Transverse reinforcement of a reinforced box: its embedded paths.
struct TransverseSpec {
    std::vector<BarPath> polylines{};  ///< the paths; PathSegment::path indexes them
};

/// Data of one line cell of an embedded path: owning path, segment and bar properties.
struct PathSegment {
    std::size_t path{0};     ///< index of the owning path in TransverseSpec::polylines [-]
    std::size_t segment{0};  ///< index of the segment within the path [-]
    double area{0.0};        ///< cross-sectional area of the path [L²]
    double diameter{0.0};    ///< diameter of the path [L]
    std::string group{"embedded_rebar"};  ///< group of the cell in the domain
};

/// Number of nodes of the line cells of the longitudinal bars.
enum class BarDegree {
    automatic,  ///< three nodes on a hex27 host, two on hex8 and hex20 hosts
    linear,     ///< two-node cells
    quadratic   ///< three-node cells; needs a quadratic host, hex20 or hex27
};

/// Label table of BarDegree, found by argument-dependent lookup (see util::Label).
///
/// The texts are the keys written to output files. For linear and quadratic they differ from
/// the enumerator names.
[[nodiscard]] constexpr std::array<fall_n::util::Label<BarDegree>, 3> labels(BarDegree) noexcept
{
    using enum BarDegree;
    return {{{automatic, "automatic"},
             {linear, "two_node_linear"},
             {quadratic, "three_node_quadratic"}}};
}
static_assert(fall_n::util::is_complete(labels(BarDegree{})));

/// Text of a bar degree, its row in labels(BarDegree).
[[nodiscard]] constexpr std::string_view to_string(BarDegree interpolation) noexcept
{
    return fall_n::util::to_string(interpolation);
}

}  // namespace fall_n::rc

namespace fall_n::rc::detail {

/// Number of nodes of a longitudinal bar cell for a host cell kind and a requested degree.
///
/// \param hex_order      kind of hexahedral host cell
/// \param interpolation  requested degree
/// \return 2 or 3 [-]
/// \throws fall_n::Error of kind unsupported if quadratic is requested on a hex8 host, and of
///         kind input for a value outside the enumerators
[[nodiscard]] inline std::size_t num_bar_nodes(
    mesh::Hex hex_order,
    BarDegree interpolation)
{
    switch (interpolation) {
        case BarDegree::automatic:
            // Three-node bars only on a hex27 host. A hex20 host gets
            // two-node bars unless quadratic is requested.
            return hex_order == mesh::Hex::hex27 ? 3u : 2u;
        case BarDegree::linear:
            return 2u;
        case BarDegree::quadratic:
            if (hex_order == mesh::Hex::hex8) {
                throw Error{ErrorKind::unsupported,
                    "fall_n::rc::make_reinforced_box: Three-node embedded rebar interpolation "
                    "requires a quadratic host mesh."};
            }
            return 3u;
    }
    throw Error{ErrorKind::input,
        "fall_n::rc::make_reinforced_box: Unsupported rebar line interpolation."};
}

}  // namespace fall_n::rc::detail

namespace fall_n::rc {

/// Half-open range [first, end) of cell indices in Domain::cells().
struct ElementRange {
    std::size_t first;  ///< index of the first cell of the range
    std::size_t end;   ///< index one past the final cell of the range
};

/// Result of make_reinforced_box: the built domain, its grid, and the bar and path data.
///
/// The domain holds the host cells first, then the bar cells (bar_range), then the path cells
/// (path_range). Its nodes are the host grid nodes, then the bar nodes bar by bar, then the
/// path nodes path by path.
struct ReinforcedBox {
    Domain<3>          domain;  ///< host, bar and path cells with their nodes, built
    mesh::BoxGrid      grid;    ///< grid of the host box mesh
    ElementRange  bar_range;    ///< cells of the longitudinal bars, num_cells_z per bar
    ElementRange  path_range{0, 0};  ///< cells of the embedded paths, one per segment
    BarDegree degree{
        BarDegree::automatic};  ///< degree requested for the bar cells
    std::size_t num_bar_nodes{2};  ///< nodes per bar cell, 2 or 3 [-]

    /// Host cell and natural coordinates of every bar node, bar by bar, with
    /// step · num_cells_z + 1 nodes per bar (step = 1 for hex8, 2 otherwise).
    std::vector<Embedding> embeddings;

    /// Diameter of every bar [L], in the order of LongitudinalBars::bars.
    std::vector<double> diameters;

    /// Host cell and natural coordinates of every path node, path by path in point order.
    std::vector<Embedding> path_embeddings;
    /// Data of every path cell, in the order of path_range.
    std::vector<PathSegment> segments;
};

/// Global position origin + x e_x + y e_y + z e_z of a point given in the local frame of a box.
///
/// \param spec   box, whose origin and axes are used
/// \param local  local coordinates (x, y, z) [L]
/// \return global coordinates [L]
inline std::array<double, 3> prismatic_local_to_global(
    const mesh::BoxSpec& spec,
    const std::array<double, 3>& local) noexcept
{
    return {
        spec.origin[0] + local[0] * spec.e_x[0] +
            local[1] * spec.e_y[0] + local[2] * spec.e_z[0],
        spec.origin[1] + local[0] * spec.e_x[1] +
            local[1] * spec.e_y[1] + local[2] * spec.e_z[1],
        spec.origin[2] + local[0] * spec.e_x[2] +
            local[1] * spec.e_y[2] + local[2] * spec.e_z[2],
    };
}

/// Host cell and natural coordinates of a node at a point of the local frame of a box.
///
/// Each local coordinate is located among the corner levels of its axis with
/// mesh::find_interval, so a point outside the box is clamped to its boundary.
///
/// \param x_corner_levels  corner levels along local x [L], increasing
/// \param y_corner_levels  corner levels along local y [L], increasing
/// \param z_corner_levels  corner levels along local z [L], increasing
/// \param node_id          node id stored in the result
/// \param local            local coordinates (x, y, z) of the node [L]
/// \return the embedding of the node
/// \throws fall_n::Error of kind input if a level vector has fewer than two values
inline Embedding embed_point(
    const std::vector<double>& x_corner_levels,
    const std::vector<double>& y_corner_levels,
    const std::vector<double>& z_corner_levels,
    PetscInt node_id,
    const std::array<double, 3>& local)
{
    const auto x_location =
        mesh::find_interval(x_corner_levels, local[0]);
    const auto y_location =
        mesh::find_interval(y_corner_levels, local[1]);
    const auto z_location =
        mesh::find_interval(z_corner_levels, local[2]);
    return Embedding{
        node_id,
        x_location.cell,
        y_location.cell,
        z_location.cell,
        x_location.xi,
        y_location.xi,
        z_location.xi};
}

/// Builds a box mesh of hexahedral cells with longitudinal bars and embedded paths.
///
/// The host nodes and cells are those of mesh::make_box for spec, with the same ids, cell types
/// and rules. Each bar gets step · num_cells_z + 1 nodes at its exact section position, one per
/// z level of the grid, with ids after the host nodes. It also gets num_cells_z line cells:
/// two-node cells on every step-th node, or three-node cells on consecutive nodes. Each path
/// gets one node per point and one two-node cell per segment. Every bar and path node is
/// located in its host cell. The bar nodes are distinct from the host nodes, even where a bar
/// lies on a grid line, and share no DOFs with the host, so the caller ties them to it, for
/// example with rc::RebarTie.
///
/// \param spec                      host box: size, cells, kind, grading, placement and group
/// \param rebar                     longitudinal bars
/// \param rebar_line_interpolation  degree of the bar cells
/// \param embedded_rebar            embedded paths, none by default
/// \return the built domain with the data of its bars and paths
/// \throws fall_n::Error of kind unsupported if quadratic bar cells are requested on a hex8
///         host, and of kind input if a path has fewer than two points or an area that is
///         not positive, or if the levels of spec are invalid (mesh::check_axis)
inline ReinforcedBox
make_reinforced_box(const mesh::BoxSpec& spec,
                                 const LongitudinalBars& rebar,
                                 BarDegree rebar_line_interpolation =
                                     BarDegree::automatic,
                                 const TransverseSpec& embedded_rebar = {})
{
    const int step = (spec.hex == mesh::Hex::hex8) ? 1 : 2;
    const double dx = spec.width  / static_cast<double>(spec.num_cells_x);
    const double dy = spec.height / static_cast<double>(spec.num_cells_y);
    const double dz = spec.length / static_cast<double>(spec.num_cells_z);
    const auto x_corner_levels = spec.x_levels.empty()
                                     ? mesh::split_axis(
                                           -0.5 * spec.width,
                                           0.5 * spec.width,
                                           spec.num_cells_x)
                                     : spec.x_levels;
    mesh::check_axis(x_corner_levels, spec.num_cells_x, "x");
    const auto y_corner_levels = spec.y_levels.empty()
                                     ? mesh::split_axis(
                                           -0.5 * spec.height,
                                           0.5 * spec.height,
                                           spec.num_cells_y)
                                     : spec.y_levels;
    mesh::check_axis(y_corner_levels, spec.num_cells_y, "y");
    const auto z_corner_levels = mesh::bias_axis(
        spec.length,
        spec.num_cells_z,
        spec.longitudinal_bias_power,
        spec.longitudinal_bias_location);
    const auto x_coordinates =
        mesh::refine_axis(x_corner_levels, step);
    const auto y_coordinates =
        mesh::refine_axis(y_corner_levels, step);
    const auto z_coordinates =
        mesh::refine_axis(z_corner_levels, step);

    mesh::BoxGrid grid{
        spec.num_cells_x, spec.num_cells_y, spec.num_cells_z,
        step,
        dx, dy, dz,
        spec.width, spec.height, spec.length,
        spec.hex,
        spec.longitudinal_bias_power,
        spec.longitudinal_bias_location,
        x_coordinates,
        y_coordinates,
        z_coordinates
    };

    Domain<3> domain;

    // ── Host nodes, with the ids and positions of mesh::make_box ──
    const auto total_hex_nodes = static_cast<std::size_t>(grid.num_nodes());
    const auto num_bars = rebar.bars.size();
    const auto rebar_nodes_per_bar =
        static_cast<std::size_t>(step * spec.num_cells_z + 1);
    const auto total_rebar_nodes = num_bars * rebar_nodes_per_bar;
    std::size_t total_embedded_rebar_nodes = 0;
    for (const auto& polyline : embedded_rebar.polylines) {
        total_embedded_rebar_nodes += polyline.points.size();
    }
    const auto rebar_line_num_nodes =
        detail::num_bar_nodes(spec.hex, rebar_line_interpolation);

    domain.preallocate_node_capacity(
        total_hex_nodes + total_rebar_nodes + total_embedded_rebar_nodes);

    for (int iz = 0; iz < grid.num_nodes_z(); ++iz) {
        for (int iy = 0; iy < grid.num_nodes_y(); ++iy) {
            for (int ix = 0; ix < grid.num_nodes_x(); ++ix) {
                const double lx = grid.x(ix);
                const double ly = grid.y(iy);
                const double lz = grid.z(iz);

                const double gx = spec.origin[0]
                    + lx * spec.e_x[0] + ly * spec.e_y[0] + lz * spec.e_z[0];
                const double gy = spec.origin[1]
                    + lx * spec.e_x[1] + ly * spec.e_y[1] + lz * spec.e_z[1];
                const double gz = spec.origin[2]
                    + lx * spec.e_x[2] + ly * spec.e_y[2] + lz * spec.e_z[2];

                domain.add_node(grid.node_id(ix, iy, iz), gx, gy, gz);
            }
        }
    }

    // ── Host cells, by cell kind ──────────────────────────────────
    std::size_t tag = 0;

    if (spec.hex == mesh::Hex::hex8) {
        for (int iz = 0; iz < spec.num_cells_z; ++iz) {
            for (int iy = 0; iy < spec.num_cells_y; ++iy) {
                for (int ix = 0; ix < spec.num_cells_x; ++ix) {
                    PetscInt conn[8] = {
                        grid.node_id(ix,     iy,     iz),
                        grid.node_id(ix + 1, iy,     iz),
                        grid.node_id(ix,     iy + 1, iz),
                        grid.node_id(ix + 1, iy + 1, iz),
                        grid.node_id(ix,     iy,     iz + 1),
                        grid.node_id(ix + 1, iy,     iz + 1),
                        grid.node_id(ix,     iy + 1, iz + 1),
                        grid.node_id(ix + 1, iy + 1, iz + 1),
                    };
                    auto& geom = domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(
                        gauss::Legendre<2, 2, 2>{}, tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    } else if (spec.hex == mesh::Hex::hex20) {
        for (int iz = 0; iz < spec.num_cells_z; ++iz) {
            for (int iy = 0; iy < spec.num_cells_y; ++iy) {
                for (int ix = 0; ix < spec.num_cells_x; ++ix) {
                    const int bx = 2 * ix, by = 2 * iy, bz = 2 * iz;
                    PetscInt conn[20] = {
                        grid.node_id(bx,   by,   bz  ),
                        grid.node_id(bx+2, by,   bz  ),
                        grid.node_id(bx+2, by+2, bz  ),
                        grid.node_id(bx,   by+2, bz  ),
                        grid.node_id(bx,   by,   bz+2),
                        grid.node_id(bx+2, by,   bz+2),
                        grid.node_id(bx+2, by+2, bz+2),
                        grid.node_id(bx,   by+2, bz+2),
                        grid.node_id(bx+1, by,   bz  ),
                        grid.node_id(bx+2, by+1, bz  ),
                        grid.node_id(bx+1, by+2, bz  ),
                        grid.node_id(bx,   by+1, bz  ),
                        grid.node_id(bx+1, by,   bz+2),
                        grid.node_id(bx+2, by+1, bz+2),
                        grid.node_id(bx+1, by+2, bz+2),
                        grid.node_id(bx,   by+1, bz+2),
                        grid.node_id(bx,   by,   bz+1),
                        grid.node_id(bx+2, by,   bz+1),
                        grid.node_id(bx+2, by+2, bz+1),
                        grid.node_id(bx,   by+2, bz+1),
                    };
                    auto& geom = domain.add_cell<mesh::Serendipity<3, 3, 2>>(
                        gauss::Legendre<3, 3, 3>{}, tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    } else {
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
                    auto& geom = domain.add_cell<mesh::Lagrange<3, 3, 3, 3>>(
                        gauss::Legendre<3, 3, 3>{}, tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    }

    // ── Bar nodes at the exact bar positions ──────────────────────
    //
    //  Each bar at section (y, z) gets rebar_nodes_per_bar nodes along
    //  the box axis, with ids after the host grid nodes. Each node is
    //  located in its host cell (ix_host, iy_host, iz_elem) with the
    //  natural coordinates (ξ, η, ζ).
    //
    PetscInt rebar_base_id = static_cast<PetscInt>(total_hex_nodes);
    std::vector<Embedding> embeddings;
    embeddings.reserve(total_rebar_nodes);
    std::vector<double> bar_diameters;
    bar_diameters.reserve(num_bars);

    for (std::size_t b = 0; b < num_bars; ++b) {
        const auto& bar = rebar.bars[b];
        bar_diameters.push_back(bar.diameter);

        // Host cell and natural coordinates across the section:
        //   bar.y lies along the local x axis of the box (width)
        //   bar.z lies along the local y axis of the box (height)
        const auto x_location =
            mesh::find_interval(x_corner_levels, bar.y);
        const auto y_location =
            mesh::find_interval(y_corner_levels, bar.z);
        const int ix_host = x_location.cell;
        const int iy_host = y_location.cell;
        const double xi = x_location.xi;
        const double eta = y_location.xi;

        // One bar node at each z level of the grid
        for (std::size_t iz = 0; iz < rebar_nodes_per_bar; ++iz) {
            const PetscInt nid = rebar_base_id++;
            const double lz_pos = grid.z(static_cast<int>(iz));

            const double gx = spec.origin[0]
                + bar.y * spec.e_x[0] + bar.z * spec.e_y[0]
                + lz_pos * spec.e_z[0];
            const double gy = spec.origin[1]
                + bar.y * spec.e_x[1] + bar.z * spec.e_y[1]
                + lz_pos * spec.e_z[1];
            const double gz = spec.origin[2]
                + bar.y * spec.e_x[2] + bar.z * spec.e_y[2]
                + lz_pos * spec.e_z[2];

            domain.add_node(nid, gx, gy, gz);

            // Host cell along z and natural coordinate ζ; the node at
            // z = length belongs to the final cell, at ζ = +1
            int iz_elem = static_cast<int>(iz) / step;
            if (iz_elem >= spec.num_cells_z) iz_elem = spec.num_cells_z - 1;
            const double zeta_r = 2.0
                * static_cast<double>(static_cast<int>(iz) - iz_elem * step)
                / static_cast<double>(step) - 1.0;

            embeddings.push_back(Embedding{
                nid, ix_host, iy_host, iz_elem,
                xi, eta, zeta_r});
        }
    }

    // ── Bar line cells ────────────────────────────────────────────
    //  Each bar gets num_cells_z line cells. Two-node cells join the
    //  bar nodes at the corner levels of each host cell layer, every
    //  step-th node, and three-node cells take consecutive triples.
    const std::size_t rebar_first = domain.num_cells();
    const PetscInt rebar_nodes_base =
        static_cast<PetscInt>(total_hex_nodes);

    for (std::size_t b = 0; b < num_bars; ++b) {
        const PetscInt bar_start =
            rebar_nodes_base + static_cast<PetscInt>(b * rebar_nodes_per_bar);

        for (int iz = 0; iz < spec.num_cells_z; ++iz) {
            if (rebar_line_num_nodes == 2) {
                PetscInt conn[2] = {
                    bar_start + static_cast<PetscInt>(step * iz),
                    bar_start + static_cast<PetscInt>(step * (iz + 1)),
                };
                auto& geom = domain.add_cell<mesh::Lagrange<3, 2>>(
                    gauss::Legendre<2>{}, tag++, conn);
                geom.set_group(rebar.bars[b].group);
                continue;
            }

            if (step != 2) {
                throw Error{ErrorKind::unsupported,
                    "fall_n::rc::make_reinforced_box: Three-node embedded rebar interpolation "
                    "requires quadratic z-level subdivision."};
            }

            PetscInt conn[3] = {
                bar_start + static_cast<PetscInt>(2 * iz),
                bar_start + static_cast<PetscInt>(2 * iz + 1),
                bar_start + static_cast<PetscInt>(2 * iz + 2),
            };
            auto& geom = domain.add_cell<mesh::Lagrange<3, 3>>(
                gauss::Legendre<3>{}, tag++, conn);
            geom.set_group(rebar.bars[b].group);
        }
    }

    const std::size_t rebar_last = domain.num_cells();

    const std::size_t embedded_rebar_first = domain.num_cells();
    std::vector<Embedding> embedded_rebar_embeddings;
    embedded_rebar_embeddings.reserve(total_embedded_rebar_nodes);
    std::vector<PathSegment> embedded_rebar_elements;

    PetscInt embedded_rebar_base_id = rebar_base_id;
    for (std::size_t p = 0; p < embedded_rebar.polylines.size(); ++p) {
        const auto& polyline = embedded_rebar.polylines[p];
        const auto point_count = polyline.points.size();
        if (point_count < 2) {
            throw Error{ErrorKind::input,
                "fall_n::rc::make_reinforced_box: Embedded rebar polylines require at least two "
                "local points."};
        }
        if (!(polyline.area > 0.0)) {
            throw Error{ErrorKind::input,
                "fall_n::rc::make_reinforced_box: Embedded rebar polylines require a positive "
                "cross-section area."};
        }

        std::vector<PetscInt> polyline_node_ids;
        polyline_node_ids.reserve(point_count);
        for (const auto& local : polyline.points) {
            const PetscInt nid = embedded_rebar_base_id++;
            const auto global = prismatic_local_to_global(spec, local);
            domain.add_node(nid, global[0], global[1], global[2]);
            polyline_node_ids.push_back(nid);
            embedded_rebar_embeddings.push_back(
                embed_point(
                    x_corner_levels,
                    y_corner_levels,
                    z_corner_levels,
                    nid,
                    local));
        }

        const auto segment_count =
            polyline.closed ? point_count : point_count - 1;
        embedded_rebar_elements.reserve(
            embedded_rebar_elements.size() + segment_count);
        for (std::size_t s = 0; s < segment_count; ++s) {
            const auto next = (s + 1) % point_count;
            PetscInt conn[2] = {
                polyline_node_ids[s],
                polyline_node_ids[next],
            };
            if (polyline.num_points == 1) {
                auto& geom = domain.add_cell<mesh::Lagrange<3, 2>>(
                    gauss::Legendre<1>{}, tag++, conn);
                geom.set_group(polyline.group);
            } else {
                auto& geom = domain.add_cell<mesh::Lagrange<3, 2>>(
                    gauss::Legendre<2>{}, tag++, conn);
                geom.set_group(polyline.group);
            }
            embedded_rebar_elements.push_back({
                .path = p,
                .segment = s,
                .area = polyline.area,
                .diameter = polyline.diameter,
                .group = polyline.group});
        }
    }

    const std::size_t embedded_rebar_last = domain.num_cells();

    domain.build();

    return {std::move(domain),
            std::move(grid),
            ElementRange{rebar_first, rebar_last},
            ElementRange{embedded_rebar_first, embedded_rebar_last},
            rebar_line_interpolation,
            rebar_line_num_nodes,
            std::move(embeddings),
            std::move(bar_diameters),
            std::move(embedded_rebar_embeddings),
            std::move(embedded_rebar_elements)};
}

}  // namespace fall_n::rc
