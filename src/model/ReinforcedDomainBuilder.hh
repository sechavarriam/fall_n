#ifndef FALL_N_REINFORCED_DOMAIN_BUILDER_HH
#define FALL_N_REINFORCED_DOMAIN_BUILDER_HH

// ═══════════════════════════════════════════════════════════════════════
//  ReinforcedDomainBuilder — prismatic hexahedral mesh with embedded bars
// ═══════════════════════════════════════════════════════════════════════
//
//  Builds the box of PrismaticDomainBuilder.hh and adds longitudinal bars
//  and embedded paths (ties, stirrup legs) as line elements at their exact
//  physical positions, with the host cell and parent coordinates of every
//  bar node.
//
// ═══════════════════════════════════════════════════════════════════════

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/mesh/box.hh>

// ═══════════════════════════════════════════════════════════════════════
//  Reinforced Prismatic Domain — hex8 mesh + embedded rebar line elements
// ═══════════════════════════════════════════════════════════════════════

namespace fall_n::rc {

// ── Rebar bar specification (single longitudinal bar) ────────────────
//
//  Bars are placed at their exact physical (y, z) coordinates relative
//  to the section centre — NOT snapped to grid corners.  This gives
//  physically correct positioning inside the concrete cover.
//
//  The PrismaticDomainBuilder creates independent rebar nodes at these
//  positions (one per z-level of the grid).  The EmbeddingInfo records
//  which host hex element contains each rebar node and the parent
//  coordinates (ξ, η) on the cross-section, enabling shape-function
//  interpolation for the Master-Slave coupling.
//
struct Bar {
    double y{0};             ///< Local y coordinate [m] (section width dir)
    double z{0};             ///< Local z coordinate [m] (section height dir)
    double area{0};           ///< Bar cross-sectional area [length²]
    double diameter{0};       ///< Bar diameter [m] (for VTK visualisation)
    std::string group = "rebar";  ///< Physical group label
};

// ── Embedding info for a single rebar node ───────────────────────────
//  Maps a rebar-only node to its host hex element so that the
//  displacement can be interpolated as  u_rebar = Σ N_i(ξ,η,ζ) · u_i.
struct Embedding {
    PetscInt  node{-1};    ///< Node ID in the Domain
    int       host_elem_ix{0};      ///< Host hex element index (ix in grid)
    int       host_elem_iy{0};      ///< Host hex element index (iy in grid)
    int       host_elem_iz{0};      ///< Host hex element index (iz in grid)
    double    xi{0};                ///< Parent coordinate ξ ∈ [-1,1] in host
    double    eta{0};               ///< Parent coordinate η ∈ [-1,1] in host
    double    zeta{0};              ///< Parent coordinate ζ ∈ [-1,1] in host
};

// ── Rebar specification for a prismatic section ──────────────────────
struct LongitudinalBars {
    std::vector<Bar> bars;
};

// Generic embedded one-dimensional reinforcement paths.
//
// Longitudinal bars are still represented by RebarSpec because they have a
// structured relationship with the prism axis and produce rich validation
// histories. These polylines cover the complementary case: transverse ties,
// stirrup legs, boundary bars, and future arbitrary embedded fibers whose
// nodes must be placed at exact physical coordinates and tied to the host by
// the same interpolation/penalty machinery.
struct BarPath {
    std::vector<std::array<double, 3>> points{};
    bool closed{false};
    double area{0.0};
    double diameter{0.0};
    std::string group{"embedded_rebar"};
    // Puntos de Gauss de cada segmento de linea. 2 = historico (truss);
    // 1 = estacion unica, requerida por TimoshenkoBeamN<2> (estribos
    // como vigas). Solo 1 o 2.
    std::size_t num_points{2};
};

struct TransverseSpec {
    std::vector<BarPath> polylines{};
};

struct PathSegment {
    std::size_t path{0};
    std::size_t segment{0};
    double area{0.0};
    double diameter{0.0};
    std::string group{"embedded_rebar"};
};

enum class BarDegree {
    automatic,
    linear,
    quadratic
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<BarDegree>, 3> labels(BarDegree) noexcept
{
    using enum BarDegree;
    return {{{automatic, "automatic"},
             {linear, "two_node_linear"},
             {quadratic, "three_node_quadratic"}}};
}
static_assert(fall_n::util::is_complete(labels(BarDegree{})));

[[nodiscard]] constexpr std::string_view to_string(BarDegree interpolation) noexcept
{
    return fall_n::util::to_string(interpolation);
}

}  // namespace fall_n::rc

namespace fall_n::rc::detail {

[[nodiscard]] inline std::size_t num_bar_nodes(
    mesh::Hex hex_order,
    BarDegree interpolation)
{
    switch (interpolation) {
        case BarDegree::automatic:
            // The validated default keeps 2-node bars for Hex8/Hex20 and
            // only promotes to 3-node interpolation for the full triquadratic
            // Hex27 host. Serendipity Hex20 keeps an explicit override path
            // for research probes, but not as the canonical baseline.
            return hex_order == mesh::Hex::hex27 ? 3u : 2u;
        case BarDegree::linear:
            return 2u;
        case BarDegree::quadratic:
            if (hex_order == mesh::Hex::hex8) {
                throw std::invalid_argument(
                    "Three-node embedded rebar interpolation requires a "
                    "quadratic host mesh.");
            }
            return 3u;
    }
    throw std::invalid_argument("Unsupported rebar line interpolation.");
}

}  // namespace fall_n::rc::detail

namespace fall_n::rc {

// ─────────────────────────────────────────────────────────────────────
//  make_reinforced_prismatic_domain — hex mesh with embedded rebar
// ─────────────────────────────────────────────────────────────────────
//
//  Generates a prismatic hex mesh identical to make_prismatic_domain,
//  then adds embedded rebar bars at their EXACT physical positions
//  within the cross-section.
//
//  Each rebar bar at (ly, lz) produces:
//    - (nz + 1) × step  additional nodes at the physical bar position
//      along each z-level of the grid.
//    - nz line elements connecting consecutive rebar nodes.
//
//  The rebar nodes do NOT coincide with hex nodes (unless the bar
//  position happens to match a grid node).  The coupling between
//  rebar and continuum is provided by the caller via penalty springs
//  or MPC, using the RebarNodeEmbedding data which records:
//    - host hex element indices (ix, iy) in the cross-section
//    - parent coordinates (ξ, η) within the host element
//
//  For visualisation, each RebarBar stores its diameter so that VTK
//  can render tubes with physically correct cross-section size.
//
struct ElementRange {
    std::size_t first;  ///< First rebar element index in Domain::elements()
    std::size_t end;   ///< One past last rebar element index
};

struct ReinforcedBox {
    Domain<3>          domain;
    mesh::BoxGrid      grid;
    ElementRange  bar_range;
    ElementRange  path_range{0, 0};
    BarDegree degree{
        BarDegree::automatic};
    std::size_t num_bar_nodes{2};

    /// Per-bar embedding info: host hex element + parent coordinates.
    /// Size = num_bars × (nz + 1) rebar nodes.
    std::vector<Embedding> embeddings;

    /// Per-bar diameters: one per bar (same order as RebarSpec::bars).
    std::vector<double> diameters;

    /// Arbitrary embedded polyline nodes/elements, e.g. stirrup loops.
    std::vector<Embedding> path_embeddings;
    std::vector<PathSegment> segments;
};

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

    // ── Hex nodes (same scheme as make_prismatic_domain) ──────────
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

    // ── Hex elements (dispatched by order) ────────────────────────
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

    // ── Rebar: create independent nodes at exact physical positions ──
    //
    //  Each bar at local (ly, lz) gets rebar_nodes_per_bar nodes along
    //  the z-axis.  Node IDs start after the hex grid nodes.
    //  For each rebar node, we compute:
    //    - The host hex element (ix_host, iy_host) that contains (ly, lz)
    //    - The parent coordinates (ξ, η) within that element
    //
    PetscInt rebar_base_id = static_cast<PetscInt>(total_hex_nodes);
    std::vector<Embedding> embeddings;
    embeddings.reserve(total_rebar_nodes);
    std::vector<double> bar_diameters;
    bar_diameters.reserve(num_bars);

    for (std::size_t b = 0; b < num_bars; ++b) {
        const auto& bar = rebar.bars[b];
        bar_diameters.push_back(bar.diameter);

        // Map physical (ly, lz) → host hex element in cross-section
        //   ly ∈ [-width/2, width/2] → X direction
        //   lz ∈ [-height/2, height/2] → Y direction
        const auto x_location =
            mesh::find_interval(x_corner_levels, bar.y);
        const auto y_location =
            mesh::find_interval(y_corner_levels, bar.z);
        const int ix_host = x_location.cell;
        const int iy_host = y_location.cell;
        const double xi = x_location.xi;
        const double eta = y_location.xi;

        // Create rebar nodes along the z-axis at each z sub-level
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

            // Host hex element in the z-direction and parent ζ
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

    // ── Rebar line elements ───────────────────────────────────────
    //  Each bar produces nz line elements connecting consecutive
    //  rebar nodes.  For quadratic (step=2) meshes, line elements
    //  connect every-other rebar node (corner nodes of each z-layer).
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
                throw std::invalid_argument(
                    "Three-node embedded rebar interpolation requires "
                    "quadratic z-level subdivision.");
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
            throw std::invalid_argument(
                "Embedded rebar polylines require at least two local points.");
        }
        if (!(polyline.area > 0.0)) {
            throw std::invalid_argument(
                "Embedded rebar polylines require a positive cross-section area.");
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

#endif // FALL_N_REINFORCED_DOMAIN_BUILDER_HH
