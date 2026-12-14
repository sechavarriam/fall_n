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

#include "PrismaticDomainBuilder.hh"

// ═══════════════════════════════════════════════════════════════════════
//  Reinforced Prismatic Domain — hex8 mesh + embedded rebar line elements
// ═══════════════════════════════════════════════════════════════════════

namespace fall_n {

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
struct RebarBar {
    double ly{0};             ///< Local y coordinate [m] (section width dir)
    double lz{0};             ///< Local z coordinate [m] (section height dir)
    double area{0};           ///< Bar cross-sectional area [length²]
    double diameter{0};       ///< Bar diameter [m] (for VTK visualisation)
    std::string group = "rebar";  ///< Physical group label
};

// ── Embedding info for a single rebar node ───────────────────────────
//  Maps a rebar-only node to its host hex element so that the
//  displacement can be interpolated as  u_rebar = Σ N_i(ξ,η,ζ) · u_i.
struct RebarNodeEmbedding {
    PetscInt  rebar_node_id{-1};    ///< Node ID in the Domain
    int       host_elem_ix{0};      ///< Host hex element index (ix in grid)
    int       host_elem_iy{0};      ///< Host hex element index (iy in grid)
    int       host_elem_iz{0};      ///< Host hex element index (iz in grid)
    double    xi{0};                ///< Parent coordinate ξ ∈ [-1,1] in host
    double    eta{0};               ///< Parent coordinate η ∈ [-1,1] in host
    double    zeta{0};              ///< Parent coordinate ζ ∈ [-1,1] in host
};

// ── Rebar specification for a prismatic section ──────────────────────
struct RebarSpec {
    std::vector<RebarBar> bars;
};

// Generic embedded one-dimensional reinforcement paths.
//
// Longitudinal bars are still represented by RebarSpec because they have a
// structured relationship with the prism axis and produce rich validation
// histories. These polylines cover the complementary case: transverse ties,
// stirrup legs, boundary bars, and future arbitrary embedded fibers whose
// nodes must be placed at exact physical coordinates and tied to the host by
// the same interpolation/penalty machinery.
struct EmbeddedRebarPolyline {
    std::vector<std::array<double, 3>> local_points{};
    bool closed{false};
    double area{0.0};
    double diameter{0.0};
    std::string group{"embedded_rebar"};
    // Puntos de Gauss de cada segmento de linea. 2 = historico (truss);
    // 1 = estacion unica, requerida por TimoshenkoBeamN<2> (estribos
    // como vigas). Solo 1 o 2.
    std::size_t line_integration_points{2};
};

struct EmbeddedRebarSpec {
    std::vector<EmbeddedRebarPolyline> polylines{};
};

struct EmbeddedRebarElementMetadata {
    std::size_t polyline_index{0};
    std::size_t segment_index{0};
    double area{0.0};
    double diameter{0.0};
    std::string group{"embedded_rebar"};
};

enum class RebarLineInterpolation {
    automatic,
    two_node_linear,
    three_node_quadratic
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<RebarLineInterpolation>, 3> labels(RebarLineInterpolation) noexcept
{
    using enum RebarLineInterpolation;
    return {{{automatic, "automatic"},
             {two_node_linear, "two_node_linear"},
             {three_node_quadratic, "three_node_quadratic"}}};
}
static_assert(fall_n::util::is_complete(labels(RebarLineInterpolation{})));

[[nodiscard]] constexpr std::string_view to_string(RebarLineInterpolation interpolation) noexcept
{
    return fall_n::util::to_string(interpolation);
}

[[nodiscard]] inline std::size_t resolve_rebar_line_num_nodes(
    mesh::HexOrder hex_order,
    RebarLineInterpolation interpolation)
{
    switch (interpolation) {
        case RebarLineInterpolation::automatic:
            // The validated default keeps 2-node bars for Hex8/Hex20 and
            // only promotes to 3-node interpolation for the full triquadratic
            // Hex27 host. Serendipity Hex20 keeps an explicit override path
            // for research probes, but not as the canonical baseline.
            return hex_order == mesh::HexOrder::Quadratic ? 3u : 2u;
        case RebarLineInterpolation::two_node_linear:
            return 2u;
        case RebarLineInterpolation::three_node_quadratic:
            if (hex_order == mesh::HexOrder::Linear) {
                throw std::invalid_argument(
                    "Three-node embedded rebar interpolation requires a "
                    "quadratic host mesh.");
            }
            return 3u;
    }
    throw std::invalid_argument("Unsupported rebar line interpolation.");
}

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
struct RebarElementRange {
    std::size_t first;  ///< First rebar element index in Domain::elements()
    std::size_t last;   ///< One past last rebar element index
};

struct ReinforcedDomainResult {
    Domain<3>          domain;
    mesh::PrismaticGrid      grid;
    RebarElementRange  rebar_range;
    RebarElementRange  embedded_rebar_range{0, 0};
    RebarLineInterpolation rebar_line_interpolation{
        RebarLineInterpolation::automatic};
    std::size_t rebar_line_num_nodes{2};

    /// Per-bar embedding info: host hex element + parent coordinates.
    /// Size = num_bars × (nz + 1) rebar nodes.
    std::vector<RebarNodeEmbedding> embeddings;

    /// Per-bar diameters: one per bar (same order as RebarSpec::bars).
    std::vector<double> bar_diameters;

    /// Arbitrary embedded polyline nodes/elements, e.g. stirrup loops.
    std::vector<RebarNodeEmbedding> embedded_rebar_embeddings;
    std::vector<EmbeddedRebarElementMetadata> embedded_rebar_elements;
};

inline std::array<double, 3> prismatic_local_to_global(
    const mesh::PrismaticSpec& spec,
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

inline RebarNodeEmbedding make_prismatic_point_embedding(
    const std::vector<double>& x_corner_levels,
    const std::vector<double>& y_corner_levels,
    const std::vector<double>& z_corner_levels,
    PetscInt node_id,
    const std::array<double, 3>& local)
{
    const auto x_location =
        mesh::locate_prismatic_axis_interval(x_corner_levels, local[0]);
    const auto y_location =
        mesh::locate_prismatic_axis_interval(y_corner_levels, local[1]);
    const auto z_location =
        mesh::locate_prismatic_axis_interval(z_corner_levels, local[2]);
    return RebarNodeEmbedding{
        node_id,
        x_location.element_index,
        y_location.element_index,
        z_location.element_index,
        x_location.parent_coordinate,
        y_location.parent_coordinate,
        z_location.parent_coordinate};
}

inline ReinforcedDomainResult
make_reinforced_prismatic_domain(const mesh::PrismaticSpec& spec,
                                 const RebarSpec& rebar,
                                 RebarLineInterpolation rebar_line_interpolation =
                                     RebarLineInterpolation::automatic,
                                 const EmbeddedRebarSpec& embedded_rebar = {})
{
    const int step = (spec.hex_order == mesh::HexOrder::Linear) ? 1 : 2;
    const double dx = spec.width  / static_cast<double>(spec.nx);
    const double dy = spec.height / static_cast<double>(spec.ny);
    const double dz = spec.length / static_cast<double>(spec.nz);
    const auto x_corner_levels = spec.x_corner_levels_local.empty()
                                     ? mesh::build_prismatic_uniform_corner_axis_levels(
                                           -0.5 * spec.width,
                                           0.5 * spec.width,
                                           spec.nx)
                                     : spec.x_corner_levels_local;
    mesh::validate_prismatic_corner_axis_levels(x_corner_levels, spec.nx, "x");
    const auto y_corner_levels = spec.y_corner_levels_local.empty()
                                     ? mesh::build_prismatic_uniform_corner_axis_levels(
                                           -0.5 * spec.height,
                                           0.5 * spec.height,
                                           spec.ny)
                                     : spec.y_corner_levels_local;
    mesh::validate_prismatic_corner_axis_levels(y_corner_levels, spec.ny, "y");
    const auto z_corner_levels = mesh::build_prismatic_corner_axis_levels(
        spec.length,
        spec.nz,
        spec.longitudinal_bias_power,
        spec.longitudinal_bias_location);
    const auto x_coordinates =
        mesh::expand_prismatic_axis_levels(x_corner_levels, step);
    const auto y_coordinates =
        mesh::expand_prismatic_axis_levels(y_corner_levels, step);
    const auto z_coordinates =
        mesh::expand_prismatic_axis_levels(z_corner_levels, step);

    mesh::PrismaticGrid grid{
        spec.nx, spec.ny, spec.nz,
        step,
        dx, dy, dz,
        spec.width, spec.height, spec.length,
        spec.hex_order,
        spec.longitudinal_bias_power,
        spec.longitudinal_bias_location,
        x_coordinates,
        y_coordinates,
        z_coordinates
    };

    Domain<3> domain;

    // ── Hex nodes (same scheme as make_prismatic_domain) ──────────
    const auto total_hex_nodes = static_cast<std::size_t>(grid.total_nodes());
    const auto num_bars = rebar.bars.size();
    const auto rebar_nodes_per_bar =
        static_cast<std::size_t>(step * spec.nz + 1);
    const auto total_rebar_nodes = num_bars * rebar_nodes_per_bar;
    std::size_t total_embedded_rebar_nodes = 0;
    for (const auto& polyline : embedded_rebar.polylines) {
        total_embedded_rebar_nodes += polyline.local_points.size();
    }
    const auto rebar_line_num_nodes =
        resolve_rebar_line_num_nodes(spec.hex_order, rebar_line_interpolation);

    domain.preallocate_node_capacity(
        total_hex_nodes + total_rebar_nodes + total_embedded_rebar_nodes);

    for (int iz = 0; iz < grid.nodes_z(); ++iz) {
        for (int iy = 0; iy < grid.nodes_y(); ++iy) {
            for (int ix = 0; ix < grid.nodes_x(); ++ix) {
                const double lx = grid.x_coordinate(ix);
                const double ly = grid.y_coordinate(iy);
                const double lz = grid.z_coordinate(iz);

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

    if (spec.hex_order == mesh::HexOrder::Linear) {
        for (int iz = 0; iz < spec.nz; ++iz) {
            for (int iy = 0; iy < spec.ny; ++iy) {
                for (int ix = 0; ix < spec.nx; ++ix) {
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
                    auto& geom = domain.make_element<mesh::LagrangeElement<3, 2, 2, 2>>(
                        gauss::Legendre<2, 2, 2>{}, tag++, conn);
                    geom.set_physical_group(spec.physical_group);
                }
            }
        }
    } else if (spec.hex_order == mesh::HexOrder::Serendipity) {
        for (int iz = 0; iz < spec.nz; ++iz) {
            for (int iy = 0; iy < spec.ny; ++iy) {
                for (int ix = 0; ix < spec.nx; ++ix) {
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
                    auto& geom = domain.make_element<mesh::SerendipityElement<3, 3, 2>>(
                        gauss::Legendre<3, 3, 3>{}, tag++, conn);
                    geom.set_physical_group(spec.physical_group);
                }
            }
        }
    } else {
        for (int iz = 0; iz < spec.nz; ++iz) {
            for (int iy = 0; iy < spec.ny; ++iy) {
                for (int ix = 0; ix < spec.nx; ++ix) {
                    const int bx = 2 * ix, by = 2 * iy, bz = 2 * iz;
                    PetscInt conn[27];
                    for (int i2 = 0; i2 < 3; ++i2)
                        for (int i1 = 0; i1 < 3; ++i1)
                            for (int i0 = 0; i0 < 3; ++i0)
                                conn[i0 + 3 * i1 + 9 * i2] =
                                    grid.node_id(bx + i0, by + i1, bz + i2);
                    auto& geom = domain.make_element<mesh::LagrangeElement<3, 3, 3, 3>>(
                        gauss::Legendre<3, 3, 3>{}, tag++, conn);
                    geom.set_physical_group(spec.physical_group);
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
    std::vector<RebarNodeEmbedding> embeddings;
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
            mesh::locate_prismatic_axis_interval(x_corner_levels, bar.ly);
        const auto y_location =
            mesh::locate_prismatic_axis_interval(y_corner_levels, bar.lz);
        const int ix_host = x_location.element_index;
        const int iy_host = y_location.element_index;
        const double xi = x_location.parent_coordinate;
        const double eta = y_location.parent_coordinate;

        // Create rebar nodes along the z-axis at each z sub-level
        for (std::size_t iz = 0; iz < rebar_nodes_per_bar; ++iz) {
            const PetscInt nid = rebar_base_id++;
            const double lz_pos = grid.z_coordinate(static_cast<int>(iz));

            const double gx = spec.origin[0]
                + bar.ly * spec.e_x[0] + bar.lz * spec.e_y[0]
                + lz_pos * spec.e_z[0];
            const double gy = spec.origin[1]
                + bar.ly * spec.e_x[1] + bar.lz * spec.e_y[1]
                + lz_pos * spec.e_z[1];
            const double gz = spec.origin[2]
                + bar.ly * spec.e_x[2] + bar.lz * spec.e_y[2]
                + lz_pos * spec.e_z[2];

            domain.add_node(nid, gx, gy, gz);

            // Host hex element in the z-direction and parent ζ
            int iz_elem = static_cast<int>(iz) / step;
            if (iz_elem >= spec.nz) iz_elem = spec.nz - 1;
            const double zeta_r = 2.0
                * static_cast<double>(static_cast<int>(iz) - iz_elem * step)
                / static_cast<double>(step) - 1.0;

            embeddings.push_back(RebarNodeEmbedding{
                nid, ix_host, iy_host, iz_elem,
                xi, eta, zeta_r});
        }
    }

    // ── Rebar line elements ───────────────────────────────────────
    //  Each bar produces nz line elements connecting consecutive
    //  rebar nodes.  For quadratic (step=2) meshes, line elements
    //  connect every-other rebar node (corner nodes of each z-layer).
    const std::size_t rebar_first = domain.num_elements();
    const PetscInt rebar_nodes_base =
        static_cast<PetscInt>(total_hex_nodes);

    for (std::size_t b = 0; b < num_bars; ++b) {
        const PetscInt bar_start =
            rebar_nodes_base + static_cast<PetscInt>(b * rebar_nodes_per_bar);

        for (int iz = 0; iz < spec.nz; ++iz) {
            if (rebar_line_num_nodes == 2) {
                PetscInt conn[2] = {
                    bar_start + static_cast<PetscInt>(step * iz),
                    bar_start + static_cast<PetscInt>(step * (iz + 1)),
                };
                auto& geom = domain.make_element<mesh::LagrangeElement<3, 2>>(
                    gauss::Legendre<2>{}, tag++, conn);
                geom.set_physical_group(rebar.bars[b].group);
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
            auto& geom = domain.make_element<mesh::LagrangeElement<3, 3>>(
                gauss::Legendre<3>{}, tag++, conn);
            geom.set_physical_group(rebar.bars[b].group);
        }
    }

    const std::size_t rebar_last = domain.num_elements();

    const std::size_t embedded_rebar_first = domain.num_elements();
    std::vector<RebarNodeEmbedding> embedded_rebar_embeddings;
    embedded_rebar_embeddings.reserve(total_embedded_rebar_nodes);
    std::vector<EmbeddedRebarElementMetadata> embedded_rebar_elements;

    PetscInt embedded_rebar_base_id = rebar_base_id;
    for (std::size_t p = 0; p < embedded_rebar.polylines.size(); ++p) {
        const auto& polyline = embedded_rebar.polylines[p];
        const auto point_count = polyline.local_points.size();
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
        for (const auto& local : polyline.local_points) {
            const PetscInt nid = embedded_rebar_base_id++;
            const auto global = prismatic_local_to_global(spec, local);
            domain.add_node(nid, global[0], global[1], global[2]);
            polyline_node_ids.push_back(nid);
            embedded_rebar_embeddings.push_back(
                make_prismatic_point_embedding(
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
            if (polyline.line_integration_points == 1) {
                auto& geom = domain.make_element<mesh::LagrangeElement<3, 2>>(
                    gauss::Legendre<1>{}, tag++, conn);
                geom.set_physical_group(polyline.group);
            } else {
                auto& geom = domain.make_element<mesh::LagrangeElement<3, 2>>(
                    gauss::Legendre<2>{}, tag++, conn);
                geom.set_physical_group(polyline.group);
            }
            embedded_rebar_elements.push_back({
                .polyline_index = p,
                .segment_index = s,
                .area = polyline.area,
                .diameter = polyline.diameter,
                .group = polyline.group});
        }
    }

    const std::size_t embedded_rebar_last = domain.num_elements();

    domain.assemble_sieve();

    return {std::move(domain),
            std::move(grid),
            RebarElementRange{rebar_first, rebar_last},
            RebarElementRange{embedded_rebar_first, embedded_rebar_last},
            rebar_line_interpolation,
            rebar_line_num_nodes,
            std::move(embeddings),
            std::move(bar_diameters),
            std::move(embedded_rebar_embeddings),
            std::move(embedded_rebar_elements)};
}

} // namespace fall_n

#endif // FALL_N_REINFORCED_DOMAIN_BUILDER_HH
