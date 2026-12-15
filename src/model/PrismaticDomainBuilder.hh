#ifndef PRISMATIC_DOMAIN_BUILDER_HH
#define PRISMATIC_DOMAIN_BUILDER_HH

// ═══════════════════════════════════════════════════════════════════════
//  PrismaticDomainBuilder — Hex8/Hex20/Hex27 prismatic mesh for
//  sub-model volumes
// ═══════════════════════════════════════════════════════════════════════
//
//  Generates a structured hexahedral mesh for a rectangular prism
//  defined by its width (X), height (Y) and length (Z), optionally
//  rotated and translated to align with a beam element's local frame.
//
//  Supports three element types via the `hex_order` field:
//
//    HexOrder::Linear      →  Hex8   (LagrangeElement<3,2,2,2>)
//    HexOrder::Serendipity →  Hex20  (SerendipityElement<3,3,2>)
//    HexOrder::Quadratic   →  Hex27  (LagrangeElement<3,3,3,3>)
//
//  Usage:
//    auto [domain, grid] = fall_n::make_prismatic_domain({
//        .width  = 0.40,
//        .height = 0.60,
//        .length = 3.20,
//        .nx = 4, .ny = 6, .nz = 8,
//        .hex_order = fall_n::HexOrder::Serendipity,
//    });
//
//  The returned PrismaticGrid provides O(1) node_id() lookups and
//  face extraction for boundary condition application.  For quadratic
//  meshes the grid has (2·n+1) nodes per direction; face extraction
//  returns ALL nodes on the face (corners + mid-edge + mid-face).
//
// ═══════════════════════════════════════════════════════════════════════

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include "../domain/Domain.hh"
#include "../elements/element_geometry/LagrangeElement.hh"
#include "../elements/element_geometry/SerendipityElement.hh"
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::mesh {

// ─────────────────────────────────────────────────────────────────────
//  HexOrder — element polynomial order for prismatic meshes
// ─────────────────────────────────────────────────────────────────────
enum class Hex {
    hex8,       // Hex8  — 8-node trilinear
    hex20,  // Hex20 — 20-node serendipity (quadratic, no interior nodes)
    hex27     // Hex27 — 27-node triquadratic
};

enum class BiasEnd {
    z_min,
    z_max,
    both
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<BiasEnd>, 3> labels(BiasEnd) noexcept
{
    using enum BiasEnd;
    return {{{z_min, "fixed_end"},
             {z_max, "loaded_end"},
             {both, "both_ends"}}};
}
static_assert(fall_n::util::is_complete(labels(BiasEnd{})));

// ─────────────────────────────────────────────────────────────────────
//  Face identifiers for the six faces of the prism
// ─────────────────────────────────────────────────────────────────────
enum class BoxFace { x_min, x_max, y_min, y_max, z_min, z_max };

// ─────────────────────────────────────────────────────────────────────
//  PrismaticGrid — metadata for a structured hex mesh (any order)
// ─────────────────────────────────────────────────────────────────────
//
//  For linear meshes (Hex8):     nodes_per_dir  = n + 1      (step = 1)
//  For quadratic meshes (Hex20/27): nodes_per_dir = 2·n + 1  (step = 2)
//
//  The grid always stores the FULL quadratic-level grid of node IDs.
//  For Hex20 (serendipity), mid-face and body-centre nodes simply
//  do not exist in the Domain — they are never created.  The grid's
//  node_id() still provides valid indices for the nodes that DO exist;
//  the caller is responsible for only querying corner + mid-edge nodes
//  in the serendipity case.
//
struct BoxGrid {
    int nx, ny, nz;          // number of elements per direction
    int step;                // 1 for linear, 2 for quadratic
    double dx, dy, dz;       // nominal element sizes
    double width, height, length;
    Hex hex;
    double longitudinal_bias_power{1.0};
    BiasEnd longitudinal_bias_location{
        BiasEnd::z_min};
    std::vector<double> x_coordinates{};
    std::vector<double> y_coordinates{};
    std::vector<double> z_coordinates{};

    int num_nodes_x() const noexcept { return step * nx + 1; }
    int num_nodes_y() const noexcept { return step * ny + 1; }
    int num_nodes_z() const noexcept { return step * nz + 1; }
    int num_nodes()    const noexcept { return num_nodes_x() * num_nodes_y() * num_nodes_z(); }
    int num_cells() const noexcept { return nx * ny * nz; }

    double x(int ix) const noexcept {
        if (!x_coordinates.empty() &&
            ix >= 0 &&
            ix < static_cast<int>(x_coordinates.size())) {
            return x_coordinates[static_cast<std::size_t>(ix)];
        }
        return -0.5 * width +
               static_cast<double>(ix) * (dx / static_cast<double>(step));
    }

    double y(int iy) const noexcept {
        if (!y_coordinates.empty() &&
            iy >= 0 &&
            iy < static_cast<int>(y_coordinates.size())) {
            return y_coordinates[static_cast<std::size_t>(iy)];
        }
        return -0.5 * height +
               static_cast<double>(iy) * (dy / static_cast<double>(step));
    }

    double z(int iz) const noexcept {
        if (!z_coordinates.empty() &&
            iz >= 0 &&
            iz < static_cast<int>(z_coordinates.size())) {
            return z_coordinates[static_cast<std::size_t>(iz)];
        }
        return static_cast<double>(iz) * (dz / static_cast<double>(step));
    }

    /// O(1) node ID from structured grid indices.
    ///  For linear:    ix ∈ [0, nx],  iy ∈ [0, ny],  iz ∈ [0, nz]
    ///  For quadratic: ix ∈ [0, 2·nx], iy ∈ [0, 2·ny], iz ∈ [0, 2·nz]
    PetscInt node_id(int ix, int iy, int iz) const noexcept {
        return static_cast<PetscInt>(
            iz * num_nodes_x() * num_nodes_y() + iy * num_nodes_x() + ix);
    }

    [[nodiscard]] bool is_active(int ix,
                                             int iy,
                                             int iz) const noexcept
    {
        if (hex != Hex::hex20) {
            return true;
        }

        // Hex20 uses corner and edge-midpoint nodes only. The full quadratic
        // grid still contains face-centre/body-centre coordinates for Hex27
        // compatibility, but those nodes do not receive elemental DOFs.
        const int odd_count = (std::abs(ix) % 2) +
                              (std::abs(iy) % 2) +
                              (std::abs(iz) % 2);
        return odd_count <= 1;
    }

    /// Collect all node IDs on a given prism face.
    ///  For linear meshes: returns corner nodes only.
    ///  For quadratic meshes: returns ALL grid nodes on the face
    ///  (corners + mid-edge + mid-face).  For Hex20 one should
    ///  filter out the mid-face nodes that don't exist, but in
    ///  practice all face nodes are needed for BC application.
    std::vector<PetscInt> face_nodes(BoxFace face) const {
        std::vector<PetscInt> ids;
        const auto push_if_active = [&](int ix, int iy, int iz) {
            if (is_active(ix, iy, iz)) {
                ids.push_back(node_id(ix, iy, iz));
            }
        };
        const int gnx = num_nodes_x() - 1;  // max index in x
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

// ─────────────────────────────────────────────────────────────────────
//  PrismaticSpec — user-facing specification
// ─────────────────────────────────────────────────────────────────────
struct BoxSpec {
    double width;    // X-extent
    double height;   // Y-extent
    double length = 0.0;  // Z-extent (beam axis direction); set it, or let BoxSpec::along
                          // set it. make_box rejects a length that is not positive.
    int    nx;       // elements in X
    int    ny;       // elements in Y
    int    nz;       // elements in Z

    // Element polynomial order (default: linear Hex8)
    Hex hex = Hex::hex8;

    // Bias power for the longitudinal grid. 1.0 is uniform. Values > 1.0
    // cluster nodes near the selected longitudinal end(s) without changing
    // connectivity.
    double longitudinal_bias_power = 1.0;
    BiasEnd longitudinal_bias_location =
        BiasEnd::z_min;

    // Optional user-supplied local corner levels in the cross-section.
    // When empty, the builder falls back to a uniform centred axis.
    std::vector<double> x_levels{};
    std::vector<double> y_levels{};

    // Optional origin and rotation (default: centred at origin, aligned
    // with global axes: X = width, Y = height, Z = length).
    std::array<double, 3> origin = {0.0, 0.0, 0.0};

    // Rotation matrix columns (identity = no rotation).
    // e_x, e_y, e_z define the local frame in global coordinates.
    std::array<double, 3> e_x = {1.0, 0.0, 0.0};
    std::array<double, 3> e_y = {0.0, 1.0, 0.0};
    std::array<double, 3> e_z = {0.0, 0.0, 1.0};

    std::string group = "solid";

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
    /// z in [0, length] from face A.
    ///
    /// \param a, b   end points of the axis [L], distinct
    /// \param up     reference direction of the strong axis, not parallel to b − a
    /// \param cross  section and mesh of the box; its length, origin and frame are ignored
    /// \return the placed box
    /// \throws std::invalid_argument if a = b or `up` is parallel to b − a
    [[nodiscard]] static BoxSpec along(const std::array<double, 3>& a,
                                       const std::array<double, 3>& b,
                                       const std::array<double, 3>& up,
                                       BoxSpec cross)
    {
        const std::array<double, 3> ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const double L = std::sqrt(ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]);
        if (!(L > 0.0))
            throw std::invalid_argument("mesh::BoxSpec::along: the end points coincide");
        const std::array<double, 3> ez{ab[0] / L, ab[1] / L, ab[2] / L};

        std::array<double, 3> ex{up[1] * ez[2] - up[2] * ez[1],
                                 up[2] * ez[0] - up[0] * ez[2],
                                 up[0] * ez[1] - up[1] * ez[0]};
        const double norm_x = std::sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
        if (!(norm_x > 0.0))
            throw std::invalid_argument("mesh::BoxSpec::along: `up` is parallel to the axis");
        ex = {ex[0] / norm_x, ex[1] / norm_x, ex[2] / norm_x};

        const std::array<double, 3> ey{ez[1] * ex[2] - ez[2] * ex[1],
                                       ez[2] * ex[0] - ez[0] * ex[2],
                                       ez[0] * ex[1] - ez[1] * ex[0]};

        cross.length = L;
        cross.origin = a;
        cross.e_x = ex;
        cross.e_y = ey;
        cross.e_z = ez;
        return cross;
    }
};

inline std::vector<double>
bias_axis(
    double length,
    int subdivisions,
    double bias_power,
    BiasEnd bias_location = BiasEnd::z_min)
{
    if (subdivisions <= 0) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires positive longitudinal subdivisions.");
    }
    if (!(length > 0.0)) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires a positive length.");
    }
    if (!(bias_power > 0.0)) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires longitudinal_bias_power > 0.");
    }

    std::vector<double> levels(static_cast<std::size_t>(subdivisions + 1), 0.0);
    for (int i = 0; i <= subdivisions; ++i) {
        const double s =
            static_cast<double>(i) / static_cast<double>(subdivisions);
        double biased_s = s;
        switch (bias_location) {
            case BiasEnd::z_min:
                biased_s = std::pow(s, bias_power);
                break;
            case BiasEnd::z_max:
                biased_s = 1.0 - std::pow(1.0 - s, bias_power);
                break;
            case BiasEnd::both:
                biased_s = s <= 0.5
                    ? 0.5 * std::pow(2.0 * s, bias_power)
                    : 1.0 - 0.5 * std::pow(2.0 * (1.0 - s), bias_power);
                break;
        }
        levels[static_cast<std::size_t>(i)] =
            length * biased_s;
    }
    levels.front() = 0.0;
    levels.back() = length;
    return levels;
}

inline std::vector<double>
split_axis(
    double min_value,
    double max_value,
    int subdivisions)
{
    if (subdivisions <= 0) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires positive subdivisions.");
    }
    if (!(max_value > min_value)) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires increasing axis bounds.");
    }

    std::vector<double> levels(static_cast<std::size_t>(subdivisions + 1), 0.0);
    const double delta =
        (max_value - min_value) / static_cast<double>(subdivisions);
    for (int i = 0; i <= subdivisions; ++i) {
        levels[static_cast<std::size_t>(i)] =
            min_value + delta * static_cast<double>(i);
    }
    levels.front() = min_value;
    levels.back() = max_value;
    return levels;
}

inline void check_axis(
    const std::vector<double>& levels,
    int subdivisions,
    std::string_view axis_name)
{
    if (levels.size() != static_cast<std::size_t>(subdivisions + 1)) {
        throw std::invalid_argument(
            std::string{"PrismaticDomainBuilder requires "} +
            std::string{axis_name} +
            " corner levels to match the number of elements + 1.");
    }
    for (std::size_t i = 1; i < levels.size(); ++i) {
        if (!(levels[i] > levels[i - 1])) {
            throw std::invalid_argument(
                std::string{"PrismaticDomainBuilder requires strictly "}
                + "increasing " + std::string{axis_name} + " corner levels.");
        }
    }
}

inline std::vector<double> refine_axis(
    const std::vector<double>& corner_levels,
    int step)
{
    if (corner_levels.size() < 2) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires at least two corner levels.");
    }
    if (step != 1 && step != 2) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder supports only linear or quadratic z-level expansion.");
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

struct AxisLocation {
    int cell{0};
    double xi{0.0};
};

inline AxisLocation find_interval(
    const std::vector<double>& corner_levels,
    double coordinate)
{
    if (corner_levels.size() < 2) {
        throw std::invalid_argument(
            "PrismaticDomainBuilder requires at least two axis levels.");
    }

    if (coordinate <= corner_levels.front()) {
        return {0, -1.0};
    }
    if (coordinate >= corner_levels.back()) {
        return {static_cast<int>(corner_levels.size()) - 2, 1.0};
    }

    const auto upper =
        std::upper_bound(corner_levels.begin(), corner_levels.end(), coordinate);
    const auto element_index =
        static_cast<int>(std::distance(corner_levels.begin(), upper) - 1);
    const double x0 = corner_levels[static_cast<std::size_t>(element_index)];
    const double x1 = corner_levels[static_cast<std::size_t>(element_index + 1)];
    const double local = (coordinate - x0) / (x1 - x0);
    return {
        element_index,
        std::clamp(2.0 * local - 1.0, -1.0, 1.0),
    };
}

// ─────────────────────────────────────────────────────────────────────
//  make_prismatic_domain — construct a structured hex mesh (Hex8/20/27)
// ─────────────────────────────────────────────────────────────────────
inline std::pair<Domain<3>, BoxGrid>
make_box(const BoxSpec& spec)
{
    const int step = (spec.hex == Hex::hex8) ? 1 : 2;
    const double dx = spec.width  / static_cast<double>(spec.nx);
    const double dy = spec.height / static_cast<double>(spec.ny);
    const double dz = spec.length / static_cast<double>(spec.nz);
    const auto x_corner_levels = spec.x_levels.empty()
                                     ? split_axis(
                                           -0.5 * spec.width,
                                           0.5 * spec.width,
                                           spec.nx)
                                     : spec.x_levels;
    check_axis(x_corner_levels, spec.nx, "x");
    const auto y_corner_levels = spec.y_levels.empty()
                                     ? split_axis(
                                           -0.5 * spec.height,
                                           0.5 * spec.height,
                                           spec.ny)
                                     : spec.y_levels;
    check_axis(y_corner_levels, spec.ny, "y");
    const auto z_corner_levels = bias_axis(
        spec.length,
        spec.nz,
        spec.longitudinal_bias_power,
        spec.longitudinal_bias_location);
    const auto x_coordinates =
        refine_axis(x_corner_levels, step);
    const auto y_coordinates =
        refine_axis(y_corner_levels, step);
    const auto z_coordinates =
        refine_axis(z_corner_levels, step);

    BoxGrid grid{
        spec.nx, spec.ny, spec.nz,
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

    // ── Nodes ─────────────────────────────────────────────────────
    //  For linear meshes:    (nx+1)×(ny+1)×(nz+1) nodes.
    //  For quadratic meshes: (2·nx+1)×(2·ny+1)×(2·nz+1) nodes.
    //
    //  All grid nodes are created, even for Hex20 where face-centre
    //  and body-centre positions are unused — they are harmless.
    const auto total = static_cast<std::size_t>(grid.num_nodes());
    domain.preallocate_node_capacity(total);

    // Local coordinates: x ∈ [-w/2, w/2], y ∈ [-h/2, h/2], z ∈ [0, L]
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

    // ── Elements ──────────────────────────────────────────────────
    std::size_t tag = 0;

    if (spec.hex == Hex::hex8) {
        // ── Hex8 — LagrangeElement<3,2,2,2> ──────────────────────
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
                    auto& geom = domain.make_element<Lagrange<3, 2, 2, 2>>(
                        gauss::Legendre<2, 2, 2>{}, tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    } else if (spec.hex == Hex::hex20) {
        // ── Hex20 — SerendipityElement<3,3,2> ────────────────────
        //  Connectivity follows SerendipityCell<3,2> node ordering:
        //    0–7   : corners   (even, even, even)
        //    8–11  : bottom-face edge midpoints
        //    12–15 : top-face edge midpoints
        //    16–19 : vertical edge midpoints
        for (int iz = 0; iz < spec.nz; ++iz) {
            for (int iy = 0; iy < spec.ny; ++iy) {
                for (int ix = 0; ix < spec.nx; ++ix) {
                    const int bx = 2 * ix, by = 2 * iy, bz = 2 * iz;
                    PetscInt conn[20] = {
                        grid.node_id(bx,   by,   bz  ),   //  0 (-1,-1,-1)
                        grid.node_id(bx+2, by,   bz  ),   //  1 (+1,-1,-1)
                        grid.node_id(bx+2, by+2, bz  ),   //  2 (+1,+1,-1)
                        grid.node_id(bx,   by+2, bz  ),   //  3 (-1,+1,-1)
                        grid.node_id(bx,   by,   bz+2),   //  4 (-1,-1,+1)
                        grid.node_id(bx+2, by,   bz+2),   //  5 (+1,-1,+1)
                        grid.node_id(bx+2, by+2, bz+2),   //  6 (+1,+1,+1)
                        grid.node_id(bx,   by+2, bz+2),   //  7 (-1,+1,+1)
                        grid.node_id(bx+1, by,   bz  ),   //  8 ( 0,-1,-1)
                        grid.node_id(bx+2, by+1, bz  ),   //  9 (+1, 0,-1)
                        grid.node_id(bx+1, by+2, bz  ),   // 10 ( 0,+1,-1)
                        grid.node_id(bx,   by+1, bz  ),   // 11 (-1, 0,-1)
                        grid.node_id(bx+1, by,   bz+2),   // 12 ( 0,-1,+1)
                        grid.node_id(bx+2, by+1, bz+2),   // 13 (+1, 0,+1)
                        grid.node_id(bx+1, by+2, bz+2),   // 14 ( 0,+1,+1)
                        grid.node_id(bx,   by+1, bz+2),   // 15 (-1, 0,+1)
                        grid.node_id(bx,   by,   bz+1),   // 16 (-1,-1, 0)
                        grid.node_id(bx+2, by,   bz+1),   // 17 (+1,-1, 0)
                        grid.node_id(bx+2, by+2, bz+1),   // 18 (+1,+1, 0)
                        grid.node_id(bx,   by+2, bz+1),   // 19 (-1,+1, 0)
                    };
                    auto& geom = domain.make_element<Serendipity<3, 3, 2>>(
                        gauss::Legendre<3, 3, 3>{}, tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    } else {
        // ── Hex27 — LagrangeElement<3,3,3,3> ─────────────────────
        //  Column-major ordering: conn[i0 + 3·i1 + 9·i2]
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
                    auto& geom = domain.make_element<Lagrange<3, 3, 3, 3>>(
                        gauss::Legendre<3, 3, 3>{}, tag++, conn);
                    geom.set_group(spec.group);
                }
            }
        }
    }

    domain.build();

    return {std::move(domain), std::move(grid)};
}

}  // namespace fall_n::mesh

#endif // PRISMATIC_DOMAIN_BUILDER_HH
