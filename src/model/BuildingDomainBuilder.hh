#ifndef BUILDING_DOMAIN_BUILDER_HH
#define BUILDING_DOMAIN_BUILDER_HH

/// \file
/// Mesh generator for frame buildings: the input mesh::BuildingSpec, the builder
/// mesh::make_building of a Domain<3> with column and beam line cells and optional slab
/// quadrilaterals, its grid description mesh::BuildingGrid with an optional plan cutout for
/// L-shaped and setback plans, the line-cell kind FrameCell, and the nodal self-weight loads
/// mesh::SelfWeightSpec and mesh::apply_building_self_weight.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

#include "../domain/Domain.hh"
#include "../elements/element_geometry/LagrangeElement.hh"
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/Lobatto.hh>

namespace fall_n::mesh {

/// Axis grid of a frame building: plan axes, floor levels, plan cutout, node ids and counts.
///
/// Columns stand where an x axis crosses a y axis. Level 0 is the ground and level k
/// (1 … num_stories) is floor k at elevation k · story_height. Bay (ix, iy) is the plan
/// rectangle between axes ix and ix + 1 along x and iy and iy + 1 along y. An optional cutout
/// removes the bays [cutout_x_start, cutout_x_end) × [cutout_y_start, cutout_y_end) from every
/// floor above cutout_above_story, which gives L-shaped plans and setbacks. A grid node is
/// active, and make_building turns it into a node of the Domain, when it touches an active bay.
///
/// Node ids are dense over all grid positions, active or not, so inactive positions leave gaps.
/// The interior nodes of line4 members are numbered after the grid (see make_building).
struct BuildingGrid {
    std::vector<double> x_axes;    ///< global x of the axes along x [L], one entry per axis
    std::vector<double> y_axes;    ///< global y of the axes along y [L], one entry per axis
    std::vector<double> z_levels;  ///< elevation of each level [L]: z_k = k · story_height
    int num_axes_x;                ///< number of axes along x, x_axes.size() [-]
    int num_axes_y;                ///< number of axes along y, y_axes.size() [-]
    int num_stories;               ///< number of stories [-]; the grid has num_stories + 1 levels
    double story_height;           ///< height of every story [L]

    /// Half-open range [cutout_x_start, cutout_x_end) of bay indices removed by the cutout along
    /// x [-], 0-based. cutout_x_start ≥ cutout_x_end means no cutout.
    int cutout_x_start = 0, cutout_x_end = 0;
    /// Half-open range of bay indices removed by the cutout along y [-], 0-based.
    int cutout_y_start = 0, cutout_y_end = 0;
    /// Floors k > cutout_above_story lose the cutout bays [-]; 0 removes them from every floor.
    int cutout_above_story = 0;

    /// Id of the grid node (ix, iy) at a level, with x running fastest:
    /// id = ix + N_x (iy + N_y · level), N_x = num_axes_x, N_y = num_axes_y.
    ///
    /// The numbering is dense: it ignores whether the node is active.
    ///
    /// \param ix, iy  axis indices along x and y (not checked)
    /// \param level   level, 0 … num_stories (not checked)
    PetscInt node_id(int ix, int iy, int level) const noexcept {
        return static_cast<PetscInt>(
            level * num_axes_x * num_axes_y + iy * num_axes_x + ix);
    }

    /// Tells whether bay (ix, iy) exists at a floor level.
    ///
    /// True without a cutout, at every level up to cutout_above_story, and outside the cutout
    /// ranges.
    ///
    /// \param ix, iy  bay indices along x and y
    /// \param level   floor level, 1 … num_stories
    bool is_bay_active(int ix, int iy, int level) const noexcept {
        if (cutout_x_start >= cutout_x_end) return true;
        if (level <= cutout_above_story) return true;
        return !(ix >= cutout_x_start && ix < cutout_x_end
              && iy >= cutout_y_start && iy < cutout_y_end);
    }

    /// Tells whether grid node (ix, iy) exists at a level.
    ///
    /// True when one of the up to four bays around the node is active at that level. The
    /// ground (level 0) takes the bays of floor 1, so every node of floor 1 has a ground node
    /// below it and the columns reach the ground.
    ///
    /// \param ix, iy  axis indices along x and y
    /// \param level   level, 0 … num_stories
    bool is_node_active(int ix, int iy, int level) const noexcept {
        if (cutout_x_start >= cutout_x_end) return true;
        const int eff = (level == 0) ? 1 : level;
        for (int bx : {ix - 1, ix})
            for (int by : {iy - 1, iy})
                if (bx >= 0 && bx < num_axes_x - 1
                    && by >= 0 && by < num_axes_y - 1
                    && is_bay_active(bx, by, eff))
                    return true;
        return false;
    }

    /// Tells whether a cutout is set, that is cutout_x_start < cutout_x_end.
    ///
    /// An empty y range with a non-empty x range counts as a cutout that removes no bay.
    bool has_cutout() const noexcept {
        return cutout_x_start < cutout_x_end;
    }

    /// Number of grid positions on one level, num_axes_x · num_axes_y [-].
    int num_plan_nodes()  const noexcept { return num_axes_x * num_axes_y; }
    /// Number of levels, ground included: num_stories + 1 [-].
    int num_levels()      const noexcept { return num_stories + 1; }

    /// Number of active grid nodes over all levels [-], the nodes that make_building creates
    /// before the interior nodes of line4 members.
    int num_nodes() const noexcept {
        if (!has_cutout())
            return num_levels() * num_plan_nodes();
        int c = 0;
        for (int level = 0; level < num_levels(); ++level)
            for (int iy = 0; iy < num_axes_y; ++iy)
                for (int ix = 0; ix < num_axes_x; ++ix)
                    c += is_node_active(ix, iy, level) ? 1 : 0;
        return c;
    }

    /// Number of columns [-]: pairs of active nodes at one plan position on consecutive levels.
    std::size_t num_columns() const noexcept {
        if (!has_cutout())
            return static_cast<std::size_t>(num_stories * num_axes_x * num_axes_y);
        std::size_t c = 0;
        for (int level = 0; level < num_stories; ++level)
            for (int iy = 0; iy < num_axes_y; ++iy)
                for (int ix = 0; ix < num_axes_x; ++ix)
                    if (is_node_active(ix, iy, level)
                        && is_node_active(ix, iy, level + 1))
                        ++c;
        return c;
    }

    /// Number of beams [-]: pairs of active neighbor nodes along x or y on floors 1 … num_stories.
    std::size_t num_beams() const noexcept {
        if (!has_cutout())
            return static_cast<std::size_t>(
                num_stories * ((num_axes_x - 1) * num_axes_y
                             + (num_axes_y - 1) * num_axes_x));
        std::size_t c = 0;
        for (int level = 1; level <= num_stories; ++level) {
            for (int iy = 0; iy < num_axes_y; ++iy)
                for (int ix = 0; ix < num_axes_x - 1; ++ix)
                    if (is_node_active(ix, iy, level)
                        && is_node_active(ix + 1, iy, level))
                        ++c;
            for (int ix = 0; ix < num_axes_x; ++ix)
                for (int iy = 0; iy < num_axes_y - 1; ++iy)
                    if (is_node_active(ix, iy, level)
                        && is_node_active(ix, iy + 1, level))
                        ++c;
        }
        return c;
    }

    /// Number of active bays over floors 1 … num_stories [-]. make_building makes one slab cell
    /// per active bay only when BuildingSpec::slab_group is not empty.
    std::size_t num_slabs() const noexcept {
        if (!has_cutout())
            return static_cast<std::size_t>(
                num_stories * (num_axes_x - 1) * (num_axes_y - 1));
        std::size_t c = 0;
        for (int level = 1; level <= num_stories; ++level)
            for (int iy = 0; iy < num_axes_y - 1; ++iy)
                for (int ix = 0; ix < num_axes_x - 1; ++ix)
                    if (is_bay_active(ix, iy, level))
                        ++c;
        return c;
    }
};

}  // namespace fall_n::mesh

namespace fall_n {

/// Line cell of the columns and beams that make_building creates.
///
/// line2 is mesh::Lagrange<3, 2> with gauss::Legendre<2>: two end nodes and two Gauss–Legendre
/// points. line4 is mesh::Lagrange<3, 4> with gauss::Lobatto<3>: the end nodes plus two
/// interior nodes at the thirds of the member, and three Gauss–Lobatto points, the two ends and
/// the midpoint, for four-node Timoshenko beam elements.
enum class FrameCell { line2, line4 };

}  // namespace fall_n

namespace fall_n::mesh {

/// Input of make_building: plan axes, stories, group names, plan cutout and line-cell kind.
///
/// BuildingSpec is an aggregate. With designated initializers in declaration order,
/// \code
/// auto [domain, grid] = fall_n::mesh::make_building({
///     .x_axes = {0.0, 6.0, 12.0, 18.0}, .y_axes = {0.0, 5.0, 10.0},
///     .num_stories = 5, .story_height = 3.20,
///     .cutout_x_start = 2, .cutout_x_end = 3, .cutout_y_start = 1, .cutout_y_end = 2});
/// \endcode
/// builds a five-story frame with an L-shaped plan: the corner bay x ∈ [12, 18], y ∈ [5, 10]
/// is missing on every floor. make_building does not validate the fields.
struct BuildingSpec {
    std::vector<double> x_axes;  ///< global x of the axes along x [L], strictly increasing (not checked)
    std::vector<double> y_axes;  ///< global y of the axes along y [L], strictly increasing (not checked)
    int    num_stories;          ///< number of stories [-], at least 1 (not checked)
    double story_height;         ///< height of every story [L], positive (not checked)

    std::string column_group = "Columns";  ///< physical group name of the column cells
    std::string beam_group   = "Beams";    ///< physical group name of the beam cells
    /// Physical group name of the slab cells. Empty makes no slab cells, which leaves a bare
    /// frame of beams and columns.
    std::string slab_group   = "Slabs";

    /// Plan cutout, as in BuildingGrid: the bays [cutout_x_start, cutout_x_end) ×
    /// [cutout_y_start, cutout_y_end) are removed from the floors above cutout_above_story.
    /// start = end, the default, means no cutout. Indices within the bays (not checked).
    int cutout_x_start = 0, cutout_x_end = 0;
    /// Bay range of the cutout along y; see cutout_x_start.
    int cutout_y_start = 0, cutout_y_end = 0;
    /// Floors k > cutout_above_story lose the cutout bays; 0 removes them from every floor.
    int cutout_above_story = 0;

    /// Line cell of the columns and beams, line2 by default.
    FrameCell frame = FrameCell::line2;
};

/// Builds the Domain<3> of a frame building and the grid that indexes its axis nodes.
///
/// Nodes: one per active grid node, at (x_axes[ix], y_axes[iy], z_k), with id
/// BuildingGrid::node_id. Cells, with ids 0, 1, … in this order:
/// - columns, from the ground up, between one plan position on levels k and k + 1 when both
///   nodes are active, in group column_group;
/// - beams, floor by floor, first along x then along y, between active neighbor nodes, in
///   group beam_group;
/// - slabs, when slab_group is not empty: per active bay one mesh::Lagrange<3, 2, 2>
///   quadrilateral with gauss::Legendre<2, 2> and nodes (ix, iy), (ix + 1, iy), (ix, iy + 1),
///   (ix + 1, iy + 1), in group slab_group.
///
/// Columns and beams are line cells of the kind spec.frame, with end nodes a and b: a is the
/// lower end of a column and the end with the lower axis index of a beam. A line4 member gets
/// two new nodes at a + (b − a)/3 and a + 2(b − a)/3, with ids from
/// num_levels() · num_plan_nodes() upward in member order, and its node order is a, the two new
/// nodes, b. Finally Domain::build.
///
/// \param spec  the building; read only
/// \return the built domain and the grid of its axis nodes
/// \pre PetscInitialize has run, since Domain::build creates the DMPlex (not checked)
/// \pre the fields of spec satisfy their stated conditions (not checked)
inline std::pair<Domain<3>, BuildingGrid>
make_building(const BuildingSpec& spec)
{
    const int nx = static_cast<int>(spec.x_axes.size());
    const int ny = static_cast<int>(spec.y_axes.size());
    const int ns = spec.num_stories;
    const int nl = ns + 1;

    // Elevation of each level, z_k = k · story_height.
    std::vector<double> z_levels(static_cast<std::size_t>(nl));
    for (int k = 0; k < nl; ++k)
        z_levels[static_cast<std::size_t>(k)] = spec.story_height * static_cast<double>(k);

    BuildingGrid grid{
        spec.x_axes, spec.y_axes, z_levels,
        nx, ny, ns, spec.story_height,
        spec.cutout_x_start, spec.cutout_x_end,
        spec.cutout_y_start, spec.cutout_y_end,
        spec.cutout_above_story
    };

    Domain<3> domain;

    // Nodes: the active grid nodes; a line4 member adds two interior nodes.
    const auto frame_aux_nodes = (spec.frame == FrameCell::line4)
        ? static_cast<std::size_t>(2) * (grid.num_columns() + grid.num_beams())
        : std::size_t{0};
    domain.preallocate_node_capacity(
        static_cast<std::size_t>(grid.num_nodes()) + frame_aux_nodes);

    for (int level = 0; level < nl; ++level) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                if (!grid.is_node_active(ix, iy, level)) continue;
                domain.add_node(
                    grid.node_id(ix, iy, level),
                    spec.x_axes[static_cast<std::size_t>(ix)],
                    spec.y_axes[static_cast<std::size_t>(iy)],
                    z_levels[static_cast<std::size_t>(level)]);
            }
        }
    }

    std::size_t tag = 0;
    PetscInt next_aux_node = static_cast<PetscInt>(nl * nx * ny);

    // One column or beam from grid node a at (ax, ay, az) to grid node b
    // at (bx, by, bz).  The interior nodes of a line4 member are numbered
    // after the dense grid numbering, in member order.
    auto add_member = [&](double ax,
                          double ay,
                          double az,
                          PetscInt node_a,
                          double bx,
                          double by,
                          double bz,
                          PetscInt node_b,
                          const std::string& physical_group) {
        if (spec.frame == FrameCell::line2) {
            PetscInt conn[2] = {node_a, node_b};
            auto& geom = domain.make_element<Lagrange<3, 2>>(
                gauss::Legendre<2>{}, tag++, conn);
            geom.set_group(physical_group);
            return;
        }

        const PetscInt node_i = next_aux_node++;
        const PetscInt node_j = next_aux_node++;
        domain.add_node(static_cast<std::size_t>(node_i),
                        ax + (bx - ax) / 3.0,
                        ay + (by - ay) / 3.0,
                        az + (bz - az) / 3.0);
        domain.add_node(static_cast<std::size_t>(node_j),
                        ax + 2.0 * (bx - ax) / 3.0,
                        ay + 2.0 * (by - ay) / 3.0,
                        az + 2.0 * (bz - az) / 3.0);

        PetscInt conn[4] = {node_a, node_i, node_j, node_b};
        auto& geom = domain.make_element<Lagrange<3, 4>>(
            gauss::Lobatto<3>{}, tag++, conn);
        geom.set_group(physical_group);
    };

    // Columns: vertical line cells, story by story from the ground.
    for (int level = 0; level < ns; ++level) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                if (!grid.is_node_active(ix, iy, level) ||
                    !grid.is_node_active(ix, iy, level + 1)) {
                    continue;
                }
                const double x = spec.x_axes[static_cast<std::size_t>(ix)];
                const double y = spec.y_axes[static_cast<std::size_t>(iy)];
                add_member(x, y, z_levels[static_cast<std::size_t>(level)],
                           grid.node_id(ix, iy, level),
                           x, y, z_levels[static_cast<std::size_t>(level + 1)],
                           grid.node_id(ix, iy, level + 1),
                           spec.column_group);
            }
        }
    }

    // Beams: horizontal line cells on each floor, first along x, then along y.
    for (int level = 1; level <= ns; ++level) {
        const double z = z_levels[static_cast<std::size_t>(level)];
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx - 1; ++ix) {
                if (!grid.is_node_active(ix, iy, level) ||
                    !grid.is_node_active(ix + 1, iy, level)) {
                    continue;
                }
                add_member(
                    spec.x_axes[static_cast<std::size_t>(ix)],
                    spec.y_axes[static_cast<std::size_t>(iy)],
                    z,
                    grid.node_id(ix, iy, level),
                    spec.x_axes[static_cast<std::size_t>(ix + 1)],
                    spec.y_axes[static_cast<std::size_t>(iy)],
                    z,
                    grid.node_id(ix + 1, iy, level),
                    spec.beam_group);
            }
        }
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny - 1; ++iy) {
                if (!grid.is_node_active(ix, iy, level) ||
                    !grid.is_node_active(ix, iy + 1, level)) {
                    continue;
                }
                add_member(
                    spec.x_axes[static_cast<std::size_t>(ix)],
                    spec.y_axes[static_cast<std::size_t>(iy)],
                    z,
                    grid.node_id(ix, iy, level),
                    spec.x_axes[static_cast<std::size_t>(ix)],
                    spec.y_axes[static_cast<std::size_t>(iy + 1)],
                    z,
                    grid.node_id(ix, iy + 1, level),
                    spec.beam_group);
            }
        }
    }

    // Slabs: one four-node quadrilateral per active bay, nodes in tensor order (x fastest).
    if (!spec.slab_group.empty()) {
        for (int level = 1; level <= ns; ++level) {
            for (int iy = 0; iy < ny - 1; ++iy) {
                for (int ix = 0; ix < nx - 1; ++ix) {
                    if (!grid.is_bay_active(ix, iy, level)) {
                        continue;
                    }
                    PetscInt conn[4] = {
                        grid.node_id(ix,     iy,     level),
                        grid.node_id(ix + 1, iy,     level),
                        grid.node_id(ix,     iy + 1, level),
                        grid.node_id(ix + 1, iy + 1, level)
                    };
                    auto& geom =
                        domain.make_element<Lagrange<3, 2, 2>>(
                            gauss::Legendre<2, 2>{}, tag++, conn);
                    geom.set_group(spec.slab_group);
                }
            }
        }
    }

    domain.build();
    return {std::move(domain), std::move(grid)};
}

/// Input of apply_building_self_weight: mass density, gravity and the member sizes.
///
/// The units must be consistent with the model; the examples are in MN, m and s, where a
/// density of 2.4e-3 MN·s²/m⁴ is 2400 kg/m³.
struct SelfWeightSpec {
    double density;        ///< mass density ρ [F·T²/L⁴], e.g. 2.4e-3 MN·s²/m⁴ for reinforced concrete
    double gravity;        ///< gravitational acceleration g [L/T²], e.g. 9.81 m/s²
    double column_area;    ///< cross-section area A_col of every column [L²]
    double beam_area;      ///< cross-section area A_beam of every beam [L²]
    double slab_thickness; ///< slab thickness t [L]
};

/// Adds the self-weight of the columns, beams and slabs as lumped nodal forces along −z.
///
/// The weight of each member goes in equal parts to its end grid nodes:
///
///     column  W = ρ g A_col H     ½ W at each end, H = story_height
///     beam    W = ρ g A_beam L    ½ W at each end, L = distance between the two axes
///     slab    W = ρ g t L_x L_y   ¼ W at each corner of the bay
///
/// The loops visit the members that make_building creates from the same grid, active nodes and
/// bays only. Slab weight is added for every active bay even when the domain has no slab cells
/// (empty slab_group). The interior nodes of line4 members get no load. Each call applies six
/// components (0, 0, −w, 0, 0, 0): three forces and three moments.
///
/// \tparam ModelT  type with a member apply_node_force(id, fx, fy, fz, mx, my, mz) that adds a
///                 nodal force; Model adds the values to its nodal force vector
/// \param model    model built on the domain of make_building; modified
/// \param grid     the grid returned with that domain; read only
/// \param sw       density, gravity and member sizes; read only
/// \pre the axes of grid are strictly increasing, so that L, L_x and L_y are positive (not
///      checked)
/// \throws whatever apply_node_force throws; Model throws std::runtime_error when a loaded
///         node does not have six degrees of freedom
template <typename ModelT>
void apply_building_self_weight(
    ModelT& model,
    const BuildingGrid& grid,
    const SelfWeightSpec& sw)
{
    const int nx = grid.num_axes_x;
    const int ny = grid.num_axes_y;
    const int ns = grid.num_stories;

    // Column self-weight
    for (int level = 0; level < ns; ++level) {
        const double w_half = 0.5 * sw.density * sw.gravity
                            * sw.column_area * grid.story_height;
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                if (!grid.is_node_active(ix, iy, level)
                    || !grid.is_node_active(ix, iy, level + 1))
                    continue;
                model.apply_node_force(
                    grid.node_id(ix, iy, level),
                    0.0, 0.0, -w_half, 0.0, 0.0, 0.0);
                model.apply_node_force(
                    grid.node_id(ix, iy, level + 1),
                    0.0, 0.0, -w_half, 0.0, 0.0, 0.0);
            }
        }
    }

    // Beam self-weight (X-direction)
    for (int level = 1; level <= ns; ++level) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx - 1; ++ix) {
                if (!grid.is_node_active(ix, iy, level)
                    || !grid.is_node_active(ix + 1, iy, level))
                    continue;
                const double Lx = grid.x_axes[static_cast<std::size_t>(ix + 1)]
                                - grid.x_axes[static_cast<std::size_t>(ix)];
                const double w_half = 0.5 * sw.density * sw.gravity * sw.beam_area * Lx;
                model.apply_node_force(
                    grid.node_id(ix, iy, level),
                    0.0, 0.0, -w_half, 0.0, 0.0, 0.0);
                model.apply_node_force(
                    grid.node_id(ix + 1, iy, level),
                    0.0, 0.0, -w_half, 0.0, 0.0, 0.0);
            }
        }

        // Beam self-weight (Y-direction)
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny - 1; ++iy) {
                if (!grid.is_node_active(ix, iy, level)
                    || !grid.is_node_active(ix, iy + 1, level))
                    continue;
                const double Ly = grid.y_axes[static_cast<std::size_t>(iy + 1)]
                                - grid.y_axes[static_cast<std::size_t>(iy)];
                const double w_half = 0.5 * sw.density * sw.gravity * sw.beam_area * Ly;
                model.apply_node_force(
                    grid.node_id(ix, iy, level),
                    0.0, 0.0, -w_half, 0.0, 0.0, 0.0);
                model.apply_node_force(
                    grid.node_id(ix, iy + 1, level),
                    0.0, 0.0, -w_half, 0.0, 0.0, 0.0);
            }
        }
    }

    // Slab tributary self-weight (¼ of panel weight at each corner)
    for (int level = 1; level <= ns; ++level) {
        for (int iy = 0; iy < ny - 1; ++iy) {
            for (int ix = 0; ix < nx - 1; ++ix) {
                if (!grid.is_bay_active(ix, iy, level)) continue;
                const double Lx = grid.x_axes[static_cast<std::size_t>(ix + 1)]
                                - grid.x_axes[static_cast<std::size_t>(ix)];
                const double Ly = grid.y_axes[static_cast<std::size_t>(iy + 1)]
                                - grid.y_axes[static_cast<std::size_t>(iy)];
                const double w_quarter = 0.25 * sw.density * sw.gravity
                                       * sw.slab_thickness * Lx * Ly;
                model.apply_node_force(
                    grid.node_id(ix,     iy,     level),
                    0.0, 0.0, -w_quarter, 0.0, 0.0, 0.0);
                model.apply_node_force(
                    grid.node_id(ix + 1, iy,     level),
                    0.0, 0.0, -w_quarter, 0.0, 0.0, 0.0);
                model.apply_node_force(
                    grid.node_id(ix,     iy + 1, level),
                    0.0, 0.0, -w_quarter, 0.0, 0.0, 0.0);
                model.apply_node_force(
                    grid.node_id(ix + 1, iy + 1, level),
                    0.0, 0.0, -w_quarter, 0.0, 0.0, 0.0);
            }
        }
    }
}

}  // namespace fall_n::mesh

#endif // BUILDING_DOMAIN_BUILDER_HH
