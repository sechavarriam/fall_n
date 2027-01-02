// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::fe2::Coordinator, which builds the local continuum domains of a two-scale model from
/// the end kinematics of critical macro beams: one prismatic box of hexahedra per beam, with
/// embedded longitudinal bars when requested, and on both end faces the displacement of the
/// Timoshenko end section [Timoshenko1921]. Also BeamEnds (its input), LocalDomain (its output)
/// and BuildReport. The transfer is one-way: nothing returns to the macro model.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <fall_n/fe2/SectionKinematics.hh>

namespace fall_n::fe2 {

/// Kinematics of one macro beam at both end sections, with the geometry that places its box.
///
/// fe2::BeamBridge::extract_ends fills it from the current displacement of the macro model.
struct BeamEnds {
    /// Index of the macro beam element in the macro model [-].
    std::size_t element_id{0};
    /// Index of the coupling site that the box serves [-]; the largest std::size_t when not set,
    /// and LocalDomain::output_id then falls back to element_id.
    std::size_t local_site_index{std::numeric_limits<std::size_t>::max()};
    /// Position of the site along the beam as the fraction z/L of its length [-]; NaN when not
    /// set. The coordinator copies it to LocalDomain and does not read it.
    double z_over_l{std::numeric_limits<double>::quiet_NaN()};

    /// Kinematics of end section A, at ξ = −1 of the beam unless the bridge has another span.
    SectionKinematics face_a;
    /// Kinematics of end section B, at ξ = +1 of the beam unless the bridge has another span.
    SectionKinematics face_b;

    std::array<double, 3> point_a{}; ///< global position of the centroid of end A [L]
    std::array<double, 3> point_b{}; ///< global position of the centroid of end B [L]
    /// Global direction of the local y axis of the beam [-]: the height of the box runs along
    /// its part normal to the axis (mesh::BoxSpec::along); (0, 1, 0) by default.
    std::array<double, 3> up{0.0, 1.0, 0.0};
};

/// Local continuum domain of one critical beam, built by Coordinator::build.
///
/// The box spans local z ∈ [0, L] from face A (z_min, at end A of the beam) to face B (z_max, at
/// end B). bc_a and bc_b hold the displacement that the end sections of the beam prescribe at the
/// nodes of those faces, the end nodes of the bars included.
struct LocalDomain {
    std::size_t element_id{0}; ///< index of the macro beam element [-]
    /// Index of the coupling site [-], copied from BeamEnds::local_site_index.
    std::size_t local_site_index{std::numeric_limits<std::size_t>::max()};
    /// Position of the site along the beam, z/L [-], copied from BeamEnds::z_over_l.
    double z_over_l{std::numeric_limits<double>::quiet_NaN()};
    /// Domain of the box: the host hexahedra, then the bar cells when bars were requested.
    Domain<3> domain;
    mesh::BoxGrid grid{}; ///< grid of the host box

    SectionKinematics face_a; ///< kinematics of end A, imposed through bc_a
    SectionKinematics face_b; ///< kinematics of end B, imposed through bc_b

    /// (node id, global displacement u [L]) of every node of nodes_a, in that order.
    std::vector<std::pair<std::size_t, Eigen::Vector3d>> bc_a;
    /// (node id, global displacement u [L]) of every node of nodes_b, in that order.
    std::vector<std::pair<std::size_t, Eigen::Vector3d>> bc_b;

    /// Ids of the nodes of face A: the active grid nodes of face z_min, then the first node of
    /// every bar. Set once by Coordinator::build and constant for the life of the domain.
    std::vector<PetscInt> nodes_a;
    /// Ids of the nodes of face B: the active grid nodes of face z_max, then the last node of
    /// every bar. Set once by Coordinator::build and constant for the life of the domain.
    std::vector<PetscInt> nodes_b;

    /// Sets nodes_a and nodes_b to the active grid nodes of faces z_min and z_max; bar nodes
    /// appended before are dropped.
    void cache_faces()
    {
        nodes_a = grid.face_nodes(mesh::BoxFace::z_min);
        nodes_b = grid.face_nodes(mesh::BoxFace::z_max);
    }

    /// Range of the bar cells in Domain::cells(); empty (first == end) without bars.
    rc::ElementRange rebar_range{0, 0};

    /// Area of every longitudinal bar [L²], in the order of LocalSpec::bars.
    std::vector<double> rebar_areas;

    /// Diameter of every bar [L], in the same order; output files draw the bars as tubes of it.
    std::vector<double> rebar_diameters;

    /// Yield stress f_y of the bars [F/L²], LocalSpec::rebar_fy. The output files divide the bar
    /// stress by it.
    double rebar_fy{420.0};

    /// Number of nodes of a bar cell [-]: 3 on a hex27 host, 2 otherwise
    /// (rc::make_reinforced_box).
    std::size_t num_bar_nodes{2};

    /// Host cell and natural coordinates (ξ, η, ζ) of every bar node, bar by bar, with
    /// step · num_cells_z + 1 nodes per bar; rc::RebarTie uses them to tie every bar node to
    /// the displacement of its host cell.
    std::vector<rc::Embedding> rebar_embeddings;

    /// True when the domain has bar cells.
    [[nodiscard]] bool has_rebar() const noexcept { return rebar_range.first != rebar_range.end; }

    /// Identifier of the domain in output files: local_site_index when set, else element_id.
    [[nodiscard]] std::size_t output_id() const noexcept
    {
        return local_site_index == std::numeric_limits<std::size_t>::max() ? element_id
                                                                           : local_site_index;
    }
};

/// Counts and boundary-displacement statistics of the domains of a Coordinator.
///
/// Coordinator::report fills it.
struct BuildReport {
    /// Number of registered critical beams [-].
    std::size_t num_critical{0};
    std::size_t num_domains{0}; ///< number of domains built [-]
    /// Grid positions of all host boxes [-] (mesh::BoxGrid::num_nodes: the unused hex20
    /// positions counted, the bar nodes not).
    std::size_t num_nodes{0};
    /// Host cells of all boxes [-], bar cells not counted. Coordinator::report also adds the
    /// number of registered beams to it.
    std::size_t num_elements{0};
    double max_displacement{0};  ///< largest |u| over the nodes of bc_a and bc_b [L]
    double mean_displacement{0}; ///< mean |u| over the same nodes [L]; 0 without nodes
};

/// Builds the local continuum domains of the critical macro beams of a two-scale model.
///
/// The caller registers the end kinematics of every critical beam (add), builds the domains
/// (build) and reads them (domains). The coordinator holds no reference to the macro model and
/// works on the BeamEnds it receives, so it can be tested without a PETSc solve. The transfer is
/// one-way, from the beam scale to the continuum scale.
class Coordinator {

    std::vector<BeamEnds> critical_elements_; ///< registered end kinematics, in add order
    /// Built domains; domains_[i] belongs to critical_elements_[i] after build.
    std::vector<LocalDomain> domains_;
    bool built_{false}; ///< true after build and until the next add or clear

public:
    /// Coordinator with no registered beam and no domain.
    Coordinator() = default;

    /// Registers the end kinematics of one critical beam.
    ///
    /// The coordinator is then not built; the domains of the last build stay in domains() until
    /// the next build or clear.
    ///
    /// \param ek  end kinematics and placement of the beam, moved in
    void add(BeamEnds ek)
    {
        built_ = false;
        critical_elements_.push_back(std::move(ek));
    }

    /// Removes every registered beam and every built domain.
    void clear()
    {
        critical_elements_.clear();
        domains_.clear();
        built_ = false;
    }

    /// Number of registered critical beams [-].
    [[nodiscard]] std::size_t num_critical() const noexcept { return critical_elements_.size(); }

    /// Builds one LocalDomain per registered beam, in registration order, replacing the domains
    /// of the last build.
    ///
    /// First, on the calling thread, it builds the box of every beam: mesh::BoxSpec::along lays a
    /// spec.width × spec.height section with spec.nx × spec.ny × spec.nz cells of kind
    /// spec.hex_order, graded toward spec.bias_end with exponent spec.bias_power, on the segment
    /// from point_a to point_b, the height along `up`. With spec.bars not empty,
    /// rc::make_reinforced_box adds one embedded longitudinal bar per entry at its section
    /// position (y, z); otherwise mesh::make_box builds the plain box. Every box builds a PETSc
    /// DMPlex (Domain::build), and PETSc is not thread safe, so this pass runs on one thread.
    ///
    /// Then, across OpenMP threads when OpenMP is enabled, it sets the face nodes of every domain
    /// (cache_faces), appends the first and last node of every bar to nodes_a and nodes_b, and
    /// evaluates at every such node the displacement of the Timoshenko end section, a rigid
    /// section with its rotation linearized,
    ///     u = Rᵀ (u_c + θ × (0, y, z)),
    /// with u_c, θ and R the translation, rotation vector and rotation (global to local) of
    /// face_a or face_b, and (y, z) the section coordinates of the node, the components of
    /// R (X − x_c) across the axis [Timoshenko1921]. This pass reads only critical_elements_ and
    /// the domain at hand, and writes only its own LocalDomain.
    ///
    /// \param spec  section size [L], cell counts [-], cell kind, grading and bars (position [L],
    ///              area [L²], diameter [L]) of the boxes, and rebar_fy, the only one of its bar
    ///              material fields that is read
    /// \post is_built() and domains().size() == num_critical() (not checked)
    /// \throws fall_n::Error of kind input from mesh::BoxSpec::along when point_a = point_b or
    ///         `up` is parallel to the axis. With OpenMP, an exception in the parallel pass
    ///         (such as the fall_n::Error of boundary_values for a node id outside the domain)
    ///         terminates the program.
    void build(const LocalSpec& spec)
    {
        const std::size_t n = critical_elements_.size();
        domains_.clear();
        domains_.reserve(n);

        // Boxes and bars, on the calling thread.
        for (const auto& ek : critical_elements_) {
            LocalDomain sub;
            sub.element_id = ek.element_id;
            sub.local_site_index = ek.local_site_index;
            sub.z_over_l = ek.z_over_l;
            sub.face_a = ek.face_a;
            sub.face_b = ek.face_b;

            auto pspec = mesh::BoxSpec::along(ek.point_a, ek.point_b, ek.up,
                                              {.width = spec.width,
                                               .height = spec.height,
                                               .num_cells_x = spec.nx,
                                               .num_cells_y = spec.ny,
                                               .num_cells_z = spec.nz,
                                               .hex = spec.hex_order,
                                               .bias_power = spec.bias_power,
                                               .bias_end = spec.bias_end});

            if (spec.has_rebar()) {
                // The bars keep their section positions (y, z): the rebar builder creates
                // their nodes at those exact positions, independent of the host grid.
                rc::LongitudinalBars rebar;
                for (const auto& bar : spec.bars) {
                    rebar.bars.push_back(rc::Bar{bar.y, bar.z, bar.area, bar.diameter, "rebar"});
                    sub.rebar_areas.push_back(bar.area);
                }
                sub.rebar_fy = spec.rebar_fy;

                auto result = rc::make_reinforced_box(pspec, rebar);
                sub.domain = std::move(result.domain);
                sub.grid = std::move(result.grid);
                sub.rebar_range = result.bar_range;
                sub.num_bar_nodes = result.num_bar_nodes;
                sub.rebar_embeddings = std::move(result.embeddings);
                sub.rebar_diameters = std::move(result.diameters);
            } else {
                auto [domain, grid] = mesh::make_box(pspec);
                sub.domain = std::move(domain);
                sub.grid = std::move(grid);
            }

            domains_.push_back(std::move(sub));
        }

        // Boundary displacements, one domain per iteration. Each iteration reads its own
        // domain and critical_elements_ (read-only) and writes only its own LocalDomain.

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::size_t i = 0; i < n; ++i) {
            const auto& ek = critical_elements_[i];
            auto& sub = domains_[i];

            // Face nodes of the host grid, fixed for the life of the domain.
            sub.cache_faces();

            // The end nodes of every bar receive the displacement of their end face too:
            // embeddings hold step · num_cells_z + 1 nodes per bar, bar by bar.
            if (sub.has_rebar() && !sub.rebar_embeddings.empty()) {
                const std::size_t rpb =
                    static_cast<std::size_t>(sub.grid.step * sub.grid.num_cells_z + 1);
                const std::size_t nb = sub.rebar_diameters.size();
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::size_t base = b * rpb;
                    sub.nodes_a.push_back(sub.rebar_embeddings[base].node);
                    sub.nodes_b.push_back(sub.rebar_embeddings[base + rpb - 1].node);
                }
            }

            sub.bc_a = boundary_values(ek.face_a, sub.domain, sub.nodes_a);
            sub.bc_b = boundary_values(ek.face_b, sub.domain, sub.nodes_b);
        }

        built_ = true;
    }

    /// Domains of the last build, in registration order; they do not reflect beams added since.
    [[nodiscard]] const std::vector<LocalDomain>& domains() const noexcept { return domains_; }

    /// Domains of the last build, mutable, so that their Domain<3> can be handed to a Model.
    [[nodiscard]] std::vector<LocalDomain>& domains() noexcept { return domains_; }

    /// True after build and until the next add or clear.
    [[nodiscard]] bool is_built() const noexcept { return built_; }

    /// Counts and boundary-displacement statistics of the domains held.
    ///
    /// num_critical is the number of registered critical beams, num_domains the number of
    /// domains, num_nodes and num_elements add up the grid positions and the host cells of every
    /// box, and the displacement statistics run over every node of bc_a and bc_b.
    ///
    /// \return the report; all zero without domains, except num_critical
    [[nodiscard]] BuildReport report() const
    {
        BuildReport r;
        r.num_critical = critical_elements_.size();
        r.num_domains = domains_.size();

        double sum_u = 0.0;
        std::size_t count_u = 0;

        for (const auto& sub : domains_) {
            r.num_nodes += sub.grid.num_nodes();
            r.num_elements += sub.grid.num_cells();

            auto process_face = [&](const auto& bcs) {
                for (const auto& [id, u] : bcs) {
                    double norm = u.norm();
                    r.max_displacement = std::max(r.max_displacement, norm);
                    sum_u += norm;
                    ++count_u;
                }
            };

            process_face(sub.bc_a);
            process_face(sub.bc_b);
        }

        r.mean_displacement = (count_u > 0) ? sum_u / static_cast<double>(count_u) : 0.0;
        return r;
    }
};

} // namespace fall_n::fe2
