// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// xfem::Continuum, the 3D solid element with shifted-Heaviside enrichment for one or more planar
/// cohesive cracks [XFEM_Original_Moes1999], [XFEM_Moes2000], [FriesBelytschko2010_XFEMreview],
/// [Wells2001_StrongDiscontinuityCohesive], with its options, its cut-cell report and the crack
/// plane proposed by the largest principal strain. Experimental with nonlinear kinematics.

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/Error.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/DofMap.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/xfem/cohesive_law.hh>
#include <fall_n/xfem/surface.hh>
#include <fall_n/xfem/Formulation.hh>
#include <fall_n/xfem/EnrichedDisplacement.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>

#include <fall_n/kin.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/Material.hh>
#include <fall_n/elem/HostedPoint.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/detail/take_history.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/util/log.hh>

#include <Eigen/Dense>
#include <petsc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include <span>

namespace fall_n::xfem {

/// How the cohesive tangent of xfem::Continuum treats the dependence of the crack normal and
/// area on u (ContinuumOptions::surface_tangent).
enum class SurfaceTangent {
    /// Normal and area frozen at their values at u. Complete for small strain.
    frozen,
    /// Frozen part plus the Nanson derivatives of the normal and the area, for the total and
    /// updated Lagrangian formulations with a current_spatial traction. The rotation of the
    /// corotated normal is not differentiated.
    nanson,
    /// Central differences of the cohesive force in every element DOF (see
    /// ContinuumOptions::h_rel and ContinuumOptions::min_h), one-sided where one side fails, and
    /// the frozen tangent where both sides fail.
    fd
};

/// Lumped mass of the enriched DOFs of a cut cell (xfem::Continuum::lumped_mass). The n nodes that
/// a plane enriches in the cell take the same mass in both forms, (1/n) ∫ ρ φ² dV with φ a
/// velocity whose kinetic energy it keeps [Menouillard2006_ExplicitXFEM, Eq. (25)].
enum class EnrichedMass {
    /// φ = H, the step enrichment of values ±1, which gives the mass of the cell over n. The
    /// default. The stable step of an explicit analysis stays of the order of that of the cell
    /// without a crack, wherever the plane cuts.
    nodal_share,
    /// φ = Σ_I N_I (H(x) − H(x_I)), the velocity of the shifted functions of the element with a
    /// unit value at every enriched node. It adds less mass to a part that the crack separates,
    /// and gives a shorter stable step.
    kinetic_energy
};

/// Tolerances, tangent choices and lumped mass of xfem::Continuum.
struct ContinuumOptions {
    /// Half-width of the band |φ| ≤ cut_atol taken as the plane [L], an absolute tolerance on φ.
    /// The cut test, the Heaviside values and the side of each Gauss point use it.
    double cut_atol{1.0e-12};
    /// Smallest area of a surface triangle that receives quadrature points [L²]. cut_report calls
    /// a cut cell degenerate when its crack area does not exceed it.
    double min_area{1.0e-14};
    /// Cohesive surface tangent of K_T (default frozen).
    SurfaceTangent surface_tangent{SurfaceTangent::frozen};
    /// Measure in which the cohesive law evaluates the traction (default current_spatial).
    TractionMeasure traction{TractionMeasure::current_spatial};
    /// Relative step of the fd surface tangent [-]. The step of DOF j is
    /// h = max(min_h, h_rel · max(|u_j|, s, 10⁻¹²)) with s = |u_e|/√n, the root mean square of
    /// the n element DOFs, so the step follows the scale of the displacements and not the unit
    /// of length.
    double h_rel{1.0e-6};
    /// Absolute floor of the step of the fd surface tangent [L]; keep it well below the
    /// separation δ₀ = f_t/K_n of the cohesive law, so that a step does not cross its peak.
    double min_h{1.0e-9};
    /// Step on the crack normal for ∂t/∂n in the nanson tangent [-], floored at 10⁻¹².
    double h_normal{1.0e-7};
    /// Lumped mass of the enriched DOFs (default nodal_share).
    EnrichedMass enriched_mass{EnrichedMass::nodal_share};
};

/// Text labels of SurfaceTangent, as written to output files.
[[nodiscard]] constexpr std::array<util::Label<SurfaceTangent>, 3> labels(SurfaceTangent) noexcept
{
    using enum SurfaceTangent;
    return {{{frozen, "frozen_surface_frame"},
             {nanson, "nanson_geometric_surface_frame"},
             {fd, "finite_difference_surface_frame"}}};
}
static_assert(util::is_complete(labels(SurfaceTangent{})));

/// Text label of `mode`.
[[nodiscard]] constexpr std::string_view to_string(SurfaceTangent mode) noexcept
{
    return util::to_string(mode);
}

/// Crack plane proposed by the largest principal strain over the Gauss points of an element.
struct CrackCandidate {
    /// False when no Gauss point gave a finite principal strain.
    bool valid{false};
    /// Largest principal value of the strain of the formulation at the chosen point [-].
    double principal_strain{0.0};
    /// Reference position of the chosen Gauss point [L], a point of the proposed plane.
    Eigen::Vector3d point{Eigen::Vector3d::Zero()};
    /// Unit principal direction of that strain [-], the normal of the proposed plane.
    Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
};

/// Report on the cut-cell integration of one plane in one element: side volumes and crack area.
struct CutCellReport {
    /// Identifier of the plane, CrackPlane::id [-].
    int plane{0};
    /// Activation order of the plane, CrackPlane::sequence [-].
    int sequence{0};
    /// "cut", "uncut", "degenerated" (cut with area ≤ min_area), "inactive", "missing_plane" or
    /// "unknown" (default).
    std::string_view status{"unknown"};
    /// Uncorrected Gauss volume of the cell, Σ_g w_g det J_g [L³].
    double volume{0.0};
    /// Volumes of the two sides of the plane in the cell [L³].
    struct SideVolume {
        double positive{0.0}; ///< volume of the side φ > 0 [L³]
        double negative{0.0}; ///< volume of the side φ < 0 [L³]
    };
    /// Gauss points of the cell by side of the plane [-].
    struct SideCount {
        int positive{0}; ///< points with φ > cut_atol [-]
        int negative{0}; ///< points with φ < −cut_atol [-]
        int band{0};     ///< points with |φ| ≤ cut_atol [-]
    };
    /// Volumes of the two sides with the corrected Gauss weights [L³]. A Gauss point in the
    /// band of the plane counts half to each side.
    SideVolume gauss_volume{};
    /// Volumes of the two sides by midpoint sampling of the reference cell, 16³ points [L³]. A
    /// midpoint in the band of the plane counts half to each side.
    SideVolume reference_volume{};
    /// |gauss_volume.positive − reference_volume.positive| / volume [-].
    double error{0.0};
    /// Crack surface area inside the cell, the sum of the surface quadrature weights [L²].
    double area{0.0};
    /// Gauss points of the cell by side.
    SideCount gauss_points{};
};

/// Solid element with shifted-Heaviside enrichment for planar cohesive cracks.
///
/// It has the element protocol of elem::Continuum and can stand in its place in a model. Each
/// plane p of the element has its own enriched vector a_{pI} at every node of the cell when the
/// plane cuts the cell, so a node carries q_I = [u_x, u_y, u_z, a1_x, a1_y, a1_z, a2_x, …]. The
/// bulk field is
///     u_h = Σ_I N_I u_I + Σ_p Σ_I N_I (H_p(x) − H_p(x_I)) a_{pI},
/// with H_p the signed Heaviside function of plane p, so that the standard DOFs keep their nodal
/// values [FriesBelytschko2010_XFEMreview]. The crack surface of plane p sees the jump
///     ⟦u⟧_p = 2 Σ_I N_I a_{pI}
/// and carries a cohesive traction t(⟦u⟧_p, κ) with its own history per surface point
/// [Wells2001_StrongDiscontinuityCohesive], [HillerborgModeerPetersson1976_FictitiousCrack]. The
/// element integrates
///     f   = Σ_g s_g w_g det J_g c_g Bᵀ σ̂_g + Σ_p Σ_q (A_q γ_q) G_qᵀ t_q,
///     K_T = Σ_g s_g w_g det J_g c_g (Bᵀ D̂_g B + K_σ,g) + K_c,
/// where σ̂ and D̂ are the stress and tangent of the material point in the frame of assembly of
/// the formulation, s_g scales the Gauss weights of a cut cell so that each side gets its
/// sampled volume, c_g = det F for the updated Lagrangian formulation and 1 otherwise, A_q is
/// the weight of surface point q, γ_q the area ratio of its traction frame, G_q maps the
/// enriched DOFs to ⟦u⟧, K_σ is the initial-stress stiffness of the total and updated
/// Lagrangian formulations (detail::initial_stress_stiffness) and K_c is the cohesive tangent of
/// SurfaceTangent.
/// The crack surface of a plane is the polygon where it cuts the cell edges, split into
/// triangles from its centroid with three quadrature points of weight A/3 each. The cohesive
/// states advance only in commit.
///
/// Experimental with nonlinear kinematics. The frozen cohesive tangent omits the variation of the
/// crack frame.
///
/// The element keeps its bulk points in one set, PointsType. The residual evaluates each point
/// once and the point keeps that trial, the tangent takes the tangent of each point from its
/// trial, and a commit at the displacement of the last evaluation accepts the trials without
/// evaluating a law. The points store no strain: it is the kinematics of the element.
///
/// \tparam Space            continuum constitutive space of the bulk points, with
///                          Space::dim = 3 (checked by the constructor at run time)
/// \tparam KinematicPolicy  model of xfem::Formulation (default kin::SmallStrain)
/// \tparam PointsType       set that keeps the bulk points, a mat::MaterialPoints of Space
///                          (default mat::Block<Space>, which erases the law)
template <typename Space,
          typename KinematicPolicy = kin::SmallStrain,
          mat::MaterialPoints<Space> PointsType = mat::Block<Space>>
    requires Formulation<KinematicPolicy>
class Continuum {
public:
    /// Constitutive space of the bulk points, Space.
    using space_type = Space;
    /// Kinematic formulation of the element, KinematicPolicy.
    using kinematics_type = KinematicPolicy;
    /// Material handle of the space, which makes the default set of bulk points.
    using material_type = Material<Space>;
    /// Set that keeps the bulk points of the element.
    using points_type = PointsType;
    /// View of one bulk point for a reader: the point and its strain at a displacement.
    using point_type = elem::HostedPoint<PointsType>;
    /// Strain type of the constitutive space.
    using strain_type = typename Space::strain_type;

    /// Restorable state of the element: bulk points, cohesive states and planes.
    struct Checkpoint {
        /// Bulk material points in rule order, with their state.
        PointsType points;
        /// Cohesive states per plane, one per surface point in quadrature order.
        std::vector<std::vector<CohesiveCrackVariables>> cohesive{};
        /// Plane descriptors, by which restore matches the cohesive states.
        std::vector<CrackPlane> planes{};
    };

    /// Spatial dimension, 3.
    static constexpr std::size_t dim = 3;
    /// Standard displacement DOFs per node, 3. The enriched DOFs follow them.
    static constexpr std::size_t ndof = dim;

private:
    /// Column of the element vectors: one component of a node, standard or enriched for a plane.
    struct DofSlot {
        /// Local index of the node in the cell [-].
        std::size_t node{0};
        /// Displacement component, 0 to 2 [-].
        std::size_t component{0};
        /// True for an enriched DOF a_{pI}, false for a standard DOF u_I.
        bool enriched{false};
        /// Position p of the plane of an enriched DOF; no_plane_ for a standard DOF.
        std::size_t plane{std::numeric_limits<std::size_t>::max()};
        /// H_p(x_I) of the node for an enriched DOF, 0 for a standard DOF [-].
        double node_heaviside{0.0};
    };

    /// Quadrature point of a crack surface.
    struct SurfacePoint {
        /// Natural coordinates (ξ, η, ζ) of the point in the cell [-].
        std::array<double, 3> xi{};
        /// Quadrature weight, a third of the area of its triangle [L²].
        double weight_area{0.0};
    };

    /// Quadrature of the crack surface of one plane in the cell, with the points that the
    /// inverse map could not place.
    struct SurfaceQuadrature {
        /// Points placed in the cell, in quadrature order.
        std::vector<SurfacePoint> points{};
        /// Points left out because natural_coordinates_ found no natural coordinates [-].
        std::size_t dropped{0};
        /// Sum of the weights of the points left out [L²].
        double dropped_area{0.0};
    };

    /// Plane position of a standard DOF slot.
    static constexpr std::size_t no_plane_ = std::numeric_limits<std::size_t>::max();

    /// Cell of the element: nodes, DOFs, shape functions and quadrature rule. Not owned.
    mesh::Cell<dim>* geometry_{nullptr};
    /// Level sets of the planes, in the order of crack_planes_.
    std::vector<PlaneLevelSet> cracks_{};
    /// Plane descriptors of the element.
    std::vector<CrackPlane> crack_planes_{};
    /// Parameters of the cohesive law, shared by every plane.
    CohesiveParameters cohesive_{};
    /// Tolerances and tangent choices of the element.
    ContinuumOptions options_{};
    /// Bulk material points, one per Gauss point in rule order, with their state.
    PointsType points_;
    /// Element DOFs of the last evaluation of every bulk point, the key of their trials.
    Eigen::VectorXd trial_u_{};
    /// Whether trial_u_ is the displacement of the trial that every bulk point holds.
    bool has_trial_u_{false};
    /// Enrichment mask per plane and node: 1 for every node when the active plane cuts the cell.
    std::vector<std::vector<std::uint8_t>> enrichment_mask_{};
    /// Committed cohesive state per plane and surface point, created at first use.
    std::vector<std::vector<CohesiveCrackVariables>> cohesive_states_{};

    /// Column descriptors node by node: the 3 standard slots, then 3 per enriching plane. The
    /// constructor fills them; they do not depend on the numbering of the DOFs.
    std::vector<DofSlot> dof_slots_{};
    /// Local PETSc indices of the columns, in slot order; empty before index_dofs().
    std::vector<PetscInt> dof_indices_{};
    /// Weight scales of every Gauss point per plane, filled on first use.
    mutable std::vector<std::vector<double>> plane_scales_cache_{};
    /// Sampled volumes of the two sides of each plane (sampled_volume_), filled on first use.
    mutable std::vector<std::optional<CutCellReport::SideVolume>> side_volumes_cache_{};
    /// Weight scales s_g of the Gauss points, the product over the planes.
    mutable std::vector<double> bulk_scales_cache_{};
    /// True when bulk_scales_cache_ is filled.
    mutable bool bulk_scales_cached_{false};
    /// Mass density ρ [F·T²/L⁴] for dynamics. Zero means that the element has no mass, as in
    /// elem::Continuum.
    double density_{0.0};
    /// Form of the matrix of add_mass.
    elem::Lumping lumping_{elem::Lumping::consistent};
    /// Per plane, 1 once the crack-surface points that the inverse map left out have been
    /// logged; filled on first use.
    mutable std::vector<std::uint8_t> dropped_logged_{};

    /// True when the active plane at position `plane` cuts the cell.
    ///
    /// The test of xfem::is_cut with the band cut_atol. It is false for an inactive plane and
    /// for a position past the last plane.
    [[nodiscard]] bool is_cut_(std::size_t plane) const
    {
        if (plane >= cracks_.size()) {
            return false;
        }
        if (plane < crack_planes_.size() && !crack_planes_[plane].active) {
            return false;
        }
        return detail::cuts_cell(
            num_nodes(), [this](std::size_t i) { return node_position_(i); }, cracks_[plane],
            options_.cut_atol);
    }

    /// Descriptors of plain level sets: id = sequence = position + 1, unspecified source, active
    /// from step 0.
    [[nodiscard]] static std::vector<CrackPlane>
    make_planes_(const std::vector<PlaneLevelSet>& cracks)
    {
        std::vector<CrackPlane> planes;
        planes.reserve(cracks.size());
        for (std::size_t i = 0; i < cracks.size(); ++i) {
            planes.emplace_back(cracks[i], static_cast<int>(i + 1), static_cast<int>(i + 1),
                                PlaneSource::unspecified, 0, 0.0, true);
        }
        return planes;
    }

    /// Reference position of local node i [L].
    [[nodiscard]] Eigen::Vector3d node_position_(std::size_t i) const
    {
        const auto& p = geometry_->node_point(i);
        return {p.coord(0), p.coord(1), p.coord(2)};
    }

    /// The cell of the element, checked.
    ///
    /// \throws fall_n::Error of kind usage when geometry is null or not a hexahedron, and of kind
    ///         unsupported when Space::dim ≠ 3
    [[nodiscard]] static mesh::Cell<dim>* require_cell_(mesh::Cell<dim>* geometry)
    {
        if (geometry == nullptr) {
            throw Error{ErrorKind::usage, "fall_n::xfem::Continuum: requires a geometry."};
        }
        if constexpr (Space::dim != dim) {
            throw Error{ErrorKind::unsupported,
                        "fall_n::xfem::Continuum: currently supports 3D materials."};
        }
        if (geometry->num_faces() != 6) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::xfem::Continuum: the crack is sampled in the natural "
                                    "cube of a hexahedron, and cell {} has {} nodes and {} faces.",
                                    geometry->id(), geometry->num_nodes(), geometry->num_faces())};
        }
        return geometry;
    }

    /// The plane descriptors of the element, checked.
    ///
    /// \throws fall_n::Error of kind usage when there is no plane
    [[nodiscard]] static std::vector<CrackPlane> require_planes_(std::vector<CrackPlane> planes)
    {
        if (planes.empty()) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::Continuum: requires at least one crack plane."};
        }
        return planes;
    }

    /// Number of integration points that the cell has placed.
    ///
    /// \throws fall_n::Error of kind usage when the cell has not placed its integration points
    [[nodiscard]] static std::size_t placed_points_(const mesh::Cell<dim>* geometry)
    {
        const std::size_t n = geometry->num_points();
        if (geometry->integration_points().size() < n) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::xfem::Continuum: the cell has {} integration points for {} "
                            "material points; place them first with Domain::build() or "
                            "Domain::setup_integration_points()",
                            geometry->integration_points().size(), n)};
        }
        return n;
    }

    /// Records u_e as the displacement of the trial of every bulk point.
    void keep_trial_(const Eigen::VectorXd& u_e)
    {
        if (mat::detail::points_have_memory(points_)) {
            trial_u_ = u_e;
            has_trial_u_ = true;
        }
    }

    /// Whether u_e has the bits of the displacement of the trials.
    [[nodiscard]] bool is_trial_(const Eigen::VectorXd& u_e) const noexcept
    {
        return has_trial_u_ && u_e.size() == trial_u_.size() &&
               std::memcmp(u_e.data(), trial_u_.data(),
                           static_cast<std::size_t>(u_e.size()) * sizeof(double)) == 0;
    }

    /// \throws fall_n::DomainError when the law of a bulk point has no solution
    static void require_solution_(mat::LawStatus status)
    {
        if (status == mat::LawStatus::no_solution) {
            throw DomainError{"fall_n::xfem::Continuum: the law of a material point has no "
                              "solution at the strain of this iteration"};
        }
    }

    /// Element DOFs read from u_local.
    ///
    /// \throws fall_n::Error of kind usage when u_local is null
    [[nodiscard]] Eigen::VectorXd reader_displacement_(petsc::DofField u_local) const
    {
        if (u_local == nullptr) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::Continuum::material_points: the strain of a material "
                        "point needs the displacement vector"};
        }
        return gather(u_local);
    }

    /// Enriches every node of the cell for each active plane that cuts it.
    void initialize_mask_()
    {
        enrichment_mask_.assign(cracks_.size(), std::vector<std::uint8_t>(num_nodes(), 0));
        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            if (!is_cut_(plane)) {
                continue;
            }
            for (auto& flag : enrichment_mask_[plane]) {
                flag = 1;
            }
        }
    }

    /// True when some plane enriches some node.
    [[nodiscard]] bool has_enrichment_() const noexcept
    {
        return std::ranges::any_of(enrichment_mask_, [](const auto& plane_mask) {
            return std::ranges::any_of(plane_mask, [](std::uint8_t flag) { return flag != 0; });
        });
    }

    /// True when some plane enriches local node `node`.
    [[nodiscard]] bool is_enriched_(std::size_t node) const noexcept
    {
        return std::ranges::any_of(enrichment_mask_, [node](const auto& plane_mask) {
            return node < plane_mask.size() && plane_mask[node] != 0;
        });
    }

    /// True when the plane at position `plane` enriches local node `node`.
    [[nodiscard]] bool is_enriched_(std::size_t plane, std::size_t node) const noexcept
    {
        return plane < enrichment_mask_.size() && node < enrichment_mask_[plane].size() &&
               enrichment_mask_[plane][node] != 0;
    }

    /// Column descriptors node by node, from the enrichment mask.
    ///
    /// Each node gives its 3 displacement slots, then, for each plane p that enriches it, the
    /// slots of the DOFs 3(1 + p) to 3(1 + p) + 2 with the nodal value H_p(x_I).
    [[nodiscard]] std::vector<DofSlot> make_dof_slots_() const
    {
        std::vector<DofSlot> slots;
        slots.reserve(num_nodes() * (1 + cracks_.size()) * dim);
        for (std::size_t node = 0; node < num_nodes(); ++node) {
            for (std::size_t c = 0; c < dim; ++c) {
                slots.push_back({node, c, false, no_plane_, 0.0});
            }
            if (!is_enriched_(node)) {
                continue;
            }
            for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
                if (!is_enriched_(plane, node)) {
                    continue;
                }
                const double h_node = heaviside(
                    cracks_[plane].signed_distance(node_position_(node)), options_.cut_atol);
                for (std::size_t c = 0; c < dim; ++c) {
                    slots.push_back({node, c, true, plane, h_node});
                }
            }
        }
        return slots;
    }

    /// Number of columns of the element vectors, one per slot [-].
    [[nodiscard]] Eigen::Index num_slots_() const noexcept
    {
        return static_cast<Eigen::Index>(dof_slots_.size());
    }

    /// Gradients ∂N/∂X of the shape functions at one point, one row per node [1/L].
    using gradient_type = typename mesh::Cell<dim>::gradient_type;

    /// Material gradients ∂N/∂X at ξ, one row per node [1/L].
    [[nodiscard]] gradient_type physical_gradients_(const std::array<double, 3>& xi) const
    {
        return kin::material_gradients<dim>(geometry_, num_nodes(), xi);
    }

    /// Kinematic state of the enriched field at ξ for the element DOFs u_e, under KinematicPolicy.
    [[nodiscard]] kin::Evaluation<dim> kinematics_(const std::array<double, 3>& xi,
                                                   const Eigen::VectorXd& u_e) const
    {
        return kinematics_(physical_gradients_(xi), mapped_point_(xi), u_e);
    }

    /// Kinematic state of the enriched field at Gauss point gp for the element DOFs u_e.
    [[nodiscard]] kin::Evaluation<dim> point_kinematics_(std::size_t gp,
                                                         const Eigen::VectorXd& u_e) const
    {
        gradient_type grad;
        (void)geometry_->gradients(gp, grad);
        return kinematics_(grad, gauss_position_(gp), u_e);
    }

    /// Kinematic state of the enriched field for the element DOFs u_e at the point of reference
    /// position x with the material gradients grad, under KinematicPolicy.
    [[nodiscard]] kin::Evaluation<dim> kinematics_(const gradient_type& grad,
                                                   const Eigen::Vector3d& x,
                                                   const Eigen::VectorXd& u_e) const
    {
        auto slot_at = [&](std::size_t local_col) {
            const auto& slot = dof_slots_[local_col];
            double scale = 1.0;
            if (slot.enriched && slot.plane < cracks_.size()) {
                const double h_x =
                    heaviside(cracks_[slot.plane].signed_distance(x), options_.cut_atol);
                scale = h_x - slot.node_heaviside;
            }
            return xfem::DofSlot{.node = slot.node, .component = slot.component, .scale = scale};
        };
        return detail::kinematics<KinematicPolicy, dim>(grad, dof_slots_.size(), slot_at, u_e);
    }

    /// ∂F/∂u_j at ξ, the derivative of F along column j: scale_j e_k ⊗ ∂N_I/∂X [1/L].
    ///
    /// Zero when j is not a column of the element.
    [[nodiscard]] Eigen::Matrix3d dF_du_(const std::array<double, 3>& xi,
                                         std::size_t local_col) const
    {
        Eigen::Matrix3d dF = Eigen::Matrix3d::Zero();
        if (local_col >= dof_slots_.size()) {
            return dF;
        }

        const auto grad = physical_gradients_(xi);
        const auto x = mapped_point_(xi);
        const auto& slot = dof_slots_[local_col];
        double scale = 1.0;
        if (slot.enriched && slot.plane < cracks_.size()) {
            const double h_x = heaviside(cracks_[slot.plane].signed_distance(x), options_.cut_atol);
            scale = h_x - slot.node_heaviside;
        }
        for (std::size_t j = 0; j < dim; ++j) {
            dF(static_cast<Eigen::Index>(slot.component), static_cast<Eigen::Index>(j)) =
                scale * grad(static_cast<Eigen::Index>(slot.node), static_cast<Eigen::Index>(j));
        }
        return dF;
    }

    /// Reference position x(ξ) of natural coordinates ξ [L].
    [[nodiscard]] Eigen::Vector3d mapped_point_(const std::array<double, 3>& xi) const
    {
        const auto p = geometry_->position(std::span<const double>{xi.data(), xi.size()});
        return {p[0], p[1], p[2]};
    }

    /// Reference position x(ξ_g) of Gauss point gp [L].
    [[nodiscard]] Eigen::Vector3d gauss_position_(std::size_t gp) const
    {
        const auto p = geometry_->position(geometry_->xi(gp));
        return {p[0], p[1], p[2]};
    }

    /// Size h of the cell, the diagonal of the box of its node positions [L].
    [[nodiscard]] double cell_size_() const
    {
        Eigen::Vector3d lower = node_position_(0);
        Eigen::Vector3d upper = lower;
        for (std::size_t i = 1; i < num_nodes(); ++i) {
            const Eigen::Vector3d x = node_position_(i);
            lower = lower.cwiseMin(x);
            upper = upper.cwiseMax(x);
        }
        return (upper - lower).norm();
    }

    /// Natural coordinates ξ of a reference position, by Newton iteration from ξ = 0.
    ///
    /// At most 12 steps, each clamping ξ to [−1.25, 1.25]³. With h the cell size (cell_size_),
    /// the iteration stops when |x(ξ) − target| < 10⁻¹¹ h, and after the last step it accepts
    /// |x(ξ) − target| < 10⁻⁸ h, so the tolerances follow the cell and not the unit of length
    /// or the distance of the cell from the origin. An h that is not positive and finite counts
    /// as 1. The start ξ = 0 and the clamp suit the natural cube [−1, 1]³ of a hexahedron.
    ///
    /// \param target  reference position [L]
    /// \param size    cell size h [L]
    /// \return ξ, or nullopt when the residual stays above the tolerance, the Jacobian is not
    ///         3 × 3 or a Newton step is not finite
    [[nodiscard]] std::optional<std::array<double, 3>>
    natural_coordinates_(const Eigen::Vector3d& target, double size) const
    {
        const double scale = (size > 0.0 && std::isfinite(size)) ? size : 1.0;
        std::array<double, 3> xi{0.0, 0.0, 0.0};
        for (int iter = 0; iter < 12; ++iter) {
            const auto mapped = geometry_->position(std::span<const double>{xi.data(), xi.size()});
            const Eigen::Vector3d x{mapped[0], mapped[1], mapped[2]};
            const Eigen::Vector3d residual = x - target;
            if (residual.norm() < 1.0e-11 * scale) {
                return xi;
            }
            const auto J = geometry_->jacobian(std::span<const double>{xi.data(), xi.size()});
            if (J.cols() != 3) {
                return std::nullopt;
            }
            const Eigen::Vector3d delta = J.colPivHouseholderQr().solve(residual);
            if (!delta.allFinite()) {
                return std::nullopt;
            }
            for (std::size_t i = 0; i < 3; ++i) {
                xi[i] -= delta[static_cast<Eigen::Index>(i)];
                xi[i] = std::clamp(xi[i], -1.25, 1.25);
            }
        }

        const auto mapped = geometry_->position(std::span<const double>{xi.data(), xi.size()});
        const Eigen::Vector3d x{mapped[0], mapped[1], mapped[2]};
        if ((x - target).norm() < 1.0e-8 * scale) {
            return xi;
        }
        return std::nullopt;
    }

    /// Edges of the cell, as pairs of local nodes, along which the crack polygon is sought.
    ///
    /// For each face, the nodes farther than a quarter of the largest centroid distance from the
    /// face centroid are sorted by angle around it, and consecutive ones pair up into the
    /// perimeter of the face: the edges of a hex8, the corner–midside halves of a hex27. When
    /// the faces give no edge and the cell has 8 nodes, the 12 edges of a hex8 in tensor
    /// numbering are used.
    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> candidate_edges_() const
    {
        std::vector<std::pair<std::size_t, std::size_t>> edges;
        auto add_edge = [&](std::size_t a, std::size_t b) {
            if (a == b || a >= num_nodes() || b >= num_nodes()) {
                return;
            }
            if (a > b) {
                std::swap(a, b);
            }
            const auto e = std::pair{a, b};
            if (std::ranges::find(edges, e) == edges.end()) {
                edges.push_back(e);
            }
        };

        // Geometric perimeter of each face. face_nodes lists the nodes in tensor order, not in
        // perimeter order, and pairing consecutive nodes in that order would give face
        // diagonals instead of edges. So the nodes inside the face are left out, the others are
        // sorted by angle around the face centroid, and consecutive pairs are chords of the
        // true perimeter (edges of a hex8, corner–midside halves of a hex27).
        const std::size_t nf = geometry_->num_faces();
        for (std::size_t f = 0; f < nf; ++f) {
            const auto face_nodes = geometry_->face_nodes(f);
            if (face_nodes.size() < 3) {
                continue;
            }
            Eigen::Vector3d fc = Eigen::Vector3d::Zero();
            for (const auto n : face_nodes) {
                fc += node_position_(n);
            }
            fc /= static_cast<double>(face_nodes.size());

            double rmax = 0.0;
            for (const auto n : face_nodes) {
                rmax = std::max(rmax, (node_position_(n) - fc).norm());
            }
            if (rmax <= options_.cut_atol) {
                continue;
            }

            Eigen::Vector3d t1 = Eigen::Vector3d::Zero();
            Eigen::Vector3d fn = Eigen::Vector3d::Zero();
            for (const auto n : face_nodes) {
                const Eigen::Vector3d r = node_position_(n) - fc;
                if (t1.norm() <= 1.0e-12 * rmax) {
                    if (r.norm() > 0.25 * rmax) {
                        t1 = r;
                    }
                    continue;
                }
                const Eigen::Vector3d cross = t1.cross(r);
                if (cross.norm() > 1.0e-10 * rmax * rmax) {
                    fn = cross;
                    break;
                }
            }
            if (fn.norm() <= 0.0) {
                continue;
            }
            t1.normalize();
            const Eigen::Vector3d t2 = fn.normalized().cross(t1);

            std::vector<std::pair<double, std::size_t>> ring;
            ring.reserve(face_nodes.size());
            for (const auto n : face_nodes) {
                const Eigen::Vector3d r = node_position_(n) - fc;
                if (r.norm() <= 0.25 * rmax) {
                    continue; // node inside the face, such as its center
                }
                ring.emplace_back(std::atan2(r.dot(t2), r.dot(t1)), n);
            }
            if (ring.size() < 3) {
                continue;
            }
            std::ranges::sort(ring, {}, &std::pair<double, std::size_t>::first);
            for (std::size_t i = 0; i < ring.size(); ++i) {
                add_edge(ring[i].second, ring[(i + 1) % ring.size()].second);
            }
        }

        if (edges.empty() && num_nodes() == 8) {
            static constexpr std::array<std::pair<std::size_t, std::size_t>, 12> hex8_edges{{
                {0, 1},
                {1, 3},
                {3, 2},
                {2, 0},
                {4, 5},
                {5, 7},
                {7, 6},
                {6, 4},
                {0, 4},
                {1, 5},
                {2, 6},
                {3, 7},
            }};
            edges.assign(hex8_edges.begin(), hex8_edges.end());
        }
        return edges;
    }

    /// Quadrature of the crack surface of the plane at position `plane` in the cell.
    ///
    /// The plane cuts each candidate edge with ends on opposite sides at x_a + t(x_b − x_a),
    /// t = φ_a/(φ_a − φ_b), and every node with |φ| ≤ cut_atol joins the polygon. Points closer
    /// than 10⁻⁹ [L] merge. The polygon, sorted by angle around its centroid c in the plane, is
    /// split into the n triangles (c, p_i, p_{i+1}), and each triangle of area A > min_area gets
    /// the three points of barycentric coordinates (2/3, 1/6, 1/6) and their permutations, with
    /// weight A/3 [Wells2001_StrongDiscontinuityCohesive]. A point whose natural coordinates
    /// natural_coordinates_ does not find is left out and counted with its weight.
    ///
    /// \return the quadrature; no point when the position is out of range, the plane enriches
    ///         no node, the cell gives no candidate edge or the polygon has fewer than 3 vertices
    [[nodiscard]] SurfaceQuadrature surface_quadrature_(std::size_t plane) const
    {
        if (plane >= cracks_.size()) {
            return {};
        }
        if (!std::ranges::any_of(enrichment_mask_[plane], [](std::uint8_t f) { return f != 0; })) {
            return {};
        }

        const auto& crack = cracks_[plane];
        const auto edges = candidate_edges_();
        if (edges.empty()) {
            return {};
        }

        std::vector<Eigen::Vector3d> polygon;
        auto add_unique = [&](const Eigen::Vector3d& x) {
            for (const auto& p : polygon) {
                if ((p - x).norm() <= 1.0e-9) {
                    return;
                }
            }
            polygon.push_back(x);
        };

        for (const auto& [a, b] : edges) {
            const Eigen::Vector3d xa = node_position_(a);
            const Eigen::Vector3d xb = node_position_(b);
            const double da = crack.signed_distance(xa);
            const double db = crack.signed_distance(xb);
            const bool a_on = std::abs(da) <= options_.cut_atol;
            const bool b_on = std::abs(db) <= options_.cut_atol;
            if (a_on) {
                add_unique(xa);
            }
            if (b_on) {
                add_unique(xb);
            }
            if ((da < -options_.cut_atol && db > options_.cut_atol) ||
                (da > options_.cut_atol && db < -options_.cut_atol)) {
                const double t = da / (da - db);
                add_unique(xa + t * (xb - xa));
            }
        }

        if (polygon.size() < 3) {
            return {};
        }

        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (const auto& p : polygon) {
            centroid += p;
        }
        centroid /= static_cast<double>(polygon.size());

        Eigen::Vector3d tangent_1;
        if (std::abs(crack.normal.x()) < 0.9) {
            tangent_1 = crack.normal.cross(Eigen::Vector3d::UnitX()).normalized();
        } else {
            tangent_1 = crack.normal.cross(Eigen::Vector3d::UnitY()).normalized();
        }
        const Eigen::Vector3d tangent_2 = crack.normal.cross(tangent_1).normalized();

        std::ranges::sort(polygon, [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
            const Eigen::Vector3d ra = a - centroid;
            const Eigen::Vector3d rb = b - centroid;
            const double aa = std::atan2(ra.dot(tangent_2), ra.dot(tangent_1));
            const double ab = std::atan2(rb.dot(tangent_2), rb.dot(tangent_1));
            return aa < ab;
        });

        SurfaceQuadrature surface;
        surface.points.reserve(3 * polygon.size());
        const double size = cell_size_();
        static constexpr std::array<std::array<double, 3>, 3> bary{{
            {2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0},
            {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0},
            {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0},
        }};
        // Full fan from the centroid: the n triangles (c, p_i, p_{i+1 mod n}) cover the whole
        // polygon.
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const Eigen::Vector3d p0 = centroid;
            const Eigen::Vector3d p1 = polygon[i];
            const Eigen::Vector3d p2 = polygon[(i + 1) % polygon.size()];
            const double area = 0.5 * (p1 - p0).cross(p2 - p0).norm();
            if (area <= options_.min_area) {
                continue;
            }
            for (const auto& b : bary) {
                const Eigen::Vector3d xq = b[0] * p0 + b[1] * p1 + b[2] * p2;
                if (auto xi = natural_coordinates_(xq, size)) {
                    surface.points.push_back({*xi, area / 3.0});
                } else {
                    ++surface.dropped;
                    surface.dropped_area += area / 3.0;
                }
            }
        }
        return surface;
    }

    /// Quadrature points of the crack surface of the plane at position `plane`, those of
    /// surface_quadrature_.
    ///
    /// When the inverse map left points out, the first call for the plane logs a warning with
    /// their number and weight; dropped_surface_points() counts them.
    [[nodiscard]] std::vector<SurfacePoint> crack_surface_points_(std::size_t plane) const
    {
        auto surface = surface_quadrature_(plane);
        if (surface.dropped > 0) {
            if (dropped_logged_.size() != cracks_.size()) {
                dropped_logged_.assign(cracks_.size(), 0);
            }
            if (dropped_logged_[plane] == 0) {
                dropped_logged_[plane] = 1;
                util::warning("xfem::Continuum",
                              "cell {}, plane {}: {} crack-surface points could not be mapped to "
                              "natural coordinates and carry no cohesive traction, a weight of {} "
                              "[L²] missing from the crack area",
                              geometry_->plex_id(), crack_planes_[plane].id, surface.dropped,
                              surface.dropped_area);
            }
        }
        return std::move(surface.points);
    }

    /// Adds the cohesive force and tangent of every plane with a frozen frame, and advances the
    /// cohesive states on request.
    ///
    /// At surface point q of plane p: ⟦u⟧ = Σ_I c_I a_{pI} with c_I = 2N_I(ξ_q), the traction
    /// frame of select_frame(map_area(N_p, kinematic state at ξ_q)), the weight A_q γ_q and the
    /// response t, ∂t/∂⟦u⟧ of the cohesive law at the stored state. Then
    ///     f_a += A_q γ_q c_a t_{k_a},   K_ab += A_q γ_q c_a c_b (∂t/∂⟦u⟧)_{k_a k_b}
    /// over the enriched slots a, b of plane p. The normal and the area ratio are frozen, so
    /// their dependence on u is not differentiated.
    ///
    /// \param u_e            element DOFs in slot order [L]
    /// \param f_e            force to add to [F], or nullptr
    /// \param K_e            tangent to add to [F/L], or nullptr
    /// \param advance_state  when true, stores the updated cohesive state of every point
    void add_frozen_terms_(const Eigen::VectorXd& u_e,
                           Eigen::VectorXd* f_e,
                           Eigen::MatrixXd* K_e,
                           bool advance_state)
    {
        if (cohesive_states_.size() != cracks_.size()) {
            cohesive_states_.resize(cracks_.size());
        }

        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto surface = crack_surface_points_(plane);
            if (surface.empty()) {
                continue;
            }
            auto& cohesive_state = cohesive_states_[plane];
            if (cohesive_state.size() != surface.size()) {
                cohesive_state.assign(surface.size(), {});
            }

            for (std::size_t qp = 0; qp < surface.size(); ++qp) {
                const auto& sp = surface[qp];
                Eigen::Vector3d jump = Eigen::Vector3d::Zero();

                std::vector<std::pair<std::size_t, double>> enriched_weights;
                enriched_weights.reserve(num_nodes());
                for (std::size_t node = 0; node < num_nodes(); ++node) {
                    if (!is_enriched_(plane, node)) {
                        continue;
                    }
                    const double N =
                        geometry_->shape(node, std::span<const double>{sp.xi.data(), sp.xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }
                    enriched_weights.emplace_back(node, 2.0 * N);
                }

                for (std::size_t local_col = 0; local_col < dof_slots_.size(); ++local_col) {
                    const auto& slot = dof_slots_[local_col];
                    if (!slot.enriched || slot.plane != plane) {
                        continue;
                    }
                    double coeff = 0.0;
                    for (const auto& [node, w] : enriched_weights) {
                        if (node == slot.node) {
                            coeff = w;
                            break;
                        }
                    }
                    if (coeff == 0.0) {
                        continue;
                    }
                    jump[static_cast<Eigen::Index>(slot.component)] +=
                        coeff * u_e[static_cast<Eigen::Index>(local_col)];
                }

                const auto area_map =
                    map_area<KinematicPolicy>(cracks_[plane].normal, kinematics_(sp.xi, u_e));
                const auto traction_measure = select_frame(options_.traction, area_map);
                const double surface_weight = sp.weight_area * traction_measure.area_ratio;

                const auto split = split_jump(traction_measure.normal, jump);
                const auto response =
                    evaluate_cohesive_law(cohesive_, cohesive_state[qp], traction_measure.normal,
                                          split.opening, split.slip);

                if (advance_state) {
                    cohesive_state[qp] = next_cohesive_variables(response);
                }

                if (f_e != nullptr) {
                    for (std::size_t local_col = 0; local_col < dof_slots_.size(); ++local_col) {
                        const auto& slot = dof_slots_[local_col];
                        if (!slot.enriched || slot.plane != plane) {
                            continue;
                        }
                        double coeff = 0.0;
                        for (const auto& [node, w] : enriched_weights) {
                            if (node == slot.node) {
                                coeff = w;
                                break;
                            }
                        }
                        if (coeff == 0.0) {
                            continue;
                        }
                        (*f_e)[static_cast<Eigen::Index>(local_col)] +=
                            surface_weight * coeff *
                            response.traction[static_cast<Eigen::Index>(slot.component)];
                    }
                }

                if (K_e != nullptr) {
                    for (std::size_t a = 0; a < dof_slots_.size(); ++a) {
                        const auto& sa = dof_slots_[a];
                        if (!sa.enriched || sa.plane != plane) {
                            continue;
                        }
                        double ca = 0.0;
                        for (const auto& [node, w] : enriched_weights) {
                            if (node == sa.node) {
                                ca = w;
                                break;
                            }
                        }
                        if (ca == 0.0) {
                            continue;
                        }
                        for (std::size_t b = 0; b < dof_slots_.size(); ++b) {
                            const auto& sb = dof_slots_[b];
                            if (!sb.enriched || sb.plane != plane) {
                                continue;
                            }
                            double cb = 0.0;
                            for (const auto& [node, w] : enriched_weights) {
                                if (node == sb.node) {
                                    cb = w;
                                    break;
                                }
                            }
                            if (cb == 0.0) {
                                continue;
                            }
                            (*K_e)(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) +=
                                surface_weight * ca * cb *
                                response.tangent(static_cast<Eigen::Index>(sa.component),
                                                 static_cast<Eigen::Index>(sb.component));
                        }
                    }
                }
            }
        }
    }

    /// ∂t/∂n at a fixed jump and state, by central differences on the normal [F/L²].
    ///
    /// Each perturbed normal n ± h e_j is normalized again, with h = max(h_normal, 10⁻¹²).
    [[nodiscard]] Eigen::Matrix3d normal_tangent_(const Eigen::Vector3d& normal,
                                                  const Eigen::Vector3d& jump,
                                                  const CohesiveCrackVariables& state) const
    {
        const double h = std::max(options_.h_normal, 1.0e-12);
        Eigen::Matrix3d tangent = Eigen::Matrix3d::Zero();
        for (Eigen::Index column = 0; column < 3; ++column) {
            Eigen::Vector3d direction = Eigen::Vector3d::Zero();
            direction[column] = 1.0;

            const Eigen::Vector3d n_plus = unit_normal(normal + h * direction);
            const Eigen::Vector3d n_minus = unit_normal(normal - h * direction);

            const auto split_plus = split_jump(n_plus, jump);
            const auto response_plus = evaluate_cohesive_law(cohesive_, state, n_plus,
                                                             split_plus.opening, split_plus.slip);

            const auto split_minus = split_jump(n_minus, jump);
            const auto response_minus = evaluate_cohesive_law(
                cohesive_, state, n_minus, split_minus.opening, split_minus.slip);

            tangent.col(column) = (response_plus.traction - response_minus.traction) / (2.0 * h);
        }
        return tangent;
    }

    /// Cohesive force alone at u_e [F], without advancing the states.
    [[nodiscard]] Eigen::VectorXd cohesive_force_(const Eigen::VectorXd& u_e)
    {
        Eigen::VectorXd f_e = Eigen::VectorXd::Zero(num_slots_());
        add_frozen_terms_(u_e, &f_e, nullptr, false);
        return f_e;
    }

    /// Cohesive tangent alone at u_e with a frozen frame [F/L].
    [[nodiscard]] Eigen::MatrixXd frozen_tangent_(const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(num_slots_(), num_slots_());
        add_frozen_terms_(u_e, nullptr, &K_e, false);
        return K_e;
    }

    /// Cohesive tangent with the frozen frame plus the derivative of the surface measure [F/L].
    ///
    /// For every column b, with dn_b and dγ_b the derivatives of the normal and area ratio
    /// along ∂F/∂u_b (nanson_derivative) and ∂t/∂n from normal_tangent_,
    ///     K_ab += A_q c_a (dγ_b t_{k_a} + γ_q (∂t/∂n dn_b)_{k_a}).
    /// It adds nothing for a traction frame on the reference surface or for a formulation
    /// without a surface derivative (small strain, corotational) [BonetWood2008].
    [[nodiscard]] Eigen::MatrixXd nanson_tangent_(const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = frozen_tangent_(u_e);
        if (cohesive_states_.size() != cracks_.size()) {
            cohesive_states_.resize(cracks_.size());
        }

        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto surface = crack_surface_points_(plane);
            if (surface.empty()) {
                continue;
            }
            auto& cohesive_state = cohesive_states_[plane];
            if (cohesive_state.size() != surface.size()) {
                cohesive_state.assign(surface.size(), {});
            }

            for (std::size_t qp = 0; qp < surface.size(); ++qp) {
                const auto& sp = surface[qp];
                Eigen::Vector3d jump = Eigen::Vector3d::Zero();

                std::vector<std::pair<std::size_t, double>> enriched_weights;
                enriched_weights.reserve(num_nodes());
                for (std::size_t node = 0; node < num_nodes(); ++node) {
                    if (!is_enriched_(plane, node)) {
                        continue;
                    }
                    const double N =
                        geometry_->shape(node, std::span<const double>{sp.xi.data(), sp.xi.size()});
                    if (std::abs(N) > 1.0e-14) {
                        enriched_weights.emplace_back(node, 2.0 * N);
                    }
                }

                for (std::size_t local_col = 0; local_col < dof_slots_.size(); ++local_col) {
                    const auto& slot = dof_slots_[local_col];
                    if (!slot.enriched || slot.plane != plane) {
                        continue;
                    }
                    double coeff = 0.0;
                    for (const auto& [node, w] : enriched_weights) {
                        if (node == slot.node) {
                            coeff = w;
                            break;
                        }
                    }
                    if (coeff != 0.0) {
                        jump[static_cast<Eigen::Index>(slot.component)] +=
                            coeff * u_e[static_cast<Eigen::Index>(local_col)];
                    }
                }

                const auto gp = kinematics_(sp.xi, u_e);
                const auto area_map = map_area<KinematicPolicy>(cracks_[plane].normal, gp);
                const auto traction_measure = select_frame(options_.traction, area_map);
                const auto split = split_jump(traction_measure.normal, jump);
                const auto response =
                    evaluate_cohesive_law(cohesive_, cohesive_state[qp], traction_measure.normal,
                                          split.opening, split.slip);
                const Eigen::Matrix3d dt_dn =
                    normal_tangent_(traction_measure.normal, jump, cohesive_state[qp]);

                for (std::size_t b = 0; b < dof_slots_.size(); ++b) {
                    if (traction_measure.is_reference) {
                        continue;
                    }
                    const auto differential = area_derivative<KinematicPolicy>(
                        cracks_[plane].normal, gp, dF_du_(sp.xi, b));
                    if (!differential.has_derivative) {
                        continue;
                    }
                    const Eigen::Vector3d dtraction = dt_dn * differential.d_normal;

                    for (std::size_t a = 0; a < dof_slots_.size(); ++a) {
                        const auto& sa = dof_slots_[a];
                        if (!sa.enriched || sa.plane != plane) {
                            continue;
                        }
                        double ca = 0.0;
                        for (const auto& [node, w] : enriched_weights) {
                            if (node == sa.node) {
                                ca = w;
                                break;
                            }
                        }
                        if (ca == 0.0) {
                            continue;
                        }
                        const auto row = static_cast<Eigen::Index>(a);
                        const auto col = static_cast<Eigen::Index>(b);
                        const auto component = static_cast<Eigen::Index>(sa.component);
                        K_e(row, col) += sp.weight_area * ca *
                                         (differential.d_area_ratio * response.traction[component] +
                                          traction_measure.area_ratio * dtraction[component]);
                    }
                }
            }
        }
        return K_e;
    }

    /// Cohesive tangent by finite differences of the cohesive force over every element DOF [F/L].
    ///
    /// The step of DOF j is the one of ContinuumOptions::h_rel. A force exists when it is
    /// finite and its evaluation does not throw DomainError (a trial state outside the domain of
    /// the cohesive surface map, such as det F <= 0). A column takes the central difference when
    /// both perturbed forces exist, a one-sided difference when one exists, and keeps the
    /// frozen-frame column when none does. When the force at u_e itself does not exist, the
    /// result is the frozen-frame tangent.
    ///
    /// \throws fall_n::Error of any kind but domain that the force evaluation throws; such an
    ///         error is not a trial state outside a domain, so the tangent does not hide it
    [[nodiscard]] Eigen::MatrixXd fd_tangent_(const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = frozen_tangent_(u_e);
        Eigen::VectorXd f0;
        try {
            f0 = cohesive_force_(u_e);
        } catch (const DomainError&) {
            return K_e;
        }
        if (!f0.allFinite()) {
            return K_e;
        }

        const double vector_scale =
            u_e.norm() / std::sqrt(static_cast<double>(std::max<Eigen::Index>(u_e.size(), 1)));
        const double rel_step = std::max(options_.h_rel, 0.0);
        const double abs_step = std::max(options_.min_h, 0.0);

        auto force_or_empty = [&](const Eigen::VectorXd& trial) {
            try {
                Eigen::VectorXd f = cohesive_force_(trial);
                if (f.allFinite()) {
                    return f;
                }
            } catch (const DomainError&) {
            }
            return Eigen::VectorXd{};
        };

        for (Eigen::Index column = 0; column < u_e.size(); ++column) {
            const double h = std::max(
                abs_step, rel_step * std::max({std::abs(u_e[column]), vector_scale, 1.0e-12}));
            if (!(h > 0.0)) {
                continue;
            }

            Eigen::VectorXd plus = u_e;
            Eigen::VectorXd minus = u_e;
            plus[column] += h;
            minus[column] -= h;
            const Eigen::VectorXd f_plus = force_or_empty(plus);
            const Eigen::VectorXd f_minus = force_or_empty(minus);

            if (f_plus.size() == f0.size() && f_minus.size() == f0.size()) {
                K_e.col(column) = (f_plus - f_minus) / (2.0 * h);
            } else if (f_plus.size() == f0.size()) {
                K_e.col(column) = (f_plus - f0) / h;
            } else if (f_minus.size() == f0.size()) {
                K_e.col(column) = (f0 - f_minus) / h;
            }
        }
        return K_e;
    }

    /// Adds the cohesive force and the tangent of options_.surface_tangent, and advances the
    /// states on request.
    ///
    /// With the nanson or fd tangent, the force and the state update come from the frozen-frame
    /// pass and the tangent from the selected one.
    void add_cohesive_terms_(const Eigen::VectorXd& u_e,
                             Eigen::VectorXd* f_e,
                             Eigen::MatrixXd* K_e,
                             bool advance_state)
    {
        if (K_e != nullptr && options_.surface_tangent == SurfaceTangent::nanson) {
            add_frozen_terms_(u_e, f_e, nullptr, advance_state);
            *K_e += nanson_tangent_(u_e);
            return;
        }

        if (K_e != nullptr && options_.surface_tangent == SurfaceTangent::fd) {
            add_frozen_terms_(u_e, f_e, nullptr, advance_state);
            *K_e += fd_tangent_(u_e);
            return;
        }

        add_frozen_terms_(u_e, f_e, K_e, advance_state);
    }

    /// Element stiffness at u_e with the bulk tangent bulk_tangent(gp, strain) and the cohesive
    /// planes at their stored states [F/L].
    ///
    /// K = Σ_g s_g w_g det J_g c_g (Bᵀ D̂_g B + K_σ,g) + K_c, with D̂_g the tangent in the frame
    /// of assembly of the formulation. With `initial_stress` and a formulation that has a
    /// geometric stiffness, K_σ,g is detail::initial_stress_stiffness with the stress of the
    /// material point at its strain in the frame of assembly, from the material gradients
    /// (S, total Lagrangian) or the spatial gradients (σ, updated Lagrangian); otherwise it is
    /// zero.
    ///
    /// \tparam BulkTangent  callable (std::size_t gp, const strain_type&) returning the
    ///                      constitutive tangent D of Gauss point gp
    /// \param u_e             element DOFs in slot order [L]
    /// \param bulk_tangent    the bulk tangent
    /// \param initial_stress  whether K_σ enters
    template <typename BulkTangent>
    [[nodiscard]] Eigen::MatrixXd assemble_tangent_(const Eigen::VectorXd& u_e,
                                                    BulkTangent&& bulk_tangent,
                                                    [[maybe_unused]] bool initial_stress)
    {
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(num_slots_(), num_slots_());
        const auto bulk_scales = bulk_scales_();

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(geometry_->xi(gp));
            const auto kin = point_kinematics_(gp, u_e);
            const auto strain = strain_state_(kin.strain);
            const auto C = bulk_tangent(gp, strain);
            const auto C_hat = kin::assembly_tangent_matrix<KinematicPolicy, dim>(C, kin);
            const double volume_factor = KinematicPolicy::is_spatial ? kin.detF : 1.0;
            K_e += bulk_scales[gp] * w * Jdet * volume_factor * (kin.B.transpose() * C_hat * kin.B);
            if constexpr (KinematicPolicy::has_geometric_stiffness) {
                if (initial_stress) {
                    K_e += bulk_scales[gp] * w * Jdet * volume_factor *
                           stress_stiffness_(gp, strain, kin);
                }
            }
        }

        add_cohesive_terms_(u_e, nullptr, &K_e, false);
        return K_e;
    }

    /// Initial-stress stiffness K_σ of Gauss point gp, with the stress of its material point at
    /// `strain` in the frame of assembly [F/L⁴].
    ///
    /// Material gradients ∂N/∂X with S under the total Lagrangian formulation, spatial
    /// gradients ∂N/∂x = ∂N/∂X F⁻¹ with σ under the updated Lagrangian one.
    [[nodiscard]] Eigen::MatrixXd
    stress_stiffness_(std::size_t gp, const strain_type& strain, const kin::Evaluation<dim>& kin)
    {
        const auto sigma = points_.stress(gp, strain);
        const Eigen::Vector<double, 6> stress_voigt =
            kin::assembly_stress_voigt<KinematicPolicy, dim>(sigma.components(), kin);
        const auto stress = kin::TotalLagrangian::stress_voigt_to_matrix<dim>(stress_voigt);
        const auto x = gauss_position_(gp);
        auto slot_at = [&](std::size_t local_col) {
            const auto& slot = dof_slots_[local_col];
            double scale = 1.0;
            if (slot.enriched && slot.plane < cracks_.size()) {
                const double h_x =
                    heaviside(cracks_[slot.plane].signed_distance(x), options_.cut_atol);
                scale = h_x - slot.node_heaviside;
            }
            return xfem::DofSlot{.node = slot.node, .component = slot.component, .scale = scale};
        };
        gradient_type grad_X;
        (void)geometry_->gradients(gp, grad_X);
        if constexpr (KinematicPolicy::is_spatial) {
            const Eigen::Matrix<double, Eigen::Dynamic, 3> grad_x =
                kin::UpdatedLagrangian::spatial_gradients<dim>(grad_X, kin.F);
            return detail::initial_stress_stiffness<dim>(grad_x, dof_slots_.size(), slot_at,
                                                         stress);
        } else {
            return detail::initial_stress_stiffness<dim>(grad_X, dof_slots_.size(), slot_at,
                                                         stress);
        }
    }

    /// Strain object of the constitutive space from a Voigt vector [-].
    [[nodiscard]] strain_type strain_state_(const Eigen::Matrix<double, 6, 1>& strain) const
    {
        strain_type out;
        out.set_components(strain);
        return out;
    }

    /// Symmetric tensor of an engineering-shear Voigt strain {11, 22, 33, 23, 13, 12} [-].
    [[nodiscard]] static Eigen::Matrix3d
    strain_tensor_(const Eigen::Matrix<double, 6, 1>& strain) noexcept
    {
        Eigen::Matrix3d eps = Eigen::Matrix3d::Zero();
        eps(0, 0) = strain[0];
        eps(1, 1) = strain[1];
        eps(2, 2) = strain[2];
        eps(1, 2) = eps(2, 1) = 0.5 * strain[3];
        eps(0, 2) = eps(2, 0) = 0.5 * strain[4];
        eps(0, 1) = eps(1, 0) = 0.5 * strain[5];
        return eps;
    }

    /// Volume of one side of a plane inside the cell, by midpoint sampling [L³].
    ///
    /// The natural cube [−1, 1]³ is split into samples_per_axis³ cells, and each midpoint on the
    /// requested side adds h³ det J. A midpoint with φ > cut_atol is on the positive side, one
    /// with φ < −cut_atol on the negative side, and one in the band |φ| ≤ cut_atol adds half to
    /// each, as the Gauss points do. The cube is the natural cell of a hexahedron, the only
    /// cell that the constructor takes.
    ///
    /// \return 0 when the plane position is out of range or samples_per_axis ≤ 0
    [[nodiscard]] double
    sampled_volume_(std::size_t plane, bool positive_side, int samples_per_axis = 16) const
    {
        if (plane >= cracks_.size() || samples_per_axis <= 0) {
            return 0.0;
        }
        const auto& crack = cracks_[plane];
        const double h = 2.0 / static_cast<double>(samples_per_axis);
        double volume = 0.0;
        for (int i = 0; i < samples_per_axis; ++i) {
            for (int j = 0; j < samples_per_axis; ++j) {
                for (int k = 0; k < samples_per_axis; ++k) {
                    const std::array<double, 3> xi{-1.0 + (static_cast<double>(i) + 0.5) * h,
                                                   -1.0 + (static_cast<double>(j) + 0.5) * h,
                                                   -1.0 + (static_cast<double>(k) + 0.5) * h};
                    const auto x = mapped_point_(xi);
                    const double phi = crack.signed_distance(x);
                    const double share =
                        std::abs(phi) <= options_.cut_atol
                            ? 0.5
                            : ((positive_side ? phi > 0.0 : phi < 0.0) ? 1.0 : 0.0);
                    if (share > 0.0) {
                        volume += share * h * h * h *
                                  geometry_->measure_density(
                                      std::span<const double>{xi.data(), xi.size()});
                    }
                }
            }
        }
        return volume;
    }

    /// Volumes of the two sides of the plane at position `plane` by midpoint sampling [L³],
    /// those of sampled_volume_, computed once per plane; 0 for a position out of range.
    [[nodiscard]] CutCellReport::SideVolume sampled_volumes_(std::size_t plane) const
    {
        if (side_volumes_cache_.size() != cracks_.size()) {
            side_volumes_cache_.assign(cracks_.size(), std::nullopt);
        }
        if (plane >= side_volumes_cache_.size()) {
            return {};
        }
        auto& cached = side_volumes_cache_[plane];
        if (!cached) {
            cached = CutCellReport::SideVolume{.positive = sampled_volume_(plane, true),
                                               .negative = sampled_volume_(plane, false)};
        }
        return *cached;
    }

    /// Gauss weight scales of one plane, cached per plane [-].
    ///
    /// A Gauss point on the positive side gets V⁺_ref/V⁺_gauss, one on the negative side
    /// V⁻_ref/V⁻_gauss, and one in the band the mean of the two, so that the corrected weights
    /// give each side its sampled volume. All scales are 1 when the plane is inactive or does
    /// not cut the cell, when a side has no Gauss volume (≤ max(10⁻¹⁴, 10⁻¹⁰ V_ref)) or when a
    /// ratio is not finite and positive.
    [[nodiscard]] std::vector<double> plane_scales_(std::size_t plane) const
    {
        if (plane_scales_cache_.size() != cracks_.size()) {
            plane_scales_cache_.assign(cracks_.size(), {});
        }
        if (plane < plane_scales_cache_.size() &&
            plane_scales_cache_[plane].size() == num_points()) {
            return plane_scales_cache_[plane];
        }

        std::vector<double> scales(num_points(), 1.0);
        if (plane >= cracks_.size() || plane >= crack_planes_.size() ||
            !crack_planes_[plane].active || !is_cut_(plane)) {
            if (plane < plane_scales_cache_.size()) {
                plane_scales_cache_[plane] = scales;
            }
            return scales;
        }

        const auto& crack = cracks_[plane];
        std::vector<int> side(num_points(), 0);
        double raw_positive = 0.0;
        double raw_negative = 0.0;
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double weight = geometry_->weight(gp) * geometry_->measure_density(ref_pt);
            const double phi = crack.signed_distance(mapped_point_(xi));
            if (phi > options_.cut_atol) {
                side[gp] = 1;
                raw_positive += weight;
            } else if (phi < -options_.cut_atol) {
                side[gp] = -1;
                raw_negative += weight;
            } else {
                raw_positive += 0.5 * weight;
                raw_negative += 0.5 * weight;
            }
        }

        const auto sampled = sampled_volumes_(plane);
        const double sampled_positive = sampled.positive;
        const double sampled_negative = sampled.negative;
        const double scale = std::max(1.0e-14, 1.0e-10 * (sampled_positive + sampled_negative));
        if (raw_positive <= scale || raw_negative <= scale) {
            if (plane < plane_scales_cache_.size()) {
                plane_scales_cache_[plane] = scales;
            }
            return scales;
        }

        const double positive_scale = sampled_positive / raw_positive;
        const double negative_scale = sampled_negative / raw_negative;
        if (!std::isfinite(positive_scale) || !std::isfinite(negative_scale) ||
            positive_scale <= 0.0 || negative_scale <= 0.0) {
            if (plane < plane_scales_cache_.size()) {
                plane_scales_cache_[plane] = scales;
            }
            return scales;
        }

        for (std::size_t gp = 0; gp < scales.size(); ++gp) {
            if (side[gp] > 0) {
                scales[gp] = positive_scale;
            } else if (side[gp] < 0) {
                scales[gp] = negative_scale;
            } else {
                scales[gp] = 0.5 * (positive_scale + negative_scale);
            }
        }
        if (plane < plane_scales_cache_.size()) {
            plane_scales_cache_[plane] = scales;
        }
        return scales;
    }

    /// Weight scales s_g of the Gauss points, the product of the scales of every plane [-].
    ///
    /// All 1 when no node is enriched. Cached on first use.
    [[nodiscard]] std::vector<double> bulk_scales_() const
    {
        if (bulk_scales_cached_ && bulk_scales_cache_.size() == num_points()) {
            return bulk_scales_cache_;
        }
        std::vector<double> scales(num_points(), 1.0);
        if (!has_enrichment_()) {
            bulk_scales_cache_ = scales;
            bulk_scales_cached_ = true;
            return scales;
        }
        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto plane_scales = plane_scales_(plane);
            for (std::size_t gp = 0; gp < scales.size(); ++gp) {
                scales[gp] *= plane_scales[gp];
            }
        }
        bulk_scales_cache_ = scales;
        bulk_scales_cached_ = true;
        return scales;
    }

    /// Gives each plane of the element the cohesive states of the plane with the same id among
    /// `planes`. A plane without a match, or one without states, gets none.
    ///
    /// \param planes  planes of the source
    /// \param states  cohesive states of the source, in the order of its planes; it may be
    ///                shorter
    void match_cohesive_(const std::vector<CrackPlane>& planes,
                         const std::vector<std::vector<CohesiveCrackVariables>>& states)
    {
        std::vector<std::vector<CohesiveCrackVariables>> matched(crack_planes_.size());
        for (std::size_t p = 0; p < crack_planes_.size(); ++p) {
            const auto source = std::ranges::find(planes, crack_planes_[p].id, &CrackPlane::id);
            const auto place = static_cast<std::size_t>(source - planes.begin());
            if (place < planes.size() && place < states.size()) {
                matched[p] = states[place];
            }
        }
        cohesive_states_ = std::move(matched);
    }

public:
    /// An element needs a cell, a material and at least one plane.
    Continuum() = delete;

    /// Element with one crack plane given as a level set (id 1, sequence 1, unspecified source).
    ///
    /// \param geometry  cell of the element, not owned; it must outlive the element
    /// \param material  material of the bulk, which the element asks for its points
    /// \param crack     level set of the plane
    /// \param cohesive  parameters of the cohesive law
    /// \param options   tolerances and tangent choices
    /// \throws fall_n::Error as the descriptor constructor
    template <mat::TypedMaterial MaterialType>
        requires std::same_as<mat::PointsOf<MaterialType>, PointsType>
    Continuum(mesh::Cell<dim>* geometry,
              const MaterialType& material,
              PlaneLevelSet crack,
              CohesiveParameters cohesive,
              ContinuumOptions options = {})
        : Continuum(geometry,
                    material,
                    std::vector<PlaneLevelSet>{std::move(crack)},
                    std::move(cohesive),
                    options)
    {
    }

    /// Element with several crack planes given as level sets; plane i gets id = sequence = i + 1.
    ///
    /// \param cracks  level sets of the planes; the other parameters as in the one-plane form
    /// \throws fall_n::Error as the descriptor constructor
    template <mat::TypedMaterial MaterialType>
        requires std::same_as<mat::PointsOf<MaterialType>, PointsType>
    Continuum(mesh::Cell<dim>* geometry,
              const MaterialType& material,
              std::vector<PlaneLevelSet> cracks,
              CohesiveParameters cohesive,
              ContinuumOptions options = {})
        : Continuum(geometry, material, make_planes_(cracks), std::move(cohesive), options)
    {
    }

    /// Element with the given plane descriptors.
    ///
    /// A descriptor with id ≤ 0 gets id = position + 1, and one with sequence ≤ 0 gets
    /// sequence = id. Every node of the cell is enriched for each active plane that cuts it.
    /// The id names the enriched unknowns of the plane, so no two planes share one.
    ///
    /// \param geometry      cell of the element, not owned; it must outlive the element
    /// \tparam MaterialType  a mat::TypedMaterial that makes points of PointsType: a
    ///                       Material<Space> for the default set
    /// \param material      material of the bulk, which the element asks for its points
    /// \param crack_planes  plane descriptors, at least one
    /// \param cohesive      parameters of the cohesive law, shared by every plane
    /// \param options       tolerances and tangent choices
    /// \throws fall_n::Error of kind usage when geometry is null or not a hexahedron, when
    ///         crack_planes is empty or repeats an id, or when the cell has not placed its
    ///         integration points, and of kind
    ///         unsupported when Space::dim ≠ 3
    template <mat::TypedMaterial MaterialType>
        requires std::same_as<mat::PointsOf<MaterialType>, PointsType>
    Continuum(mesh::Cell<dim>* geometry,
              const MaterialType& material,
              std::vector<CrackPlane> crack_planes,
              CohesiveParameters cohesive,
              ContinuumOptions options = {})
        : geometry_{require_cell_(geometry)},
          crack_planes_{require_planes_(std::move(crack_planes))},
          cohesive_{std::move(cohesive)},
          options_{options},
          points_{material.points(placed_points_(geometry_), mat::AnyRef::from(*geometry_))}
    {
        cracks_.clear();
        cracks_.reserve(crack_planes_.size());
        for (auto& plane : crack_planes_) {
            if (plane.id <= 0) {
                plane.id = static_cast<int>(cracks_.size() + 1);
            }
            if (plane.sequence <= 0) {
                plane.sequence = plane.id;
            }
            const auto before = std::span{crack_planes_}.first(cracks_.size());
            if (std::ranges::contains(before, plane.id, &CrackPlane::id)) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::xfem::Continuum: two crack planes have the id {}; "
                                        "give each plane its own, which names its unknowns",
                                        plane.id)};
            }
            cracks_.push_back(plane.level_set);
        }
        initialize_mask_();
        dof_slots_ = make_dof_slots_();
    }

    /// The bulk points of the element, one per Gauss point in rule order: their state and
    /// their verbs.
    [[nodiscard]] const PointsType& points() const noexcept { return points_; }

    /// The bulk points of the element, to drive them outside the element. After this call a
    /// commit does not take their trials for those of the last evaluation of the element.
    [[nodiscard]] PointsType& points() noexcept
    {
        has_trial_u_ = false;
        return points_;
    }

    /// Strain of the formulation at Gauss point gp for the element DOFs u_e [-].
    ///
    /// \param gp   Gauss point index, 0-based; gp < num_points() (not checked)
    /// \param u_e  element DOFs in slot order [L]
    [[nodiscard]] strain_type strain_at(std::size_t gp, const Eigen::VectorXd& u_e) const
    {
        return strain_state_(point_kinematics_(gp, u_e).strain);
    }

    /// View of the bulk point of Gauss point i at the element DOFs u_e.
    ///
    /// \param i    Gauss point index, 0-based; i < num_points() (not checked)
    /// \param u_e  element DOFs in slot order [L]
    [[nodiscard]] point_type material_point(std::size_t i, const Eigen::VectorXd& u_e) const
    {
        return point_type{points_, i, geometry_->integration_points()[i], strain_at(i, u_e)};
    }

    /// The bulk points at the element DOFs u_e, as a range of views in rule order.
    ///
    /// \param u_e  element DOFs in slot order [L]
    [[nodiscard]] elem::HostedPoints<Continuum> material_points(Eigen::VectorXd u_e) const
    {
        return elem::HostedPoints<Continuum>{*this, std::move(u_e)};
    }

    /// The bulk points at the displacement u_local of the model.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \throws fall_n::Error of kind usage when u_local is null
    [[nodiscard]] elem::HostedPoints<Continuum> material_points(petsc::DofField u_local) const
    {
        return elem::HostedPoints<Continuum>{*this, reader_displacement_(u_local)};
    }

    /// Cell of the element, not owned.
    [[nodiscard]] mesh::Cell<dim>* cell() const noexcept { return geometry_; }

    /// Number of nodes of the cell.
    [[nodiscard]] constexpr std::size_t num_nodes() const noexcept
    {
        return geometry_->num_nodes();
    }

    /// Number of Gauss points of the bulk rule. The crack-surface points are not counted.
    [[nodiscard]] constexpr std::size_t num_points() const noexcept
    {
        return geometry_->num_points();
    }

    /// DMPlex point id of the cell.
    [[nodiscard]] constexpr PetscInt plex_id() const noexcept { return geometry_->plex_id(); }

    /// True when some plane enriches some node of the element.
    [[nodiscard]] bool is_cut() const { return has_enrichment_(); }

    /// True when the plane at position `plane` has crack-surface quadrature points in the cell.
    [[nodiscard]] bool has_surface(std::size_t plane) const
    {
        return plane < cracks_.size() && !crack_surface_points_(plane).empty();
    }

    /// Number of crack-surface quadrature points of the plane at position `plane` that the
    /// inverse map could not place in the cell, and that the cohesive terms and the crack area
    /// leave out; 0 for a position out of range. The first evaluation of such a surface also
    /// logs a warning through util::warning.
    [[nodiscard]] std::size_t dropped_surface_points(std::size_t plane) const
    {
        return surface_quadrature_(plane).dropped;
    }

    /// Report on the cut-cell integration of the plane at position `plane`.
    ///
    /// The status is "missing_plane" when the position is out of range and "inactive" for an
    /// inactive plane, with the volumes left at 0 in both cases. Otherwise the volumes, the
    /// area and the counts are filled and the status is "uncut", "degenerated" (cut, with area
    /// ≤ min_area) or "cut".
    [[nodiscard]] CutCellReport cut_report(std::size_t plane) const
    {
        CutCellReport report{};
        if (plane >= cracks_.size()) {
            report.status = "missing_plane";
            return report;
        }
        const auto& descriptor = crack_planes_[plane];
        report.plane = descriptor.id;
        report.sequence = descriptor.sequence;
        if (!descriptor.active) {
            report.status = "inactive";
            return report;
        }

        const auto surface = crack_surface_points_(plane);
        for (const auto& sp : surface) {
            report.area += sp.weight_area;
        }

        const auto& crack = cracks_[plane];
        const auto volume_scales = plane_scales_(plane);
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double raw_weight = geometry_->weight(gp) * geometry_->measure_density(ref_pt);
            const double weight = raw_weight * volume_scales[gp];
            report.volume += raw_weight;
            const double phi = crack.signed_distance(mapped_point_(xi));
            if (phi > options_.cut_atol) {
                report.gauss_volume.positive += weight;
                ++report.gauss_points.positive;
            } else if (phi < -options_.cut_atol) {
                report.gauss_volume.negative += weight;
                ++report.gauss_points.negative;
            } else {
                report.gauss_volume.positive += 0.5 * weight;
                report.gauss_volume.negative += 0.5 * weight;
                ++report.gauss_points.band;
            }
        }

        report.reference_volume = sampled_volumes_(plane);
        const double denom = std::max(1.0e-14, report.volume);
        report.error =
            std::abs(report.gauss_volume.positive - report.reference_volume.positive) / denom;

        if (!is_cut_(plane)) {
            report.status = "uncut";
        } else if (report.area <= options_.min_area) {
            report.status = "degenerated";
        } else {
            report.status = "cut";
        }
        return report;
    }

    /// Plane descriptors of the element.
    [[nodiscard]] const std::vector<CrackPlane>& planes() const noexcept { return crack_planes_; }

    /// Copy of the restorable state: bulk points, cohesive states and planes.
    [[nodiscard]] Checkpoint checkpoint() const
    {
        return Checkpoint{.points = points_, .cohesive = cohesive_states_, .planes = crack_planes_};
    }

    /// Restores a checkpoint, matching the cohesive states of each plane by plane id.
    ///
    /// The bulk points are restored with their state. Each plane of the element takes the
    /// cohesive states of the checkpoint plane with the same id. A plane without a match gets no
    /// state, that is, a crack without history.
    ///
    /// \throws fall_n::Error of kind usage when the checkpoint holds another number of bulk
    ///         material points than the element, as one of an element with another integration
    ///         rule; the element does not change
    void restore(const Checkpoint& state)
    {
        if (state.points.num_points() != points_.num_points()) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::xfem::Continuum::restore: the checkpoint holds {} bulk "
                            "material points and the element has {}; restore a checkpoint "
                            "of an element with the same integration rule",
                            state.points.num_points(), points_.num_points())};
        }
        points_ = state.points;
        has_trial_u_ = false;
        match_cohesive_(state.planes, state.cohesive);
    }

    /// Lists the accepted state of the element, for a checkpoint (elem::StateListing): the
    /// history of its bulk points and the cohesive states of its planes.
    ///
    /// \param visit  callable that takes the fields
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(points_, cohesive_states_);
    }

    /// Takes the committed history of another element (elem::HistoryTaking): the internal
    /// variables of its bulk points and the cohesive states of the planes with the same id. A
    /// plane that the other element does not have starts without history.
    ///
    /// \param other  element that gives its history, on a cell of any domain
    /// \return false when the bulk points differ in number or in kind; nothing has then changed
    /// \throws fall_n::Error of kind usage when the bulk laws keep variables of different types
    [[nodiscard]] bool take_history(const Continuum& other)
    {
        if (!elem::detail::take_history(points_, other.points_)) {
            return false;
        }
        has_trial_u_ = false;
        match_cohesive_(other.crack_planes_, other.cohesive_states_);
        return true;
    }

    /// Number of active planes of the element.
    [[nodiscard]] std::size_t num_active_planes() const noexcept
    {
        return static_cast<std::size_t>(std::ranges::count_if(
            crack_planes_, [](const CrackPlane& plane) { return plane.active; }));
    }

    /// One mat::CrackRecord per crack-surface point of every plane, at the displacements of
    /// u_local and the stored cohesive states.
    ///
    /// Each record has the reference position of the point, the jump ⟦u⟧ as `displacement`, the
    /// plane id, sequence, activation data and source_id, num_cracks = 1, the normal of the
    /// traction frame, the opening δ_n, `opening_max_1` = |δ_n| (the current value, not the
    /// largest reached), closed_1 = (δ_n ≤ 0), the damage of the law at the current jump,
    /// peak_normal = t · n and peak_shear = |t − (t · n) n| of the current traction, `area`, the
    /// quadrature weight A_q of the point, and `max_separation` = κ' = max(κ, δ_eff), the history
    /// that gives the damage. A point reads its stored state, or the virgin state κ = 0 when the
    /// cohesive terms have not been evaluated yet; no state is created or advanced.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \return the records, empty when no node is enriched
    [[nodiscard]] std::vector<mat::CrackRecord> crack_records(petsc::DofField u_local) const
    {
        std::vector<mat::CrackRecord> records;
        if (!has_enrichment_()) {
            return records;
        }

        const auto u_e = gather(u_local);

        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto surface = crack_surface_points_(plane);
            if (surface.empty()) {
                continue;
            }
            // The states of the plane, when the cohesive terms have created them.
            const bool has_states =
                plane < cohesive_states_.size() && cohesive_states_[plane].size() == surface.size();
            records.reserve(records.size() + surface.size());

            for (std::size_t qp = 0; qp < surface.size(); ++qp) {
                const auto& sp = surface[qp];
                Eigen::Vector3d jump = Eigen::Vector3d::Zero();

                std::vector<std::pair<std::size_t, double>> enriched_weights;
                enriched_weights.reserve(num_nodes());
                for (std::size_t node = 0; node < num_nodes(); ++node) {
                    if (!is_enriched_(plane, node)) {
                        continue;
                    }
                    const double N =
                        geometry_->shape(node, std::span<const double>{sp.xi.data(), sp.xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }
                    enriched_weights.emplace_back(node, 2.0 * N);
                }

                for (std::size_t local_col = 0; local_col < dof_slots_.size(); ++local_col) {
                    const auto& slot = dof_slots_[local_col];
                    if (!slot.enriched || slot.plane != plane) {
                        continue;
                    }
                    double coeff = 0.0;
                    for (const auto& [node, w] : enriched_weights) {
                        if (node == slot.node) {
                            coeff = w;
                            break;
                        }
                    }
                    if (coeff == 0.0) {
                        continue;
                    }
                    jump[static_cast<Eigen::Index>(slot.component)] +=
                        coeff * u_e[static_cast<Eigen::Index>(local_col)];
                }

                const auto area_map =
                    map_area<KinematicPolicy>(cracks_[plane].normal, kinematics_(sp.xi, u_e));
                const auto traction_measure = select_frame(options_.traction, area_map);
                const auto split = split_jump(traction_measure.normal, jump);
                const CohesiveCrackVariables state =
                    has_states ? cohesive_states_[plane][qp] : CohesiveCrackVariables{};
                const auto response = evaluate_cohesive_law(
                    cohesive_, state, traction_measure.normal, split.opening, split.slip);

                mat::CrackRecord record{};
                record.position = mapped_point_(sp.xi);
                record.displacement = jump;
                const auto& plane_descriptor = crack_planes_[plane];
                record.plane = plane_descriptor.id;
                record.sequence = plane_descriptor.sequence;
                record.activation_step = plane_descriptor.activation_step;
                record.activation_time = plane_descriptor.activation_time;
                record.source = source_id(plane_descriptor.source);
                record.num_cracks = 1;
                record.normal_1 = traction_measure.normal;
                record.opening_1 = split.opening;
                record.opening_max_1 = std::abs(split.opening);
                record.closed_1 = split.opening <= 0.0;
                record.damage = response.damage;
                record.has_damage = true;
                record.has_history = true;
                record.peak_normal = response.traction.dot(traction_measure.normal);
                record.peak_shear =
                    (response.traction - record.peak_normal * traction_measure.normal).norm();
                record.area = sp.weight_area;
                record.max_separation = response.variables.max_separation;
                records.push_back(record);
            }
        }

        return records;
    }

    /// Declares the displacement on every node of the cell, and on the nodes that some plane
    /// enriches the enriched unknowns of every plane of the element (EnrichedDisplacement, one
    /// per plane id), before the model numbers its unknowns.
    ///
    /// \param map  map of the model
    void declare_dofs(DofMap& map) const
    {
        for (std::size_t i = 0; i < num_nodes(); ++i) {
            const auto node = static_cast<std::size_t>(geometry_->node_id(i));
            map.declare<elem::Displacement<dim>>(node);
            if (is_enriched_(i)) {
                for (const CrackPlane& plane : crack_planes_) {
                    map.declare<EnrichedDisplacement<dim>>(node, plane.id);
                }
            }
        }
    }

    /// Reads the indices of the unknowns of the element, in slot order. They stay with it.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    /// \throws fall_n::Error of kind usage when a node lacks a field that declare_dofs declares
    void index_dofs(const DofMap& map)
    {
        dof_indices_.clear();
        dof_indices_.reserve(dof_slots_.size());
        for (const DofSlot& slot : dof_slots_) {
            const auto node = static_cast<std::size_t>(geometry_->node_id(slot.node));
            const mesh::DofRange dofs =
                slot.enriched
                    ? map.dofs<EnrichedDisplacement<dim>>(node, crack_planes_[slot.plane].id)
                    : map.dofs<elem::Displacement<dim>>(node);
            if (dofs.empty()) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::xfem::Continuum::index_dofs: node {} lacks a "
                                        "field of the element in the map; call declare_dofs with "
                                        "the same map first",
                                        node)};
            }
            dof_indices_.push_back(dofs[static_cast<PetscInt>(slot.component)]);
        }
    }

    /// Element DOFs u_e read from a local PETSc vector, in slot order [L].
    ///
    /// The vector and the element are only read, so concurrent calls on one element are safe.
    ///
    /// \param u_local  local PETSc vector of the model DOFs, not owned
    /// \throws fall_n::Error of kind usage before index_dofs(), which Model::setup() calls
    [[nodiscard]] Eigen::VectorXd gather(petsc::DofField u_local) const
    {
        const auto& indices = dofs();
        Eigen::VectorXd u_e(static_cast<Eigen::Index>(indices.size()));
        FALL_N_PETSC_CHECK(VecGetValues(u_local, static_cast<PetscInt>(indices.size()),
                                        indices.data(), u_e.data()));
        return u_e;
    }

    /// Internal force f(u_e) of the bulk and the cohesive planes [F], in slot order.
    ///
    /// The bulk part is Σ_g s_g w_g det J_g c_g Bᵀ σ̂_g with the stress of each material point
    /// at its strain, and each point keeps the trial of this evaluation. The cohesive part
    /// uses the stored states. No committed state advances.
    ///
    /// \param u_e  element DOFs in slot order [L]
    [[nodiscard]] Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        Eigen::VectorXd f_e = Eigen::VectorXd::Zero(num_slots_());
        const auto bulk_scales = bulk_scales_();
        // Until every point is evaluated at u_e, the points hold no trial of one displacement.
        has_trial_u_ = false;

        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(geometry_->xi(gp));
            const auto kin = point_kinematics_(gp, u_e);
            const auto strain = strain_state_(kin.strain);
            typename Space::stress_type sigma;
            require_solution_(points_.respond(gp, strain, sigma));
            const auto sigma_assembly =
                kin::assembly_stress_voigt<KinematicPolicy, dim>(sigma.components(), kin);
            const double volume_factor = KinematicPolicy::is_spatial ? kin.detF : 1.0;
            f_e +=
                bulk_scales[gp] * w * Jdet * volume_factor * (kin.B.transpose() * sigma_assembly);
        }

        add_cohesive_terms_(u_e, &f_e, nullptr, false);
        keep_trial_(u_e);
        return f_e;
    }

    /// Tangent stiffness K_T(u_e) [F/L] with the material tangents at the current strains, the
    /// initial-stress stiffness of the total and updated Lagrangian formulations and the
    /// cohesive tangent of options_.surface_tangent.
    ///
    /// \param u_e  element DOFs in slot order [L]
    [[nodiscard]] Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    {
        has_trial_u_ = false;
        Eigen::MatrixXd K_e = assemble_tangent_(
            u_e,
            [this](std::size_t gp, const strain_type& strain) {
                mat::SpaceTangent<Space> C;
                require_solution_(points_.linearize(gp, strain, C));
                return C;
            },
            true);
        keep_trial_(u_e);
        return K_e;
    }

    /// Stiffness before any history, at u = 0 [F/L]: virgin bulk material and cohesive planes
    /// that have not opened. The committed states are kept.
    [[nodiscard]] Eigen::MatrixXd initial_stiffness_matrix()
    {
        // The cohesive states are created at first use, so an empty set stands
        // for planes without history.
        struct RestoreStates {
            std::vector<std::vector<CohesiveCrackVariables>>& target;
            std::vector<std::vector<CohesiveCrackVariables>> committed;
            ~RestoreStates() { target = std::move(committed); }
        } restore{cohesive_states_, std::exchange(cohesive_states_, {})};
        const Eigen::VectorXd u_zero = Eigen::VectorXd::Zero(num_slots_());
        return assemble_tangent_(
            u_zero,
            [this](std::size_t gp, const strain_type&) {
                return mat::detail::point_initial_tangent(points_, gp);
            },
            false);
    }

    /// Cohesive part of the internal force at u_e [F], in slot order; no state advances.
    [[nodiscard]] Eigen::VectorXd cohesive_force(const Eigen::VectorXd& u_e)
    {
        return cohesive_force_(u_e);
    }

    /// Cohesive part of K_T at u_e for options_.surface_tangent [F/L].
    [[nodiscard]] Eigen::MatrixXd cohesive_K_T(const Eigen::VectorXd& u_e)
    {
        if (options_.surface_tangent == SurfaceTangent::nanson) {
            return nanson_tangent_(u_e);
        }
        if (options_.surface_tangent == SurfaceTangent::fd) {
            return fd_tangent_(u_e);
        }
        return frozen_tangent_(u_e);
    }

    /// Adds f(u_e) to the local vector f_local at the element DOFs (ADD_VALUES).
    ///
    /// \param u_local  local PETSc vector of the model DOFs, read only
    /// \param f_local  local PETSc force vector, added to
    void add_internal_force(petsc::DofField u_local, petsc::DofField f_local)
    {
        auto u_e = gather(u_local);
        auto f_e = internal_force(u_e);
        FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(dof_indices_.size()),
                                        dof_indices_.data(), f_e.data(), ADD_VALUES));
    }

    /// Adds K_T(u_e) to J_mat with local indices (MatSetValuesLocal, ADD_VALUES).
    ///
    /// \param u_local  local PETSc vector of the model DOFs, read only
    /// \param J_mat    tangent matrix of the model, added to
    void add_K_T(petsc::DofField u_local, Mat J_mat)
    {
        auto u_e = gather(u_local);
        auto K_e = K_T(u_e);
        FALL_N_PETSC_CHECK(petsc::add_matrix(J_mat, dofs(), K_e));
    }

    /// Adds the initial stiffness to K with local indices (MatSetValuesLocal, ADD_VALUES).
    void add_K(Mat K)
    {
        const auto& indices = dofs();
        auto K_e = initial_stiffness_matrix();
        FALL_N_PETSC_CHECK(petsc::add_matrix(K, indices, K_e));
    }

    // ── Mass, for dynamics ──────────────────────────────────────────────

    /// Sets the mass density ρ [F·T²/L⁴]; ρ ≤ 0 gives an element without mass.
    void set_density(double rho) noexcept { density_ = rho; }
    /// Mass density ρ [F·T²/L⁴].
    [[nodiscard]] double density() const noexcept { return density_; }

    /// Selects the form of the matrix of add_mass: the consistent mass, the default, or for
    /// either lumped form the diagonal mass of lumped_mass().
    void set_lumping(elem::Lumping policy) noexcept { lumping_ = policy; }
    /// Form of the matrix of add_mass.
    [[nodiscard]] elem::Lumping lumping() const noexcept { return lumping_; }

    /// Consistent mass matrix M_e with the cut-cell weights [F·T²/L].
    ///
    ///     M_ab = ρ Σ_g s_g w_g det J_g ψ_a ψ_b   for slots a, b of the same component,
    /// with ψ the interpolation of each slot that the kinematics uses (N_I for a standard slot,
    /// N_I (H_p(x) − H_p(x_I)) for an enriched one) and the weight scales s_g of the stiffness.
    /// Slots of different components do not couple. With ρ ≤ 0 the matrix is zero, as in
    /// elem::Continuum. This lets the XFEM solid, also with a plane that does not cut it, run in
    /// a dynamic analysis.
    [[nodiscard]] Eigen::MatrixXd consistent_mass()
    {
        const auto n = num_slots_();
        Eigen::MatrixXd M_e = Eigen::MatrixXd::Zero(n, n);
        if (!(density_ > 0.0) || n == 0) {
            return M_e;
        }
        const auto bulk_scales = bulk_scales_();
        Eigen::VectorXd psi = Eigen::VectorXd::Zero(n);
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(ref_pt);
            const auto x = mapped_point_(xi);
            for (std::size_t col = 0; col < dof_slots_.size(); ++col) {
                const auto& slot = dof_slots_[col];
                double scale = 1.0;
                if (slot.enriched && slot.plane < cracks_.size()) {
                    const double h_x =
                        heaviside(cracks_[slot.plane].signed_distance(x), options_.cut_atol);
                    scale = h_x - slot.node_heaviside;
                }
                psi[static_cast<Eigen::Index>(col)] =
                    scale *
                    geometry_->shape(slot.node, std::span<const double>{xi.data(), xi.size()});
            }
            const double factor = density_ * bulk_scales[gp] * w * Jdet;
            for (Eigen::Index i = 0; i < n; ++i) {
                const auto ci = dof_slots_[static_cast<std::size_t>(i)].component;
                for (Eigen::Index j = 0; j < n; ++j) {
                    if (dof_slots_[static_cast<std::size_t>(j)].component != ci) {
                        continue;
                    }
                    M_e(i, j) += factor * psi[i] * psi[j];
                }
            }
        }
        return M_e;
    }

    /// Lumped mass, one diagonal entry per DOF of dofs() [M].
    ///
    /// The standard DOFs take the lumped mass of the cell by the rule of elem::detail::lump, as
    /// in elem::Continuum, so a rigid translation keeps its kinetic energy. The DOFs that a plane
    /// enriches take the mass of ContinuumOptions::enriched_mass, the same for every node that it
    /// enriches in the cell: a function N_I (H(x) − H(x_I)) is small where the plane passes near
    /// its node, and a mass that followed it would make the stable step of an explicit analysis
    /// vanish. A plane that cuts the cell nowhere adds nothing.
    ///
    /// The coupling between the standard and the enriched DOFs is left out, so the kinetic energy
    /// of an opening crack is approximate, with an error that is local to the cut cells and
    /// vanishes with their size.
    [[nodiscard]] Eigen::VectorXd lumped_mass()
    {
        const Eigen::MatrixXd M_c = consistent_mass();
        Eigen::VectorXd mass = Eigen::VectorXd::Zero(M_c.rows());
        if (M_c.isZero()) {
            return mass;
        }

        // The columns of the standard DOFs, and those of each plane.
        std::vector<Eigen::Index> standard;
        std::vector<std::vector<Eigen::Index>> enriched(cracks_.size());
        for (std::size_t col = 0; col < dof_slots_.size(); ++col) {
            const auto& slot = dof_slots_[col];
            if (!slot.enriched) {
                standard.push_back(static_cast<Eigen::Index>(col));
            } else if (slot.plane < enriched.size()) {
                enriched[slot.plane].push_back(static_cast<Eigen::Index>(col));
            }
        }

        const Eigen::MatrixXd M_s = M_c(standard, standard);
        mass(standard) = elem::detail::lump(M_s, dim);
        const double total = mass.sum(); // of the three directions
        for (const auto& columns : enriched) {
            const bool cut =
                std::ranges::any_of(columns, [&](Eigen::Index i) { return M_c(i, i) > 0.0; });
            if (cut) {
                // The columns are those of n nodes in three directions, which do not couple.
                const double shared = options_.enriched_mass == EnrichedMass::kinetic_energy
                                          ? M_c(columns, columns).sum()
                                          : total;
                mass(columns).setConstant(shared / static_cast<double>(columns.size()));
            }
        }
        return mass;
    }

    /// Adds lumped_mass() into m at the DOFs of the element; nothing when ρ ≤ 0
    /// (elem::MassLumping).
    ///
    /// \param m  field of the degrees of freedom of the model [M]; the element adds into it
    void add_lumped_mass(petsc::DofField m)
    {
        if (!(density_ > 0.0)) {
            return;
        }
        const Eigen::VectorXd m_e = lumped_mass();
        FALL_N_PETSC_CHECK(VecSetValues(m, static_cast<PetscInt>(dof_indices_.size()),
                                        dof_indices_.data(), m_e.data(), ADD_VALUES));
    }

    /// Adds the mass matrix in the form of lumping() to M with local indices; adds nothing when
    /// it is zero.
    void add_mass(Mat M)
    {
        Eigen::MatrixXd M_e;
        if (elem::is_lumped(lumping_)) {
            M_e = lumped_mass().asDiagonal();
        } else {
            M_e = consistent_mass();
        }
        if (M_e.size() == 0 || M_e.isZero()) {
            return;
        }
        FALL_N_PETSC_CHECK(petsc::add_matrix(M, dofs(), M_e));
    }

    /// Commits the bulk material points at the strains of u_local and advances the cohesive
    /// state of every surface point to κ' = max(κ, δ_eff).
    ///
    /// When u_local holds the element DOFs of the last residual or tangent, every bulk point
    /// accepts the trial it holds and no law is evaluated. Otherwise each point commits at its
    /// strain. Points without internal variables have nothing to commit.
    void commit(petsc::DofField u_local)
    {
        auto u_e = gather(u_local);
        if (mat::detail::points_have_memory(points_)) {
            const bool at_trial = is_trial_(u_e);
            has_trial_u_ = false;
            if (!(at_trial && mat::detail::promote_points(points_))) {
                for (std::size_t gp = 0; gp < num_points(); ++gp) {
                    (void)points_.commit(gp, strain_at(gp, u_e));
                }
            }
        }
        add_cohesive_terms_(u_e, nullptr, nullptr, true);
    }

    /// Discards the trial of every bulk material point. The cohesive states change only in
    /// commit, so they hold their committed values already.
    void revert()
    {
        has_trial_u_ = false;
        points_.revert();
    }

    /// Local PETSc indices of the element DOFs, in slot order.
    ///
    /// \throws fall_n::Error of kind usage before index_dofs(), which Model::setup() calls
    [[nodiscard]] const std::vector<PetscInt>& dofs() const
    {
        if (dof_indices_.empty()) {
            throw Error{ErrorKind::usage,
                        "fall_n::xfem::Continuum: the element has no indices of unknowns yet; "
                        "Model::setup() gives them, or index_dofs(map) of an element outside a "
                        "model"};
        }
        return dof_indices_;
    }

    /// Crack plane proposed by the largest principal strain over the Gauss points at u_local.
    ///
    /// The strain is the one of the formulation, with the shears halved into a tensor. The
    /// plane passes through the Gauss point with the largest eigenvalue, normal to its
    /// eigenvector.
    [[nodiscard]] CrackCandidate propose_crack(petsc::DofField u_local)
    {
        CrackCandidate best{};
        const auto u_e = gather(u_local);
        for (std::size_t gp = 0; gp < num_points(); ++gp) {
            const auto kin = point_kinematics_(gp, u_e);
            const Eigen::Matrix3d eps = strain_tensor_(kin.strain);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver{eps};
            if (solver.info() != Eigen::Success) {
                continue;
            }
            const double value = solver.eigenvalues()[2];
            if (!std::isfinite(value)) {
                continue;
            }
            if (!best.valid || value > best.principal_strain) {
                Eigen::Vector3d normal = solver.eigenvectors().col(2);
                if (normal.squaredNorm() <= 1.0e-20) {
                    normal = Eigen::Vector3d::UnitZ();
                }
                best.valid = true;
                best.principal_strain = value;
                best.point = gauss_position_(gp);
                best.normal = normal.normalized();
            }
        }
        return best;
    }
};

} // namespace fall_n::xfem
