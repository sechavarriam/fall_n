#ifndef FALL_N_XFEM_SHIFTED_HEAVISIDE_SOLID_ELEMENT_HH
#define FALL_N_XFEM_SHIFTED_HEAVISIDE_SOLID_ELEMENT_HH

#include "CohesiveCrackLaw.hh"
#include "ShiftedHeavisideCohesiveKinematics.hh"
#include "ShiftedHeavisideKinematicPolicy.hh"
#include "XFEMDofManager.hh"
#include "XFEMEnrichment.hh"

#include "../continuum/FormulationScopeAudit.hh"
#include <fall_n/kin.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/Material.hh>
#include "../model/MaterialPoint.hh"
#include <fall_n/mat/CrackRecord.hh>

#include <Eigen/Dense>
#include <petsc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace fall_n::xfem {

struct ShiftedHeavisideSolidOptions {
    double cut_tolerance{1.0e-12};
    double minimum_area_measure{1.0e-14};
    enum class CohesiveSurfaceTangentMode {
        frozen_surface_frame,
        nanson_geometric_surface_frame,
        finite_difference_surface_frame
    };
    CohesiveSurfaceTangentMode cohesive_surface_tangent_mode{
        CohesiveSurfaceTangentMode::frozen_surface_frame};
    ShiftedHeavisideCohesiveTractionMeasureKind
        cohesive_traction_measure_kind{
            ShiftedHeavisideCohesiveTractionMeasureKind::current_spatial};
    double cohesive_surface_tangent_relative_step{1.0e-6};
    double cohesive_surface_tangent_absolute_step{1.0e-9};
    double cohesive_surface_normal_tangent_step{1.0e-7};
};

[[nodiscard]] constexpr std::array<util::Label<ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode>, 3> labels(ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode) noexcept
{
    using enum ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode;
    return {{{frozen_surface_frame, "frozen_surface_frame"},
             {nanson_geometric_surface_frame, "nanson_geometric_surface_frame"},
             {finite_difference_surface_frame, "finite_difference_surface_frame"}}};
}
static_assert(util::is_complete(labels(ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode{})));

[[nodiscard]] constexpr std::string_view to_string(ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode mode) noexcept
{
    return util::to_string(mode);
}

struct XFEMPrincipalStrainPlaneCandidate {
    bool valid{false};
    double principal_strain{0.0};
    Eigen::Vector3d point{Eigen::Vector3d::Zero()};
    Eigen::Vector3d normal{Eigen::Vector3d::UnitZ()};
};

struct XFEMEnrichedCellIntegrationAudit {
    int plane_id{0};
    int sequence_id{0};
    std::string_view status{"unknown"};
    double total_volume{0.0};
    double gauss_positive_volume{0.0};
    double gauss_negative_volume{0.0};
    double reference_positive_volume{0.0};
    double reference_negative_volume{0.0};
    double positive_volume_relative_error{0.0};
    double interface_area{0.0};
    int positive_gauss_points{0};
    int negative_gauss_points{0};
    int interface_gauss_points{0};
};

// Small-strain solid XFEM element with shifted-Heaviside enrichment.
//
// Unknown layout per enriched host node:
//   [u_x, u_y, u_z, a1_x, a1_y, a1_z, a2_x, ...]
//
// The regular volumetric operator uses
//   u_h = sum_I N_I u_I
//       + sum_p sum_I N_I (H_p(x) - H_p(x_I)) a_{pI},
// while the cohesive crack surface receives the distributional part through
//   [[u]]_p = 2 sum_I N_I a_{pI}.
//
// This class is intentionally separate from ContinuumElement so the standard
// hot path remains compact and so XFEM-specific costs are paid only by XFEM
// models.  It supports one or more planar shifted-Heaviside discontinuities
// with arbitrary normals; each plane receives its own enriched vector block
// and its own cohesive-surface state.
template <typename MaterialPolicy,
          typename KinematicPolicy = kin::SmallStrain>
    requires ShiftedHeavisideKinematicPolicy<KinematicPolicy>
class ShiftedHeavisideSolidElement {
public:
    using kinematic_policy_type = KinematicPolicy;
    using MaterialT = Material<MaterialPolicy>;
    using MaterialPointT = elem::MaterialPoint<MaterialPolicy>;
    using StateVariableT = typename MaterialPolicy::StateVariableT;

    struct InternalState {
        std::vector<MaterialPointT> material_points{};
        std::vector<std::vector<CohesiveCrackState>> cohesive_states{};
        std::vector<XFEMCrackPlane> crack_planes{};
    };

    static constexpr std::size_t dim = 3;
    static constexpr std::size_t standard_dofs = dim;
    static constexpr kin::ElementFamilyKind element_family_kind =
        kin::ElementFamilyKind::continuum_solid_3d;
    static constexpr kin::FormulationKind formulation_kind =
        kin::KinematicFormulationTraits<KinematicPolicy>::
            kind;
    static constexpr kin::FamilyFormulationAuditScope
        family_formulation_audit_scope =
            kin::KinematicFormulationTraits<
                KinematicPolicy>::family_audit_scope;

private:
    struct DofSlot {
        std::size_t node{0};
        std::size_t component{0};
        bool enriched{false};
        std::size_t plane{std::numeric_limits<std::size_t>::max()};
        double node_heaviside{0.0};
    };

    struct SurfacePoint {
        std::array<double, 3> xi{};
        double weight_area{0.0};
    };

    static constexpr std::size_t no_plane_ =
        std::numeric_limits<std::size_t>::max();

    mesh::Cell<dim>* geometry_{nullptr};
    std::vector<MaterialPointT> material_points_{};
    std::vector<PlaneCrackLevelSet> cracks_{};
    std::vector<XFEMCrackPlane> crack_planes_{};
    BilinearCohesiveLawParameters cohesive_{};
    ShiftedHeavisideSolidOptions options_{};
    std::vector<std::vector<std::uint8_t>> enriched_local_nodes_by_plane_{};
    std::vector<std::vector<CohesiveCrackState>> cohesive_state_by_plane_{};

    std::vector<DofSlot> dof_slots_{};
    std::vector<PetscInt> dof_indices_{};
    bool dofs_cached_{false};
    mutable std::vector<std::vector<double>>
        plane_side_volume_scales_cache_{};
    mutable std::vector<double> bulk_weight_scales_cache_{};
    mutable bool bulk_weight_scales_cached_{false};
    // Densidad de masa [fuerza·s²/longitud⁴] para la dinamica; 0 = sin masa
    // (misma convencion que ContinuumElement::density_).
    double density_{0.0};

    [[nodiscard]] bool is_cut_by_plane_(std::size_t plane) const
    {
        if (plane >= cracks_.size()) {
            return false;
        }
        if (plane < crack_planes_.size() && !crack_planes_[plane].active) {
            return false;
        }
        const auto& crack = cracks_[plane];
        bool has_positive = false;
        bool has_negative = false;
        bool has_interface = false;
        for (std::size_t i = 0; i < num_nodes(); ++i) {
            const auto x = node_position_(i);
            switch (crack.side(x, options_.cut_tolerance)) {
                case HeavisideSide::positive:
                    has_positive = true;
                    break;
                case HeavisideSide::negative:
                    has_negative = true;
                    break;
                case HeavisideSide::on_interface:
                    has_interface = true;
                    break;
            }
        }
        return (has_positive && has_negative) ||
               (has_interface && (has_positive || has_negative));
    }

    [[nodiscard]] static std::vector<XFEMCrackPlane>
    make_legacy_crack_planes_(const std::vector<PlaneCrackLevelSet>& cracks)
    {
        std::vector<XFEMCrackPlane> planes;
        planes.reserve(cracks.size());
        for (std::size_t i = 0; i < cracks.size(); ++i) {
            planes.emplace_back(cracks[i],
                                static_cast<int>(i + 1),
                                static_cast<int>(i + 1),
                                XFEMCrackPlaneSource::legacy,
                                0,
                                0.0,
                                true);
        }
        return planes;
    }

    [[nodiscard]] Eigen::Vector3d node_position_(std::size_t i) const
    {
        const auto& p = geometry_->node_point(i);
        return {p.coord(0), p.coord(1), p.coord(2)};
    }

    void initialize_material_sites_(MaterialT prototype)
    {
        material_points_.clear();
        material_points_.reserve(geometry_->num_points());
        for (std::size_t i = 0; i < geometry_->num_points(); ++i) {
            material_points_.emplace_back(prototype);
        }
        bind_integration_points();
    }

    void initialize_enrichment_mask_()
    {
        enriched_local_nodes_by_plane_.assign(
            cracks_.size(), std::vector<std::uint8_t>(num_nodes(), 0));
        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            if (!is_cut_by_plane_(plane)) {
                continue;
            }
            for (auto& flag : enriched_local_nodes_by_plane_[plane]) {
                flag = 1;
            }
        }
    }

    [[nodiscard]] bool has_enrichment_() const noexcept
    {
        return std::ranges::any_of(
            enriched_local_nodes_by_plane_,
            [](const auto& plane_mask) {
                return std::ranges::any_of(
                    plane_mask,
                    [](std::uint8_t flag) { return flag != 0; });
            });
    }

    [[nodiscard]] bool node_has_any_enrichment_(
        std::size_t node) const noexcept
    {
        return std::ranges::any_of(
            enriched_local_nodes_by_plane_,
            [node](const auto& plane_mask) {
                return node < plane_mask.size() && plane_mask[node] != 0;
            });
    }

    [[nodiscard]] bool node_has_plane_enrichment_(
        std::size_t plane,
        std::size_t node) const noexcept
    {
        return plane < enriched_local_nodes_by_plane_.size() &&
               node < enriched_local_nodes_by_plane_[plane].size() &&
               enriched_local_nodes_by_plane_[plane][node] != 0;
    }

    void collect_dof_indices_()
    {
        dof_slots_.clear();
        dof_indices_.clear();
        dof_slots_.reserve(num_nodes() * (1 + cracks_.size()) * dim);
        dof_indices_.reserve(num_nodes() * (1 + cracks_.size()) * dim);

        for (std::size_t node = 0; node < num_nodes(); ++node) {
            const auto node_dofs = geometry_->node(node).dofs();
            if (node_dofs.size() < dim) {
                throw std::runtime_error(
                    "XFEM solid found a node with fewer than three displacement DOFs.");
            }
            for (std::size_t c = 0; c < dim; ++c) {
                dof_slots_.push_back({node, c, false, no_plane_, 0.0});
                dof_indices_.push_back(node_dofs[c]);
            }
            if (!node_has_any_enrichment_(node)) {
                continue;
            }
            if (node_dofs.size() <
                shifted_heaviside_total_dofs<dim>(cracks_.size())) {
                throw std::runtime_error(
                    "XFEM solid enriched node does not expose enriched PETSc DOFs.");
            }
            for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
                if (!node_has_plane_enrichment_(plane, node)) {
                    continue;
                }
                const double h_node = signed_heaviside(
                    cracks_[plane].signed_distance(node_position_(node)),
                    options_.cut_tolerance);
                for (std::size_t c = 0; c < dim; ++c) {
                    dof_slots_.push_back({node, c, true, plane, h_node});
                    dof_indices_.push_back(
                        node_dofs[shifted_heaviside_enriched_component<dim>(
                            plane,
                            c)]);
                }
            }
        }
        dofs_cached_ = true;
    }

    void ensure_dof_cache_()
    {
        if (!dofs_cached_) {
            collect_dof_indices_();
        }
    }

    [[nodiscard]] Eigen::Matrix<double, Eigen::Dynamic, 3>
    physical_gradients_(const std::array<double, 3>& xi) const
    {
        return kin::material_gradients<dim>(
            geometry_,
            num_nodes(),
            xi);
    }

    [[nodiscard]] Eigen::Matrix<double, 6, Eigen::Dynamic>
    shifted_heaviside_B_(const std::array<double, 3>& xi) const
    {
        const auto grad = physical_gradients_(xi);
        const auto x = mapped_point_(xi);
        auto slot_at = [&](std::size_t local_col) {
            const auto& slot = dof_slots_[local_col];
            double scale = 1.0;
            if (slot.enriched && slot.plane < cracks_.size()) {
                const double h_x = signed_heaviside(
                    cracks_[slot.plane].signed_distance(x),
                    options_.cut_tolerance);
                scale = h_x - slot.node_heaviside;
            }
            return ShiftedHeavisideKinematicSlot{
                .node = slot.node,
                .component = slot.component,
                .enrichment_scale = scale};
        };
        return compute_shifted_heaviside_B_from_slot_provider<dim>(
            grad,
            dof_slots_.size(),
            slot_at);
    }

    [[nodiscard]] kin::Evaluation<dim> shifted_heaviside_kinematics_(
        const std::array<double, 3>& xi,
        const Eigen::VectorXd& u_e) const
    {
        const auto grad = physical_gradients_(xi);
        const auto x = mapped_point_(xi);
        auto slot_at = [&](std::size_t local_col) {
            const auto& slot = dof_slots_[local_col];
            double scale = 1.0;
            if (slot.enriched && slot.plane < cracks_.size()) {
                const double h_x = signed_heaviside(
                    cracks_[slot.plane].signed_distance(x),
                    options_.cut_tolerance);
                scale = h_x - slot.node_heaviside;
            }
            return ShiftedHeavisideKinematicSlot{
                .node = slot.node,
                .component = slot.component,
                .enrichment_scale = scale};
        };
        return evaluate_shifted_heaviside_kinematics_from_slot_provider<
            KinematicPolicy,
            dim>(
            grad,
            dof_slots_.size(),
            slot_at,
            u_e);
    }

    [[nodiscard]] Eigen::Matrix3d
    shifted_heaviside_deformation_gradient_direction_(
        const std::array<double, 3>& xi,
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
            const double h_x = signed_heaviside(
                cracks_[slot.plane].signed_distance(x),
                options_.cut_tolerance);
            scale = h_x - slot.node_heaviside;
        }
        for (std::size_t j = 0; j < dim; ++j) {
            dF(static_cast<Eigen::Index>(slot.component),
               static_cast<Eigen::Index>(j)) =
                scale *
                grad(static_cast<Eigen::Index>(slot.node),
                     static_cast<Eigen::Index>(j));
        }
        return dF;
    }

    [[nodiscard]] Eigen::Vector3d mapped_point_(
        const std::array<double, 3>& xi) const
    {
        const auto p = geometry_->position(
            std::span<const double>{xi.data(), xi.size()});
        return {p[0], p[1], p[2]};
    }

    [[nodiscard]] std::optional<std::array<double, 3>>
    reference_coordinates_for_physical_(const Eigen::Vector3d& target) const
    {
        std::array<double, 3> xi{0.0, 0.0, 0.0};
        for (int iter = 0; iter < 12; ++iter) {
            const auto mapped = geometry_->position(
                std::span<const double>{xi.data(), xi.size()});
            const Eigen::Vector3d x{mapped[0], mapped[1], mapped[2]};
            const Eigen::Vector3d residual = x - target;
            if (residual.norm() < 1.0e-11) {
                return xi;
            }
            const auto J = geometry_->jacobian(
                std::span<const double>{xi.data(), xi.size()});
            if (J.cols() != 3) {
                return std::nullopt;
            }
            const Eigen::Vector3d delta =
                J.colPivHouseholderQr().solve(residual);
            if (!delta.allFinite()) {
                return std::nullopt;
            }
            for (std::size_t i = 0; i < 3; ++i) {
                xi[i] -= delta[static_cast<Eigen::Index>(i)];
                xi[i] = std::clamp(xi[i], -1.25, 1.25);
            }
        }

        const auto mapped = geometry_->position(
            std::span<const double>{xi.data(), xi.size()});
        const Eigen::Vector3d x{mapped[0], mapped[1], mapped[2]};
        if ((x - target).norm() < 1.0e-8) {
            return xi;
        }
        return std::nullopt;
    }

    [[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>>
    candidate_edges_() const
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

        // Perimetro GEOMETRICO por cara. face_node_indices entrega los
        // nodos en orden tensorial (no de perimetro): emparejar
        // consecutivos en ese orden fabricaba DIAGONALES de cara y omitia
        // aristas reales, de modo que el poligono de traza quedaba
        // inscrito (p. ej. el rombo de area 1/2 en el corte horizontal de
        // un hex8). Aqui se excluyen los nodos interiores de la cara y el
        // resto se ordena por angulo alrededor del centroide de la cara;
        // los pares consecutivos son cuerdas del perimetro verdadero
        // (aristas en hex8; semi-aristas corner-mid en hex27).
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
            if (rmax <= options_.cut_tolerance) {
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
                    continue;  // nodo interior de la cara (p. ej. centro)
                }
                ring.emplace_back(std::atan2(r.dot(t2), r.dot(t1)), n);
            }
            if (ring.size() < 3) {
                continue;
            }
            std::ranges::sort(ring, {},
                              &std::pair<double, std::size_t>::first);
            for (std::size_t i = 0; i < ring.size(); ++i) {
                add_edge(ring[i].second,
                         ring[(i + 1) % ring.size()].second);
            }
        }

        if (edges.empty() && num_nodes() == 8) {
            static constexpr std::array<std::pair<std::size_t, std::size_t>,
                                        12>
                hex8_edges{{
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

    [[nodiscard]] std::vector<SurfacePoint> crack_surface_points_(
        std::size_t plane) const
    {
        if (plane >= cracks_.size()) {
            return {};
        }
        if (!std::ranges::any_of(enriched_local_nodes_by_plane_[plane],
                                 [](std::uint8_t f) { return f != 0; })) {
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
            const bool a_on = std::abs(da) <= options_.cut_tolerance;
            const bool b_on = std::abs(db) <= options_.cut_tolerance;
            if (a_on) {
                add_unique(xa);
            }
            if (b_on) {
                add_unique(xb);
            }
            if ((da < -options_.cut_tolerance &&
                 db > options_.cut_tolerance) ||
                (da > options_.cut_tolerance &&
                 db < -options_.cut_tolerance)) {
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
            tangent_1 =
                crack.normal.cross(Eigen::Vector3d::UnitX()).normalized();
        } else {
            tangent_1 =
                crack.normal.cross(Eigen::Vector3d::UnitY()).normalized();
        }
        const Eigen::Vector3d tangent_2 =
            crack.normal.cross(tangent_1).normalized();

        std::ranges::sort(
            polygon,
            [&](const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
                const Eigen::Vector3d ra = a - centroid;
                const Eigen::Vector3d rb = b - centroid;
                const double aa =
                    std::atan2(ra.dot(tangent_2), ra.dot(tangent_1));
                const double ab =
                    std::atan2(rb.dot(tangent_2), rb.dot(tangent_1));
                return aa < ab;
            });

        std::vector<SurfacePoint> surface;
        surface.reserve(3 * polygon.size());
        static constexpr std::array<std::array<double, 3>, 3> bary{{
            {2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0},
            {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0},
            {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0},
        }};
        // Abanico centroidal completo: n cuñas (c, p_i, p_{i+1 mod n}).
        // El lazo previo (i = 1 .. n-2 con apice centroidal) heredaba los
        // limites del abanico por vertice y omitia dos cuñas, de modo que
        // la superficie cohesiva integraba (n-2)/n del poligono de traza.
        for (std::size_t i = 0; i < polygon.size(); ++i) {
            const Eigen::Vector3d p0 = centroid;
            const Eigen::Vector3d p1 = polygon[i];
            const Eigen::Vector3d p2 = polygon[(i + 1) % polygon.size()];
            const double area = 0.5 * (p1 - p0).cross(p2 - p0).norm();
            if (area <= options_.minimum_area_measure) {
                continue;
            }
            for (const auto& b : bary) {
                const Eigen::Vector3d xq =
                    b[0] * p0 + b[1] * p1 + b[2] * p2;
                if (auto xi = reference_coordinates_for_physical_(xq)) {
                    surface.push_back({*xi, area / 3.0});
                }
            }
        }
        return surface;
    }

    void add_cohesive_terms_frozen_surface_frame_(
        const Eigen::VectorXd& u_e,
        Eigen::VectorXd* f_e,
        Eigen::MatrixXd* K_e,
        bool advance_state)
    {
        if (cohesive_state_by_plane_.size() != cracks_.size()) {
            cohesive_state_by_plane_.resize(cracks_.size());
        }

        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto surface = crack_surface_points_(plane);
            if (surface.empty()) {
                continue;
            }
            auto& cohesive_state = cohesive_state_by_plane_[plane];
            if (cohesive_state.size() != surface.size()) {
                cohesive_state.assign(surface.size(), {});
            }

            for (std::size_t qp = 0; qp < surface.size(); ++qp) {
                const auto& sp = surface[qp];
                Eigen::Vector3d jump = Eigen::Vector3d::Zero();

                std::vector<std::pair<std::size_t, double>> enriched_weights;
                enriched_weights.reserve(num_nodes());
                for (std::size_t node = 0; node < num_nodes(); ++node) {
                    if (!node_has_plane_enrichment_(plane, node)) {
                        continue;
                    }
                    const double N = geometry_->shape(
                        node,
                        std::span<const double>{sp.xi.data(),
                                                sp.xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }
                    enriched_weights.emplace_back(node, 2.0 * N);
                }

                for (std::size_t local_col = 0;
                     local_col < dof_slots_.size();
                     ++local_col) {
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

                const auto surface_kinematics =
                    evaluate_shifted_heaviside_cohesive_surface_kinematics<
                        KinematicPolicy>(
                        cracks_[plane].normal,
                        shifted_heaviside_kinematics_(sp.xi, u_e));
                const auto traction_measure =
                    select_shifted_heaviside_cohesive_traction_measure(
                        options_.cohesive_traction_measure_kind,
                        surface_kinematics);
                const double surface_weight =
                    sp.weight_area * traction_measure.area_scale;

                const auto split =
                    split_crack_jump(traction_measure.normal, jump);
                const auto response = evaluate_bilinear_cohesive_law(
                    cohesive_,
                    cohesive_state[qp],
                    traction_measure.normal,
                    split.normal_opening,
                    split.tangential_jump);

                if (advance_state) {
                    cohesive_state[qp] =
                        advance_bilinear_cohesive_state(response);
                }

                if (f_e != nullptr) {
                    for (std::size_t local_col = 0;
                         local_col < dof_slots_.size();
                         ++local_col) {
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
                            response.traction[
                                static_cast<Eigen::Index>(slot.component)];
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
                            (*K_e)(static_cast<Eigen::Index>(a),
                                   static_cast<Eigen::Index>(b)) +=
                                surface_weight * ca * cb *
                                response.tangent_stiffness(
                                    static_cast<Eigen::Index>(sa.component),
                                    static_cast<Eigen::Index>(sb.component));
                        }
                    }
                }
            }
        }
    }

    [[nodiscard]] Eigen::Matrix3d cohesive_traction_normal_tangent_(
        const Eigen::Vector3d& normal,
        const Eigen::Vector3d& jump,
        const CohesiveCrackState& state) const
    {
        const double h = std::max(
            options_.cohesive_surface_normal_tangent_step,
            1.0e-12);
        Eigen::Matrix3d tangent = Eigen::Matrix3d::Zero();
        for (Eigen::Index column = 0; column < 3; ++column) {
            Eigen::Vector3d direction = Eigen::Vector3d::Zero();
            direction[column] = 1.0;

            const Eigen::Vector3d n_plus =
                normalized_cohesive_normal(normal + h * direction);
            const Eigen::Vector3d n_minus =
                normalized_cohesive_normal(normal - h * direction);

            const auto split_plus = split_crack_jump(n_plus, jump);
            const auto response_plus = evaluate_bilinear_cohesive_law(
                cohesive_,
                state,
                n_plus,
                split_plus.normal_opening,
                split_plus.tangential_jump);

            const auto split_minus = split_crack_jump(n_minus, jump);
            const auto response_minus = evaluate_bilinear_cohesive_law(
                cohesive_,
                state,
                n_minus,
                split_minus.normal_opening,
                split_minus.tangential_jump);

            tangent.col(column) =
                (response_plus.traction - response_minus.traction) /
                (2.0 * h);
        }
        return tangent;
    }

    [[nodiscard]] Eigen::VectorXd cohesive_internal_force_vector_(
        const Eigen::VectorXd& u_e)
    {
        Eigen::VectorXd f_e = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(dof_indices_.size()));
        add_cohesive_terms_frozen_surface_frame_(
            u_e,
            &f_e,
            nullptr,
            false);
        return f_e;
    }

    [[nodiscard]] Eigen::MatrixXd cohesive_frozen_surface_tangent_(
        const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(dof_indices_.size()),
            static_cast<Eigen::Index>(dof_indices_.size()));
        add_cohesive_terms_frozen_surface_frame_(
            u_e,
            nullptr,
            &K_e,
            false);
        return K_e;
    }

    [[nodiscard]] Eigen::MatrixXd cohesive_nanson_geometric_surface_tangent_(
        const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = cohesive_frozen_surface_tangent_(u_e);
        if (cohesive_state_by_plane_.size() != cracks_.size()) {
            cohesive_state_by_plane_.resize(cracks_.size());
        }

        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto surface = crack_surface_points_(plane);
            if (surface.empty()) {
                continue;
            }
            auto& cohesive_state = cohesive_state_by_plane_[plane];
            if (cohesive_state.size() != surface.size()) {
                cohesive_state.assign(surface.size(), {});
            }

            for (std::size_t qp = 0; qp < surface.size(); ++qp) {
                const auto& sp = surface[qp];
                Eigen::Vector3d jump = Eigen::Vector3d::Zero();

                std::vector<std::pair<std::size_t, double>> enriched_weights;
                enriched_weights.reserve(num_nodes());
                for (std::size_t node = 0; node < num_nodes(); ++node) {
                    if (!node_has_plane_enrichment_(plane, node)) {
                        continue;
                    }
                    const double N = geometry_->shape(
                        node,
                        std::span<const double>{sp.xi.data(),
                                                sp.xi.size()});
                    if (std::abs(N) > 1.0e-14) {
                        enriched_weights.emplace_back(node, 2.0 * N);
                    }
                }

                for (std::size_t local_col = 0;
                     local_col < dof_slots_.size();
                     ++local_col) {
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

                const auto gp = shifted_heaviside_kinematics_(sp.xi, u_e);
                const auto surface_kinematics =
                    evaluate_shifted_heaviside_cohesive_surface_kinematics<
                        KinematicPolicy>(cracks_[plane].normal, gp);
                const auto traction_measure =
                    select_shifted_heaviside_cohesive_traction_measure(
                        options_.cohesive_traction_measure_kind,
                        surface_kinematics);
                const auto split =
                    split_crack_jump(traction_measure.normal, jump);
                const auto response = evaluate_bilinear_cohesive_law(
                    cohesive_,
                    cohesive_state[qp],
                    traction_measure.normal,
                    split.normal_opening,
                    split.tangential_jump);
                const Eigen::Matrix3d traction_normal_tangent =
                    cohesive_traction_normal_tangent_(
                        traction_measure.normal,
                        jump,
                        cohesive_state[qp]);

                for (std::size_t b = 0; b < dof_slots_.size(); ++b) {
                    if (traction_measure.uses_reference_surface) {
                        continue;
                    }
                    const auto surface_differential =
                        evaluate_shifted_heaviside_cohesive_surface_differential<
                            KinematicPolicy>(
                            cracks_[plane].normal,
                            gp,
                            shifted_heaviside_deformation_gradient_direction_(
                                sp.xi,
                                b));
                    if (!surface_differential
                             .includes_surface_measure_derivative) {
                        continue;
                    }
                    const Eigen::Vector3d dtraction =
                        traction_normal_tangent *
                        surface_differential.normal_directional_derivative;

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
                        const auto component =
                            static_cast<Eigen::Index>(sa.component);
                        K_e(row, col) +=
                            sp.weight_area * ca *
                            (surface_differential
                                     .area_scale_directional_derivative *
                                 response.traction[component] +
                             traction_measure.area_scale *
                                 dtraction[component]);
                    }
                }
            }
        }
        return K_e;
    }

    [[nodiscard]] Eigen::MatrixXd cohesive_finite_difference_surface_tangent_(
        const Eigen::VectorXd& u_e)
    {
        Eigen::MatrixXd K_e = cohesive_frozen_surface_tangent_(u_e);
        Eigen::VectorXd f0;
        try {
            f0 = cohesive_internal_force_vector_(u_e);
        } catch (const std::exception&) {
            return K_e;
        }
        if (!f0.allFinite()) {
            return K_e;
        }

        const double vector_scale =
            std::max(1.0, u_e.norm() /
                              std::sqrt(
                                  std::max<Eigen::Index>(u_e.size(), 1)));
        const double rel_step =
            std::max(options_.cohesive_surface_tangent_relative_step, 0.0);
        const double abs_step =
            std::max(options_.cohesive_surface_tangent_absolute_step, 0.0);

        auto force_or_empty = [&](const Eigen::VectorXd& trial) {
            try {
                Eigen::VectorXd f = cohesive_internal_force_vector_(trial);
                if (f.allFinite()) {
                    return f;
                }
            } catch (const std::exception&) {
            }
            return Eigen::VectorXd{};
        };

        for (Eigen::Index column = 0; column < u_e.size(); ++column) {
            const double h = std::max(
                abs_step,
                rel_step *
                    std::max({std::abs(u_e[column]), vector_scale, 1.0e-12}));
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

    void add_cohesive_terms_(
        const Eigen::VectorXd& u_e,
        Eigen::VectorXd* f_e,
        Eigen::MatrixXd* K_e,
        bool advance_state)
    {
        if (K_e != nullptr &&
            options_.cohesive_surface_tangent_mode ==
                ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode::
                    nanson_geometric_surface_frame) {
            add_cohesive_terms_frozen_surface_frame_(
                u_e,
                f_e,
                nullptr,
                advance_state);
            *K_e += cohesive_nanson_geometric_surface_tangent_(u_e);
            return;
        }

        if (K_e != nullptr &&
            options_.cohesive_surface_tangent_mode ==
                ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode::
                    finite_difference_surface_frame) {
            add_cohesive_terms_frozen_surface_frame_(
                u_e,
                f_e,
                nullptr,
                advance_state);
            *K_e += cohesive_finite_difference_surface_tangent_(u_e);
            return;
        }

        add_cohesive_terms_frozen_surface_frame_(
            u_e,
            f_e,
            K_e,
            advance_state);
    }

    // Stiffness at u_e with the bulk tangent bulk_tangent(gp, strain) and the
    // cohesive planes at their stored states.
    template <typename BulkTangent>
    [[nodiscard]] Eigen::MatrixXd assemble_tangent_(
        const Eigen::VectorXd& u_e,
        BulkTangent&& bulk_tangent)
    {
        ensure_dof_cache_();
        Eigen::MatrixXd K_e = Eigen::MatrixXd::Zero(
            static_cast<Eigen::Index>(dof_indices_.size()),
            static_cast<Eigen::Index>(dof_indices_.size()));
        const auto bulk_weight_scales = corrected_bulk_weight_scales_();

        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(ref_pt);
            const auto kin = shifted_heaviside_kinematics_(xi, u_e);
            const auto strain = strain_state_(kin.strain);
            const auto C = bulk_tangent(gp, strain);
            const auto C_assembly =
                kin::assembly_tangent_matrix<KinematicPolicy, dim>(
                    C,
                    kin);
            const double volume_factor =
                KinematicPolicy::is_spatial ? kin.detF : 1.0;
            K_e += bulk_weight_scales[gp] * w * Jdet * volume_factor *
                   (kin.B.transpose() * C_assembly * kin.B);
        }

        add_cohesive_terms_(u_e, nullptr, &K_e, false);
        return K_e;
    }

    [[nodiscard]] StateVariableT strain_state_(
        const Eigen::Matrix<double, 6, 1>& strain) const
    {
        StateVariableT out;
        out.set_components(strain);
        return out;
    }

    [[nodiscard]] static Eigen::Matrix3d strain_tensor_from_voigt_(
        const Eigen::Matrix<double, 6, 1>& strain) noexcept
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

    [[nodiscard]] double reference_side_volume_by_sampling_(
        std::size_t plane,
        bool positive_side,
        int samples_per_axis = 16) const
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
                    const std::array<double, 3> xi{
                        -1.0 + (static_cast<double>(i) + 0.5) * h,
                        -1.0 + (static_cast<double>(j) + 0.5) * h,
                        -1.0 + (static_cast<double>(k) + 0.5) * h};
                    const auto x = mapped_point_(xi);
                    const double phi = crack.signed_distance(x);
                    if ((positive_side && phi >= 0.0) ||
                        (!positive_side && phi < 0.0)) {
                        volume += h * h * h *
                                  geometry_->measure_density(
                                      std::span<const double>{xi.data(),
                                                              xi.size()});
                    }
                }
            }
        }
        return volume;
    }

    [[nodiscard]] std::vector<double> plane_side_volume_scales_(
        std::size_t plane) const
    {
        if (plane_side_volume_scales_cache_.size() != cracks_.size()) {
            plane_side_volume_scales_cache_.assign(cracks_.size(), {});
        }
        if (plane < plane_side_volume_scales_cache_.size() &&
            plane_side_volume_scales_cache_[plane].size() ==
                num_integration_points()) {
            return plane_side_volume_scales_cache_[plane];
        }

        std::vector<double> scales(num_integration_points(), 1.0);
        if (plane >= cracks_.size() || plane >= crack_planes_.size() ||
            !crack_planes_[plane].active || !is_cut_by_plane_(plane)) {
            if (plane < plane_side_volume_scales_cache_.size()) {
                plane_side_volume_scales_cache_[plane] = scales;
            }
            return scales;
        }

        const auto& crack = cracks_[plane];
        std::vector<int> side(num_integration_points(), 0);
        double raw_positive = 0.0;
        double raw_negative = 0.0;
        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double weight =
                geometry_->weight(gp) *
                geometry_->measure_density(ref_pt);
            const double phi = crack.signed_distance(mapped_point_(xi));
            if (phi > options_.cut_tolerance) {
                side[gp] = 1;
                raw_positive += weight;
            } else if (phi < -options_.cut_tolerance) {
                side[gp] = -1;
                raw_negative += weight;
            } else {
                raw_positive += 0.5 * weight;
                raw_negative += 0.5 * weight;
            }
        }

        const double reference_positive =
            reference_side_volume_by_sampling_(plane, true);
        const double reference_negative =
            reference_side_volume_by_sampling_(plane, false);
        const double scale = std::max(
            1.0e-14,
            1.0e-10 * (reference_positive + reference_negative));
        if (raw_positive <= scale || raw_negative <= scale) {
            if (plane < plane_side_volume_scales_cache_.size()) {
                plane_side_volume_scales_cache_[plane] = scales;
            }
            return scales;
        }

        const double positive_scale = reference_positive / raw_positive;
        const double negative_scale = reference_negative / raw_negative;
        if (!std::isfinite(positive_scale) || !std::isfinite(negative_scale) ||
            positive_scale <= 0.0 || negative_scale <= 0.0) {
            if (plane < plane_side_volume_scales_cache_.size()) {
                plane_side_volume_scales_cache_[plane] = scales;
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
        if (plane < plane_side_volume_scales_cache_.size()) {
            plane_side_volume_scales_cache_[plane] = scales;
        }
        return scales;
    }

    [[nodiscard]] std::vector<double>
    corrected_bulk_weight_scales_() const
    {
        if (bulk_weight_scales_cached_ &&
            bulk_weight_scales_cache_.size() == num_integration_points()) {
            return bulk_weight_scales_cache_;
        }
        std::vector<double> scales(num_integration_points(), 1.0);
        if (!has_enrichment_()) {
            bulk_weight_scales_cache_ = scales;
            bulk_weight_scales_cached_ = true;
            return scales;
        }
        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto plane_scales = plane_side_volume_scales_(plane);
            for (std::size_t gp = 0; gp < scales.size(); ++gp) {
                scales[gp] *= plane_scales[gp];
            }
        }
        bulk_weight_scales_cache_ = scales;
        bulk_weight_scales_cached_ = true;
        return scales;
    }

public:
    ShiftedHeavisideSolidElement() = delete;

    ShiftedHeavisideSolidElement(
        mesh::Cell<dim>* geometry,
        MaterialT material,
        PlaneCrackLevelSet crack,
        BilinearCohesiveLawParameters cohesive,
        ShiftedHeavisideSolidOptions options = {})
        : ShiftedHeavisideSolidElement(
              geometry,
              std::move(material),
              std::vector<PlaneCrackLevelSet>{std::move(crack)},
              std::move(cohesive),
              options)
    {
    }

    ShiftedHeavisideSolidElement(
        mesh::Cell<dim>* geometry,
        MaterialT material,
        std::vector<PlaneCrackLevelSet> cracks,
        BilinearCohesiveLawParameters cohesive,
        ShiftedHeavisideSolidOptions options = {})
        : ShiftedHeavisideSolidElement(
              geometry,
              std::move(material),
              make_legacy_crack_planes_(cracks),
              std::move(cohesive),
              options)
    {
    }

    ShiftedHeavisideSolidElement(
        mesh::Cell<dim>* geometry,
        MaterialT material,
        std::vector<XFEMCrackPlane> crack_planes,
        BilinearCohesiveLawParameters cohesive,
        ShiftedHeavisideSolidOptions options = {})
        : geometry_{geometry},
          crack_planes_{std::move(crack_planes)},
          cohesive_{std::move(cohesive)},
          options_{options}
    {
        if (geometry_ == nullptr) {
            throw std::invalid_argument(
                "ShiftedHeavisideSolidElement requires a geometry.");
        }
        if constexpr (MaterialPolicy::dim != dim) {
            throw std::invalid_argument(
                "ShiftedHeavisideSolidElement currently supports 3D materials.");
        }
        if (crack_planes_.empty()) {
            throw std::invalid_argument(
                "ShiftedHeavisideSolidElement requires at least one crack plane.");
        }
        cracks_.clear();
        cracks_.reserve(crack_planes_.size());
        for (auto& plane : crack_planes_) {
            if (plane.plane_id <= 0) {
                plane.plane_id = static_cast<int>(cracks_.size() + 1);
            }
            if (plane.sequence_id <= 0) {
                plane.sequence_id = plane.plane_id;
            }
            cracks_.push_back(plane.geometry);
        }
        initialize_material_sites_(std::move(material));
        initialize_enrichment_mask_();
    }

    constexpr const auto& material_points() const noexcept
    {
        return material_points_;
    }
    constexpr auto& material_points() noexcept { return material_points_; }

    [[nodiscard]] mesh::Cell<dim>* get_geometry() const noexcept
    {
        return geometry_;
    }

    [[nodiscard]] constexpr std::size_t num_nodes() const noexcept
    {
        return geometry_->num_nodes();
    }

    [[nodiscard]] constexpr std::size_t num_integration_points() const noexcept
    {
        return geometry_->num_points();
    }

    [[nodiscard]] constexpr PetscInt sieve_id() const noexcept
    {
        return geometry_->plex_id();
    }

    [[nodiscard]] bool is_cut_by_crack() const { return has_enrichment_(); }

    [[nodiscard]] bool plane_has_surface(std::size_t plane) const
    {
        return plane < cracks_.size() && !crack_surface_points_(plane).empty();
    }

    [[nodiscard]] XFEMEnrichedCellIntegrationAudit
    enriched_cell_integration_audit(std::size_t plane) const
    {
        XFEMEnrichedCellIntegrationAudit audit{};
        if (plane >= cracks_.size()) {
            audit.status = "missing_plane";
            return audit;
        }
        const auto& descriptor = crack_planes_[plane];
        audit.plane_id = descriptor.plane_id;
        audit.sequence_id = descriptor.sequence_id;
        if (!descriptor.active) {
            audit.status = "inactive";
            return audit;
        }

        const auto surface = crack_surface_points_(plane);
        for (const auto& sp : surface) {
            audit.interface_area += sp.weight_area;
        }

        const auto& crack = cracks_[plane];
        const auto volume_scales = plane_side_volume_scales_(plane);
        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double raw_weight =
                geometry_->weight(gp) *
                geometry_->measure_density(ref_pt);
            const double weight = raw_weight * volume_scales[gp];
            audit.total_volume += raw_weight;
            const double phi = crack.signed_distance(mapped_point_(xi));
            if (phi > options_.cut_tolerance) {
                audit.gauss_positive_volume += weight;
                ++audit.positive_gauss_points;
            } else if (phi < -options_.cut_tolerance) {
                audit.gauss_negative_volume += weight;
                ++audit.negative_gauss_points;
            } else {
                audit.gauss_positive_volume += 0.5 * weight;
                audit.gauss_negative_volume += 0.5 * weight;
                ++audit.interface_gauss_points;
            }
        }

        audit.reference_positive_volume =
            reference_side_volume_by_sampling_(plane, true);
        audit.reference_negative_volume =
            reference_side_volume_by_sampling_(plane, false);
        const double denom = std::max(1.0e-14, audit.total_volume);
        audit.positive_volume_relative_error =
            std::abs(audit.gauss_positive_volume -
                     audit.reference_positive_volume) /
            denom;

        if (!is_cut_by_plane_(plane)) {
            audit.status = "uncut";
        } else if (audit.interface_area <= options_.minimum_area_measure) {
            audit.status = "degenerated";
        } else {
            audit.status = "cut";
        }
        return audit;
    }

    [[nodiscard]] const std::vector<XFEMCrackPlane>& crack_planes()
        const noexcept
    {
        return crack_planes_;
    }

    [[nodiscard]] InternalState capture_internal_state() const
    {
        return InternalState{
            .material_points = material_points_,
            .cohesive_states = cohesive_state_by_plane_,
            .crack_planes = crack_planes_};
    }

    void restore_existing_plane_internal_state(const InternalState& state)
    {
        if (state.material_points.size() == material_points_.size()) {
            material_points_ = state.material_points;
            bind_integration_points();
        }

        std::vector<std::vector<CohesiveCrackState>> restored(
            crack_planes_.size());
        for (std::size_t new_plane = 0;
             new_plane < crack_planes_.size();
             ++new_plane) {
            for (std::size_t old_plane = 0;
                 old_plane < state.crack_planes.size();
                 ++old_plane) {
                if (state.crack_planes[old_plane].plane_id ==
                    crack_planes_[new_plane].plane_id) {
                    if (old_plane < state.cohesive_states.size()) {
                        restored[new_plane] =
                            state.cohesive_states[old_plane];
                    }
                    break;
                }
            }
        }
        cohesive_state_by_plane_ = std::move(restored);
    }

    [[nodiscard]] std::size_t active_crack_plane_count() const noexcept
    {
        return static_cast<std::size_t>(std::ranges::count_if(
            crack_planes_,
            [](const XFEMCrackPlane& plane) { return plane.active; }));
    }

    [[nodiscard]] int last_active_crack_plane_id() const noexcept
    {
        int last = 0;
        int last_sequence = std::numeric_limits<int>::min();
        for (const auto& plane : crack_planes_) {
            if (!plane.active) {
                continue;
            }
            if (plane.sequence_id >= last_sequence) {
                last_sequence = plane.sequence_id;
                last = plane.plane_id;
            }
        }
        return last;
    }

    [[nodiscard]] std::vector<mat::CrackRecord>
    collect_crack_records(Vec u_local)
    {
        std::vector<mat::CrackRecord> records;
        if (!has_enrichment_()) {
            return records;
        }

        ensure_dof_cache_();
        if (cohesive_state_by_plane_.size() != cracks_.size()) {
            cohesive_state_by_plane_.resize(cracks_.size());
        }
        const auto u_e = extract_element_dofs(u_local);

        for (std::size_t plane = 0; plane < cracks_.size(); ++plane) {
            const auto surface = crack_surface_points_(plane);
            if (surface.empty()) {
                continue;
            }
            auto& cohesive_state = cohesive_state_by_plane_[plane];
            if (cohesive_state.size() != surface.size()) {
                cohesive_state.assign(surface.size(), {});
            }
            records.reserve(records.size() + surface.size());

            for (std::size_t qp = 0; qp < surface.size(); ++qp) {
                const auto& sp = surface[qp];
                Eigen::Vector3d jump = Eigen::Vector3d::Zero();

                std::vector<std::pair<std::size_t, double>> enriched_weights;
                enriched_weights.reserve(num_nodes());
                for (std::size_t node = 0; node < num_nodes(); ++node) {
                    if (!node_has_plane_enrichment_(plane, node)) {
                        continue;
                    }
                    const double N = geometry_->shape(
                        node,
                        std::span<const double>{sp.xi.data(),
                                                sp.xi.size()});
                    if (std::abs(N) <= 1.0e-14) {
                        continue;
                    }
                    enriched_weights.emplace_back(node, 2.0 * N);
                }

                for (std::size_t local_col = 0;
                     local_col < dof_slots_.size();
                     ++local_col) {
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

                const auto surface_kinematics =
                    evaluate_shifted_heaviside_cohesive_surface_kinematics<
                        KinematicPolicy>(
                        cracks_[plane].normal,
                        shifted_heaviside_kinematics_(sp.xi, u_e));
                const auto traction_measure =
                    select_shifted_heaviside_cohesive_traction_measure(
                        options_.cohesive_traction_measure_kind,
                        surface_kinematics);
                const auto split =
                    split_crack_jump(traction_measure.normal, jump);
                const auto response = evaluate_bilinear_cohesive_law(
                    cohesive_,
                    cohesive_state[qp],
                    traction_measure.normal,
                    split.normal_opening,
                    split.tangential_jump);

                mat::CrackRecord record{};
                record.position = mapped_point_(sp.xi);
                record.displacement = jump;
                const auto& plane_descriptor = crack_planes_[plane];
                record.plane = plane_descriptor.plane_id;
                record.sequence = plane_descriptor.sequence_id;
                record.activation_step = plane_descriptor.activation_step;
                record.activation_time = plane_descriptor.activation_time;
                record.source = source_id(plane_descriptor.source);
                record.num_cracks = 1;
                record.normal_1 = traction_measure.normal;
                record.opening_1 = split.normal_opening;
                record.opening_max_1 = std::abs(split.normal_opening);
                record.closed_1 = split.normal_opening <= 0.0;
                record.damage = response.damage;
                record.damage_scalar_available = true;
                record.fracture_history_available = true;
                record.peak_normal =
                    response.traction.dot(traction_measure.normal);
                record.peak_shear =
                    (response.traction -
                     record.peak_normal * traction_measure.normal).norm();
                records.push_back(record);
            }
        }

        return records;
    }

    void bind_integration_points()
    {
        std::size_t count = 0;
        for (auto& point : material_points_) {
            point.bind_integration_point(geometry_->integration_points()[count++]);
        }
    }

    void set_num_dof_in_nodes() noexcept
    {
        for (std::size_t i = 0; i < num_nodes(); ++i) {
            auto& node = geometry_->node(i);
            const std::size_t required =
                node_has_any_enrichment_(i)
                    ? shifted_heaviside_total_dofs<dim>(cracks_.size())
                    : ShiftedHeavisideDofLayout<dim>::standard_dofs;
            if (node.num_dofs() < required) {
                node.set_num_dof(required);
            }
        }
    }

    [[nodiscard]] Eigen::VectorXd extract_element_dofs(Vec u_local)
    {
        ensure_dof_cache_();
        Eigen::VectorXd u_e(dof_indices_.size());
        VecGetValues(
            u_local,
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            u_e.data());
        return u_e;
    }

    [[nodiscard]] Eigen::VectorXd compute_internal_force_vector(
        const Eigen::VectorXd& u_e)
    {
        ensure_dof_cache_();
        Eigen::VectorXd f_e = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(dof_indices_.size()));
        const auto bulk_weight_scales = corrected_bulk_weight_scales_();

        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(ref_pt);
            const auto kin = shifted_heaviside_kinematics_(xi, u_e);
            const auto strain = strain_state_(kin.strain);
            const auto sigma = material_points_[gp].stress(strain);
            const auto sigma_assembly =
                kin::assembly_stress_voigt<KinematicPolicy, dim>(
                    sigma.components(),
                    kin);
            const double volume_factor =
                KinematicPolicy::is_spatial ? kin.detF : 1.0;
            f_e += bulk_weight_scales[gp] * w * Jdet * volume_factor *
                   (kin.B.transpose() * sigma_assembly);
        }

        add_cohesive_terms_(u_e, &f_e, nullptr, false);
        return f_e;
    }

    [[nodiscard]] Eigen::MatrixXd compute_tangent_stiffness_matrix(
        const Eigen::VectorXd& u_e)
    {
        return assemble_tangent_(
            u_e,
            [this](std::size_t gp, const StateVariableT& strain) {
                return material_points_[gp].tangent(strain);
            });
    }

    // Stiffness before any history, at u = 0: virgin bulk material and
    // cohesive planes that have not opened. The committed states are kept.
    [[nodiscard]] Eigen::MatrixXd initial_stiffness_matrix()
    {
        ensure_dof_cache_();
        // The cohesive states are created at first use, so an empty set stands
        // for planes without history.
        struct RestoreStates {
            std::vector<std::vector<CohesiveCrackState>>& target;
            std::vector<std::vector<CohesiveCrackState>> committed;
            ~RestoreStates() { target = std::move(committed); }
        } restore{cohesive_state_by_plane_,
                  std::exchange(cohesive_state_by_plane_, {})};
        const Eigen::VectorXd u_zero = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(dof_indices_.size()));
        return assemble_tangent_(
            u_zero,
            [this](std::size_t gp, const StateVariableT&) {
                return material_points_[gp].tangent();
            });
    }

    [[nodiscard]] Eigen::VectorXd compute_cohesive_internal_force_vector(
        const Eigen::VectorXd& u_e)
    {
        ensure_dof_cache_();
        return cohesive_internal_force_vector_(u_e);
    }

    [[nodiscard]] Eigen::MatrixXd compute_cohesive_tangent_stiffness_matrix(
        const Eigen::VectorXd& u_e)
    {
        ensure_dof_cache_();
        if (options_.cohesive_surface_tangent_mode ==
            ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode::
                nanson_geometric_surface_frame) {
            return cohesive_nanson_geometric_surface_tangent_(u_e);
        }
        if (options_.cohesive_surface_tangent_mode ==
            ShiftedHeavisideSolidOptions::CohesiveSurfaceTangentMode::
                finite_difference_surface_frame) {
            return cohesive_finite_difference_surface_tangent_(u_e);
        }
        return cohesive_frozen_surface_tangent_(u_e);
    }

    void compute_internal_forces(Vec u_local, Vec f_local)
    {
        auto u_e = extract_element_dofs(u_local);
        auto f_e = compute_internal_force_vector(u_e);
        VecSetValues(
            f_local,
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            f_e.data(),
            ADD_VALUES);
    }

    void inject_tangent_stiffness(Vec u_local, Mat J_mat)
    {
        auto u_e = extract_element_dofs(u_local);
        auto K_e = compute_tangent_stiffness_matrix(u_e);
        const Eigen::Matrix<double,
                            Eigen::Dynamic,
                            Eigen::Dynamic,
                            Eigen::RowMajor>
            K_row_major = K_e;
        MatSetValuesLocal(
            J_mat,
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            K_row_major.data(),
            ADD_VALUES);
    }

    void inject_K(Mat K)
    {
        auto K_e = initial_stiffness_matrix();
        const Eigen::Matrix<double,
                            Eigen::Dynamic,
                            Eigen::Dynamic,
                            Eigen::RowMajor>
            K_row_major = K_e;
        MatSetValuesLocal(
            K,
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            K_row_major.data(),
            ADD_VALUES);
    }

    // ── Masa consistente (dinamica) ──────────────────────────────────────
    //  M_e = rho · Σ_gp s_gp · w · |J| · ψᵀψ, con ψ la MISMA interpolacion por
    //  ranura que usa la cinematica del elemento (N_a para las ranuras
    //  estandar y N_a·(H(x) − H(x_a)) para las enriquecidas) y los mismos
    //  pesos de celda cortada s_gp que la rigidez tangente. Solo se acoplan
    //  ranuras de la misma componente. Sin densidad (rho <= 0) el elemento no
    //  aporta masa, como ContinuumElement. Permite usar el solido XFEM (y el
    //  modo continuo puro, con plano lejano) dentro de DynamicAnalysis.
    void set_density(double rho) noexcept { density_ = rho; }
    [[nodiscard]] double density() const noexcept { return density_; }

    [[nodiscard]] Eigen::MatrixXd compute_consistent_mass_matrix()
    {
        ensure_dof_cache_();
        const auto n = static_cast<Eigen::Index>(dof_indices_.size());
        Eigen::MatrixXd M_e = Eigen::MatrixXd::Zero(n, n);
        if (!(density_ > 0.0) || n == 0) {
            return M_e;
        }
        const auto bulk_weight_scales = corrected_bulk_weight_scales_();
        Eigen::VectorXd psi = Eigen::VectorXd::Zero(n);
        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const double w = geometry_->weight(gp);
            const double Jdet = geometry_->measure_density(ref_pt);
            const auto x = mapped_point_(xi);
            for (std::size_t col = 0; col < dof_slots_.size(); ++col) {
                const auto& slot = dof_slots_[col];
                double scale = 1.0;
                if (slot.enriched && slot.plane < cracks_.size()) {
                    const double h_x = signed_heaviside(
                        cracks_[slot.plane].signed_distance(x),
                        options_.cut_tolerance);
                    scale = h_x - slot.node_heaviside;
                }
                psi[static_cast<Eigen::Index>(col)] =
                    scale * geometry_->shape(
                                slot.node,
                                std::span<const double>{xi.data(), xi.size()});
            }
            const double factor =
                density_ * bulk_weight_scales[gp] * w * Jdet;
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

    void inject_mass(Mat M)
    {
        const auto M_e = compute_consistent_mass_matrix();
        if (M_e.size() == 0 || M_e.isZero()) {
            return;
        }
        const Eigen::Matrix<double,
                            Eigen::Dynamic,
                            Eigen::Dynamic,
                            Eigen::RowMajor>
            M_row_major = M_e;
        MatSetValuesLocal(
            M,
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            static_cast<PetscInt>(dof_indices_.size()),
            dof_indices_.data(),
            M_row_major.data(),
            ADD_VALUES);
    }

    void commit_material_state(Vec u_local)
    {
        auto u_e = extract_element_dofs(u_local);
        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const auto kin = shifted_heaviside_kinematics_(xi, u_e);
            const auto strain = strain_state_(kin.strain);
            material_points_[gp].commit(strain);
            material_points_[gp].set_strain(strain);
        }
        add_cohesive_terms_(u_e, nullptr, nullptr, true);
    }

    void revert_material_state()
    {
        for (auto& mp : material_points_) {
            mp.revert();
        }
    }

    [[nodiscard]] const std::vector<PetscInt>& get_dof_indices()
    {
        ensure_dof_cache_();
        return dof_indices_;
    }

    [[nodiscard]] XFEMPrincipalStrainPlaneCandidate
    max_principal_strain_plane_candidate(Vec u_local)
    {
        XFEMPrincipalStrainPlaneCandidate best{};
        const auto u_e = extract_element_dofs(u_local);
        for (std::size_t gp = 0; gp < num_integration_points(); ++gp) {
            const auto ref_pt = geometry_->xi(gp);
            std::array<double, 3> xi{ref_pt[0], ref_pt[1], ref_pt[2]};
            const auto kin = shifted_heaviside_kinematics_(xi, u_e);
            const Eigen::Matrix3d eps =
                strain_tensor_from_voigt_(kin.strain);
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
                best.point = mapped_point_(xi);
                best.normal = normal.normalized();
            }
        }
        return best;
    }
};

} // namespace fall_n::xfem

#endif // FALL_N_XFEM_SHIFTED_HEAVISIDE_SOLID_ELEMENT_HH
