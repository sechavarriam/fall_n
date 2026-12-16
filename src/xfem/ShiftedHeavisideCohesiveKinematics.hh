#ifndef FALL_N_XFEM_SHIFTED_HEAVISIDE_COHESIVE_KINEMATICS_HH
#define FALL_N_XFEM_SHIFTED_HEAVISIDE_COHESIVE_KINEMATICS_HH

#include "ShiftedHeavisideKinematicPolicy.hh"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::xfem {

enum class SurfaceMeasure {
    reference,
    corotated,
    current
};

enum class TractionMeasure {
    reference_nominal,
    current_spatial,
    audit_dual
};

struct AreaMap {
    Eigen::Vector3d reference_normal = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    double area_ratio{1.0};
    SurfaceMeasure measure{
        SurfaceMeasure::
            reference};
    bool geometric_tangent_is_complete{true};
    bool finite_measure_guard_required{false};
};

struct AreaMapDerivative {
    Eigen::Vector3d d_normal =
        Eigen::Vector3d::Zero();
    double d_area_ratio{0.0};
    bool includes_surface_measure_derivative{true};
};

struct TractionFrame {
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    double area_ratio{1.0};
    TractionMeasure measure{
        TractionMeasure::current_spatial};
    bool uses_reference_surface{false};
    bool audits_dual_work{false};
};

struct ShiftedHeavisideCohesiveSurfaceWorkAudit {
    double reference_work_density{0.0};
    double spatial_work_density{0.0};
    double absolute_gap{0.0};
    double relative_gap{0.0};
};

[[nodiscard]] constexpr std::array<util::Label<SurfaceMeasure>, 3> labels(SurfaceMeasure) noexcept
{
    using enum SurfaceMeasure;
    return {{{reference, "reference_area_reference_normal"},
             {corotated, "corotated_reference_area"},
             {current, "nanson_current_area"}}};
}
static_assert(util::is_complete(labels(SurfaceMeasure{})));

[[nodiscard]] constexpr std::string_view to_string(SurfaceMeasure kind) noexcept
{
    return util::to_string(kind);
}

[[nodiscard]] constexpr std::array<util::Label<TractionMeasure>, 3> labels(TractionMeasure) noexcept
{
    using enum TractionMeasure;
    return {{{reference_nominal, "reference_nominal"},
             {current_spatial, "current_spatial"},
             {audit_dual, "audit_dual"}}};
}
static_assert(util::is_complete(labels(TractionMeasure{})));

[[nodiscard]] constexpr std::string_view to_string(TractionMeasure kind) noexcept
{
    return util::to_string(kind);
}

[[nodiscard]] inline Eigen::Vector3d normalized_cohesive_normal(
    const Eigen::Vector3d& raw_normal)
{
    const double norm = raw_normal.norm();
    if (!(norm > 0.0)) {
        throw std::invalid_argument(
            "Shifted-Heaviside cohesive surface needs a non-zero normal.");
    }
    return raw_normal / norm;
}

[[nodiscard]] inline TractionFrame
select_frame(
    TractionMeasure kind,
    const AreaMap& surface)
{
    const auto normalized_reference =
        normalized_cohesive_normal(surface.reference_normal);

    if (kind ==
        TractionMeasure::reference_nominal) {
        return {
            .normal = normalized_reference,
            .area_ratio = 1.0,
            .measure = kind,
            .uses_reference_surface = true,
            .audits_dual_work = false};
    }
    if (kind == TractionMeasure::audit_dual) {
        return {
            .normal = normalized_reference,
            .area_ratio = 1.0,
            .measure = kind,
            .uses_reference_surface = true,
            .audits_dual_work = true};
    }
    return {
        .normal = normalized_cohesive_normal(surface.normal),
        .area_ratio = surface.area_ratio,
        .measure = kind,
        .uses_reference_surface = false,
        .audits_dual_work = false};
}

[[nodiscard]] inline ShiftedHeavisideCohesiveSurfaceWorkAudit
evaluate_shifted_heaviside_cohesive_surface_work_audit(
    const Eigen::Vector3d& reference_traction,
    const Eigen::Vector3d& spatial_traction,
    const Eigen::Vector3d& virtual_jump,
    double spatial_area_scale)
{
    const double reference_work = reference_traction.dot(virtual_jump);
    const double spatial_work =
        std::max(spatial_area_scale, 0.0) *
        spatial_traction.dot(virtual_jump);
    const double gap = spatial_work - reference_work;
    const double scale =
        std::max({1.0, std::abs(reference_work), std::abs(spatial_work)});
    return {
        .reference_work_density = reference_work,
        .spatial_work_density = spatial_work,
        .absolute_gap = std::abs(gap),
        .relative_gap = std::abs(gap) / scale};
}

[[nodiscard]] inline AreaMapDerivative
nanson_derivative(
    const Eigen::Vector3d& reference_normal,
    const kin::Evaluation<3>& gp,
    const Eigen::Matrix3d& dF)
{
    const Eigen::Vector3d n0 = normalized_cohesive_normal(reference_normal);
    if (!(gp.detF > 0.0)) {
        throw std::runtime_error(
            "Shifted-Heaviside Nanson differential received det(F) <= 0.");
    }

    const Eigen::Matrix3d F_inv = gp.F.matrix().inverse();
    const Eigen::Matrix3d F_inv_T = F_inv.transpose();
    const Eigen::Vector3d area_vector = gp.detF * F_inv_T * n0;
    const double area_scale = area_vector.norm();
    if (!(area_scale > 0.0)) {
        throw std::runtime_error(
            "Shifted-Heaviside Nanson differential produced zero area.");
    }

    const Eigen::Vector3d normal = area_vector / area_scale;
    const double dJ = gp.detF * (F_inv * dF).trace();
    const Eigen::Matrix3d dF_inv_T = -F_inv_T * dF.transpose() * F_inv_T;
    const Eigen::Vector3d d_area_vector =
        dJ * F_inv_T * n0 + gp.detF * dF_inv_T * n0;
    const double d_area_scale = normal.dot(d_area_vector);
    const Eigen::Vector3d d_normal =
        (Eigen::Matrix3d::Identity() - normal * normal.transpose()) *
        d_area_vector / area_scale;

    return {
        .d_normal = d_normal,
        .d_area_ratio = d_area_scale,
        .includes_surface_measure_derivative = true};
}

template <typename KinematicPolicy>
    requires Formulation<KinematicPolicy>
[[nodiscard]] inline AreaMapDerivative
evaluate_shifted_heaviside_cohesive_surface_differential(
    const Eigen::Vector3d& reference_normal,
    const kin::Evaluation<3>& gp,
    const Eigen::Matrix3d& dF)
{
    if constexpr (std::same_as<KinematicPolicy,
                               kin::TotalLagrangian> ||
                  std::same_as<KinematicPolicy,
                               kin::UpdatedLagrangian>) {
        return nanson_derivative(
            reference_normal,
            gp,
            dF);
    } else {
        (void)reference_normal;
        (void)gp;
        (void)dF;
        return {
            .d_normal = Eigen::Vector3d::Zero(),
            .d_area_ratio = 0.0,
            .includes_surface_measure_derivative = false};
    }
}

template <typename KinematicPolicy>
    requires Formulation<KinematicPolicy>
[[nodiscard]] inline AreaMap
map_area(
    const Eigen::Vector3d& reference_normal,
    const kin::Evaluation<3>& gp)
{
    const Eigen::Vector3d n0 = normalized_cohesive_normal(reference_normal);

    if constexpr (std::same_as<KinematicPolicy, kin::detail::Corotational>) {
        const Eigen::Vector3d n =
            gp.rotation.matrix() * n0;
        return {
            .reference_normal = n0,
            .normal = normalized_cohesive_normal(n),
            .area_ratio = 1.0,
            .measure = SurfaceMeasure::
                corotated,
            .geometric_tangent_is_complete = false,
            .finite_measure_guard_required = false};
    } else if constexpr (std::same_as<KinematicPolicy,
                                      kin::TotalLagrangian> ||
                         std::same_as<KinematicPolicy,
                                      kin::UpdatedLagrangian>) {
        if (!(gp.detF > 0.0)) {
            throw std::runtime_error(
                "Shifted-Heaviside finite cohesive surface received det(F) <= 0.");
        }
        const Eigen::Vector3d area_vector =
            gp.detF * gp.F.matrix().inverse().transpose() * n0;
        const double area_scale = area_vector.norm();
        if (!(area_scale > 0.0)) {
            throw std::runtime_error(
                "Shifted-Heaviside finite cohesive surface produced zero area.");
        }
        return {
            .reference_normal = n0,
            .normal = area_vector / area_scale,
            .area_ratio = area_scale,
            .measure = SurfaceMeasure::
                current,
            .geometric_tangent_is_complete = false,
            .finite_measure_guard_required = true};
    } else {
        return {
            .reference_normal = n0,
            .normal = n0,
            .area_ratio = 1.0,
            .measure = SurfaceMeasure::
                reference,
            .geometric_tangent_is_complete = true,
            .finite_measure_guard_required = false};
    }
}

} // namespace fall_n::xfem

#endif // FALL_N_XFEM_SHIFTED_HEAVISIDE_COHESIVE_KINEMATICS_HH
