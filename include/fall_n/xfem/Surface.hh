#pragma once

/// \file
/// Surface measure of a cohesive crack point of the XFEM solid: the crack normal and area ratio
/// of each kinematic formulation (reference, corotated, or Nanson's n da = det F F⁻ᵀ N dA), their
/// derivatives, the traction frame of the cohesive law and a comparison of reference and spatial
/// virtual work [BonetWood2008], [Wells2001_StrongDiscontinuityCohesive]. Experimental with
/// nonlinear kinematics.

#include <fall_n/Error.hh>
#include <fall_n/xfem/Formulation.hh>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <string_view>

#include <fall_n/util/Label.hh>

namespace fall_n::xfem {

/// Surface measure of the crack at a point, set by the kinematic formulation.
enum class SurfaceMeasure {
    /// Reference normal N and reference area (small strain).
    reference,
    /// Normal R N rotated by the polar rotation R of F, reference area (corotational).
    corotated,
    /// Normal and area of the current surface by Nanson's formula (total and updated Lagrangian).
    current
};

/// Measure in which the cohesive law evaluates the traction and the element integrates it.
enum class TractionMeasure {
    /// Reference normal and area: a nominal traction per unit reference area.
    reference_nominal,
    /// Normal and area ratio of the SurfaceMeasure of the formulation: a spatial traction.
    current_spatial,
    /// Reference normal and area, as reference_nominal, with the dual-work flag of TractionFrame
    /// set for a comparison of reference and spatial virtual work.
    audit_dual
};

/// Crack normal and area ratio at a surface point, as map_area computes them.
struct AreaMap {
    /// N, unit reference normal of the crack [-].
    Eigen::Vector3d reference_normal = Eigen::Vector3d::UnitZ();
    /// n, unit normal in the surface measure of `measure` [-].
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    /// γ = da/dA, current over reference area [-]: |det F F⁻ᵀ N| for `current`, 1 otherwise.
    double area_ratio{1.0};
    /// Surface measure of the point.
    SurfaceMeasure measure{
        SurfaceMeasure::
            reference};
    /// True when n and γ do not depend on u, so a tangent with a frozen frame is complete.
    /// Only the reference measure sets it.
    bool geometric_tangent_is_complete{true};
    /// True when the measure needs det F > 0 (`current`), which map_area checks.
    bool finite_measure_guard_required{false};
};

/// Derivative of the crack normal and area ratio along one direction dF of F.
struct AreaMapDerivative {
    /// dn, derivative of the unit normal [-].
    Eigen::Vector3d d_normal =
        Eigen::Vector3d::Zero();
    /// dγ, derivative of the area ratio [-].
    double d_area_ratio{0.0};
    /// False when the formulation has no surface derivative (small strain, corotational), and
    /// the derivatives are then zero.
    bool includes_surface_measure_derivative{true};
};

/// Normal and area ratio with which the cohesive law evaluates and integrates the traction.
struct TractionFrame {
    /// Unit normal of the frame [-].
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    /// Area ratio that scales the surface weight [-].
    double area_ratio{1.0};
    /// Traction measure that chose the frame.
    TractionMeasure measure{
        TractionMeasure::current_spatial};
    /// True when the frame is the reference normal and area.
    bool uses_reference_surface{false};
    /// True when the caller is asked to compare reference and spatial virtual work.
    bool audits_dual_work{false};
};

/// Cohesive virtual work per unit reference area in the reference and spatial measures.
struct ShiftedHeavisideCohesiveSurfaceWorkAudit {
    /// W₀ = t₀ · δ⟦u⟧, with the nominal traction t₀ [F/L].
    double reference_work_density{0.0};
    /// W = γ t · δ⟦u⟧, with the spatial traction t and the area ratio γ [F/L].
    double spatial_work_density{0.0};
    /// |W − W₀| [F/L].
    double absolute_gap{0.0};
    /// |W − W₀| / max(1, |W₀|, |W|) [-].
    double relative_gap{0.0};
};

/// Text labels of SurfaceMeasure, as written to output files.
[[nodiscard]] constexpr std::array<util::Label<SurfaceMeasure>, 3> labels(SurfaceMeasure) noexcept
{
    using enum SurfaceMeasure;
    return {{{reference, "reference_area_reference_normal"},
             {corotated, "corotated_reference_area"},
             {current, "nanson_current_area"}}};
}
static_assert(util::is_complete(labels(SurfaceMeasure{})));

/// Text label of `kind`.
[[nodiscard]] constexpr std::string_view to_string(SurfaceMeasure kind) noexcept
{
    return util::to_string(kind);
}

/// Text labels of TractionMeasure, as written to output files.
[[nodiscard]] constexpr std::array<util::Label<TractionMeasure>, 3> labels(TractionMeasure) noexcept
{
    using enum TractionMeasure;
    return {{{reference_nominal, "reference_nominal"},
             {current_spatial, "current_spatial"},
             {audit_dual, "audit_dual"}}};
}
static_assert(util::is_complete(labels(TractionMeasure{})));

/// Text label of `kind`.
[[nodiscard]] constexpr std::string_view to_string(TractionMeasure kind) noexcept
{
    return util::to_string(kind);
}

/// n/|n| for a crack normal of any positive length.
///
/// It accepts any |n| > 0, whereas detail::unit_normal rejects |n| ≤ 10⁻¹⁴.
///
/// \throws fall_n::Error of kind input when |n| is zero or not a number
[[nodiscard]] inline Eigen::Vector3d normalized_cohesive_normal(
    const Eigen::Vector3d& raw_normal)
{
    const double norm = raw_normal.norm();
    if (!(norm > 0.0)) {
        throw Error{ErrorKind::input,
            "fall_n::xfem::normalized_cohesive_normal: Shifted-Heaviside cohesive surface needs a "
            "non-zero normal."};
    }
    return raw_normal / norm;
}

/// Traction frame of the measure `kind` at a surface point.
///
/// reference_nominal and the dual-work measure take the reference normal N and the area ratio
/// 1. current_spatial takes the normal and the area ratio of `surface`.
///
/// \param kind     traction measure
/// \param surface  surface measure of the point, from map_area
/// \throws fall_n::Error of kind input when a normal it normalizes is zero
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

/// Reference and spatial virtual work of one jump variation per unit reference area, and their gap.
///
/// W₀ = t₀ · δ⟦u⟧ and W = max(γ, 0) t · δ⟦u⟧. By Nanson's formula the two agree when the
/// tractions are related by t₀ = γ t.
///
/// \param reference_traction  t₀, nominal traction [F/L²]
/// \param spatial_traction    t, spatial traction [F/L²]
/// \param virtual_jump        δ⟦u⟧ [L]
/// \param spatial_area_scale  γ = da/dA [-], a negative value counting as 0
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

/// Derivative of the Nanson normal n and area ratio γ along dF [BonetWood2008].
///
/// With a = det F F⁻ᵀ N, γ = |a| and n = a/γ:
///     d(det F) = det F tr(F⁻¹ dF),   d(F⁻ᵀ) = −F⁻ᵀ dFᵀ F⁻ᵀ,
///     da = d(det F) F⁻ᵀ N + det F d(F⁻ᵀ) N,   dγ = n · da,   dn = (I − n nᵀ) da / γ.
///
/// \param reference_normal  N, of any positive length
/// \param gp                kinematic state with F and det F
/// \param dF                direction of F [-]
/// \throws fall_n::DomainError when det F ≤ 0 or γ = 0
/// \throws fall_n::Error of kind input when N is zero
[[nodiscard]] inline AreaMapDerivative
nanson_derivative(
    const Eigen::Vector3d& reference_normal,
    const kin::Evaluation<3>& gp,
    const Eigen::Matrix3d& dF)
{
    const Eigen::Vector3d n0 = normalized_cohesive_normal(reference_normal);
    if (!(gp.detF > 0.0)) {
        throw DomainError{
            "fall_n::xfem::nanson_derivative: Shifted-Heaviside Nanson differential received "
            "det(F) <= 0."};
    }

    const Eigen::Matrix3d F_inv = gp.F.matrix().inverse();
    const Eigen::Matrix3d F_inv_T = F_inv.transpose();
    const Eigen::Vector3d area_vector = gp.detF * F_inv_T * n0;
    const double area_scale = area_vector.norm();
    if (!(area_scale > 0.0)) {
        throw DomainError{
            "fall_n::xfem::nanson_derivative: Shifted-Heaviside Nanson differential produced zero "
            "area."};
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

/// Derivative of the surface measure along dF for KinematicPolicy.
///
/// The total and updated Lagrangian formulations return nanson_derivative. Small strain and the
/// corotational formulation return zero derivatives with includes_surface_measure_derivative
/// false. The rotation of the corotated normal R N is therefore not differentiated.
///
/// \tparam KinematicPolicy  model of xfem::Formulation
/// \param reference_normal  N, of any positive length
/// \param gp                kinematic state at the point
/// \param dF                direction of F [-]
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

/// Crack normal and area ratio at a surface point for KinematicPolicy.
///
///  - Corotational: n = R N with the polar rotation R of F, γ = 1 (corotated).
///  - Total and updated Lagrangian: a = det F F⁻ᵀ N, n = a/|a|, γ = |a| (current), Nanson's
///    formula [BonetWood2008].
///  - Small strain: n = N, γ = 1 (reference).
///
/// \tparam KinematicPolicy  model of xfem::Formulation
/// \param reference_normal  N, of any positive length
/// \param gp                kinematic state at the point
/// \throws fall_n::DomainError when det F ≤ 0 or the area vanishes (Lagrangian formulations)
/// \throws fall_n::Error of kind input when N is zero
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
            throw DomainError{
                "fall_n::xfem::map_area: Shifted-Heaviside finite cohesive surface received "
                "det(F) <= 0."};
        }
        const Eigen::Vector3d area_vector =
            gp.detF * gp.F.matrix().inverse().transpose() * n0;
        const double area_scale = area_vector.norm();
        if (!(area_scale > 0.0)) {
            throw DomainError{
                "fall_n::xfem::map_area: Shifted-Heaviside finite cohesive surface produced zero "
                "area."};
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
