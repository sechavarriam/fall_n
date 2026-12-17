#pragma once

/// \file
/// Types of a managed local site of the FE² coupling: the patch specification of the local
/// domain (PatchSpec), the boundary sample that the macro element hands to it (SiteSample),
/// the report of one local step (PatchReport), and the crack planes that the site carries
/// (PlaneSpec, PlaneRecord, PlaneMode), with the labels of their enumerations.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/fe2/history/Sample.hh>
#include <fall_n/fe2/SectionResponse.hh>

namespace fall_n {

enum class ReducedRCManagedLocalBoundaryMode {
    top_face_dirichlet,
    affine_section_dirichlet,
    mixed_dirichlet_neumann
};

enum class ReducedRCLocalLongitudinalBiasLocation {
    fixed_end,
    loaded_end,
    both_ends
};

enum class ReducedRCManagedLocalCrackPlaneSource {
    legacy = 0,
    prescribed = 1,
    automatic = 2,
    macro_inferred = 3
};

}  // namespace fall_n

namespace fall_n::fe2 {

enum class PlaneMode {
    single,
    prescribed,
    automatic,
    hybrid
};

struct PlaneSpec {
    // Local coordinates in the prismatic micromodel frame, in metres.
    std::array<double, 3> point{0.0, 0.0, 0.0};
    std::array<double, 3> normal{0.0, 0.0, 1.0};
    int id{1};
    int sequence{1};
    ReducedRCManagedLocalCrackPlaneSource source{
        ReducedRCManagedLocalCrackPlaneSource::prescribed};
    int activation_step{0};
    double activation_time{0.0};
    double criterion{0.0};
    bool active{true};
};

struct PlaneRecord {
    std::size_t site{0};
    int plane{0};
    int sequence{0};
    ReducedRCManagedLocalCrackPlaneSource source{
        ReducedRCManagedLocalCrackPlaneSource::legacy};
    int activation_step{0};
    double activation_time{0.0};
    std::array<double, 3> point{0.0, 0.0, 0.0};
    std::array<double, 3> normal{0.0, 0.0, 1.0};
    double criterion{0.0};
    std::string_view status{"unknown"};
};

}  // namespace fall_n::fe2

namespace fall_n {

[[nodiscard]] constexpr std::string_view to_string(
    ReducedRCManagedLocalBoundaryMode mode) noexcept
{
    switch (mode) {
        case ReducedRCManagedLocalBoundaryMode::top_face_dirichlet:
            return "top_face_dirichlet";
        case ReducedRCManagedLocalBoundaryMode::affine_section_dirichlet:
            return "affine_section_dirichlet";
        case ReducedRCManagedLocalBoundaryMode::mixed_dirichlet_neumann:
            return "mixed_dirichlet_neumann";
    }
    return "unknown_reduced_rc_managed_local_boundary_mode";
}

[[nodiscard]] constexpr std::string_view to_string(
    ReducedRCLocalLongitudinalBiasLocation location) noexcept
{
    switch (location) {
        case ReducedRCLocalLongitudinalBiasLocation::fixed_end:
            return "fixed_end";
        case ReducedRCLocalLongitudinalBiasLocation::loaded_end:
            return "loaded_end";
        case ReducedRCLocalLongitudinalBiasLocation::both_ends:
            return "both_ends";
    }
    return "unknown_reduced_rc_local_longitudinal_bias_location";
}

[[nodiscard]] constexpr std::string_view to_string(
    ReducedRCManagedLocalCrackPlaneSource source) noexcept
{
    switch (source) {
        case ReducedRCManagedLocalCrackPlaneSource::legacy:
            return "legacy";
        case ReducedRCManagedLocalCrackPlaneSource::prescribed:
            return "prescribed";
        case ReducedRCManagedLocalCrackPlaneSource::automatic:
            return "automatic";
        case ReducedRCManagedLocalCrackPlaneSource::macro_inferred:
            return "macro_inferred";
    }
    return "unknown_reduced_rc_managed_local_crack_plane_source";
}

}  // namespace fall_n

namespace fall_n::fe2 {

[[nodiscard]] constexpr std::string_view to_string(
    PlaneMode mode) noexcept
{
    switch (mode) {
        case PlaneMode::single:
            return "single_horizontal";
        case PlaneMode::prescribed:
            return "prescribed";
        case PlaneMode::automatic:
            return "auto";
        case PlaneMode::hybrid:
            return "hybrid";
    }
    return "unknown_reduced_rc_managed_local_multiplane_mode";
}

}  // namespace fall_n::fe2

namespace fall_n::fe2 {

struct PatchSpec {
    std::size_t site{0};
    double z_over_l{0.0};
    double length_m{0.10};
    double width_m{0.20};
    double depth_m{0.20};
    std::size_t nx{2};
    std::size_t ny{2};
    std::size_t nz{4};
    double crack_z_over_l{0.40};
    std::vector<PlaneSpec> crack_planes{};
    PlaneMode xfem_multiplane_mode{
        PlaneMode::single};
    int xfem_auto_plane_max_count{3};
    double xfem_auto_plane_onset_multiplier{1.0};
    double xfem_auto_plane_min_angle_deg{10.0};
    double xfem_auto_plane_min_spacing_factor{0.25};
    double bias_power{1.0};
    ReducedRCLocalLongitudinalBiasLocation bias_end{
        ReducedRCLocalLongitudinalBiasLocation::fixed_end};
    ReducedRCLocalLongitudinalBiasLocation mesh_refinement_location{
        ReducedRCLocalLongitudinalBiasLocation::fixed_end};
    bool mesh_refinement_location_explicit{false};
    bool inferred_crack{false};
    bool double_hinge_bias_inferred_from_macro{false};
    ReducedRCManagedLocalBoundaryMode boundary_mode{
        ReducedRCManagedLocalBoundaryMode::affine_section_dirichlet};
    bool independent_domain_and_mesh{true};
    bool vtk_time_series_required{true};
    bool warm_start_required{true};
    bool vtk_global_placement{false};
    std::array<double, 3> vtk_origin{0.0, 0.0, 0.0};
    std::array<double, 3> vtk_e_x{1.0, 0.0, 0.0};
    std::array<double, 3> vtk_e_y{0.0, 1.0, 0.0};
    std::array<double, 3> vtk_e_z{0.0, 0.0, 1.0};
    std::array<double, 3> vtk_displacement_offset{0.0, 0.0, 0.0};
    std::size_t vtk_parent_element_id{0};
    std::size_t vtk_section_gp{0};
    double vtk_xi{0.0};
};

struct SiteSample {
    std::size_t site{0};
    std::size_t index{0};
    double time{0.0};
    double physical_time{0.0};
    double z_over_l{0.0};
    double tip_drift{0.0};
    double curvature_y{0.0};
    double curvature_z{0.0};
    double imposed_rotation_y_rad{0.0};
    double imposed_rotation_z_rad{0.0};
    double axial_strain{0.0};
    double macro_moment_y_mn_m{0.0};
    double macro_moment_z_mn_m{0.0};
    double macro_base_shear_mn{0.0};
    double macro_steel_stress_mpa{0.0};
    double macro_damage_indicator{0.0};
    double macro_work_increment_mn_mm{0.0};
    Eigen::Vector3d top_translation{Eigen::Vector3d::Zero()};
    Eigen::Vector3d imposed_top_rotation_rad{Eigen::Vector3d::Zero()};
};

struct PatchReport {
    bool converged{true};
    bool hard_failure{false};
    int num_iter{0};
    double elapsed_seconds{0.0};
    double residual_norm{0.0};
    double macro_work{
        std::numeric_limits<double>::quiet_NaN()};
    double macro_damage{0.0};
    double macro_steel{0.0};
    std::string_view label{"converged"};
};

}  // namespace fall_n::fe2

namespace fall_n {

/// Macro sample of a structural replay at one site and pseudo-time: the generalized kinematics
/// and resultants of the macro element that a managed local patch receives.
struct ReducedRCStructuralReplaySample {
    std::size_t site_index{0};
    double pseudo_time{0.0};
    double physical_time{0.0};
    double z_over_l{0.0};
    double drift_mm{0.0};
    double curvature_y{0.0};
    double curvature_z{0.0};
    double moment_y_mn_m{0.0};
    double moment_z_mn_m{0.0};
    double base_shear_mn{0.0};
    double steel_stress_mpa{0.0};
    double damage_indicator{0.0};
    double work_increment_mn_mm{0.0};
};

template <typename Adapter>
concept ReducedRCManagedLocalModelAdapter =
    requires(Adapter adapter,
             const fe2::PatchSpec& patch,
             const fe2::SiteSample& sample) {
        { adapter.initialize_managed_local_model(patch) } ->
            std::convertible_to<bool>;
        { adapter.apply_sample(sample) } ->
            std::convertible_to<bool>;
        { adapter.solve_sample(sample) } ->
            std::same_as<fe2::PatchReport>;
        { adapter.response() } ->
            std::same_as<fe2::UpscalingReport>;
    };

[[nodiscard]] inline fe2::SiteSample
make_reduced_rc_managed_local_boundary_sample(
    const ReducedRCStructuralReplaySample& sample,
    const fe2::PatchSpec& patch,
    std::size_t sample_index,
    double axial_strain = 0.0)
{
    fe2::SiteSample out{};
    out.site = sample.site_index;
    out.index = sample_index;
    out.time = sample.pseudo_time;
    out.physical_time = sample.physical_time;
    out.z_over_l = sample.z_over_l;
    out.tip_drift = sample.drift_mm / 1000.0;
    out.curvature_y = sample.curvature_y;
    out.curvature_z = sample.curvature_z;
    out.imposed_rotation_y_rad = sample.curvature_y *
        std::max(patch.length_m, 0.0);
    out.imposed_rotation_z_rad = sample.curvature_z *
        std::max(patch.length_m, 0.0);
    out.axial_strain = axial_strain;
    out.macro_moment_y_mn_m = sample.moment_y_mn_m;
    out.macro_moment_z_mn_m = sample.moment_z_mn_m;
    out.macro_base_shear_mn = sample.base_shear_mn;
    out.macro_steel_stress_mpa = sample.steel_stress_mpa;
    out.macro_damage_indicator = sample.damage_indicator;
    out.macro_work_increment_mn_mm = sample.work_increment_mn_mm;

    // First reduced-column closure: one lateral direction, top-face Dirichlet.
    // Richer adapters may reinterpret the same generalized fields as an affine
    // boundary map over all local boundary nodes.
    out.top_translation =
        Eigen::Vector3d{out.tip_drift, 0.0,
                        axial_strain * patch.length_m};
    out.imposed_top_rotation_rad =
        Eigen::Vector3d{0.0,
                        out.imposed_rotation_y_rad,
                        out.imposed_rotation_z_rad};
    return out;
}

}  // namespace fall_n
