#pragma once

/// \file
/// Site types of the patch local models of FE² [FeyelChaboche2000_FE2]: the patch geometry and
/// crack-plane options (PatchSpec, PlaneSpec, PlaneMode), the boundary sample that a macro site
/// hands to a patch (SiteSample, built by make_reduced_rc_managed_local_boundary_sample from a
/// ReducedRCStructuralReplaySample), the report of one patch solve and of its crack planes
/// (PatchReport, PlaneRecord), the labels of the enumerations and the patch adapter concept.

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

/// How the macro section is meant to drive the boundary of a patch local model.
///
/// The face z = 0 of the patch is the clamped (fixed) end and the face z = length the loaded end
/// that receives the macro state. The value names the intended boundary operator and is recorded
/// with the patch. XfemPatch does not read it: it always clamps the face z = 0 and imposes the
/// affine section map of affine_section_dirichlet on the face z = length, with the lateral
/// component chosen by XfemPatchOptions::PatchDownscaling.
enum class ReducedRCManagedLocalBoundaryMode {
    /// The loaded face takes the lateral drift and the end rotations of the macro section as
    /// Dirichlet values, in one lateral direction.
    top_face_dirichlet,
    /// Every node of the loaded face takes the plane-section displacement of the macro section
    /// kinematics u_z = L (ε₀ + κ_y x + κ_z y) as Dirichlet values (L the patch length).
    affine_section_dirichlet,
    /// Part of the loaded face is prescribed from the macro kinematics and the rest is loaded by
    /// the macro resultants.
    mixed_dirichlet_neumann
};

/// End of a patch toward which the longitudinal mesh grading concentrates the elements, or where
/// the macro demand places the crack band.
///
/// The patch axis z runs from the clamped face (z = 0) to the face that receives the macro state
/// (z = length), as in a column clamped at its base. XfemPatch maps the values to mesh::BiasEnd.
enum class ReducedRCLocalLongitudinalBiasLocation {
    /// The clamped face z = 0 (mesh::BiasEnd::z_min).
    fixed_end,
    /// The loaded face z = length (mesh::BiasEnd::z_max).
    loaded_end,
    /// Both faces, symmetric about mid-length (mesh::BiasEnd::both), for a member with a hinge at
    /// each end.
    both_ends
};

/// Origin of a crack plane of a patch; XfemPatch maps it to xfem::PlaneSource.
///
/// The explicit values are the integers written to output files.
enum class ReducedRCManagedLocalCrackPlaneSource {
    /// No declared origin: the single default plane that XfemPatch builds at crack_z_over_l in
    /// PlaneMode::single (xfem::PlaneSource::unspecified).
    legacy = 0,
    /// Given by the input of the analysis, or the default plane in the other plane modes.
    prescribed = 1,
    /// Activated during the analysis from the strain state of the patch.
    automatic = 2,
    /// Placed by inference from the state of the macro model.
    macro_inferred = 3
};

}  // namespace fall_n

namespace fall_n::fe2 {

/// Policy of the crack planes of an XFEM patch [XFEM_Original_Moes1999] [XFEM_Moes2000].
///
/// Automatic activation happens after an accepted step, when the largest principal strain of
/// the patch exceeds xfem_auto_plane_onset_multiplier · f_t / E (see PatchSpec).
enum class PlaneMode {
    /// No activation. Without input planes, one plane perpendicular to the axis at
    /// crack_z_over_l, with no declared origin.
    single,
    /// No activation. The input planes, or one default plane at crack_z_over_l marked
    /// prescribed.
    prescribed,
    /// Activation on, up to xfem_auto_plane_max_count planes. Without input planes, an inactive
    /// seed plane at crack_z_over_l holds the place and is dropped at the first activation.
    automatic,
    /// Activation on, starting from the input planes or from one active default plane at
    /// crack_z_over_l.
    hybrid
};

/// Crack plane of an XFEM patch: a plane level set and its activation data.
///
/// Coordinates are in the patch frame: x across the width, y across the depth, both from the
/// axis, and z along the axis from the clamped face.
struct PlaneSpec {
    /// A point of the plane, patch frame [L].
    std::array<double, 3> point{0.0, 0.0, 0.0};
    /// Normal of the plane, patch frame [-]; the default is perpendicular to the axis.
    std::array<double, 3> normal{0.0, 0.0, 1.0};
    /// Identifier of the plane, unique within the patch; outputs and state transfers match
    /// planes by it.
    int id{1};
    /// Activation order of the plane within the patch [-]; a later plane has a larger value.
    int sequence{1};
    /// Origin of the plane.
    ReducedRCManagedLocalCrackPlaneSource source{
        ReducedRCManagedLocalCrackPlaneSource::prescribed};
    /// Index of the site sample (SiteSample::index) at which the plane was activated; 0 for a
    /// plane present from the start [-].
    int activation_step{0};
    /// Pseudo-time of the sample at which the plane was activated [T or -].
    double activation_time{0.0};
    /// Value of the activation criterion when the plane was placed: the largest principal strain
    /// [-] for an automatic plane; other producers store their own criterion or leave 0.
    double criterion{0.0};
    /// Whether the plane enriches the mesh; an inactive plane cuts no element.
    bool active{true};
};

/// One row of the crack-plane sequence of a site, as XfemPatch records and writes it.
///
/// Fields point to criterion repeat those of the PlaneSpec it records.
struct PlaneRecord {
    /// Index of the site (PatchSpec::site).
    std::size_t site{0};
    /// Identifier of the plane (PlaneSpec::id).
    int plane{0};
    /// Activation order of the plane (PlaneSpec::sequence) [-].
    int sequence{0};
    /// Origin of the plane.
    ReducedRCManagedLocalCrackPlaneSource source{
        ReducedRCManagedLocalCrackPlaneSource::legacy};
    /// Sample index of the activation [-].
    int activation_step{0};
    /// Pseudo-time of the activation [T or -].
    double activation_time{0.0};
    /// A point of the plane, patch frame [L].
    std::array<double, 3> point{0.0, 0.0, 0.0};
    /// Normal of the plane, patch frame [-].
    std::array<double, 3> normal{0.0, 0.0, 1.0};
    /// Value of the activation criterion (PlaneSpec::criterion).
    double criterion{0.0};
    /// "active" when the plane cuts at least one element, "inactive" when it was declared
    /// inactive, "inactive_not_cut" when it is active but cuts no element. It must view a string
    /// of static storage duration.
    std::string_view status{"unknown"};
};

}  // namespace fall_n::fe2

namespace fall_n {

/// Label of a boundary mode, as written to output files.
///
/// \param mode  boundary mode
/// \return the enumerator name; a fixed "unknown_…" text for a value outside the enumeration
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

/// Label of a patch end, as written to output files.
///
/// \param location  patch end
/// \return the enumerator name; a fixed "unknown_…" text for a value outside the enumeration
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

/// Label of a crack-plane origin, as written to the plane records.
///
/// \param source  origin of the plane
/// \return the enumerator name; a fixed "unknown_…" text for a value outside the enumeration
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

/// Label of a crack-plane policy, as written to output files.
///
/// \param mode  crack-plane policy
/// \return "single_horizontal", "prescribed", "auto" or "hybrid"; a fixed "unknown_…" text for a
///         value outside the enumeration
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

/// Specification of a patch local model: a prismatic reinforced-concrete block that one macro
/// site hosts, its mesh, its crack planes and its output placement.
///
/// The patch frame has x across the width, y across the depth, both from the axis, and z along
/// the axis from the clamped face (z = 0) to the face that receives the macro state
/// (z = length_m). Lengths are in the length unit of the model; the defaults assume metres.
struct PatchSpec {
    /// Index of the site that hosts the patch; it names the output folder and the site_id
    /// column of the outputs. XfemLocal replaces 0 by the index of the host macro element when
    /// neither inferred_crack nor vtk_global_placement is set.
    std::size_t site{0};
    /// Position of the site along the macro element, as a fraction of its length [-] in [0, 1];
    /// recorded, not read by XfemPatch or XfemLocal.
    double z_over_l{0.0};
    /// Length of the patch along its axis [L], positive.
    double length_m{0.10};
    /// Width of the patch section, along patch x [L], positive.
    double width_m{0.20};
    /// Depth of the patch section, along patch y [L], positive.
    double depth_m{0.20};
    /// Number of hexahedral cells across the width [-], positive.
    std::size_t nx{2};
    /// Number of hexahedral cells across the depth [-], positive.
    std::size_t ny{2};
    /// Number of hexahedral cells along the axis [-], positive.
    std::size_t nz{4};
    /// Position of the crack band as a fraction [-] in [0, 1]. XfemPatch places the default crack
    /// plane at z = crack_z_over_l · length_m (moved by half a cell when it falls on a mesh
    /// plane), and XfemLocal samples the macro section kinematics at the same fraction of the
    /// macro element.
    double crack_z_over_l{0.40};
    /// Crack planes given by the input; empty lets XfemPatch build one default plane.
    std::vector<PlaneSpec> crack_planes{};
    /// Policy of the crack planes.
    PlaneMode xfem_multiplane_mode{
        PlaneMode::single};
    /// Largest number of automatically activated planes [-]; negative counts as 0.
    int xfem_auto_plane_max_count{3};
    /// Factor m of the activation threshold m · f_t / E on the largest principal strain [-],
    /// with f_t the cohesive tensile strength and E the concrete modulus.
    double xfem_auto_plane_onset_multiplier{1.0};
    /// Smallest angle between a candidate plane and an active plane for the candidate to count
    /// as a distinct plane when they are also closer than the spacing below [deg], clamped to
    /// [0, 89.9].
    double xfem_auto_plane_min_angle_deg{10.0};
    /// Smallest distance between a candidate plane and an active plane of similar orientation,
    /// as a fraction of the smallest cell size [-]; negative counts as 0.
    double xfem_auto_plane_min_spacing_factor{0.25};
    /// Exponent p of the longitudinal grading of the mesh [-]; XfemPatch uses max(1, p), so 1
    /// or less gives uniform cells.
    double bias_power{1.0};
    /// End of the patch where the macro demand places the crack band; it is also the refined end
    /// of the mesh unless mesh_refinement_location_explicit is set.
    ReducedRCLocalLongitudinalBiasLocation bias_end{
        ReducedRCLocalLongitudinalBiasLocation::fixed_end};
    /// End toward which the mesh is graded, read only when mesh_refinement_location_explicit is
    /// set.
    ReducedRCLocalLongitudinalBiasLocation mesh_refinement_location{
        ReducedRCLocalLongitudinalBiasLocation::fixed_end};
    /// Grade the mesh toward mesh_refinement_location instead of bias_end.
    bool mesh_refinement_location_explicit{false};
    /// The crack band position was inferred from the macro state, not given by the input.
    bool inferred_crack{false};
    /// The macro state calls for a hinge at both ends of the member, so the inferred bias is
    /// both_ends.
    bool double_hinge_bias_inferred_from_macro{false};
    /// Boundary operator intended for the patch; recorded, not read by XfemPatch.
    ReducedRCManagedLocalBoundaryMode boundary_mode{
        ReducedRCManagedLocalBoundaryMode::affine_section_dirichlet};
    /// The patch owns its own domain and mesh, independent of the macro mesh; recorded for the
    /// adapters that check it (XfemPatch always builds its own).
    bool independent_domain_and_mesh{true};
    /// The site is expected to write a VTK time series; recorded, not enforced by the patch.
    bool vtk_time_series_required{true};
    /// The site is expected to start each solve from the last accepted state; recorded, not
    /// enforced by the patch.
    bool warm_start_required{true};
    /// Place the VTK output in the global frame with vtk_origin and the axes below; false
    /// writes it in the patch frame.
    bool vtk_global_placement{false};
    /// Global position of the origin of the patch frame [L].
    std::array<double, 3> vtk_origin{0.0, 0.0, 0.0};
    /// Global components of the patch x axis [-].
    std::array<double, 3> vtk_e_x{1.0, 0.0, 0.0};
    /// Global components of the patch y axis [-].
    std::array<double, 3> vtk_e_y{0.0, 1.0, 0.0};
    /// Global components of the patch z axis [-].
    std::array<double, 3> vtk_e_z{0.0, 0.0, 1.0};
    /// Global displacement added to every written displacement with global placement, such as
    /// the macro displacement of the site [L].
    std::array<double, 3> vtk_displacement_offset{0.0, 0.0, 0.0};
    /// Index of the host macro element, written as parent_element_id with global placement
    /// (without it the site index is written there).
    std::size_t vtk_parent_element_id{0};
    /// Index of the section integration point of the host element, recorded for the output.
    std::size_t vtk_section_gp{0};
    /// Natural coordinate ξ ∈ [−1, 1] of that section point, recorded for the output [-].
    double vtk_xi{0.0};
};

/// Boundary sample of a patch: the macro state of its site at one pseudo-time, in the form that
/// the patch imposes on its loaded face.
///
/// XfemPatch builds the loaded-face displacement from axial_strain, the two curvatures and
/// top_translation (see XfemPatchOptions::PatchDownscaling for the lateral component); the
/// rotation fields are recorded and interpolated with the sample but do not enter that
/// displacement. Units follow the suffixes of the names with the default units of the model
/// (MN, m, MPa), except where a member says otherwise.
struct SiteSample {
    /// Index of the site (PatchSpec::site).
    std::size_t site{0};
    /// Index of the sample in the sequence of samples of the site [-].
    std::size_t index{0};
    /// Pseudo-time of the sample [T or -].
    double time{0.0};
    /// Physical time of the sample [T].
    double physical_time{0.0};
    /// Station of the sample along the macro element, as a fraction of its length [-].
    double z_over_l{0.0};
    /// Lateral translation of the loaded face along patch x relative to the clamped face [L].
    double tip_drift{0.0};
    /// Curvature κ_y of the section, imposed through u_z = L κ_y x [1/L].
    double curvature_y{0.0};
    /// Curvature κ_z of the section, imposed through u_z = L κ_z y [1/L].
    double curvature_z{0.0};
    /// Rotation of the loaded face about the section y axis relative to the clamped face,
    /// θ_y = κ_y L [rad]. LocalVariant stores curvatures [1/L] here instead.
    double imposed_rotation_y_rad{0.0};
    /// Rotation of the loaded face about the section z axis, θ_z = κ_z L [rad]. LocalVariant
    /// stores curvatures [1/L] here instead.
    double imposed_rotation_z_rad{0.0};
    /// Axial strain ε₀ of the section [-].
    double axial_strain{0.0};
    /// Macro bending moment M_y at the site [F·L].
    double macro_moment_y_mn_m{0.0};
    /// Macro bending moment M_z at the site [F·L].
    double macro_moment_z_mn_m{0.0};
    /// Magnitude √(V_y² + V_z²) of the macro shear force at the site [F].
    double macro_base_shear_mn{0.0};
    /// Stress of the macro reinforcing steel at the site [F/L²].
    double macro_steel_stress_mpa{0.0};
    /// Macro damage indicator of the site [-] in [0, 1].
    double macro_damage_indicator{0.0};
    /// Increment of macro work at the site in the step [F·L], in MN·mm as the name says.
    double macro_work_increment_mn_mm{0.0};
    /// Translation of the loaded face relative to the clamped face, patch frame [L]: x and y
    /// lateral, z axial.
    Eigen::Vector3d top_translation{Eigen::Vector3d::Zero()};
    /// Rotation vector of the loaded face relative to the clamped face, (0, θ_y, θ_z) in the
    /// patch frame [rad].
    Eigen::Vector3d imposed_top_rotation_rad{Eigen::Vector3d::Zero()};
};

/// Report of one solve of a patch for one boundary sample.
struct PatchReport {
    /// The local nonlinear solve converged.
    bool converged{true};
    /// The solve failed, threw, or the patch was not initialized; XfemPatch sets it whenever
    /// converged is false.
    bool hard_failure{false};
    /// Nonlinear iterations of the local solve [-].
    int num_iter{0};
    /// Wall-clock time of the local solve [s].
    double elapsed_seconds{0.0};
    /// Norm of the final residual of the local solve, in the residual units of the patch model.
    double residual_norm{0.0};
    /// Macro work increment of the sample [F·L] (SiteSample::macro_work_increment_mn_mm, 0 when
    /// not finite); NaN before the first solve.
    double macro_work{
        std::numeric_limits<double>::quiet_NaN()};
    /// Macro damage indicator of the sample, clamped to [0, 1] [-].
    double macro_damage{0.0};
    /// Absolute value of the macro steel stress of the sample [F/L²].
    double macro_steel{0.0};
    /// Outcome label: "converged", or the reason of the failure.
    std::string_view label{"converged"};
};

}  // namespace fall_n::fe2

namespace fall_n {

/// Macro sample of a structural analysis at one site and pseudo-time: the generalized kinematics
/// and resultants of the macro element that a patch local model receives.
///
/// make_reduced_rc_managed_local_boundary_sample turns it into a SiteSample. Units follow the
/// suffixes of the names (MN, m, MPa, mm).
struct ReducedRCStructuralReplaySample {
    /// Index of the site.
    std::size_t site_index{0};
    /// Pseudo-time of the sample [T or -].
    double pseudo_time{0.0};
    /// Physical time of the sample [T].
    double physical_time{0.0};
    /// Station of the site along the macro element, as a fraction of its length [-].
    double z_over_l{0.0};
    /// Lateral drift of the loaded face of the patch, in millimetres.
    double drift_mm{0.0};
    /// Curvature κ_y of the macro section [1/L].
    double curvature_y{0.0};
    /// Curvature κ_z of the macro section [1/L].
    double curvature_z{0.0};
    /// Macro bending moment M_y [F·L].
    double moment_y_mn_m{0.0};
    /// Macro bending moment M_z [F·L].
    double moment_z_mn_m{0.0};
    /// Magnitude of the macro shear force [F].
    double base_shear_mn{0.0};
    /// Stress of the macro reinforcing steel [F/L²].
    double steel_stress_mpa{0.0};
    /// Macro damage indicator [-] in [0, 1].
    double damage_indicator{0.0};
    /// Increment of macro work in the step [F·L], in MN·mm.
    double work_increment_mn_mm{0.0};
};

/// A patch local model that a site drives one boundary sample at a time.
///
/// - initialize_managed_local_model(patch) builds the mesh, the materials and the solver of the
///   patch and returns false when the patch cannot be built.
/// - apply_sample(sample) imposes the boundary values of the sample and returns false when the
///   model is not ready.
/// - solve_sample(sample) solves the patch for the sample.
/// - response() returns the homogenized section response of the last solve.
///
/// XfemPatch models it.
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

/// Boundary sample of a patch from a macro sample of its site.
///
/// Copies the site, the times, the station, the curvatures and the macro resultants, and sets
///   tip_drift = drift_mm / 1000, θ_y = κ_y L, θ_z = κ_z L,
///   top_translation = (tip_drift, 0, ε₀ L), imposed_top_rotation_rad = (0, θ_y, θ_z),
/// with L = max(patch.length_m, 0). The loaded face moves in the patch x direction only and stays
/// plane. The factor 1/1000 turns millimetres into metres, so the map assumes that the length
/// unit of the patch is the metre.
///
/// \param sample        macro sample of the site
/// \param patch         patch that receives the sample; only length_m is read [L]
/// \param sample_index  index of the sample in the sequence of the site [-]
/// \param axial_strain  axial strain ε₀ of the section [-]
/// \return the boundary sample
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

    // One lateral direction and a plane loaded face. An adapter may read the same generalized
    // fields as an affine map over every boundary node instead.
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
