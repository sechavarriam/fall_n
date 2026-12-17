#pragma once

/// \file
/// fe2::XfemPatch, the XFEM local model of a two-scale (FE²) site: a hexahedral concrete patch
/// with planar cohesive cracks in shifted-Heaviside enrichment, driven by the section kinematics
/// of a macro beam site and returning homogenized section forces and stiffnesses, with its
/// options fe2::XfemPatchOptions and its VTK output. Implements [FeyelChaboche2000_FE2],
/// [FriesBelytschko2010_XFEMreview], [Wells2001_StrongDiscontinuityCohesive].

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/detail/ElementPolicy.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/Model.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/fe2/VtkReport.hh>
#include <fall_n/io/vtk/OutputOptions.hh>
#include <fall_n/fe2/PatchSpec.hh>
#include <fall_n/xfem/CohesiveLaw.hh>
#include <fall_n/xfem/jump.hh>
#include <fall_n/xfem/Continuum.hh>

namespace fall_n::fe2 {

/// Material, crack, boundary, solver and output options of an XfemPatch.
///
/// Values are in the units of the patch model: lengths in m, forces in MN, stresses in MPa. The
/// bulk is linear elastic concrete, so every nonlinearity of the patch lies in its cohesive
/// cracks. The observation_rebar_* members describe bars that only the VTK output draws: the
/// patch mechanics carry no reinforcement.
struct XfemPatchOptions {
    /// How the patch turns its solution into a section response (UpscalingReport).
    enum class PatchHomogenization {
        /// N, M_y and M_z from the internal forces at the top-face nodes, with diagonal secant
        /// stiffnesses s_i / ε̄_i, elastic where ε̄_i ≈ 0 (make_reaction_section_response_).
        reaction,
        /// The gross elastic section at the imposed strains; the solution of the patch does not
        /// enter the resultants (make_linearized_section_response_).
        elastic_proxy
    };

    /// How a macro sample sets the lateral translation and the curvatures of the top face.
    ///
    /// The axial translation of the top face always comes from the sample. Label of each mode
    /// in output files: to_string(PatchDownscaling).
    enum class PatchDownscaling {
        /// Lateral translation ū_x = SiteSample::top_translation.x(); curvatures of the sample.
        tip_drift,
        /// ū_x = 0; curvatures of the sample.
        kinematic,
        /// ū_x = V L / (k G A) from the macro shear V (imposed_lateral_translation_x_);
        /// curvatures of the sample.
        shear_dual,
        /// ū_x as in shear_dual; κ_y from the macro moment M_y and the secant of the last
        /// response, κ_z from M_z and the elastic section (imposed_curvature_y_,
        /// imposed_curvature_z_).
        resultant_dual,
        /// ū_x = 0 and κ_z of the sample as in kinematic; κ_y from M_y as in resultant_dual.
        /// Only the pair (κ_y, M_y) is moment controlled, which isolates its contribution to the
        /// returned moment.
        bending_dual
    };

    /// E, Young's modulus of the bulk concrete [F/L²]. It also sets the onset strain f_t / E of
    /// automatic crack planes and the elastic section stiffnesses.
    double concrete_elastic_modulus_mpa{30000.0};
    /// ν, Poisson's ratio of the bulk concrete [-].
    double nu{0.20};
    /// K_n, initial normal stiffness of the cohesive law [F/L³].
    double cohesive_normal_stiffness_mpa_per_m{1.0e6};
    /// K_s, initial shear stiffness of the cohesive law [F/L³].
    double cohesive_shear_stiffness_mpa_per_m{5.0e5};
    /// f_t, tensile strength of the cohesive law [F/L²]. It also sets the onset strain f_t / E
    /// of automatic crack planes.
    double cohesive_tensile_strength_mpa{3.0};
    /// G_f, fracture energy of the cohesive law [F/L]. With linear softening the traction
    /// vanishes at δ_f = 2 G_f / f_t, about 67 mm with the default values.
    double cohesive_fracture_energy_mn_per_m{0.10};
    /// K_c, penalty stiffness of a closing (negative) opening [F/L³].
    double cohesive_compression_stiffness_mpa_per_m{2.0e6};
    /// Floor of the retained shear ratio of the cohesive law, in [0, 1] [-].
    double cohesive_residual_shear_fraction{0.10};
    /// Height of the seed crack plane as a fraction z/L of the patch length [-], read only for
    /// a patch without crack planes whose PatchSpec::crack_z_over_l is not finite. The default
    /// 0.40 lies off the node levels of a uniform mesh unless nz is a multiple of 5; a plane on
    /// a level can still be requested through PatchSpec::crack_planes.
    double crack_z{0.40};
    /// When true, a seed plane that falls on a node level of the mesh is moved by half a cell
    /// (adjusted_crack_z_ratio_for_mesh_).
    bool crack_off_grid{true};
    /// When true, the top face gets u_y = SiteSample::top_translation.y(); when false, u_y = 0.
    bool prescribe_top_y{true};
    /// How the solution becomes a section response (default reaction).
    PatchHomogenization homogenization{
        PatchHomogenization::reaction};
    /// How a macro sample sets the top face (default shear_dual).
    PatchDownscaling downscaling{
        PatchDownscaling::shear_dual};
    /// When true, response() keeps the response with the largest |M_y| so far instead of the
    /// last one. Off by default: the FE² feedback needs the response conjugate to the current
    /// imposed state, and an envelope would feed stale forces and stiffnesses to the macro
    /// Newton iteration.
    bool peak_envelope{false};
    /// When true, solve_sample moves the boundary from the last accepted state to the target in
    /// transition_steps load steps; when false, it runs one NonlinearAnalysis::solve at the
    /// boundary written by apply_sample.
    bool incremental{true};
    /// When true, the nonlinear analysis of each solve logs its iterations.
    bool log_steps{false};
    /// Load steps of the incremental transition [-], raised to 1 at use.
    int transition_steps{3};
    /// Bisection levels allowed per load step of the incremental transition [-], raised to 0
    /// at use.
    int max_cuts{6};
    /// Clear cover from a face of the patch to the surface of an observation bar [L].
    double observation_rebar_cover_m{0.04};
    /// Diameter of an observation bar [L].
    double observation_rebar_diameter_m{0.025};
    /// E_s, modulus of the observation bars, σ = E_s ε [F/L²].
    double observation_rebar_elastic_modulus_mpa{200000.0};
    /// f_y, yield strength of the observation bars [F/L²], floored at 1; it only scales the
    /// yield_ratio array of the VTK output.
    double observation_rebar_yield_strength_mpa{420.0};
};

}  // namespace fall_n::fe2

namespace fall_n {

/// Name in namespace fall_n of fe2::VtkReport, the report of XfemPatch::write_vtk.
using ReducedRCManagedXfemLocalVTKSnapshot = fe2::VtkReport;

}  // namespace fall_n

namespace fall_n::fe2 {

/// Label of a downscaling mode, as written to output files.
///
/// \param mode  downscaling mode
/// \return "tip_drift_top_face", "section_kinematics_only", "macro_shear_compliance",
///         "macro_resultant_compliance" or "moment_y_compliance_only"; a fallback label for a
///         value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(
    XfemPatchOptions::PatchDownscaling mode) noexcept
{
    using DownscalingMode =
        XfemPatchOptions::PatchDownscaling;
    switch (mode) {
        case DownscalingMode::tip_drift:
            return "tip_drift_top_face";
        case DownscalingMode::kinematic:
            return "section_kinematics_only";
        case DownscalingMode::shear_dual:
            return "macro_shear_compliance";
        case DownscalingMode::resultant_dual:
            return "macro_resultant_compliance";
        case DownscalingMode::bending_dual:
            return "moment_y_compliance_only";
    }
    return "unknown_reduced_rc_managed_xfem_downscaling_mode";
}

/// XFEM local model of one FE² site: a hexahedral concrete patch with planar cohesive cracks.
///
/// \warning The XFEM local model of fe2 is experimental in this release and has not been
/// validated against experiments.
///
/// The patch is a box of width b along its x axis, depth h along y and length L along z, with
/// x and y centered on the section and z ∈ [0, L]. It is meshed with hex8 cells
/// (mesh::make_box), graded along z when PatchSpec::bias_power > 1, and every cell is an
/// xfem::Continuum with a linear elastic bulk and the cohesive law of XfemPatchOptions on its
/// crack planes [FriesBelytschko2010_XFEMreview], [Wells2001_StrongDiscontinuityCohesive]. The
/// face z = 0 is clamped, and every node (x, y) of the face z = L receives the affine section
/// map
///     u_x = ū_x,   u_y = ū_y,   u_z = ū_z + L (κ_y x + κ_z y),
/// with ū the top translation of the macro sample and κ_y, κ_z the imposed curvatures; ū_x and
/// the curvatures depend on XfemPatchOptions::downscaling. The prism axes map to the beam axes
/// as x = −z_beam and y = y_beam. The response is [N, M_y, M_z] with a diagonal 3 × 3
/// stiffness (XfemPatchOptions::PatchHomogenization); shear forces and torsion are not
/// returned. PatchSpec::boundary_mode is not read: the boundary is always this Dirichlet map.
///
/// The patch carries no reinforcement. The bars of the VTK output are an observation computed
/// from the imposed section strain, and the homogenized forces are those of the concrete and
/// its cracks alone. Crack planes are either prescribed (PatchSpec::crack_planes, or one seed
/// plane normal to z at PatchSpec::crack_z_over_l) or activated after accepted steps where the
/// largest principal strain reaches a multiple of f_t / E (PlaneMode::automatic and hybrid).
/// An activation rebuilds the model and carries the displacements and the cohesive histories
/// over.
///
/// The type models ReducedRCManagedLocalModelAdapter, the protocol of a managed local site:
/// initialize_managed_local_model builds it, apply_sample sets the boundary of a macro sample,
/// solve_sample solves it, and response() returns the section response. It owns its domain,
/// mesh and model, and is the local solver behind fe2::XfemLocal [FeyelChaboche2000_FE2].
class XfemPatch {
public:
    /// Element of every cell: the shifted-Heaviside solid with small-strain kinematics.
    using element_type =
        xfem::Continuum<mat::Solid3D>;
    /// Element policy of the model: one element type, element_type.
    using XFEMPolicy = SingleElementPolicy<element_type>;
    /// Model of the patch: 3D solid, small strain, 3 standard DOFs per node (the enriched DOFs
    /// follow them).
    using model_type =
        Model<mat::Solid3D, kin::SmallStrain, 3, XFEMPolicy>;
    /// Nonlinear analysis of model_type; solve_sample creates one per solve.
    using analysis_type =
        NonlinearAnalysis<mat::Solid3D,
                          kin::SmallStrain,
                          3,
                          XFEMPolicy>;

    /// Value copy of the whole state of a patch, taken by checkpoint() and put back by restore().
    struct checkpoint_type {
        /// Specification of the patch, with its crack planes at the checkpoint.
        PatchSpec patch{};
        /// Last sample given to apply_sample.
        SiteSample last_boundary{};
        /// Target of the next solve.
        SiteSample pending_boundary{};
        /// Boundary of the last converged solve.
        SiteSample accepted_boundary{};
        /// Report of the last solve.
        PatchReport last_step{};
        /// Response of the last solve, without the peak-envelope filter.
        UpscalingReport current_response{};
        /// Response returned by response().
        UpscalingReport last_response{};
        /// Height of the first crack plane as a ratio z/L [-]; NaN before a build.
        double adjusted_crack_z{
            std::numeric_limits<double>::quiet_NaN()};
        /// Grading exponent p ≥ 1 of the z levels of the mesh [-].
        double bias_power{1.0};
        /// PatchSpec::bias_end of the last build; the mesh grading follows refined_end.
        ReducedRCLocalLongitudinalBiasLocation
            bias_end{
                ReducedRCLocalLongitudinalBiasLocation::fixed_end};
        /// End of the z axis toward which the mesh levels cluster.
        ReducedRCLocalLongitudinalBiasLocation
            refined_end{
                ReducedRCLocalLongitudinalBiasLocation::fixed_end};
        /// Number of model builds [-].
        std::size_t num_initializations{0};
        /// Activation records of the crack planes.
        std::vector<PlaneRecord>
            plane_records{};
        /// Whether apply_sample has set a pending boundary.
        bool has_pending_boundary{false};
        /// Whether a solve has converged since the last build.
        bool has_accepted_boundary{false};
        /// Whether solve_sample tries a plane activation after a converged solve.
        bool plane_activation{true};
        /// Whether the model was built.
        bool initialized{false};
        /// Copy of the model state (displacements, prescribed values, elements), present when
        /// the model was built. Its elements point into the domain that was live at the
        /// checkpoint.
        std::optional<model_type::checkpoint_type> model{};
    };

    /// Axial strain ε_zz of the affine section map at the patch point (x, y) [-].
    ///
    /// ε_zz = ε₀ + κ_y x + κ_z y. With the placement x = −z_beam and y = y_beam this is the
    /// fiber strain ε₀ − κ_y z_beam + κ_z y_beam of mat::FiberSection.
    ///
    /// \param axial_strain  ε₀ [-]
    /// \param curvature_y   κ_y [1/L]
    /// \param curvature_z   κ_z [1/L]
    /// \param x_prism       x of the point in the patch frame [L]
    /// \param y_prism       y of the point in the patch frame [L]
    /// \return ε_zz [-]
    [[nodiscard]] static double
    prism_strain(
        double axial_strain,
        double curvature_y,
        double curvature_z,
        double x_prism,
        double y_prism) noexcept
    {
        return axial_strain + curvature_y * x_prism + curvature_z * y_prism;
    }

    /// Axial displacement u_z of a top-face node under the affine section map [L].
    ///
    /// u_z = ū_z + L (κ_y x + κ_z y): the top translation plus the rotation L κ that a uniform
    /// curvature over the clamped patch gives to the top face. The axial strain enters only
    /// through ū_z.
    ///
    /// \param top_axial_translation_m  ū_z [L]
    /// \param patch_length_m           L [L]
    /// \param curvature_y              κ_y [1/L]
    /// \param curvature_z              κ_z [1/L]
    /// \param x_prism                  x of the node in the patch frame [L]
    /// \param y_prism                  y of the node in the patch frame [L]
    /// \return u_z [L]
    [[nodiscard]] static double
    top_displacement(
        double top_axial_translation_m,
        double patch_length_m,
        double curvature_y,
        double curvature_z,
        double x_prism,
        double y_prism) noexcept
    {
        return top_axial_translation_m +
               patch_length_m *
                   (curvature_y * x_prism + curvature_z * y_prism);
    }

    /// Patch with the given options; initialize_managed_local_model builds the model.
    ///
    /// \param options  material, crack, boundary, solver and output options
    explicit XfemPatch(
        XfemPatchOptions options = {})
        : options_{options}
    {}

    /// Value copy of the whole state of the patch.
    ///
    /// \return the copy; its model part is a deep copy of the live model when the model is
    ///         built, and its elements point into the current domain (see restore)
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint{};
        checkpoint.patch = patch_;
        checkpoint.last_boundary = last_boundary_;
        checkpoint.pending_boundary = pending_boundary_;
        checkpoint.accepted_boundary = accepted_boundary_;
        checkpoint.last_step = last_step_;
        checkpoint.current_response = current_response_;
        checkpoint.last_response = last_response_;
        checkpoint.adjusted_crack_z = effective_crack_z_over_l_;
        checkpoint.bias_power =
            effective_longitudinal_bias_power_;
        checkpoint.bias_end =
            effective_longitudinal_bias_location_;
        checkpoint.refined_end =
            effective_mesh_refinement_location_;
        checkpoint.num_initializations = initialization_count_;
        checkpoint.plane_records = plane_sequence_records_;
        checkpoint.has_pending_boundary = has_pending_boundary_;
        checkpoint.has_accepted_boundary = has_accepted_boundary_;
        checkpoint.plane_activation =
            automatic_activation_during_solve_;
        checkpoint.initialized = initialized_;
        if (initialized_ && model_) {
            checkpoint.model = model_->checkpoint();
        }
        return checkpoint;
    }

    /// Puts a checkpoint back.
    ///
    /// With a built model and a model part in the checkpoint, the model state is copied back
    /// (deep restore). Without a built model, the model is rebuilt from the checkpoint patch
    /// and the accepted (else pending) boundary of the checkpoint is written, with a virgin
    /// bulk and crack state: the displacements and cohesive histories of the checkpoint are
    /// lost, because its element copies point into a domain that this patch does not hold. A
    /// checkpoint without a model part rebuilds the model when it was built and drops the
    /// model otherwise. The samples, reports, responses, mesh data, plane records and flags of
    /// the checkpoint are then copied; the options and the VTK settings stay.
    ///
    /// \param checkpoint  copy taken by checkpoint()
    /// \pre for a deep restore, the live domain is the one of the checkpoint (not checked): a
    ///      plane activation after the checkpoint rebuilds the domain, and the element copies
    ///      of the checkpoint then point into the destroyed one, while patch_ takes the plane
    ///      list of the checkpoint and the live model keeps the later one
    void restore(const checkpoint_type& checkpoint)
    {
        const bool can_deep_restore =
            checkpoint.initialized && checkpoint.model.has_value() &&
            initialized_ && model_;
        if (can_deep_restore) {
            model_->restore(*checkpoint.model);
        } else if (checkpoint.initialized &&
                   checkpoint.model.has_value()) {
            // The element copies of a model checkpoint point into the domain that was live
            // when it was taken, which this patch does not hold when it has no model. The
            // topology is rebuilt and the boundary written again; the element copies are not
            // used.
            (void)initialize_managed_local_model(checkpoint.patch);
            if (model_ && checkpoint.has_accepted_boundary) {
                (void)apply_sample(
                    checkpoint.accepted_boundary);
            } else if (model_ && checkpoint.has_pending_boundary) {
                (void)apply_sample(
                    checkpoint.pending_boundary);
            }
        } else {
            if (checkpoint.initialized) {
                (void)initialize_managed_local_model(checkpoint.patch);
            } else {
                initialized_ = false;
                model_.reset();
                domain_.reset();
                grid_.reset();
                top_face_nodes_.clear();
            }
        }

        patch_ = checkpoint.patch;
        last_boundary_ = checkpoint.last_boundary;
        pending_boundary_ = checkpoint.pending_boundary;
        accepted_boundary_ = checkpoint.accepted_boundary;
        last_step_ = checkpoint.last_step;
        current_response_ = checkpoint.current_response;
        last_response_ = checkpoint.last_response;
        effective_crack_z_over_l_ = checkpoint.adjusted_crack_z;
        effective_longitudinal_bias_power_ =
            checkpoint.bias_power;
        effective_longitudinal_bias_location_ =
            checkpoint.bias_end;
        effective_mesh_refinement_location_ =
            checkpoint.refined_end;
        initialization_count_ = checkpoint.num_initializations;
        plane_sequence_records_ = checkpoint.plane_records;
        has_pending_boundary_ = checkpoint.has_pending_boundary;
        has_accepted_boundary_ = checkpoint.has_accepted_boundary;
        automatic_activation_during_solve_ =
            checkpoint.plane_activation;
        initialized_ = checkpoint.initialized && model_ != nullptr;
    }

    /// Sets the load steps and the bisection budget of the incremental transition.
    ///
    /// \param transition_steps  load steps from the accepted to the target boundary [-], raised
    ///                          to 1
    /// \param max_bisections    bisection levels allowed per load step [-], raised to 0
    void set_transition(int transition_steps,
                                       int max_bisections) noexcept
    {
        options_.transition_steps = std::max(1, transition_steps);
        options_.max_cuts = std::max(0, max_bisections);
    }

    /// Sets the files and arrays that write_vtk produces.
    void set_vtk_level(io::vtk::OutputLevel profile) noexcept
    {
        vtk_output_profile_ = profile;
    }

    /// Sets the crack files that write_vtk produces.
    void set_crack_filter(io::vtk::CrackFilter mode) noexcept
    {
        vtk_crack_filter_mode_ = mode;
    }

    /// Sets the quadrature-point arrays of the mesh output of write_vtk.
    void set_point_fields(
        io::vtk::FieldSet profile) noexcept
    {
        vtk_gauss_field_profile_ = profile;
    }

    /// Sets the configuration (reference, current or both) of the output of write_vtk.
    void set_placement(io::vtk::Placement frame) noexcept
    {
        vtk_placement_frame_ = frame;
    }

    /// When false, write_vtk writes neither material fields nor the quadrature-point file,
    /// whatever the output level.
    void set_vtk_emit_volume_fields(bool value) noexcept
    {
        vtk_emit_volume_fields_ = value;
    }

    /// When true (the default), solve_sample tries one plane activation after each converged
    /// solve; when false, only activate_planes activates planes.
    void set_automatic_crack_plane_activation_during_solve(
        bool enabled) noexcept
    {
        automatic_activation_during_solve_ = enabled;
    }

    /// Tries one automatic crack-plane activation at the current displacement.
    ///
    /// The caller calls it after it accepts a step. It does nothing unless
    /// PatchSpec::xfem_multiplane_mode is automatic or hybrid (see
    /// maybe_activate_automatic_crack_plane_after_accepted_step_).
    ///
    /// \param sample  sample of the accepted step; its index and time become the activation
    ///                step and time of an activated plane
    void activate_planes(
        const SiteSample& sample)
    {
        maybe_activate_automatic_crack_plane_after_accepted_step_(sample);
    }

    /// Files and arrays that write_vtk produces.
    [[nodiscard]] io::vtk::OutputLevel vtk_level() const noexcept
    {
        return vtk_output_profile_;
    }

    /// Quadrature-point arrays of the mesh output of write_vtk.
    [[nodiscard]] io::vtk::FieldSet
    point_fields() const noexcept
    {
        return vtk_gauss_field_profile_;
    }

    /// Configuration of the output of write_vtk.
    [[nodiscard]] io::vtk::Placement placement() const noexcept
    {
        return vtk_placement_frame_;
    }

    /// Builds the mesh, the elements, the crack planes and the boundary of the patch.
    ///
    /// The mesh is a hex8 box of width_m × depth_m × length_m with nx × ny × nz cells, graded
    /// along z by bias_power toward refined_end(). When the patch has no crack plane, one seed
    /// plane normal to z is added at z = r L, with r the requested ratio
    /// (PatchSpec::crack_z_over_l, else XfemPatchOptions::crack_z) moved off the node levels by
    /// adjusted_crack_z_ratio_for_mesh_. The seed plane is active except in PlaneMode::automatic,
    /// where it waits for the first strain-driven activation; its source is the one of a plane
    /// of unspecified origin in PlaneMode::single, and prescribed otherwise. Every element
    /// shares the elastic bulk and the cohesive law of the options, with β = 1 in the
    /// effective separation. The face z = 0 is clamped and the face z = L gets zero prescribed
    /// displacements until a sample is written. The responses and the last report are reset,
    /// the accepted-boundary flag is cleared (the pending one is kept), num_initializations()
    /// grows by one, and every plane not recorded yet gets a plane record.
    ///
    /// \param patch                         specification of the patch
    /// \param reset_plane_sequence_records  when true, clears the plane records first
    /// \return true when the model is built; false when a dimension or a cell count is not
    ///         positive (the patch is then left unchanged) or when the build throws (the model
    ///         is then dropped)
    [[nodiscard]] bool initialize_managed_local_model(
        const PatchSpec& patch,
        bool reset_plane_sequence_records = true)
    {
        if (patch.length_m <= 0.0 ||
            patch.width_m <= 0.0 ||
            patch.depth_m <= 0.0 ||
            patch.nx == 0 ||
            patch.ny == 0 ||
            patch.nz == 0) {
            return false;
        }

        if (reset_plane_sequence_records) {
            plane_sequence_records_.clear();
        }

        patch_ = patch;
        effective_crack_z_over_l_ = std::numeric_limits<double>::quiet_NaN();
        effective_longitudinal_bias_power_ =
            std::max(1.0, patch.bias_power);
        effective_longitudinal_bias_location_ =
            patch.bias_end;
        effective_mesh_refinement_location_ =
            patch.mesh_refinement_location_explicit
                ? patch.mesh_refinement_location
                : patch.bias_end;
        current_response_ = UpscalingReport{};
        last_response_ = UpscalingReport{};
        last_step_ = PatchReport{};
        initialization_count_ += 1;

        try {
            auto [domain, grid] = mesh::make_box(mesh::BoxSpec{
                .width = patch.width_m,
                .height = patch.depth_m,
                .length = patch.length_m,
                .num_cells_x = static_cast<int>(patch.nx),
                .num_cells_y = static_cast<int>(patch.ny),
                .num_cells_z = static_cast<int>(patch.nz),
                .hex = mesh::Hex::hex8,
                .longitudinal_bias_power =
                    effective_longitudinal_bias_power_,
                .longitudinal_bias_location =
                    to_prismatic_bias_location_(
                        effective_mesh_refinement_location_),
            });

            domain_ = std::make_unique<Domain<3>>(std::move(domain));
            grid_ = std::move(grid);

            mat::ContinuumIsotropicElasticMaterial mat_site{
                options_.concrete_elastic_modulus_mpa,
                options_.nu};
            Material<mat::Solid3D> material{
                mat_site,
                mat::ElasticUpdate{}};

            if (patch_.crack_planes.empty()) {
                const double requested_crack_ratio =
                    std::isfinite(patch_.crack_z_over_l)
                        ? patch_.crack_z_over_l
                        : options_.crack_z;
                const double crack_ratio =
                    adjusted_crack_z_ratio_for_mesh_(requested_crack_ratio,
                                                     patch_.nz);
                effective_crack_z_over_l_ = crack_ratio;
                const double crack_z =
                    crack_ratio * patch_.length_m;
                // In PlaneMode::automatic the seed plane stays inactive: it fixes the geometry
                // the model is built around while the patch waits for the strain-driven onset.
                // It cuts no element and enriches no node, so drop_inactive_seed_planes_
                // removes it as soon as a plane activates.
                PlaneSpec implicit{};
                implicit.point = {0.0, 0.0, crack_z};
                implicit.normal = {0.0, 0.0, 1.0};
                implicit.id = 1;
                implicit.sequence = 1;
                implicit.source =
                    patch_.xfem_multiplane_mode ==
                            PlaneMode::
                                single
                        ? ReducedRCManagedLocalCrackPlaneSource::legacy
                        : ReducedRCManagedLocalCrackPlaneSource::prescribed;
                implicit.active =
                    patch_.xfem_multiplane_mode !=
                    PlaneMode::automatic;
                patch_.crack_planes.push_back(implicit);
            } else {
                effective_crack_z_over_l_ =
                    std::clamp(patch_.crack_planes.front().point[2] /
                                   patch_.length_m,
                               0.0,
                               1.0);
            }

            std::vector<xfem::CrackPlane> crack_planes;
            crack_planes.reserve(patch_.crack_planes.size());
            for (const auto& plane : patch_.crack_planes) {
                crack_planes.emplace_back(
                    xfem::PlaneLevelSet{
                        Eigen::Vector3d{plane.point[0],
                                        plane.point[1],
                                        plane.point[2]},
                        Eigen::Vector3d{plane.normal[0],
                                        plane.normal[1],
                                        plane.normal[2]}},
                    plane.id,
                    plane.sequence,
                    to_xfem_source_(plane.source),
                    plane.activation_step,
                    plane.activation_time,
                    plane.active);
            }
            const xfem::CohesiveParameters cohesive{
                .normal_stiffness = options_.cohesive_normal_stiffness_mpa_per_m,
                .shear_stiffness = options_.cohesive_shear_stiffness_mpa_per_m,
                .tensile_strength = options_.cohesive_tensile_strength_mpa,
                .fracture_energy = options_.cohesive_fracture_energy_mn_per_m,
                .mode_mixity_weight = 1.0,
                .contact_stiffness =
                    options_.cohesive_compression_stiffness_mpa_per_m,
                .residual_shear =
                    options_.cohesive_residual_shear_fraction};

            std::vector<element_type> elements;
            elements.reserve(domain_->num_cells());
            for (auto& geometry : domain_->cells()) {
                elements.emplace_back(&geometry, material, crack_planes, cohesive);
            }

            model_ = std::make_unique<model_type>(*domain_, std::move(elements));

            for (PetscInt node_id : grid_->face_nodes(mesh::BoxFace::z_min)) {
                model_->fix_node(static_cast<std::size_t>(node_id));
            }
            top_face_nodes_ = grid_->face_nodes(mesh::BoxFace::z_max);
            for (PetscInt node_id : top_face_nodes_) {
                const auto id = static_cast<std::size_t>(node_id);
                model_->prescribe(id, 0, 0.0);
                model_->prescribe(id, 1, 0.0);
                model_->prescribe(id, 2, 0.0);
            }

            model_->setup();
            initialized_ = true;
            has_accepted_boundary_ = false;
            record_initial_crack_planes_();
            return true;
        } catch (...) {
            initialized_ = false;
            model_.reset();
            domain_.reset();
            grid_.reset();
            top_face_nodes_.clear();
            effective_crack_z_over_l_ =
                std::numeric_limits<double>::quiet_NaN();
            return false;
        }
    }

    /// Makes `sample` the last and the pending boundary and writes it on the top face.
    ///
    /// \param sample  macro sample of the site for the next solve
    /// \return false when the model is not built; otherwise the result of write_boundary
    [[nodiscard]] bool apply_sample(
        const SiteSample& sample)
    {
        if (!initialized_ || !model_ || !domain_) {
            return false;
        }

        last_boundary_ = sample;
        pending_boundary_ = sample;
        has_pending_boundary_ = true;
        return write_boundary(sample);
    }

    /// Writes the affine section map of `sample` as prescribed displacements of the top face.
    ///
    /// Every node (x, y) of the face z = L gets u_x = imposed_lateral_translation_x_(sample),
    /// u_y = sample.top_translation.y() (0 when XfemPatchOptions::prescribe_top_y is false) and
    /// u_z = top_displacement(sample.top_translation.z(), L, κ_y, κ_z, x, y), with κ_y and κ_z
    /// from imposed_curvature_y_ and imposed_curvature_z_. The rotation fields of the sample
    /// are not read, and the axial strain of the patch is ū_z / L, which equals
    /// sample.axial_strain only when the sample carries ū_z = ε₀ L. The stored samples do not
    /// change, so the incremental solve uses it for its intermediate boundaries.
    ///
    /// \param sample  sample whose boundary is written
    /// \return false when the model is not built, true otherwise
    [[nodiscard]] bool write_boundary(
        const SiteSample& sample)
    {
        if (!initialized_ || !model_ || !domain_) {
            return false;
        }

        for (PetscInt node_id : top_face_nodes_) {
            const auto id = static_cast<std::size_t>(node_id);
            const auto& node = domain_->node(id);

            // Affine section map in patch axes; prism_strain and the observation bars of the
            // VTK output use the same map.
            const double x = node.coord(0);
            const double ux = imposed_lateral_translation_x_(sample);
            const double uy = options_.prescribe_top_y
                ? sample.top_translation.y()
                : 0.0;
            const double uz =
                top_displacement(
                    sample.top_translation.z(),
                    patch_.length_m,
                    imposed_curvature_y_(sample),
                    imposed_curvature_z_(sample),
                    x,
                    node.coord(1));

            model_->queue_prescribed(id, 0, ux);
            model_->queue_prescribed(id, 1, uy);
            model_->queue_prescribed(id, 2, uz);
        }
        model_->flush_prescribed();
        return true;
    }

    /// Solves the patch for its pending boundary and builds the section response.
    ///
    /// With XfemPatchOptions::incremental, the boundary moves linearly from the accepted
    /// boundary (before the first acceptance, the target with its kinematics zeroed) to the
    /// target in transition_steps load steps with up to max_cuts bisection levels each, without
    /// external load; otherwise one nonlinear solve runs at the boundary already written. The
    /// target is the pending boundary, the sample of the last apply_sample, and `sample` only
    /// when no sample was ever applied. A converged solve makes the target the accepted
    /// boundary. The response (XfemPatchOptions::PatchHomogenization) is built from `sample`,
    /// whether the solve converged or not, and becomes sample_response(), and response()
    /// unless the peak envelope keeps an earlier one. After a converged solve with automatic
    /// activation during the solve enabled, one plane activation is tried.
    ///
    /// \param sample  macro sample of the step; its work increment (0 when not finite), its
    ///                damage indicator clamped to [0, 1] and its |steel stress| go to the report
    /// \return the report: convergence, hard_failure = not converged, iterations, final
    ///         residual norm, wall time [s] and a label: "converged", "petsc_snes_failed",
    ///         "managed_xfem_exception" when the solve throws (the responses are then kept) or
    ///         "managed_xfem_model_not_initialized"
    /// \pre apply_sample(sample) was called for this step (not checked)
    [[nodiscard]] PatchReport
    solve_sample(
        const SiteSample& sample)
    {
        PatchReport step{};
        if (!initialized_ || !model_) {
            step.converged = false;
            step.hard_failure = true;
            step.label = "managed_xfem_model_not_initialized";
            return step;
        }

        const auto t0 = std::chrono::steady_clock::now();
        try {
            analysis_type analysis{model_.get()};
            analysis.set_log(options_.log_steps);
            bool ok = false;
            if (options_.incremental) {
                const auto target =
                    has_pending_boundary_ ? pending_boundary_ : sample;
                const auto start =
                    has_accepted_boundary_
                        ? accepted_boundary_
                        : zero_boundary_anchor_(target);
                const int steps =
                    std::max(1, options_.transition_steps);
                const int max_bisections =
                    std::max(0, options_.max_cuts);
                // Control law of the transition: no external force, and the boundary
                // interpolated between start and target at the load parameter p ∈ [0, 1].
                auto scheme = solve::make_control(
                    [this, start, target](
                        double p, Vec f_full, Vec f_ext, model_type* model) {
                        VecCopy(f_full, f_ext);
                        VecScale(f_ext, 0.0);
                        (void)model;
                        const auto boundary =
                            interpolate_boundary_(start, target, p);
                        if (!this->write_boundary(boundary)) {
                            throw std::runtime_error(
                                "managed XFEM local boundary interpolation failed");
                        }
                    });
                ok = analysis.solve_incremental(
                    steps,
                    max_bisections,
                    std::move(scheme));
            } else {
                ok = analysis.solve();
            }
            const auto t1 = std::chrono::steady_clock::now();
            const auto& inc_diag = analysis.report();

            step.converged = ok;
            step.hard_failure = !ok;
            step.label = ok ? "converged" : "petsc_snes_failed";
            step.num_iter =
                inc_diag.num_iter > 0
                    ? inc_diag.num_iter
                    : static_cast<int>(analysis.num_iter());
            step.residual_norm = analysis.residual_norm();
            step.elapsed_seconds =
                std::chrono::duration<double>(t1 - t0).count();
            step.macro_work =
                std::isfinite(sample.macro_work_increment_mn_mm)
                    ? sample.macro_work_increment_mn_mm
                    : 0.0;
            step.macro_damage =
                std::clamp(sample.macro_damage_indicator, 0.0, 1.0);
            step.macro_steel =
                std::abs(sample.macro_steel_stress_mpa);

            last_step_ = step;
            if (ok) {
                accepted_boundary_ =
                    has_pending_boundary_ ? pending_boundary_ : sample;
                has_accepted_boundary_ = true;
            }
            auto response =
                options_.homogenization ==
                    XfemPatchOptions::
                        PatchHomogenization::reaction
                ? make_reaction_section_response_(sample, step)
                : make_linearized_section_response_(sample, step);
            current_response_ = response;
            if (options_.peak_envelope &&
                last_response_.is_valid() &&
                response.is_valid() &&
                response.resultants.size() > 1 &&
                last_response_.resultants.size() > 1) {
                if (std::abs(response.resultants(1)) >=
                    std::abs(last_response_.resultants(1))) {
                    last_response_ = response;
                }
            } else {
                last_response_ = response;
            }
            if (ok && automatic_activation_during_solve_) {
                maybe_activate_automatic_crack_plane_after_accepted_step_(
                    sample);
            }
            return step;
        } catch (...) {
            const auto t1 = std::chrono::steady_clock::now();
            step.converged = false;
            step.hard_failure = true;
            step.label = "managed_xfem_exception";
            step.elapsed_seconds =
                std::chrono::duration<double>(t1 - t0).count();
            last_step_ = step;
            return step;
        }
    }

    /// Section response returned to the macro side.
    ///
    /// \return the response of the last solve, or the one with the largest |M_y| so far when
    ///         XfemPatchOptions::peak_envelope is on: resultants [N, M_y, M_z] [F, F·L, F·L]
    ///         and a diagonal 3 × 3 stiffness ordered like them; empty before the first solve
    [[nodiscard]] UpscalingReport response() const
    {
        return last_response_;
    }

    /// Response of the last solve, converged or not, without the peak-envelope filter of
    /// response().
    ///
    /// Callers that trace the returned moment sample by sample read this one.
    [[nodiscard]] const UpscalingReport&
    sample_response() const noexcept
    {
        return current_response_;
    }

    /// Number of model builds [-], rebuilds after plane activations included; restore sets it
    /// to the value of the checkpoint.
    [[nodiscard]] std::size_t num_initializations() const noexcept
    {
        return initialization_count_;
    }

    /// Number of nodes of the patch mesh [-]; 0 before a build.
    [[nodiscard]] std::size_t num_nodes() const noexcept
    {
        return domain_ ? domain_->num_nodes() : 0;
    }

    /// Number of cells of the patch mesh [-]; 0 before a build.
    [[nodiscard]] std::size_t num_elements() const noexcept
    {
        return domain_ ? domain_->num_cells() : 0;
    }

    /// Last sample given to apply_sample.
    [[nodiscard]] const SiteSample&
    last_sample() const noexcept
    {
        return last_boundary_;
    }

    /// Report of the last solve_sample.
    [[nodiscard]] const PatchReport&
    last_report() const noexcept
    {
        return last_step_;
    }

    /// Height of the first crack plane as a ratio z/L [-].
    ///
    /// It is the seed-plane ratio after the off-grid adjustment, or, when the patch came with
    /// crack planes or after a plane activation, the z/L of the point of the first plane
    /// clamped to [0, 1], whatever its normal. NaN before a build and after a failed one.
    [[nodiscard]] double adjusted_crack_z() const noexcept
    {
        return effective_crack_z_over_l_;
    }

    /// Grading exponent p ≥ 1 of the z levels of the mesh [-].
    [[nodiscard]] double bias_power() const noexcept
    {
        return effective_longitudinal_bias_power_;
    }

    /// PatchSpec::bias_end of the last build. The mesh grading follows refined_end().
    [[nodiscard]] ReducedRCLocalLongitudinalBiasLocation
    bias_end() const noexcept
    {
        return effective_longitudinal_bias_location_;
    }

    /// End of the z axis toward which the mesh levels cluster: PatchSpec::mesh_refinement_location
    /// when mesh_refinement_location_explicit, else PatchSpec::bias_end.
    [[nodiscard]] ReducedRCLocalLongitudinalBiasLocation
    refined_end() const noexcept
    {
        return effective_mesh_refinement_location_;
    }

    /// Structured grid of the patch mesh, not owned; null before a build.
    [[nodiscard]] const mesh::BoxGrid* grid() const noexcept
    {
        return grid_ ? &(*grid_) : nullptr;
    }

    /// Crack records of every crack-surface point at the current displacement, with their
    /// summary.
    ///
    /// Not const: the elements create their cohesive states at first use.
    ///
    /// \return the records (empty before a build) and their mat::CrackReport
    [[nodiscard]] fe2::CrackSnapshot cracks()
    {
        fe2::CrackSnapshot state{};
        state.cracks = collect_crack_records_();
        state.report = summarize_crack_records_(state.cracks);
        return state;
    }

    /// Activation records of the crack planes, one per plane id, in recording order.
    [[nodiscard]] const std::vector<PlaneRecord>&
    plane_records() const noexcept
    {
        return plane_sequence_records_;
    }

    /// Writes the cut-cell integration report of every element and plane as CSV.
    ///
    /// One row per element and plane: the site id, the DMPlex id of the cell and the fields of
    /// xfem::CutCellReport (plane id, sequence, status, cell volume, Gauss and reference side
    /// volumes [L³], relative volume error [-], crack area [L²] and the Gauss-point counts).
    /// Only the header is written before a build. The parent directory is created when
    /// missing.
    ///
    /// \param path  output file
    /// \throws std::filesystem::filesystem_error when the parent directory cannot be created
    void write_cell_volumes(
        const std::filesystem::path& path) const
    {
        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream out(path);
        out << "site_id,element_id,plane_id,sequence_id,status,"
               "total_volume,gauss_positive_volume,gauss_negative_volume,"
               "reference_positive_volume,reference_negative_volume,"
               "positive_volume_relative_error,interface_area,"
               "positive_gauss_points,negative_gauss_points,"
               "interface_gauss_points\n";
        if (!model_) {
            return;
        }
        out << std::setprecision(16);
        for (const auto& element : model_->elements()) {
            const auto& planes = element.planes();
            for (std::size_t plane = 0; plane < planes.size(); ++plane) {
                const auto audit =
                    element.cut_report(plane);
                out << patch_.site << "," << element.plex_id() << ","
                    << audit.plane << "," << audit.sequence << ","
                    << audit.status << "," << audit.volume << ","
                    << audit.gauss_positive_volume << ","
                    << audit.gauss_negative_volume << ","
                    << audit.reference_positive_volume << ","
                    << audit.reference_negative_volume << ","
                    << audit.error << ","
                    << audit.area << ","
                    << audit.positive_gauss_points << ","
                    << audit.negative_gauss_points << ","
                    << audit.interface_gauss_points << "\n";
            }
        }
    }

    /// Writes plane_records() as CSV.
    ///
    /// One row per record: site, plane id, sequence, source label, activation step and time,
    /// point [L], normal [-], criterion (the largest principal strain at an automatic
    /// activation [-], 0 for a prescribed plane) and status. The parent directory is created
    /// when missing.
    ///
    /// \param path  output file
    /// \throws std::filesystem::filesystem_error when the parent directory cannot be created
    void write_plane_records(
        const std::filesystem::path& path) const
    {
        if (!path.parent_path().empty()) {
            std::filesystem::create_directories(path.parent_path());
        }
        std::ofstream out(path);
        out << "site_id,plane_id,sequence_id,source,activation_step,"
               "activation_time,point_x,point_y,point_z,normal_x,normal_y,"
               "normal_z,criterion_value,status\n";
        for (const auto& record : plane_sequence_records_) {
            out << record.site << "," << record.plane << ","
                << record.sequence << "," << to_string(record.source)
                << "," << record.activation_step << ","
                << record.activation_time << "," << record.point[0] << ","
                << record.point[1] << "," << record.point[2] << ","
                << record.normal[0] << "," << record.normal[1] << ","
                << record.normal[2] << "," << record.criterion << ","
                << record.status << "\n";
        }
    }

    /// Number of active crack planes of the patch [-].
    [[nodiscard]] std::size_t num_active_planes() const noexcept
    {
        return static_cast<std::size_t>(std::ranges::count_if(
            patch_.crack_planes,
            [](const PlaneSpec& plane) {
                return plane.active;
            }));
    }

    /// Id of the active plane with the largest sequence, the later one on a tie; 0 when none
    /// is active.
    [[nodiscard]] int last_plane_id() const noexcept
    {
        int last = 0;
        int last_sequence = std::numeric_limits<int>::min();
        for (const auto& plane : patch_.crack_planes) {
            if (!plane.active) {
                continue;
            }
            if (plane.sequence >= last_sequence) {
                last_sequence = plane.sequence;
                last = plane.id;
            }
        }
        return last;
    }

    /// Writes the VTK files of the current state of the patch for one output step.
    ///
    /// Files are `<site_output_dir>/managed_xfem_step_<step_count, 6 digits>_<kind>.vtu`: the
    /// mesh; the quadrature points, unless the output level is minimal or the volume fields
    /// are off; the crack glyphs, all of them or the visible ones or both per CrackFilter,
    /// unless the level is minimal; and the observation bars as lines and as tubes, at every
    /// output level, minimal included. With
    /// Placement::both a second mesh, quadrature-point and bar set is written in current
    /// coordinates. With PatchSpec::vtk_global_placement every point is mapped to the global
    /// frame, X = vtk_origin + [vtk_e_x vtk_e_y vtk_e_z] x, and vtk_displacement_offset is
    /// added to the displacements. The report leaves empty the paths of the files not written.
    /// It does not list the current-configuration mesh and quadrature-point files of
    /// Placement::both, and its num_visible stays 0. The second argument, a pseudo-time, is
    /// ignored.
    ///
    /// \param site_output_dir        directory of the site, created when missing
    /// \param step_count             output step number in the file names [-]
    /// \param min_abs_crack_opening  opening above which a crack glyph is visible [L]
    /// \return the report: written = true with status "written"; otherwise written = false
    ///         and the status "managed_xfem_model_not_initialized" or the message of the caught
    ///         exception
    [[nodiscard]] ReducedRCManagedXfemLocalVTKSnapshot write_vtk(
        const std::filesystem::path& site_output_dir,
        double /*time*/,
        int step_count,
        double min_abs_crack_opening = 0.0)
    {
        ReducedRCManagedXfemLocalVTKSnapshot snapshot{};
        if (!initialized_ || !model_ || !domain_ || !grid_) {
            snapshot.status = "managed_xfem_model_not_initialized";
            return snapshot;
        }

        try {
            std::filesystem::create_directories(site_output_dir);
            const auto prefix =
                site_output_dir /
                std::format("managed_xfem_step_{:06d}", step_count);
            snapshot.mesh_path = prefix.string() + "_mesh.vtu";
            snapshot.gauss_path = prefix.string() + "_gauss.vtu";
            snapshot.cracks_path = prefix.string() + "_cracks.vtu";
            snapshot.cracks_visible_path =
                prefix.string() + "_cracks_visible.vtu";
            snapshot.rebar_path = prefix.string() + "_rebar.vtu";
            snapshot.current_rebar_path =
                prefix.string() + "_current_rebar.vtu";
            snapshot.rebar_tubes_path =
                prefix.string() + "_rebar_tubes.vtu";
            snapshot.current_rebar_tubes_path =
                prefix.string() + "_current_rebar_tubes.vtu";

            io::vtk::ModelExporter exporter{*model_};
            exporter.set_point_fields(vtk_gauss_field_profile_);
            exporter.set_current_point_coordinates(
                vtk_placement_frame_ == io::vtk::Placement::current);
            if (patch_.vtk_global_placement) {
                Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
                for (int r = 0; r < 3; ++r) {
                    basis(r, 0) = patch_.vtk_e_x[static_cast<std::size_t>(r)];
                    basis(r, 1) = patch_.vtk_e_y[static_cast<std::size_t>(r)];
                    basis(r, 2) = patch_.vtk_e_z[static_cast<std::size_t>(r)];
                }
                exporter.set_transform(
                    Eigen::Vector3d{patch_.vtk_origin[0],
                                    patch_.vtk_origin[1],
                                    patch_.vtk_origin[2]},
                    basis);
                exporter.set_offset(
                    Eigen::Vector3d{patch_.vtk_displacement_offset[0],
                                    patch_.vtk_displacement_offset[1],
                                    patch_.vtk_displacement_offset[2]});
            }
            exporter.set_displacement();
            if (vtk_output_profile_ != io::vtk::OutputLevel::minimal &&
                vtk_emit_volume_fields_) {
                exporter.compute_material_fields();
                if (vtk_output_profile_ == io::vtk::OutputLevel::padded) {
                    exporter.add_crack_defaults();
                }
            }
            exporter.set_gauss_metadata(
                patch_.site,
                patch_.vtk_global_placement
                    ? patch_.vtk_parent_element_id
                    : patch_.site,
                1.0);
            exporter.write_mesh(snapshot.mesh_path);
            if (vtk_output_profile_ != io::vtk::OutputLevel::minimal &&
                vtk_emit_volume_fields_) {
                exporter.write_gauss_points(snapshot.gauss_path);
            } else {
                snapshot.gauss_path.clear();
            }

            if (vtk_placement_frame_ == io::vtk::Placement::both) {
                io::vtk::ModelExporter current_exporter{*model_};
                current_exporter.set_point_fields(
                    vtk_gauss_field_profile_);
                current_exporter.set_current_point_coordinates(true);
                if (patch_.vtk_global_placement) {
                    Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
                    for (int r = 0; r < 3; ++r) {
                        basis(r, 0) =
                            patch_.vtk_e_x[static_cast<std::size_t>(r)];
                        basis(r, 1) =
                            patch_.vtk_e_y[static_cast<std::size_t>(r)];
                        basis(r, 2) =
                            patch_.vtk_e_z[static_cast<std::size_t>(r)];
                    }
                    current_exporter.set_transform(
                        Eigen::Vector3d{patch_.vtk_origin[0],
                                        patch_.vtk_origin[1],
                                        patch_.vtk_origin[2]},
                        basis);
                    current_exporter.set_offset(
                        Eigen::Vector3d{
                            patch_.vtk_displacement_offset[0],
                            patch_.vtk_displacement_offset[1],
                            patch_.vtk_displacement_offset[2]});
                }
                current_exporter.set_displacement();
                if (vtk_output_profile_ != io::vtk::OutputLevel::minimal &&
                    vtk_emit_volume_fields_) {
                    current_exporter.compute_material_fields();
                    if (vtk_output_profile_ ==
                        io::vtk::OutputLevel::padded)
                    {
                        current_exporter
                            .add_crack_defaults();
                    }
                }
                current_exporter.set_gauss_metadata(
                    patch_.site,
                    patch_.vtk_global_placement
                        ? patch_.vtk_parent_element_id
                        : patch_.site,
                    1.0);
                current_exporter.write_mesh(
                    prefix.string() + "_current_mesh.vtu");
                if (vtk_output_profile_ != io::vtk::OutputLevel::minimal &&
                    vtk_emit_volume_fields_) {
                    current_exporter.write_gauss_points(
                        prefix.string() + "_current_gauss.vtu");
                }
            } else {
                snapshot.current_rebar_path.clear();
                snapshot.current_rebar_tubes_path.clear();
            }

            write_observation_rebar_vtu_(
                snapshot.rebar_path,
                vtk_placement_frame_ == io::vtk::Placement::current,
                false);
            write_observation_rebar_vtu_(
                snapshot.rebar_tubes_path,
                vtk_placement_frame_ == io::vtk::Placement::current,
                true);
            if (vtk_placement_frame_ == io::vtk::Placement::both) {
                write_observation_rebar_vtu_(
                    snapshot.current_rebar_path,
                    true,
                    false);
                write_observation_rebar_vtu_(
                    snapshot.current_rebar_tubes_path,
                    true,
                    true);
            }

            const auto cracks = collect_crack_records_();
            snapshot.num_cracks = cracks.size();
            snapshot.num_planes = num_active_planes();
            snapshot.last_plane_id =
                last_plane_id();
            if (vtk_output_profile_ != io::vtk::OutputLevel::minimal) {
                const auto parent_element_id = patch_.vtk_global_placement
                    ? patch_.vtk_parent_element_id
                    : patch_.site;
                const bool write_raw =
                    vtk_crack_filter_mode_ == io::vtk::CrackFilter::all ||
                    vtk_crack_filter_mode_ == io::vtk::CrackFilter::both;
                const bool write_visible =
                    vtk_crack_filter_mode_ ==
                        io::vtk::CrackFilter::visible ||
                    vtk_crack_filter_mode_ == io::vtk::CrackFilter::both;
                if (write_raw) {
                    write_crack_records_vtu_(
                        snapshot.cracks_path,
                        cracks,
                        *grid_,
                        patch_.site,
                        parent_element_id,
                        min_abs_crack_opening,
                        false,
                        patch_);
                } else {
                    snapshot.cracks_path.clear();
                }
                if (write_visible) {
                    write_crack_records_vtu_(
                        snapshot.cracks_visible_path,
                        cracks,
                        *grid_,
                        patch_.site,
                        parent_element_id,
                        min_abs_crack_opening,
                        true,
                        patch_);
                } else {
                    snapshot.cracks_visible_path.clear();
                }
            } else {
                snapshot.cracks_path.clear();
                snapshot.cracks_visible_path.clear();
            }

            snapshot.written = true;
            snapshot.status = "written";
        } catch (const std::exception& ex) {
            snapshot.written = false;
            snapshot.status =
                std::format("managed_xfem_vtk_exception: {}", ex.what());
        } catch (...) {
            snapshot.written = false;
            snapshot.status = "managed_xfem_vtk_unknown_exception";
        }
        return snapshot;
    }

private:
    /// xfem::PlaneSource of the source of a patch plane, one to one; the source of a plane of
    /// unspecified origin, used by the seed plane of PlaneMode::single, maps to
    /// xfem::PlaneSource::unspecified.
    [[nodiscard]] static xfem::PlaneSource to_xfem_source_(
        ReducedRCManagedLocalCrackPlaneSource source) noexcept
    {
        switch (source) {
            case ReducedRCManagedLocalCrackPlaneSource::legacy:
                return xfem::PlaneSource::unspecified;
            case ReducedRCManagedLocalCrackPlaneSource::prescribed:
                return xfem::PlaneSource::prescribed;
            case ReducedRCManagedLocalCrackPlaneSource::automatic:
                return xfem::PlaneSource::automatic;
            case ReducedRCManagedLocalCrackPlaneSource::macro_inferred:
                return xfem::PlaneSource::macro_inferred;
        }
        return xfem::PlaneSource::unspecified;
    }

    /// True when some element has crack-surface quadrature points of the plane at position
    /// `plane_index`, that is, when the plane cuts the mesh.
    [[nodiscard]] bool plane_has_surface_(std::size_t plane_index) const
    {
        if (!model_) {
            return false;
        }
        for (const auto& element : model_->elements()) {
            if (element.has_surface(plane_index)) {
                return true;
            }
        }
        return false;
    }

    /// True when plane_records() already holds a record of the plane `plane_id`.
    [[nodiscard]] bool has_sequence_record_for_plane_(int plane_id) const
        noexcept
    {
        return std::ranges::any_of(
            plane_sequence_records_,
            [plane_id](const auto& record) {
                return record.plane == plane_id;
            });
    }

    /// Records `plane` with `status`, unless its id is already recorded.
    ///
    /// \param plane   plane to record
    /// \param status  "active", "inactive" or "inactive_not_cut"; stored as a view, so it must
    ///                outlive the record (the callers pass string literals)
    void append_plane_sequence_record_(
        const PlaneSpec& plane,
        std::string_view status)
    {
        if (has_sequence_record_for_plane_(plane.id)) {
            return;
        }
        plane_sequence_records_.push_back(
            PlaneRecord{
                .site = patch_.site,
                .plane = plane.id,
                .sequence = plane.sequence,
                .source = plane.source,
                .activation_step = plane.activation_step,
                .activation_time = plane.activation_time,
                .point = plane.point,
                .normal = plane.normal,
                .criterion = plane.criterion,
                .status = status});
    }

    /// Records every plane of the patch after a build: "inactive" for an inactive plane,
    /// "active" for an active plane that cuts the mesh, "inactive_not_cut" for one that does
    /// not.
    void record_initial_crack_planes_()
    {
        for (std::size_t i = 0; i < patch_.crack_planes.size(); ++i) {
            const auto& plane = patch_.crack_planes[i];
            const std::string_view status =
                !plane.active ? "inactive"
                              : (plane_has_surface_(i) ? "active"
                                                       : "inactive_not_cut");
            append_plane_sequence_record_(plane, status);
        }
    }

    /// Crack records of every element at the current displacement, one per crack-surface
    /// point (xfem::Continuum::crack_records); empty before a build.
    [[nodiscard]] std::vector<mat::CrackRecord> collect_crack_records_()
    {
        std::vector<mat::CrackRecord> records;
        if (!model_) {
            return records;
        }
        for (auto& element : model_->elements()) {
            auto element_records =
                element.crack_records(model_->displacement());
            records.insert(records.end(),
                           element_records.begin(),
                           element_records.end());
        }
        return records;
    }

    /// Summary of `records`, accumulated by mat::accumulate.
    [[nodiscard]] static mat::CrackReport summarize_crack_records_(
        const std::vector<mat::CrackRecord>& records) noexcept
    {
        mat::CrackReport summary{};
        for (const auto& record : records) {
            mat::accumulate(summary, record);
        }
        return summary;
    }

    /// Writes the observation bars of the patch as a VTK unstructured grid.
    ///
    /// Eight bars run along z at the corners and the mid-sides of the section, their centers
    /// at cover + d/2 from the faces. They are not part of the model: each bar takes the axial
    /// strain ε = prism_strain(ε₀, κ_y, κ_z, x, y) of the last sample, with the imposed
    /// curvatures recomputed from the current state, and the stress σ = E_s ε without yield,
    /// so yield_ratio = |σ| / f_y may exceed 1. The displacement of a bar point interpolates
    /// the standard displacements of the corner nodes of its cell trilinearly; the enriched
    /// DOFs are not read, so the bars do not show the crack jump. The bond arrays are written
    /// as zeros: the patch has no bond model. Each segment between two z levels of the grid is
    /// a line cell, or ten quads of a tube surface. An empty grid is written when the section
    /// leaves no room for the bars.
    ///
    /// \param filename        output file; nothing is written when it is empty
    /// \param current_points  when true, points at X + u and a zero displacement array; when
    ///                        false, points at X and the displacement array u
    /// \param tube_surface    when true, tube surfaces; when false, line segments
    /// \pre the model is built (not checked)
    void write_observation_rebar_vtu_(
        const std::string& filename,
        bool current_points,
        bool tube_surface) const
    {
        if (filename.empty() || !grid_) {
            return;
        }

        vtkNew<vtkPoints> pts;
        vtkNew<vtkUnstructuredGrid> tube_grid;

        vtkNew<vtkDoubleArray> disp_arr;
        disp_arr->SetName("displacement");
        disp_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> stress_arr;
        stress_arr->SetName("axial_stress");
        stress_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> area_arr;
        area_arr->SetName("bar_area");
        area_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> tube_rad_arr;
        tube_rad_arr->SetName("TubeRadius");
        tube_rad_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> strain_arr;
        strain_arr->SetName("axial_strain");
        strain_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> yield_ratio_arr;
        yield_ratio_arr->SetName("yield_ratio");
        yield_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bar_id_arr;
        bar_id_arr->SetName("bar_id");
        bar_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_arr;
        bond_slip_arr->SetName("bond_slip");
        bond_slip_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_axial_arr;
        bond_slip_axial_arr->SetName("bond_slip_axial");
        bond_slip_axial_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_transverse_arr;
        bond_slip_transverse_arr->SetName("bond_slip_transverse");
        bond_slip_transverse_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_vector_arr;
        bond_slip_vector_arr->SetName("bond_slip_vector");
        bond_slip_vector_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> bond_force_arr;
        bond_force_arr->SetName("bond_force");
        bond_force_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_force_axial_arr;
        bond_force_axial_arr->SetName("bond_force_axial");
        bond_force_axial_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_force_transverse_arr;
        bond_force_transverse_arr->SetName("bond_force_transverse");
        bond_force_transverse_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_tangent_axial_arr;
        bond_tangent_axial_arr->SetName("bond_tangent_axial");
        bond_tangent_axial_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_ratio_arr;
        bond_slip_ratio_arr->SetName("bond_slip_ratio");
        bond_slip_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_valid_arr;
        bond_slip_valid_arr->SetName("bond_slip_valid");
        bond_slip_valid_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> site_arr;
        site_arr->SetName("site_id");
        site_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> parent_arr;
        parent_arr->SetName("parent_element_id");
        parent_arr->SetNumberOfComponents(1);

        Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
        Eigen::Vector3d origin = Eigen::Vector3d::Zero();
        Eigen::Vector3d displacement_offset = Eigen::Vector3d::Zero();
        if (patch_.vtk_global_placement) {
            origin = Eigen::Vector3d{patch_.vtk_origin[0],
                                     patch_.vtk_origin[1],
                                     patch_.vtk_origin[2]};
            displacement_offset =
                Eigen::Vector3d{patch_.vtk_displacement_offset[0],
                                patch_.vtk_displacement_offset[1],
                                patch_.vtk_displacement_offset[2]};
            for (int r = 0; r < 3; ++r) {
                basis(r, 0) = patch_.vtk_e_x[static_cast<std::size_t>(r)];
                basis(r, 1) = patch_.vtk_e_y[static_cast<std::size_t>(r)];
                basis(r, 2) = patch_.vtk_e_z[static_cast<std::size_t>(r)];
            }
        }

        const auto map_point = [&](const Eigen::Vector3d& p) {
            return patch_.vtk_global_placement ? origin + basis * p : p;
        };
        const auto map_vector = [&](const Eigen::Vector3d& v) {
            return patch_.vtk_global_placement ? basis * v : v;
        };

        const double length = patch_.length_m;
        const double radius = 0.5 * options_.observation_rebar_diameter_m;
        const double cover_to_center =
            options_.observation_rebar_cover_m + radius;
        const double half_x =
            0.5 * patch_.width_m - cover_to_center;
        const double half_y =
            0.5 * patch_.depth_m - cover_to_center;
        const double bar_area =
            3.1415926535897932384626433832795 * radius * radius;
        const double fy =
            std::max(1.0, options_.observation_rebar_yield_strength_mpa);
        const double Es = options_.observation_rebar_elastic_modulus_mpa;

        if (!(length > 0.0) || !(radius > 0.0) ||
            !(half_x > 0.0) || !(half_y > 0.0)) {
            tube_grid->SetPoints(pts);
            tube_grid->GetPointData()->AddArray(disp_arr);
            tube_grid->GetPointData()->SetActiveVectors("displacement");
            io::vtk::write_grid(tube_grid, filename);
            return;
        }

        std::vector<double> z_coords = grid_->z_coordinates;
        if (z_coords.size() < 2) {
            z_coords = {0.0, length};
        }

        // Bar centers (x, y): four corners, then the mid-sides of the four faces.
        const std::array<Eigen::Vector2d, 8> bars = {
            Eigen::Vector2d{-half_x, -half_y},
            Eigen::Vector2d{ half_x, -half_y},
            Eigen::Vector2d{ half_x,  half_y},
            Eigen::Vector2d{-half_x,  half_y},
            Eigen::Vector2d{ 0.0,    -half_y},
            Eigen::Vector2d{ half_x,  0.0},
            Eigen::Vector2d{ 0.0,     half_y},
            Eigen::Vector2d{-half_x,  0.0},
        };

        PetscInt local_size = 0;
        VecGetLocalSize(model_->displacement(), &local_size);
        const PetscScalar* u_arr = nullptr;
        VecGetArrayRead(model_->displacement(), &u_arr);

        // Index of the cell along one axis that contains `value`, by a scan of the cell ends
        // with a tolerance of 1e-12 m; clamped to the first and the last cell.
        const auto locate_element =
            [](const mesh::BoxGrid& grid,
               int n_elem,
               double value,
               auto coord_at) {
            const int step = std::max(1, grid.step);
            if (n_elem <= 1) {
                return 0;
            }
            constexpr double tol = 1.0e-12;
            if (value <= coord_at(0) + tol) {
                return 0;
            }
            for (int e = 0; e < n_elem; ++e) {
                const double right = coord_at((e + 1) * step);
                if (value <= right + tol) {
                    return e;
                }
            }
            return n_elem - 1;
        };

        // Standard displacement of grid node (ix, iy, iz), read from the local displacement
        // vector at the first three DOFs of the node; zero for a node outside the grid.
        const auto node_displacement =
            [&](int ix, int iy, int iz) -> Eigen::Vector3d {
            const PetscInt node_id = grid_->node_id(ix, iy, iz);
            if (node_id < 0 ||
                static_cast<std::size_t>(node_id) >= domain_->num_nodes()) {
                return Eigen::Vector3d::Zero();
            }
            const auto& node =
                domain_->node(static_cast<std::size_t>(node_id));
            const auto dofs = node.dofs();
            Eigen::Vector3d u = Eigen::Vector3d::Zero();
            for (std::size_t d = 0; d < 3 && d < dofs.size(); ++d) {
                const PetscInt idx = dofs[d];
                if (idx >= 0 && idx < local_size) {
                    u[static_cast<Eigen::Index>(d)] =
                        static_cast<double>(u_arr[idx]);
                }
            }
            return u;
        };

        // Displacement at the patch point p: trilinear interpolation of the standard
        // displacements of the eight corner nodes of its cell.
        const auto local_displacement =
            [&](const Eigen::Vector3d& p) -> Eigen::Vector3d {
            const int ix_e = locate_element(
                *grid_, grid_->num_cells_x, p.x(),
                [this](int i) { return grid_->x(i); });
            const int iy_e = locate_element(
                *grid_, grid_->num_cells_y, p.y(),
                [this](int i) { return grid_->y(i); });
            const int iz_e = locate_element(
                *grid_, grid_->num_cells_z, p.z(),
                [this](int i) { return grid_->z(i); });

            const int step = std::max(1, grid_->step);
            const int ix0 = ix_e * step;
            const int iy0 = iy_e * step;
            const int iz0 = iz_e * step;
            const int ix1 = ix0 + step;
            const int iy1 = iy0 + step;
            const int iz1 = iz0 + step;

            const auto fraction = [](double value, double a, double b) {
                const double denom = b - a;
                if (std::abs(denom) <= 1.0e-14) {
                    return 0.0;
                }
                return std::clamp((value - a) / denom, 0.0, 1.0);
            };
            const double rx = fraction(
                p.x(), grid_->x(ix0), grid_->x(ix1));
            const double ry = fraction(
                p.y(), grid_->y(iy0), grid_->y(iy1));
            const double rz = fraction(
                p.z(), grid_->z(iz0), grid_->z(iz1));

            const double wx[2] = {1.0 - rx, rx};
            const double wy[2] = {1.0 - ry, ry};
            const double wz[2] = {1.0 - rz, rz};
            Eigen::Vector3d u = Eigen::Vector3d::Zero();
            for (int a = 0; a < 2; ++a) {
                for (int b = 0; b < 2; ++b) {
                    for (int c = 0; c < 2; ++c) {
                        const double w = wx[a] * wy[b] * wz[c];
                        u += w * node_displacement(
                            a == 0 ? ix0 : ix1,
                            b == 0 ? iy0 : iy1,
                            c == 0 ? iz0 : iz1);
                    }
                }
            }
            return u;
        };

        // Adds the bar segment from local_p0 to local_p1 (patch frame) with its cell data,
        // as one line or as ten quads around the axis.
        const auto insert_tube_segment =
            [&](const Eigen::Vector3d& local_p0,
                const Eigen::Vector3d& local_p1,
                double axial_sigma,
                double axial_eps,
                double bar_id)
        {
            Eigen::Vector3d u0 =
                displacement_offset + map_vector(local_displacement(local_p0));
            Eigen::Vector3d u1 =
                displacement_offset + map_vector(local_displacement(local_p1));
            Eigen::Vector3d p0 = map_point(local_p0);
            Eigen::Vector3d p1 = map_point(local_p1);
            if (current_points) {
                p0 += u0;
                p1 += u1;
                u0.setZero();
                u1.setZero();
            }

            const Eigen::Vector3d axis = p1 - p0;
            const double segment_length = axis.norm();
            if (segment_length <= 1.0e-14) {
                return;
            }
            const Eigen::Vector3d e = axis / segment_length;
            Eigen::Vector3d a =
                std::abs(e.dot(Eigen::Vector3d::UnitX())) < 0.9
                    ? Eigen::Vector3d::UnitX()
                    : Eigen::Vector3d::UnitY();
            const Eigen::Vector3d n1 = e.cross(a).normalized();
            const Eigen::Vector3d n2 = e.cross(n1).normalized();

            const auto add_rebar_cell_data = [&]() {
                stress_arr->InsertNextValue(axial_sigma);
                area_arr->InsertNextValue(bar_area);
                tube_rad_arr->InsertNextValue(radius);
                strain_arr->InsertNextValue(axial_eps);
                yield_ratio_arr->InsertNextValue(
                    std::abs(axial_sigma) / fy);
                bar_id_arr->InsertNextValue(bar_id);
                bond_slip_arr->InsertNextValue(0.0);
                bond_slip_axial_arr->InsertNextValue(0.0);
                bond_slip_transverse_arr->InsertNextValue(0.0);
                bond_slip_vector_arr->InsertNextTuple3(0.0, 0.0, 0.0);
                bond_force_arr->InsertNextValue(0.0);
                bond_force_axial_arr->InsertNextValue(0.0);
                bond_force_transverse_arr->InsertNextValue(0.0);
                bond_tangent_axial_arr->InsertNextValue(0.0);
                bond_slip_ratio_arr->InsertNextValue(0.0);
                bond_slip_valid_arr->InsertNextValue(0.0);
                site_arr->InsertNextValue(
                    static_cast<double>(patch_.site));
                parent_arr->InsertNextValue(
                    static_cast<double>(patch_.vtk_global_placement
                        ? patch_.vtk_parent_element_id
                        : patch_.site));
            };

            if (!tube_surface) {
                vtkIdType ids[2];
                ids[0] = pts->InsertNextPoint(p0.x(), p0.y(), p0.z());
                disp_arr->InsertNextTuple3(u0.x(), u0.y(), u0.z());
                ids[1] = pts->InsertNextPoint(p1.x(), p1.y(), p1.z());
                disp_arr->InsertNextTuple3(u1.x(), u1.y(), u1.z());
                tube_grid->InsertNextCell(VTK_LINE, 2, ids);
                add_rebar_cell_data();
                return;
            }

            constexpr int sides = 10;
            constexpr double two_pi = 6.283185307179586476925286766559;
            for (int s = 0; s < sides; ++s) {
                const double th0 = two_pi * static_cast<double>(s) /
                                   static_cast<double>(sides);
                const double th1 = two_pi * static_cast<double>(s + 1) /
                                   static_cast<double>(sides);
                const Eigen::Vector3d r0 =
                    radius * (std::cos(th0) * n1 + std::sin(th0) * n2);
                const Eigen::Vector3d r1 =
                    radius * (std::cos(th1) * n1 + std::sin(th1) * n2);
                const Eigen::Vector3d corners[4] = {
                    p0 + r0, p1 + r0, p1 + r1, p0 + r1};
                const Eigen::Vector3d disps[4] = {u0, u1, u1, u0};
                vtkIdType ids[4];
                for (int k = 0; k < 4; ++k) {
                    ids[k] = pts->InsertNextPoint(corners[k].x(),
                                                  corners[k].y(),
                                                  corners[k].z());
                    disp_arr->InsertNextTuple3(disps[k].x(),
                                               disps[k].y(),
                                               disps[k].z());
                }
                tube_grid->InsertNextCell(VTK_QUAD, 4, ids);
                add_rebar_cell_data();
            }
        };

        for (std::size_t bar = 0; bar < bars.size(); ++bar) {
            const double x = bars[bar].x();
            const double y = bars[bar].y();
            // In the moment-controlled modes the curvatures are recomputed here with the
            // stiffness of the current response, which the solve has already updated.
            const double axial_eps =
                prism_strain(
                    last_boundary_.axial_strain,
                    imposed_curvature_y_(last_boundary_),
                    imposed_curvature_z_(last_boundary_),
                    x,
                    y);
            const double axial_sigma = Es * axial_eps;
            for (std::size_t iz = 0; iz + 1 < z_coords.size(); ++iz) {
                insert_tube_segment(Eigen::Vector3d{x, y, z_coords[iz]},
                                    Eigen::Vector3d{x, y, z_coords[iz + 1]},
                                    axial_sigma,
                                    axial_eps,
                                    static_cast<double>(bar));
            }
        }

        tube_grid->SetPoints(pts);
        tube_grid->GetPointData()->AddArray(disp_arr);
        tube_grid->GetPointData()->SetActiveVectors("displacement");
        tube_grid->GetCellData()->AddArray(stress_arr);
        tube_grid->GetCellData()->AddArray(area_arr);
        tube_grid->GetCellData()->AddArray(tube_rad_arr);
        tube_grid->GetCellData()->AddArray(strain_arr);
        tube_grid->GetCellData()->AddArray(yield_ratio_arr);
        tube_grid->GetCellData()->AddArray(bar_id_arr);
        tube_grid->GetCellData()->AddArray(bond_slip_arr);
        tube_grid->GetCellData()->AddArray(bond_slip_axial_arr);
        tube_grid->GetCellData()->AddArray(bond_slip_transverse_arr);
        tube_grid->GetCellData()->AddArray(bond_slip_vector_arr);
        tube_grid->GetCellData()->AddArray(bond_force_arr);
        tube_grid->GetCellData()->AddArray(bond_force_axial_arr);
        tube_grid->GetCellData()->AddArray(bond_force_transverse_arr);
        tube_grid->GetCellData()->AddArray(bond_tangent_axial_arr);
        tube_grid->GetCellData()->AddArray(bond_slip_ratio_arr);
        tube_grid->GetCellData()->AddArray(bond_slip_valid_arr);
        tube_grid->GetCellData()->AddArray(site_arr);
        tube_grid->GetCellData()->AddArray(parent_arr);
        VecRestoreArrayRead(model_->displacement(), &u_arr);
        io::vtk::write_grid(tube_grid, filename);
    }

    /// Writes crack records as square glyphs on their crack planes in a VTK unstructured grid.
    ///
    /// Each crack of a record gives a square of side 0.2 min(dx, dy, dz) of the nominal cell
    /// sizes, centered at the record position and normal to the crack normal, mapped to the
    /// global frame when patch.vtk_global_placement. A crack is visible when
    /// max(|opening|, |opening_max|) > min_abs_crack_opening; a crack with a zero normal is
    /// skipped. Cell arrays: opening and opening_max (for XFEM records both the current normal
    /// jump [L]), visible flag, normal, opening vector δ_n n, state (1 open, 0 closed), plane
    /// id, sequence, activation step and time, source id, site and parent element ids,
    /// cohesive damage, the normal traction vector (t · n) n and the pair (t · n, |t_s|)
    /// [F/L²]. Cracks 2 and 3 of a record take the plane ids 2 and 3. The point array
    /// `displacement` is the offset of the global placement plus the record displacement,
    /// which for an XFEM record is the jump ⟦u⟧ across the crack, not the displacement of the
    /// point.
    ///
    /// \param filename               output file
    /// \param cracks                 records to write
    /// \param grid                   grid of the patch, for the glyph size
    /// \param site_id                site id written to every cell
    /// \param parent_element_id      macro element id written to every cell
    /// \param min_abs_crack_opening  visibility threshold on the opening [L]
    /// \param visible_only           when true, the cracks that are not visible are skipped
    /// \param patch                  patch, for the global placement
    static void write_crack_records_vtu_(
        const std::string& filename,
        const std::vector<mat::CrackRecord>& cracks,
        const mesh::BoxGrid& grid,
        std::size_t site_id,
        std::size_t parent_element_id,
        double min_abs_crack_opening,
        bool visible_only,
        const PatchSpec& patch)
    {
        const double half =
            0.2 * std::min({grid.dx, grid.dy, grid.dz}) / 2.0;

        vtkNew<vtkPoints> pts;
        vtkNew<vtkUnstructuredGrid> crack_grid;

        vtkNew<vtkDoubleArray> opening_arr;
        opening_arr->SetName("crack_opening");
        opening_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> opening_max_arr;
        opening_max_arr->SetName("crack_opening_max");
        opening_max_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> visible_arr;
        visible_arr->SetName("crack_visible");
        visible_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> normal_arr;
        normal_arr->SetName("crack_normal");
        normal_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> opening_vec_arr;
        opening_vec_arr->SetName("crack_opening_vector");
        opening_vec_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> state_arr;
        state_arr->SetName("crack_state");
        state_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> plane_id_arr;
        plane_id_arr->SetName("crack_plane_id");
        plane_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> sequence_id_arr;
        sequence_id_arr->SetName("crack_sequence_id");
        sequence_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> activation_step_arr;
        activation_step_arr->SetName("crack_activation_step");
        activation_step_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> activation_time_arr;
        activation_time_arr->SetName("crack_activation_time");
        activation_time_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> source_id_arr;
        source_id_arr->SetName("crack_source_id");
        source_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> site_arr;
        site_arr->SetName("site_id");
        site_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> parent_arr;
        parent_arr->SetName("parent_element_id");
        parent_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> disp_arr;
        disp_arr->SetName("displacement");
        disp_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> damage_arr;
        damage_arr->SetName("cohesive_damage");
        damage_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> cohesive_traction_arr;
        cohesive_traction_arr->SetName("cohesive_traction");
        cohesive_traction_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> traction_arr;
        traction_arr->SetName("cohesive_traction_proxy");
        traction_arr->SetNumberOfComponents(2);

        Eigen::Matrix3d basis = Eigen::Matrix3d::Identity();
        Eigen::Vector3d origin = Eigen::Vector3d::Zero();
        Eigen::Vector3d displacement_offset = Eigen::Vector3d::Zero();
        if (patch.vtk_global_placement) {
            origin = Eigen::Vector3d{patch.vtk_origin[0],
                                     patch.vtk_origin[1],
                                     patch.vtk_origin[2]};
            displacement_offset =
                Eigen::Vector3d{patch.vtk_displacement_offset[0],
                                patch.vtk_displacement_offset[1],
                                patch.vtk_displacement_offset[2]};
            for (int r = 0; r < 3; ++r) {
                basis(r, 0) = patch.vtk_e_x[static_cast<std::size_t>(r)];
                basis(r, 1) = patch.vtk_e_y[static_cast<std::size_t>(r)];
                basis(r, 2) = patch.vtk_e_z[static_cast<std::size_t>(r)];
            }
        }
        const auto map_point = [&](const Eigen::Vector3d& p) {
            return patch.vtk_global_placement ? origin + basis * p : p;
        };
        const auto map_vector = [&](const Eigen::Vector3d& v) {
            return patch.vtk_global_placement ? basis * v : v;
        };

        // Adds the glyph of one crack of `record` with its cell data, unless it is filtered
        // out or has no normal.
        auto add_crack = [&](const mat::CrackRecord& record,
                             const Eigen::Vector3d& normal_raw,
                             double opening,
                             double opening_max,
                             bool closed,
                             int plane_id,
                             int sequence_id,
                             int activation_step,
                             double activation_time,
                             int source_id) {
            const double visible_opening =
                std::max(std::abs(opening), std::abs(opening_max));
            const bool visible = visible_opening > min_abs_crack_opening;
            if ((visible_only && !visible) ||
                normal_raw.squaredNorm() < 1.0e-20) {
                return;
            }

            const Eigen::Vector3d normal = map_vector(normal_raw).normalized();
            Eigen::Vector3d tangent_1;
            if (std::abs(normal.x()) < 0.9) {
                tangent_1 = normal.cross(Eigen::Vector3d::UnitX()).normalized();
            } else {
                tangent_1 = normal.cross(Eigen::Vector3d::UnitY()).normalized();
            }
            const Eigen::Vector3d tangent_2 =
                normal.cross(tangent_1).normalized();
            const Eigen::Vector3d position = map_point(record.position);
            const Eigen::Vector3d displacement =
                displacement_offset + map_vector(record.displacement);

            const Eigen::Vector3d corners[4] = {
                position - half * tangent_1 - half * tangent_2,
                position + half * tangent_1 - half * tangent_2,
                position + half * tangent_1 + half * tangent_2,
                position - half * tangent_1 + half * tangent_2,
            };

            vtkIdType ids[4];
            for (int corner = 0; corner < 4; ++corner) {
                ids[corner] = pts->InsertNextPoint(
                    corners[corner].x(),
                    corners[corner].y(),
                    corners[corner].z());
                disp_arr->InsertNextTuple3(displacement.x(),
                                           displacement.y(),
                                           displacement.z());
            }

            crack_grid->InsertNextCell(VTK_QUAD, 4, ids);
            opening_arr->InsertNextValue(opening);
            opening_max_arr->InsertNextValue(opening_max);
            visible_arr->InsertNextValue(visible ? 1.0 : 0.0);
            normal_arr->InsertNextTuple3(normal.x(), normal.y(), normal.z());
            const Eigen::Vector3d opening_vec = opening * normal;
            opening_vec_arr->InsertNextTuple3(opening_vec.x(),
                                             opening_vec.y(),
                                             opening_vec.z());
            state_arr->InsertNextValue(closed ? 0.0 : 1.0);
            plane_id_arr->InsertNextValue(static_cast<double>(plane_id));
            sequence_id_arr->InsertNextValue(
                static_cast<double>(sequence_id));
            activation_step_arr->InsertNextValue(
                static_cast<double>(activation_step));
            activation_time_arr->InsertNextValue(activation_time);
            source_id_arr->InsertNextValue(static_cast<double>(source_id));
            site_arr->InsertNextValue(static_cast<double>(site_id));
            parent_arr->InsertNextValue(
                static_cast<double>(parent_element_id));
            damage_arr->InsertNextValue(record.damage);
            const Eigen::Vector3d cohesive_traction =
                record.peak_normal * normal;
            cohesive_traction_arr->InsertNextTuple3(
                cohesive_traction.x(),
                cohesive_traction.y(),
                cohesive_traction.z());
            traction_arr->InsertNextTuple2(record.peak_normal,
                                           record.peak_shear);
        };

        for (const auto& record : cracks) {
            if (record.num_cracks >= 1) {
                add_crack(record,
                          record.normal_1,
                          record.opening_1,
                          record.opening_max_1,
                          record.closed_1,
                          record.plane > 0 ? record.plane : 1,
                          record.sequence > 0 ? record.sequence : 1,
                          record.activation_step,
                          record.activation_time,
                          record.source);
            }
            if (record.num_cracks >= 2) {
                add_crack(record,
                          record.normal_2,
                          record.opening_2,
                          record.opening_max_2,
                          record.closed_2,
                          2,
                          record.sequence > 0 ? record.sequence : 2,
                          record.activation_step,
                          record.activation_time,
                          record.source);
            }
            if (record.num_cracks >= 3) {
                add_crack(record,
                          record.normal_3,
                          record.opening_3,
                          record.opening_max_3,
                          record.closed_3,
                          3,
                          record.sequence > 0 ? record.sequence : 3,
                          record.activation_step,
                          record.activation_time,
                          record.source);
            }
        }

        crack_grid->SetPoints(pts);
        crack_grid->GetCellData()->AddArray(opening_arr);
        crack_grid->GetCellData()->AddArray(opening_max_arr);
        crack_grid->GetCellData()->AddArray(visible_arr);
        crack_grid->GetCellData()->AddArray(normal_arr);
        crack_grid->GetCellData()->AddArray(opening_vec_arr);
        crack_grid->GetCellData()->AddArray(state_arr);
        crack_grid->GetCellData()->AddArray(plane_id_arr);
        crack_grid->GetCellData()->AddArray(sequence_id_arr);
        crack_grid->GetCellData()->AddArray(activation_step_arr);
        crack_grid->GetCellData()->AddArray(activation_time_arr);
        crack_grid->GetCellData()->AddArray(source_id_arr);
        crack_grid->GetCellData()->AddArray(site_arr);
        crack_grid->GetCellData()->AddArray(parent_arr);
        crack_grid->GetCellData()->AddArray(damage_arr);
        crack_grid->GetCellData()->AddArray(cohesive_traction_arr);
        crack_grid->GetCellData()->AddArray(traction_arr);
        crack_grid->GetPointData()->AddArray(disp_arr);
        crack_grid->GetPointData()->SetActiveVectors("displacement");
        io::vtk::write_grid(crack_grid, filename);
    }

    /// True when the patch activates planes from its strain: PlaneMode::automatic or hybrid.
    [[nodiscard]] bool automatic_multiplane_enabled_() const noexcept
    {
        return patch_.xfem_multiplane_mode ==
                   PlaneMode::automatic ||
               patch_.xfem_multiplane_mode ==
                   PlaneMode::hybrid;
    }

    /// Number of planes of automatic source in the patch, active or not [-].
    [[nodiscard]] int automatic_plane_count_() const noexcept
    {
        return static_cast<int>(std::ranges::count_if(
            patch_.crack_planes,
            [](const PlaneSpec& plane) {
                return plane.source ==
                       ReducedRCManagedLocalCrackPlaneSource::automatic;
            }));
    }

    /// One past the largest plane id of the patch, at least 1.
    [[nodiscard]] int next_plane_id_() const noexcept
    {
        int next = 1;
        for (const auto& plane : patch_.crack_planes) {
            next = std::max(next, plane.id + 1);
        }
        return next;
    }

    /// One past the largest plane sequence of the patch, at least 1.
    [[nodiscard]] int next_sequence_id_() const noexcept
    {
        int next = 1;
        for (const auto& plane : patch_.crack_planes) {
            next = std::max(next, plane.sequence + 1);
        }
        return next;
    }

    /// The active planes of `planes`, in order; applied before an automatic plane is added.
    ///
    /// It drops every inactive plane, the seed plane of PlaneMode::automatic among them. An
    /// inactive plane cuts no element (xfem::Continuum::is_cut_by_plane_ rejects it), so it
    /// enriches no node. Yet every enriched node receives 3 + 3P DOFs for the total plane
    /// count P (xfem::Continuum::declare_dofs), while only the planes that enrich the node are
    /// assembled (xfem::Continuum::collect_dof_indices_). An inactive plane kept past the first
    /// activation would leave a block of 3 DOFs per enriched node that no element touches,
    /// with zero rows and columns in the Jacobian, and every later local solve would fail.
    [[nodiscard]] static std::vector<PlaneSpec>
    drop_inactive_seed_planes_(
        const std::vector<PlaneSpec>& planes)
    {
        std::vector<PlaneSpec> kept;
        kept.reserve(planes.size());
        std::ranges::copy_if(planes, std::back_inserter(kept),
                             [](const auto& plane) { return plane.active; });
        return kept;
    }

    /// True when an active plane already lies near the candidate plane, or when there is no
    /// grid.
    ///
    /// An active plane with unit normal n through p is near when |n · n_c| ≥ cos α_min and
    /// |n · (p_c − p)| ≤ s min(dx, dy, dz), with α_min = PatchSpec::xfem_auto_plane_min_angle_deg
    /// clamped to [0°, 89.9°], s = xfem_auto_plane_min_spacing_factor floored at 0 and dx, dy,
    /// dz the nominal cell sizes. Planes with a zero normal are ignored.
    ///
    /// \param point   point p_c of the candidate plane [L]
    /// \param normal  unit normal n_c of the candidate plane [-]
    [[nodiscard]] bool is_duplicate_auto_plane_(
        const Eigen::Vector3d& point,
        const Eigen::Vector3d& normal) const noexcept
    {
        if (!grid_) {
            return true;
        }
        constexpr double pi = 3.1415926535897932384626433832795;
        const double angle_rad =
            std::clamp(patch_.xfem_auto_plane_min_angle_deg, 0.0, 89.9) *
            pi / 180.0;
        const double cos_limit = std::cos(angle_rad);
        const double spacing =
            std::max(0.0, patch_.xfem_auto_plane_min_spacing_factor) *
            std::min({grid_->dx, grid_->dy, grid_->dz});

        for (const auto& plane : patch_.crack_planes) {
            if (!plane.active) {
                continue;
            }
            Eigen::Vector3d n{plane.normal[0],
                              plane.normal[1],
                              plane.normal[2]};
            const double norm = n.norm();
            if (norm <= 1.0e-14) {
                continue;
            }
            n /= norm;
            const double alignment = std::abs(n.dot(normal));
            const Eigen::Vector3d p{plane.point[0],
                                    plane.point[1],
                                    plane.point[2]};
            const double distance = std::abs(n.dot(point - p));
            if (alignment >= cos_limit && distance <= spacing) {
                return true;
            }
        }
        return false;
    }

    /// State captured before a rebuild of the model, to be carried over to the rebuilt one.
    struct NodalComponentState {
        /// Values of the DOFs of each node, by node id: 3 standard components, then 3 per
        /// plane when the node is enriched [L].
        std::vector<std::vector<double>> values{};
        /// Plane list of the patch at the capture, by which the enriched blocks are matched.
        std::vector<PlaneSpec> planes{};
        /// Checkpoints of the elements, in element order.
        std::vector<element_type::Checkpoint> element_states{};
    };

    /// Captures the nodal DOF values, the plane list and the element checkpoints of the live
    /// model; only the plane list when the model is not built.
    [[nodiscard]] NodalComponentState capture_nodal_component_state_() const
    {
        NodalComponentState state{};
        state.planes = patch_.crack_planes;
        if (!model_ || !domain_) {
            return state;
        }
        state.element_states.reserve(model_->elements().size());
        for (const auto& element : model_->elements()) {
            state.element_states.push_back(element.checkpoint());
        }
        state.values.resize(domain_->num_nodes());
        for (std::size_t node_id = 0; node_id < domain_->num_nodes();
             ++node_id) {
            const auto& node = domain_->node(node_id);
            const auto dofs = node.dofs();
            state.values[node_id].assign(dofs.size(), 0.0);
            if (dofs.empty()) {
                continue;
            }
            VecGetValues(model_->displacement(),
                         static_cast<PetscInt>(dofs.size()),
                         dofs.data(),
                         state.values[node_id].data());
        }
        return state;
    }

    /// Position of the first plane with id `plane_id` in `planes`; empty when there is none.
    [[nodiscard]] static std::optional<std::size_t> plane_index_by_id_(
        const std::vector<PlaneSpec>& planes,
        int plane_id) noexcept
    {
        for (std::size_t i = 0; i < planes.size(); ++i) {
            if (planes[i].id == plane_id) {
                return i;
            }
        }
        return std::nullopt;
    }

    /// Writes the captured nodal values into the rebuilt model.
    ///
    /// The three standard components of every node are copied. The enriched block of each
    /// plane p of the rebuilt list, components 3 + 3p to 3 + 3p + 2, takes the block of the
    /// plane with the same id in the captured list. A block missing on either side is skipped,
    /// so an added plane starts with zero enriched DOFs.
    ///
    /// \param old_state  state captured before the rebuild
    /// \pre the rebuilt mesh has the node numbering of the captured one (not checked)
    void restore_nodal_component_state_(
        const NodalComponentState& old_state)
    {
        if (!model_ || !domain_) {
            return;
        }
        std::vector<PetscInt> indices;
        std::vector<PetscScalar> values;
        for (std::size_t node_id = 0; node_id < domain_->num_nodes();
             ++node_id) {
            const auto& node = domain_->node(node_id);
            const auto dofs = node.dofs();
            if (node_id >= old_state.values.size()) {
                continue;
            }
            const auto& old_values = old_state.values[node_id];
            for (std::size_t c = 0; c < 3 && c < dofs.size() &&
                                    c < old_values.size();
                 ++c) {
                indices.push_back(dofs[c]);
                values.push_back(static_cast<PetscScalar>(old_values[c]));
            }
            for (std::size_t new_plane = 0;
                 new_plane < patch_.crack_planes.size();
                 ++new_plane) {
                const auto old_plane = plane_index_by_id_(
                    old_state.planes, patch_.crack_planes[new_plane].id);
                if (!old_plane) {
                    continue;
                }
                for (std::size_t c = 0; c < 3; ++c) {
                    const std::size_t old_component =
                        3 + (*old_plane) * 3 + c;
                    const std::size_t new_component =
                        3 + new_plane * 3 + c;
                    if (old_component >= old_values.size() ||
                        new_component >= dofs.size()) {
                        continue;
                    }
                    indices.push_back(dofs[new_component]);
                    values.push_back(
                        static_cast<PetscScalar>(old_values[old_component]));
                }
            }
        }
        if (!indices.empty()) {
            VecSetValues(model_->displacement(),
                         static_cast<PetscInt>(indices.size()),
                         indices.data(),
                         values.data(),
                         INSERT_VALUES);
            VecAssemblyBegin(model_->displacement());
            VecAssemblyEnd(model_->displacement());
        }
    }

    /// Restores the captured element checkpoints into the rebuilt elements, in element order.
    ///
    /// xfem::Continuum::restore matches the cohesive states by plane id, so the planes kept
    /// across the rebuild keep their histories and an added plane starts without one.
    ///
    /// \param old_state  state captured before the rebuild
    void restore_element_internal_state_(
        const NodalComponentState& old_state)
    {
        if (!model_) {
            return;
        }
        const std::size_t count =
            std::min(model_->elements().size(),
                     old_state.element_states.size());
        for (std::size_t e = 0; e < count; ++e) {
            model_->elements()[e].restore(
                old_state.element_states[e]);
        }
    }

    /// Rebuilds the model with the plane list `new_planes` and carries the state over.
    ///
    /// Captures the state, rebuilds with initialize_managed_local_model while keeping the plane
    /// records, restores the element states and the nodal values, puts back the samples, the
    /// last report and the responses, and writes the pending (else the accepted) boundary
    /// again.
    ///
    /// \param new_planes  plane list of the rebuilt model
    /// \return false when the rebuild fails, which leaves the patch without a model
    [[nodiscard]] bool rebuild_model_with_planes_preserving_state_(
        std::vector<PlaneSpec> new_planes)
    {
        const auto old_state = capture_nodal_component_state_();
        const auto saved_last_boundary = last_boundary_;
        const auto saved_pending_boundary = pending_boundary_;
        const auto saved_accepted_boundary = accepted_boundary_;
        const auto saved_last_step = last_step_;
        const auto saved_current_response = current_response_;
        const auto saved_last_response = last_response_;
        const bool saved_has_pending = has_pending_boundary_;
        const bool saved_has_accepted = has_accepted_boundary_;

        auto next_patch = patch_;
        next_patch.crack_planes = std::move(new_planes);
        if (!initialize_managed_local_model(next_patch, false)) {
            return false;
        }

        restore_element_internal_state_(old_state);
        restore_nodal_component_state_(old_state);
        last_boundary_ = saved_last_boundary;
        pending_boundary_ = saved_pending_boundary;
        accepted_boundary_ = saved_accepted_boundary;
        last_step_ = saved_last_step;
        current_response_ = saved_current_response;
        last_response_ = saved_last_response;
        has_pending_boundary_ = saved_has_pending;
        has_accepted_boundary_ = saved_has_accepted;
        if (has_pending_boundary_) {
            (void)write_boundary(pending_boundary_);
        } else if (has_accepted_boundary_) {
            (void)write_boundary(accepted_boundary_);
        }
        return true;
    }

    /// Activates one automatic crack plane when the strain of the patch calls for it.
    ///
    /// It runs only in PlaneMode::automatic or hybrid, while the patch has fewer than
    /// PatchSpec::xfem_auto_plane_max_count automatic planes. Over all elements it takes the
    /// Gauss point with the largest principal strain ε₁
    /// (xfem::Continuum::max_principal_strain_plane_candidate). When ε₁ > 0, ε₁ ≥ m f_t / E with
    /// m = xfem_auto_plane_onset_multiplier floored at 0, and no active plane lies near
    /// (is_duplicate_auto_plane_), a plane through that point normal to the principal direction
    /// is added, with the next id and sequence, automatic source, the sample index and time as
    /// activation step and time, and ε₁ as criterion. f_t / E is the strain at which the
    /// elastic bulk reaches the tensile strength of the cohesive law, where a cohesive crack
    /// starts [HillerborgModeerPetersson1976_FictitiousCrack]. The inactive planes are then
    /// dropped, the model is rebuilt with the state carried over, and the added plane is recorded
    /// as "active" when it cuts the mesh and "inactive_not_cut" otherwise.
    ///
    /// \param sample  sample of the accepted step
    void maybe_activate_automatic_crack_plane_after_accepted_step_(
        const SiteSample& sample)
    {
        if (!automatic_multiplane_enabled_() || !model_ || !grid_) {
            return;
        }
        if (automatic_plane_count_() >=
            std::max(0, patch_.xfem_auto_plane_max_count)) {
            return;
        }

        xfem::CrackCandidate best{};
        for (auto& element : model_->elements()) {
            const auto candidate =
                element.max_principal_strain_plane_candidate(
                    model_->displacement());
            if (candidate.valid &&
                (!best.valid ||
                 candidate.principal_strain > best.principal_strain)) {
                best = candidate;
            }
        }
        if (!best.valid || best.principal_strain <= 0.0) {
            return;
        }

        const double threshold =
            std::max(0.0, patch_.xfem_auto_plane_onset_multiplier) *
            options_.cohesive_tensile_strength_mpa /
            std::max(options_.concrete_elastic_modulus_mpa, 1.0e-12);
        if (best.principal_strain < threshold) {
            return;
        }
        if (is_duplicate_auto_plane_(best.point, best.normal)) {
            return;
        }

        PlaneSpec plane{};
        plane.point = {best.point.x(), best.point.y(), best.point.z()};
        plane.normal = {best.normal.x(), best.normal.y(), best.normal.z()};
        plane.id = next_plane_id_();
        plane.sequence = next_sequence_id_();
        plane.source = ReducedRCManagedLocalCrackPlaneSource::automatic;
        plane.activation_step = static_cast<int>(sample.index);
        plane.activation_time = sample.time;
        plane.criterion = best.principal_strain;
        plane.active = true;

        auto new_planes = drop_inactive_seed_planes_(patch_.crack_planes);
        new_planes.push_back(plane);
        if (rebuild_model_with_planes_preserving_state_(std::move(new_planes))) {
            const auto new_index = plane_index_by_id_(
                patch_.crack_planes, plane.id);
            const std::string_view status =
                new_index && plane_has_surface_(*new_index)
                    ? "active"
                    : "inactive_not_cut";
            append_plane_sequence_record_(plane, status);
        }
    }

    /// mesh::BiasEnd of a grading end of the patch: fixed_end, the clamped face z = 0, gives
    /// z_min; loaded_end, the face z = L that receives the sample, gives z_max; both_ends gives
    /// both.
    [[nodiscard]] static constexpr mesh::BiasEnd
    to_prismatic_bias_location_(
        ReducedRCLocalLongitudinalBiasLocation location) noexcept
    {
        switch (location) {
            case ReducedRCLocalLongitudinalBiasLocation::fixed_end:
                return mesh::BiasEnd::z_min;
            case ReducedRCLocalLongitudinalBiasLocation::loaded_end:
                return mesh::BiasEnd::z_max;
            case ReducedRCLocalLongitudinalBiasLocation::both_ends:
                return mesh::BiasEnd::both;
        }
        return mesh::BiasEnd::z_min;
    }

    /// Seed-plane ratio z/L moved off the node levels of the mesh [-].
    ///
    /// The requested ratio r is clamped to [0, 1]. With XfemPatchOptions::crack_off_grid, an r
    /// with r nz within 10⁻¹⁰ of an integer moves by half a uniform cell, 0.5/nz, upward when
    /// it stays below 1 and downward otherwise. The test assumes uniform z levels: on a mesh
    /// graded by bias_power > 1 the node levels are not at k/nz, and the test neither detects
    /// them nor moves the plane away from them.
    ///
    /// \param requested_ratio  requested z/L [-]
    /// \param nz               number of cells along z [-]
    /// \return the ratio, in [0, 1]
    [[nodiscard]] double adjusted_crack_z_ratio_for_mesh_(
        double requested_ratio,
        std::size_t nz) const noexcept
    {
        double ratio = std::clamp(requested_ratio, 0.0, 1.0);
        if (!options_.crack_off_grid || nz == 0) {
            return ratio;
        }

        // A shifted-Heaviside enrichment is poorly conditioned when the discontinuity lies
        // on a node level: the nodes on it see no clean sign split. Only such requests move,
        // by half a cell, which keeps the crack in the requested region and the enrichment
        // basis regular.
        const double scaled = ratio * static_cast<double>(nz);
        const double nearest = std::round(scaled);
        constexpr double tol = 1.0e-10;
        if (std::abs(scaled - nearest) > tol) {
            return ratio;
        }

        const double half_cell = 0.5 / static_cast<double>(nz);
        if (ratio + half_cell < 1.0 - tol) {
            ratio += half_cell;
        } else if (ratio - half_cell > tol) {
            ratio -= half_cell;
        }
        return std::clamp(ratio, 0.0, 1.0);
    }

    /// Start of the transition before the first accepted solve: `target` with its kinematics,
    /// macro resultants and work increment zeroed.
    ///
    /// The site, index, times, z/L, macro steel stress and damage indicator keep the values of
    /// the target; they do not enter the boundary.
    ///
    /// \param target  target sample of the solve
    /// \return the zero anchor
    [[nodiscard]] static SiteSample
    zero_boundary_anchor_(SiteSample target) noexcept
    {
        target.tip_drift = 0.0;
        target.curvature_y = 0.0;
        target.curvature_z = 0.0;
        target.imposed_rotation_y_rad = 0.0;
        target.imposed_rotation_z_rad = 0.0;
        target.axial_strain = 0.0;
        target.macro_moment_y_mn_m = 0.0;
        target.macro_moment_z_mn_m = 0.0;
        target.macro_base_shear_mn = 0.0;
        target.macro_work_increment_mn_mm = 0.0;
        target.top_translation.setZero();
        target.imposed_top_rotation_rad.setZero();
        return target;
    }

    /// Sample at the load parameter p of the transition from `a` to `b`.
    ///
    /// Every kinematic and macro field is (1 − q) a + q b with q = p clamped to [0, 1]; the
    /// site, index, times and z/L are those of `b`.
    ///
    /// \param a  start of the transition
    /// \param b  target of the transition
    /// \param p  load parameter [-]
    /// \return the interpolated sample
    [[nodiscard]] static SiteSample
    interpolate_boundary_(const SiteSample& a,
                          const SiteSample& b,
                          double p) noexcept
    {
        const double q = std::clamp(p, 0.0, 1.0);
        const auto lerp = [q](double x, double y) noexcept {
            return (1.0 - q) * x + q * y;
        };

        SiteSample out = b;
        out.tip_drift = lerp(a.tip_drift, b.tip_drift);
        out.curvature_y = lerp(a.curvature_y, b.curvature_y);
        out.curvature_z = lerp(a.curvature_z, b.curvature_z);
        out.imposed_rotation_y_rad =
            lerp(a.imposed_rotation_y_rad, b.imposed_rotation_y_rad);
        out.imposed_rotation_z_rad =
            lerp(a.imposed_rotation_z_rad, b.imposed_rotation_z_rad);
        out.axial_strain = lerp(a.axial_strain, b.axial_strain);
        out.macro_moment_y_mn_m =
            lerp(a.macro_moment_y_mn_m, b.macro_moment_y_mn_m);
        out.macro_moment_z_mn_m =
            lerp(a.macro_moment_z_mn_m, b.macro_moment_z_mn_m);
        out.macro_base_shear_mn =
            lerp(a.macro_base_shear_mn, b.macro_base_shear_mn);
        out.macro_steel_stress_mpa =
            lerp(a.macro_steel_stress_mpa, b.macro_steel_stress_mpa);
        out.macro_damage_indicator =
            lerp(a.macro_damage_indicator, b.macro_damage_indicator);
        out.macro_work_increment_mn_mm =
            lerp(a.macro_work_increment_mn_mm, b.macro_work_increment_mn_mm);
        out.top_translation =
            (1.0 - q) * a.top_translation +
            q * b.top_translation;
        out.imposed_top_rotation_rad =
            (1.0 - q) * a.imposed_top_rotation_rad +
            q * b.imposed_top_rotation_rad;
        return out;
    }

    /// Lateral translation ū_x of the top face for the downscaling mode [L].
    ///
    /// tip_drift: sample.top_translation.x(). kinematic and bending_dual: 0. shear_dual and
    /// resultant_dual: the shear deformation of the patch under the macro shear V,
    ///     ū_x = V L / (k G A),   G = E / (2 (1 + ν)),   A = b h,   k = 5/6,
    /// with the shear correction factor k of a rectangular section [Timoshenko1921]; 0 when
    /// k G A is not positive or not finite. V is SiteSample::macro_base_shear_mn, and its sign
    /// sets the direction of ū_x. A uniform curvature over the clamped patch would also
    /// translate the top face by κ L²/2; no mode adds that translation.
    ///
    /// \param sample  sample of the boundary
    /// \return ū_x [L]
    [[nodiscard]] double imposed_lateral_translation_x_(
        const SiteSample& sample) const noexcept
    {
        using DownscalingMode =
            XfemPatchOptions::PatchDownscaling;
        switch (options_.downscaling) {
            case DownscalingMode::tip_drift:
                return sample.top_translation.x();
            case DownscalingMode::kinematic:
            case DownscalingMode::bending_dual:
                return 0.0;
            case DownscalingMode::resultant_dual:
            case DownscalingMode::shear_dual: {
                const double b = patch_.width_m;
                const double h = patch_.depth_m;
                const double area = b * h;
                const double E = options_.concrete_elastic_modulus_mpa;
                const double nu = options_.nu;
                const double G = E / (2.0 * (1.0 + nu));
                constexpr double kappa_shear = 5.0 / 6.0;
                const double denom = kappa_shear * G * area;
                if (denom <= 0.0 || !std::isfinite(denom)) {
                    return 0.0;
                }
                return sample.macro_base_shear_mn *
                       patch_.length_m / denom;
            }
        }
        return 0.0;
    }

    /// Curvature κ_y imposed on the patch [1/L].
    ///
    /// sample.curvature_y, except in resultant_dual and bending_dual, where the macro moment
    /// controls it: κ_y = M_y / K_y with M_y = SiteSample::macro_moment_y_mn_m. K_y is the
    /// absolute value of tangent(1, 1) of the last response (a secant M_y / κ_y for the
    /// reaction homogenization) clamped to [0.02, 25] E I_y, so that κ_y stays within 1/25 to
    /// 50 times the elastic curvature; E I_y when there is no valid response. It falls back to
    /// sample.curvature_y when K_y is not positive or M_y is not finite. The value depends on
    /// the last response, so the same sample gives another curvature after a solve.
    ///
    /// \param sample  sample of the boundary
    /// \return κ_y [1/L]
    [[nodiscard]] double imposed_curvature_y_(
        const SiteSample& sample) const noexcept
    {
        using DownscalingMode =
            XfemPatchOptions::PatchDownscaling;
        if (options_.downscaling !=
                DownscalingMode::resultant_dual &&
            options_.downscaling !=
                DownscalingMode::bending_dual) {
            return sample.curvature_y;
        }

        // Moment control without a force on the prescribed DOFs: the macro moment sets the
        // curvature through the last secant, so the boundary stays a Dirichlet map and the
        // local problem stays well posed, while the gap between the macro curvature and the
        // curvature of the patch stays visible.
        double flexural_stiffness = elastic_section_flexural_stiffness_y_();
        if (current_response_.is_valid() &&
            current_response_.tangent.rows() > 1 &&
            current_response_.tangent.cols() > 1 &&
            std::isfinite(current_response_.tangent(1, 1))) {
            const double candidate = std::abs(current_response_.tangent(1, 1));
            const double elastic = elastic_section_flexural_stiffness_y_();
            const double floor = std::max(1.0e-10, 0.02 * elastic);
            const double ceiling = std::max(floor, 25.0 * elastic);
            flexural_stiffness = std::clamp(candidate, floor, ceiling);
        }

        if (!(flexural_stiffness > 0.0) ||
            !std::isfinite(sample.macro_moment_y_mn_m)) {
            return sample.curvature_y;
        }
        return sample.macro_moment_y_mn_m / flexural_stiffness;
    }

    /// Curvature κ_z imposed on the patch [1/L].
    ///
    /// sample.curvature_z, except in resultant_dual, where κ_z = M_z / (E I_z) with
    /// M_z = SiteSample::macro_moment_z_mn_m and the elastic stiffness, not a secant as for κ_y;
    /// it falls back to sample.curvature_z when E I_z is not positive or M_z is not finite.
    ///
    /// \param sample  sample of the boundary
    /// \return κ_z [1/L]
    [[nodiscard]] double imposed_curvature_z_(
        const SiteSample& sample) const noexcept
    {
        using DownscalingMode =
            XfemPatchOptions::PatchDownscaling;
        if (options_.downscaling !=
            DownscalingMode::resultant_dual) {
            return sample.curvature_z;
        }

        const double flexural_stiffness =
            elastic_section_flexural_stiffness_z_();
        if (!(flexural_stiffness > 0.0) ||
            !std::isfinite(sample.macro_moment_z_mn_m)) {
            return sample.curvature_z;
        }
        return sample.macro_moment_z_mn_m / flexural_stiffness;
    }

    /// Axial stiffness E A = E b h of the gross concrete section [F].
    [[nodiscard]] double elastic_section_axial_stiffness_() const noexcept
    {
        return options_.concrete_elastic_modulus_mpa *
               patch_.width_m * patch_.depth_m;
    }

    /// Flexural stiffness E I_y = E h b³ / 12 of the gross section for κ_y, the curvature
    /// across the width (patch x) [F·L²].
    [[nodiscard]] double elastic_section_flexural_stiffness_y_()
        const noexcept
    {
        const double b = patch_.width_m;
        const double h = patch_.depth_m;
        return options_.concrete_elastic_modulus_mpa * h * b * b * b / 12.0;
    }

    /// Flexural stiffness E I_z = E b h³ / 12 of the gross section for κ_z, the curvature
    /// across the depth (patch y) [F·L²].
    [[nodiscard]] double elastic_section_flexural_stiffness_z_()
        const noexcept
    {
        const double b = patch_.width_m;
        const double h = patch_.depth_m;
        return options_.concrete_elastic_modulus_mpa * b * h * h * h / 12.0;
    }

    /// Secant stiffness s / ε̄ when |ε̄| > 10⁻¹⁴ and s is finite, else `reference_stiffness`.
    ///
    /// The secant is not bounded, so it may be zero or negative.
    ///
    /// \param generalized_strain   ε̄, a strain [-] or a curvature [1/L]
    /// \param generalized_force    s, the conjugate force [F] or moment [F·L]
    /// \param reference_stiffness  stiffness used near ε̄ = 0
    /// \return the stiffness, in the units of s / ε̄
    [[nodiscard]] static double secant_or_reference_stiffness_(
        double generalized_strain,
        double generalized_force,
        double reference_stiffness) noexcept
    {
        constexpr double eps = 1.0e-14;
        if (std::abs(generalized_strain) > eps &&
            std::isfinite(generalized_force)) {
            return generalized_force / generalized_strain;
        }
        return reference_stiffness;
    }

    /// Section response from the reactions of the top face.
    ///
    /// The internal force vector f of the patch at the current displacement is assembled, and
    /// its z components at the top-face nodes (x, y) give
    ///     N = Σ f_z,   M_y = Σ x f_z,   M_z = Σ y f_z,
    /// which at equilibrium are the reactions of the prescribed DOFs. With x = −z_beam this is
    /// the convention M_y = −∫ σ z_beam dA of mat::FiberSection. strain_ref = [ε₀, κ_y, κ_z]
    /// with ε₀ = SiteSample::axial_strain and the imposed curvatures. The stiffness is diagonal,
    /// each term the secant s_i / ε̄_i (secant_or_reference_stiffness_), elastic where ε̄_i ≈ 0:
    /// it is not a consistent tangent. Status ok when the step converged, solve_failed when it
    /// did not, and not_ready without a model; scheme unknown, condensation not attempted.
    ///
    /// \param sample  sample of the step
    /// \param step    report of the solve
    /// \return the response, resultants in [F, F·L, F·L]
    [[nodiscard]] UpscalingReport make_reaction_section_response_(
        const SiteSample& sample,
        const PatchReport& step) const
    {
        UpscalingReport out{};
        out.strain_ref = Eigen::VectorXd::Zero(3);
        out.strain_ref[0] = sample.axial_strain;
        out.strain_ref[1] = imposed_curvature_y_(sample);
        out.strain_ref[2] = imposed_curvature_z_(sample);
        out.resultants = Eigen::VectorXd::Zero(3);
        out.tangent = Eigen::MatrixXd::Zero(3, 3);

        if (!model_ || !domain_) {
            out.converged = false;
            out.status = ResponseStatus::not_ready;
            return out;
        }

        Vec f_int = nullptr;
        VecDuplicate(model_->displacement(), &f_int);
        VecSet(f_int, 0.0);

        auto& mutable_model = const_cast<model_type&>(*model_);
        for (auto& element : mutable_model.elements()) {
            element.add_internal_force(model_->displacement(), f_int);
        }
        VecAssemblyBegin(f_int);
        VecAssemblyEnd(f_int);

        double axial_force_mn = 0.0;
        double moment_y_mn_m = 0.0;
        double moment_z_mn_m = 0.0;
        for (PetscInt node_id : top_face_nodes_) {
            const auto id = static_cast<std::size_t>(node_id);
            const auto& node = domain_->node(id);
            const auto dofs = node.dofs();
            if (dofs.size() < 3) {
                continue;
            }

            PetscScalar value_z{};
            const PetscInt iz = static_cast<PetscInt>(dofs[2]);
            VecGetValues(f_int, 1, &iz, &value_z);

            const double x = node.coord(0);
            const double y = node.coord(1);
            axial_force_mn += static_cast<double>(value_z);
            // The imposed map is u_z = ū_z + L (κ_y x + κ_z y). With x = −z_beam, Σ x f_z is
            // conjugate to κ_y in the convention M_y = −∫ σ z_beam dA = ∫ σ x dA.
            moment_y_mn_m += x * static_cast<double>(value_z);
            moment_z_mn_m += y * static_cast<double>(value_z);
        }

        VecDestroy(&f_int);

        out.resultants[0] = axial_force_mn;
        out.resultants[1] = moment_y_mn_m;
        out.resultants[2] = moment_z_mn_m;
        out.tangent(0, 0) = secant_or_reference_stiffness_(
            out.strain_ref[0], out.resultants[0],
            elastic_section_axial_stiffness_());
        out.tangent(1, 1) = secant_or_reference_stiffness_(
            out.strain_ref[1], out.resultants[1],
            elastic_section_flexural_stiffness_y_());
        out.tangent(2, 2) = secant_or_reference_stiffness_(
            out.strain_ref[2], out.resultants[2],
            elastic_section_flexural_stiffness_z_());

        out.residual_norm = std::abs(step.residual_norm);
        out.num_iter =
            static_cast<std::size_t>(std::max(0, step.num_iter));
        out.converged = step.converged;
        out.status = step.converged
            ? ResponseStatus::ok
            : ResponseStatus::solve_failed;
        out.scheme = TangentScheme::unknown;
        out.condensation = CondensationStatus::not_attempted;
        return out;
    }

    /// Section response of the gross elastic section at the imposed strains.
    ///
    /// Stiffness diag(E A, E I_y, E I_z) and resultants = stiffness × [ε₀, κ_y, κ_z]. The
    /// solution of the patch does not enter; only the convergence data of `step` do, with the
    /// statuses of make_reaction_section_response_.
    ///
    /// \param sample  sample of the step
    /// \param step    report of the solve
    /// \return the response, resultants in [F, F·L, F·L]
    [[nodiscard]] UpscalingReport make_linearized_section_response_(
        const SiteSample& sample,
        const PatchReport& step) const
    {
        UpscalingReport out{};
        out.strain_ref = Eigen::VectorXd::Zero(3);
        out.strain_ref[0] = sample.axial_strain;
        out.strain_ref[1] = imposed_curvature_y_(sample);
        out.strain_ref[2] = imposed_curvature_z_(sample);

        out.tangent = Eigen::MatrixXd::Zero(3, 3);
        out.tangent(0, 0) = elastic_section_axial_stiffness_();
        out.tangent(1, 1) = elastic_section_flexural_stiffness_y_();
        out.tangent(2, 2) = elastic_section_flexural_stiffness_z_();
        out.resultants = out.tangent * out.strain_ref;

        out.residual_norm = std::abs(step.residual_norm);
        out.num_iter =
            static_cast<std::size_t>(std::max(0, step.num_iter));
        out.converged = step.converged;
        out.status = step.converged
            ? ResponseStatus::ok
            : ResponseStatus::solve_failed;
        out.scheme = TangentScheme::unknown;
        out.condensation = CondensationStatus::not_attempted;
        return out;
    }

    /// Material, crack, boundary, solver and output options.
    XfemPatchOptions options_{};
    /// Specification of the patch, with its current crack planes.
    PatchSpec patch_{};
    /// Files and arrays of write_vtk (default full).
    io::vtk::OutputLevel vtk_output_profile_{io::vtk::OutputLevel::full};
    /// Crack files of write_vtk (default both).
    io::vtk::CrackFilter vtk_crack_filter_mode_{
        io::vtk::CrackFilter::both};
    /// Quadrature-point arrays of the mesh output (default full).
    io::vtk::FieldSet vtk_gauss_field_profile_{
        io::vtk::FieldSet::full};
    /// Configuration of the VTK output (default reference).
    io::vtk::Placement vtk_placement_frame_{
        io::vtk::Placement::reference};
    /// Whether write_vtk writes material fields and the quadrature-point file.
    bool vtk_emit_volume_fields_{true};
    /// Domain of the patch, owned; null before a build.
    std::unique_ptr<Domain<3>> domain_{};
    /// Structured grid of the mesh; empty before a build.
    std::optional<mesh::BoxGrid> grid_{};
    /// Model of the patch, owned; its elements point into domain_.
    std::unique_ptr<model_type> model_{};
    /// Node ids of the face z = L, where the sample is prescribed.
    std::vector<PetscInt> top_face_nodes_{};
    /// Activation records of the crack planes.
    std::vector<PlaneRecord>
        plane_sequence_records_{};
    /// Last sample given to apply_sample.
    SiteSample last_boundary_{};
    /// Target of the next solve, set by apply_sample.
    SiteSample pending_boundary_{};
    /// Boundary of the last converged solve, start of the next transition.
    SiteSample accepted_boundary_{};
    /// Report of the last solve.
    PatchReport last_step_{};
    /// Response of the last solve; its stiffness sets the moment-controlled curvature.
    UpscalingReport current_response_{};
    /// Response returned by response().
    UpscalingReport last_response_{};
    /// Height of the first crack plane as a ratio z/L [-]; NaN before a build.
    double effective_crack_z_over_l_{
        std::numeric_limits<double>::quiet_NaN()};
    /// Grading exponent of the z levels, at least 1 [-].
    double effective_longitudinal_bias_power_{1.0};
    /// PatchSpec::bias_end of the last build; the mesh does not read it.
    ReducedRCLocalLongitudinalBiasLocation
        effective_longitudinal_bias_location_{
            ReducedRCLocalLongitudinalBiasLocation::fixed_end};
    /// End of the z axis toward which the mesh levels cluster.
    ReducedRCLocalLongitudinalBiasLocation
        effective_mesh_refinement_location_{
            ReducedRCLocalLongitudinalBiasLocation::fixed_end};
    /// Number of model builds [-].
    std::size_t initialization_count_{0};
    /// Whether apply_sample has set a pending boundary; it stays set after the solve.
    bool has_pending_boundary_{false};
    /// Whether a solve has converged since the last build, or before a rebuild after a plane
    /// activation.
    bool has_accepted_boundary_{false};
    /// Whether solve_sample tries a plane activation after a converged solve (default true).
    bool automatic_activation_during_solve_{true};
    /// Whether the model is built.
    bool initialized_{false};
};

// XfemPatch implements the protocol of a managed local site.
static_assert(ReducedRCManagedLocalModelAdapter<
              XfemPatch>);

}  // namespace fall_n::fe2
