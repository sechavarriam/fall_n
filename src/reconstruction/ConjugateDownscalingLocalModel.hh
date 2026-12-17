#ifndef FALL_N_SRC_RECONSTRUCTION_CONJUGATE_DOWNSCALING_LOCAL_MODEL_HH
#define FALL_N_SRC_RECONSTRUCTION_CONJUGATE_DOWNSCALING_LOCAL_MODEL_HH

// =============================================================================
//  ConjugateDownscalingLocalModel — downscaling-operator wrapper for FE² local
//  models
// =============================================================================
//
//  Wraps any LocalModelAdapter and selects, at run time, how the macro beam
//  state is transferred down to it:
//
//    Kinematic : the wrapped model receives exactly the calls it would receive
//                without the wrapper, with the same arguments and in the same
//                order (shut-off property).  The wrapper only keeps a copy of
//                what went through it.
//
//    Dual      : conjugate (moment-controlled) transfer.  The macro bending
//                moment M_y is the controlled quantity and the curvature
//                imposed on the local model is inferred from the latest
//                admissible local secant,
//
//                    kappa_dual = M_macro / D_hat,
//
//                with D_hat bounded between `secant_floor_ratio` and
//                `secant_ceiling_ratio` times the elastic stiffness.  This is
//                the total-secant map of the managed XFEM adapter
//                (ReducedRCManagedXfemLocalModelAdapter::imposed_curvature_y_),
//                one substitution per solve, no residual is driven to zero.
//
//  The dual curvature is imposed by remapping the face-B section plane before
//  the wrapped solve (face A is left where the macro scale put it):
//
//      L      = |centroid_B - centroid_A|
//      k_kin  = (theta_y,B - theta_y,A) / L
//      d      = L * (kappa_dual - k_kin)
//      theta_y,B += d
//      u_z,B     -= L * d / 2
//
//  The translation correction keeps the mid-span shear distortion
//  gamma_z = du_z/ds + theta_y of the two-node Timoshenko interpolation, so
//  the remap changes the bending demand only.
//
//  DUAL FORMS.  The total-secant map loses the sign of the stiffness: after a
//  plastic excursion the local section carries a residual curvature at zero
//  moment, moment and curvature have opposite signs over part of the
//  unloading, and kappa = M / D_hat drives the curvature to zero with the
//  moment.  The incremental form advances from the last accepted state,
//
//      kappa = kappa_c + (M_macro - M_c) / D,
//
//  where M_c is the local moment of the last accepted solve (so the defect
//  left by one step enters the next increment) and D is the incremental
//  secant (M_c - M_cc) / (kappa_c - kappa_cc) of the last accepted increment,
//  bounded like D_hat and set to the floor when it is not positive.  When the
//  demanded moment increment opposes the last accepted curvature increment
//  (a reversal) the predictor is at least the elastic stiffness, which
//  undershoots the curvature instead of overshooting it.  With
//  incremental_max_solves > 1 the wrapper repeats the local solve from the
//  step-start state with secant corrections of the curvature.
//
//  ANCHOR OF THE INJECTED LAW.  The two-way loop injects the affine law
//  S(e) = S_ref + D (e - e_ref) and sets e_ref to the macro strain after the
//  local model answers.  In Kinematic mode the local model was solved at that
//  strain.  In Dual mode it was solved at the dual curvature, so handing its
//  resultants up unchanged anchors the local moment at a curvature the local
//  model never saw: the injected moment then equals the macro moment at the
//  macro curvature, the force gate of the loop closes by construction and the
//  curvature gap between the scales is never fed back.  With
//  DualAnchor::AppliedStrain the wrapper hands up
//
//      S_ref = S_loc + D (e_macro - e_applied),
//
//  where the two strains differ in kappa_y only.  The loop then injects
//  S(e) = S_loc + D (e - e_applied), the linearization of the local response
//  about the state it was solved at, without any change to the loop.  The
//  fixed point of the two-way iteration becomes M_macro = M_loc with equal
//  curvatures, which is the fixed point of the kinematic operator, and the
//  force gate measures D (kappa_macro - kappa_dual) + (M_loc - M_macro).  The
//  moment the dual map controls is always the unshifted local moment.
//
//  SECANT AND ROLLBACK.  D_hat belongs to the checkpoint.  A staggered
//  iteration that restores the step-start checkpoint therefore solves again
//  with the secant of the last accepted step, and the secant is promoted only
//  when the trial state is committed (commit_trial_state / commit_state).
//
//  CONCEPT SURFACE.  MultiscaleAnalysis detects optional capabilities of the
//  local model with requires-expressions.  Every optional member below is
//  constrained on the wrapped type having it, so the analysis compiles the
//  same branches as with the bare model.  The one deliberate exception is
//  update_macro_section_state(), which the wrapper always offers because the
//  dual map needs the macro moment.
//
//  SECTIONAL WORK.  The wrapper keeps the last face kinematics it imposed and
//  the last face-B resultants it returned (SectionalWorkSample, also in the
//  checkpoint).  With rigid faces the boundary work of the local model is
//  S_B . dq_B + S_A . dq_A; only the face-B term is measured here.
//
//  SECTION STATION.  A boundary-reaction local model returns the resultants
//  of face B, with moments about the centroid of that face, and a tangent
//  with respect to the face-B DOFs per unit length, e_B = q_B / L.  A two-node
//  macro element with one section point reads both at mid-span, in terms of
//  the mid-span generalized strain e.  The two descriptions are related by
//
//      e_B = J e,      u_y,B / L = gamma_y + kappa_z L / 2,
//                      u_z,B / L = gamma_z - kappa_y L / 2,
//
//  and virtual work gives the mid-span quantities S = J^T S_B (that is,
//  M_y = M_y,B - V_z L / 2 and M_z = M_z,B + V_y L / 2) and D = J^T D_B J.
//  SectionStation::FaceB (default) hands the wrapped response up untouched
//  (historical behaviour, part of the shut-off property).  MidSpan applies the
//  reduction to everything the wrapper returns.  In Dual mode the controlled
//  local moment is always the one the wrapper returns, so with MidSpan it is
//  the moment work-conjugate to the curvature shift of the face remap.
//
//  HOLD.  set_dual_hold(true) makes the dual operator hand the macro
//  kinematics through, like the kinematic operator, while it keeps recording
//  the accepted (curvature, moment) pair and its secants.  A driver uses it to
//  run a one-way warm-up on the kinematic path and release the dual map at the
//  first coupled step, so the dual map starts from the state the kinematic
//  operator would have.  The hold is a driving input, outside the checkpoint.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "../analysis/MultiscaleTypes.hh"
#include "FieldTransfer.hh"
#include "LocalModelAdapter.hh"

namespace fall_n::fe2 {

enum class DownscalingOperator {
    Kinematic,   ///< impose the macro section planes (historical behaviour)
    Dual         ///< control the macro moment, infer the curvature
};

[[nodiscard]] constexpr std::string_view
to_string(DownscalingOperator op) noexcept
{
    switch (op) {
        case DownscalingOperator::Kinematic: return "kinematic";
        case DownscalingOperator::Dual:      return "dual";
    }
    return "unknown";
}

enum class SectionStation {
    FaceB,     ///< resultants and tangent as the wrapped model returns them
    MidSpan    ///< reduced to the mid-span section of the two-node span
};

[[nodiscard]] constexpr std::string_view
to_string(SectionStation station) noexcept
{
    switch (station) {
        case SectionStation::FaceB:   return "face-b";
        case SectionStation::MidSpan: return "midspan";
    }
    return "unknown";
}

enum class DualForm {
    /// kappa = M / D_hat, with D_hat = |M_loc / kappa| of the last accepted
    /// solve.  The map of the managed XFEM adapter.
    TotalSecant,
    /// kappa = kappa_c + (M - M_c) / D, from the last accepted curvature
    /// kappa_c and local moment M_c, with D the incremental secant of the
    /// last accepted increment.
    Incremental
};

[[nodiscard]] constexpr std::string_view to_string(DualForm form) noexcept
{
    switch (form) {
        case DualForm::TotalSecant: return "total-secant";
        case DualForm::Incremental: return "incremental";
    }
    return "unknown";
}

enum class DualAnchor {
    /// The local resultants go up as they are.  The coupling loop references
    /// them to the macro strain, so the injected law takes the local moment
    /// at the macro curvature although the local model was solved at the dual
    /// curvature.
    MacroStrain,
    /// The resultants are extrapolated with the local tangent from the
    /// strain applied to the local model to the macro strain,
    /// S = S_loc + D (e_macro - e_applied), so the injected law is the
    /// linearization of the local response about the state it was solved at.
    AppliedStrain
};

[[nodiscard]] constexpr std::string_view to_string(DualAnchor anchor) noexcept
{
    switch (anchor) {
        case DualAnchor::MacroStrain:   return "macro";
        case DualAnchor::AppliedStrain: return "applied";
    }
    return "unknown";
}

struct ConjugateDownscalingSettings {
    DownscalingOperator mode{DownscalingOperator::Kinematic};

    /// Dual mode: strain at which the law handed up is anchored (see ANCHOR
    /// OF THE INJECTED LAW above).
    DualAnchor dual_anchor{DualAnchor::MacroStrain};

    /// Station of the resultants and of the tangent handed up to the macro
    /// scale (see SECTION STATION above).
    SectionStation station{SectionStation::FaceB};

    /// Form of the dual map (see DUAL FORMS above).
    DualForm dual_form{DualForm::TotalSecant};
    /// Incremental form: local solves allowed per solve_step().  With 1 the
    /// map is one substitution per solve and the moment defect of a step is
    /// corrected by the next one.  With more, the wrapper restores the
    /// wrapped model and corrects the curvature until the defect is below
    /// the tolerance or the solves run out.
    int incremental_max_solves{1};
    /// Incremental form: the inner corrections stop when
    /// |M_loc - M_macro| <= tolerance * (largest |M_macro| handed down so far).
    double incremental_moment_tolerance{1.0e-3};

    /// Elastic flexural stiffness EI_e about the local y axis.  Initial value
    /// of the secant, fallback when the imposed curvature vanishes, and
    /// reference of the two bounds.  Must be positive in Dual mode.
    double elastic_flexural_stiffness{0.0};
    double secant_floor_ratio{0.02};
    double secant_ceiling_ratio{25.0};

    /// Section passed to the wrapped model when the wrapper itself has to ask
    /// for the local moment (a commit that was not preceded by a
    /// section_response() call).  Unused inside MultiscaleAnalysis.
    double section_width{0.0};
    double section_height{0.0};
};

// =============================================================================
//  Face algebra
// =============================================================================

/// Generalized DOFs of a rigid section face in the beam local frame, in the
/// order of the conjugate resultants [N, My, Mz, Vy, Vz, T]:
///     q = [u_x, theta_y, theta_z, u_y, u_z, theta_x].
[[nodiscard]] inline Eigen::Vector<double, 6>
section_face_generalized_dofs(const SectionKinematics& kin)
{
    Eigen::Vector<double, 6> q;
    q << kin.u_local[0],
         kin.theta_local[1],
         kin.theta_local[2],
         kin.u_local[1],
         kin.u_local[2],
         kin.theta_local[0];
    return q;
}

struct ConjugateFaceRemap {
    SectionKinematics kin_A{};
    SectionKinematics kin_B{};
    double length{0.0};
    double kinematic_curvature{0.0};   ///< chord curvature received
    double applied_curvature{0.0};     ///< chord curvature of the output
    double rotation_shift{0.0};        ///< d added to theta_y of face B
    bool   remapped{false};
};

/// Move face B so that the chord curvature about local y equals
/// `target_curvature`, keeping the mid-span shear distortion.  A zero shift
/// returns both faces bit for bit.  The sampled generalized strains carried
/// by the faces are shifted consistently (kappa_y on both faces, gamma_z by
/// -/+ d/2), so models that read them see the same remap as models that read
/// the section planes.
[[nodiscard]] inline ConjugateFaceRemap remap_faces_to_curvature_y(
    const SectionKinematics& kin_A,
    const SectionKinematics& kin_B,
    double target_curvature)
{
    ConjugateFaceRemap out;
    out.kin_A = kin_A;
    out.kin_B = kin_B;

    const double length = (kin_B.centroid - kin_A.centroid).norm();
    out.length = length;
    if (!(length > 0.0) || !std::isfinite(length)) {
        return out;
    }

    const double k_kin =
        (kin_B.theta_local[1] - kin_A.theta_local[1]) / length;
    out.kinematic_curvature = k_kin;
    out.applied_curvature = k_kin;
    if (!std::isfinite(target_curvature)) {
        return out;
    }

    const double curvature_shift = target_curvature - k_kin;
    const double d = length * curvature_shift;
    if (d == 0.0 || !std::isfinite(d)) {
        return out;
    }

    out.kin_B.theta_local[1] += d;
    out.kin_B.u_local[2] -= 0.5 * length * d;

    out.kin_A.kappa_y += curvature_shift;
    out.kin_B.kappa_y += curvature_shift;
    out.kin_A.gamma_z -= 0.5 * d;
    out.kin_B.gamma_z += 0.5 * d;

    out.applied_curvature =
        (out.kin_B.theta_local[1] - out.kin_A.theta_local[1]) / length;
    out.rotation_shift = d;
    out.remapped = true;
    return out;
}

/// Secant flexural stiffness admitted by the dual map: |M / kappa| bounded
/// between the floor and the ceiling, the elastic value when the curvature
/// vanishes or the quotient is not finite.
[[nodiscard]] inline double bounded_secant_flexural_stiffness(
    double curvature,
    double moment,
    const ConjugateDownscalingSettings& settings) noexcept
{
    constexpr double eps = 1.0e-14;
    const double elastic = settings.elastic_flexural_stiffness;
    double candidate = elastic;
    if (std::abs(curvature) > eps && std::isfinite(moment)) {
        candidate = std::abs(moment / curvature);
    }
    if (!std::isfinite(candidate)) {
        candidate = elastic;
    }
    const double floor =
        std::max(1.0e-10, settings.secant_floor_ratio * elastic);
    const double ceiling =
        std::max(floor, settings.secant_ceiling_ratio * elastic);
    return std::clamp(candidate, floor, ceiling);
}

/// Incremental flexural stiffness admitted by the incremental dual map: the
/// signed quotient dM / dkappa bounded between the floor and the ceiling.  A
/// quotient that is not positive (softening, or a reversal inside the
/// increment) gives the floor.  A vanishing curvature increment or a quotient
/// that is not finite keeps `previous` (the elastic value if there is none).
[[nodiscard]] inline double bounded_incremental_flexural_stiffness(
    double curvature_increment,
    double moment_increment,
    double previous,
    const ConjugateDownscalingSettings& settings) noexcept
{
    constexpr double eps = 1.0e-14;
    const double elastic = settings.elastic_flexural_stiffness;
    const double floor =
        std::max(1.0e-10, settings.secant_floor_ratio * elastic);
    const double ceiling =
        std::max(floor, settings.secant_ceiling_ratio * elastic);
    const double fallback = std::clamp(
        (previous > 0.0 && std::isfinite(previous)) ? previous : elastic,
        floor, ceiling);
    if (!(std::abs(curvature_increment) > eps)
        || !std::isfinite(curvature_increment)
        || !std::isfinite(moment_increment)) {
        return fallback;
    }
    const double candidate = moment_increment / curvature_increment;
    if (!std::isfinite(candidate)) {
        return fallback;
    }
    if (candidate <= 0.0) {
        return floor;
    }
    return std::clamp(candidate, floor, ceiling);
}

// =============================================================================
//  Section station
// =============================================================================

/// Change of basis e_B = J e between the mid-span generalized strain
/// e = [eps, kappa_y, kappa_z, gamma_y, gamma_z, twist] of a two-node span of
/// length L (gamma_y = du_y/ds - theta_z, gamma_z = du_z/ds + theta_y) and the
/// relative face-B DOFs per unit length e_B = (q_B - q_A) / L.
[[nodiscard]] inline Eigen::Matrix<double, 6, 6>
midspan_station_transport(double length)
{
    Eigen::Matrix<double, 6, 6> J = Eigen::Matrix<double, 6, 6>::Identity();
    J(3, 2) = +0.5 * length;   // u_y,B / L = gamma_y + kappa_z L / 2
    J(4, 1) = -0.5 * length;   // u_z,B / L = gamma_z - kappa_y L / 2
    return J;
}

/// Face-B resultants (moments about the centroid of face B) reduced to the
/// mid-span section: S = J^T S_B.
[[nodiscard]] inline Eigen::Vector<double, 6> reduce_resultants_to_midspan(
    const Eigen::Vector<double, 6>& face_b_resultants, double length)
{
    Eigen::Vector<double, 6> s = face_b_resultants;
    s[1] -= 0.5 * length * face_b_resultants[4];   // M_y = M_y,B - V_z L / 2
    s[2] += 0.5 * length * face_b_resultants[3];   // M_z = M_z,B + V_y L / 2
    return s;
}

/// Tangent with respect to e_B reduced to the mid-span strain: D = J^T D_B J.
[[nodiscard]] inline Eigen::Matrix<double, 6, 6> reduce_tangent_to_midspan(
    const Eigen::Matrix<double, 6, 6>& face_b_tangent, double length)
{
    const Eigen::Matrix<double, 6, 6> J = midspan_station_transport(length);
    return J.transpose() * face_b_tangent * J;
}

// =============================================================================
//  Sectional work
// =============================================================================

/// What went through the wrapper at its last solve.  Lives in the checkpoint,
/// so after a rollback it describes the last accepted solve again.
struct SectionalWorkSample {
    long long solve_serial{0};       ///< solves seen (rolled back with the rest)
    bool has_faces{false};
    bool has_macro_state{false};
    bool has_local_forces{false};
    double length{0.0};
    double kinematic_curvature{0.0};   ///< chord curvature of the macro faces
    double applied_curvature{0.0};     ///< chord curvature imposed on the model
    double secant_stiffness{0.0};      ///< D_hat used by that solve (Dual mode)
    /// Macro section state handed down before the solve.
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    /// Face DOFs imposed on the wrapped model (section_face_generalized_dofs).
    Eigen::Vector<double, 6> face_a_dofs{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> face_b_dofs{Eigen::Vector<double, 6>::Zero()};
    /// Face-B resultants of the last section_response(), as the wrapped model
    /// returned them: [N, My, Mz, Vy, Vz, T], moments about the face centroid.
    Eigen::Vector<double, 6> local_forces{Eigen::Vector<double, 6>::Zero()};
    /// The same resultants at the section station (equal to local_forces with
    /// SectionStation::FaceB, reduced to mid-span otherwise).  Entry 1 is the
    /// local moment the dual map controls.
    Eigen::Vector<double, 6> station_forces{Eigen::Vector<double, 6>::Zero()};
    /// What the wrapper handed up: station_forces, plus the anchor shift
    /// D (e_macro - e_applied) with DualAnchor::AppliedStrain.
    Eigen::Vector<double, 6> returned_forces{Eigen::Vector<double, 6>::Zero()};
    /// Local solves spent by the last solve_step() (more than one only with
    /// the inner corrections of the incremental dual form) and the moment
    /// defect M_loc - M_macro seen by the last correction test.
    int inner_solves{0};
    double inner_moment_defect{0.0};
};

/// State a recorder keeps per coupling site between two accepted steps.
struct SectionalWorkState {
    /// Macro generalized strain and resultants at the site, read by the
    /// recorder itself once the step is accepted.
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    SectionalWorkSample local{};
};

struct SectionalWorkIncrement {
    double sectional{0.0};        ///< dW_sec = <S> . de, per unit length
    double sectional_span{0.0};   ///< L * dW_sec
    double local_face_b{0.0};     ///< <S_B> . dq_B
    double face_a_motion{0.0};    ///< |dq_A|: nonzero => face-A term missing
    bool   local_fresh{false};    ///< the local model was solved in between
};

/// Trapezoidal work increments between two accepted states.  `sectional_span`
/// and `local_face_b` are the two sides of the scale-transition identity: with
/// face A at rest and local resultants in equilibrium with the section ones
/// they coincide.
[[nodiscard]] inline SectionalWorkIncrement sectional_work_increment(
    const SectionalWorkState& previous,
    const SectionalWorkState& current)
{
    SectionalWorkIncrement out;
    out.sectional =
        0.5 * (previous.macro_forces + current.macro_forces)
                  .dot(current.macro_strain - previous.macro_strain);
    out.sectional_span = current.local.length * out.sectional;
    out.local_fresh =
        current.local.solve_serial != previous.local.solve_serial;
    if (current.local.has_faces && previous.local.has_faces
        && current.local.has_local_forces && previous.local.has_local_forces)
    {
        out.local_face_b =
            0.5 * (previous.local.local_forces + current.local.local_forces)
                      .dot(current.local.face_b_dofs
                           - previous.local.face_b_dofs);
        out.face_a_motion =
            (current.local.face_a_dofs - previous.local.face_a_dofs).norm();
    }
    return out;
}

/// Secant bookkeeping of the dual map (checkpointed).
struct ConjugateDownscalingDualState {
    double secant_stiffness{0.0};    ///< D_hat in force, promoted on commit
    double trial_curvature{0.0};     ///< curvature imposed by the last solve
    double trial_moment{0.0};        ///< local My returned after that solve
    bool   has_trial_curvature{false};
    bool   has_trial_moment{false};

    //  Incremental form.
    double committed_curvature{0.0};            ///< kappa_c
    double committed_moment{0.0};               ///< M_c
    double previous_committed_curvature{0.0};   ///< kappa_cc
    int    commits{0};                 ///< accepted solves, saturates at 2
    double incremental_stiffness{0.0}; ///< D in force, promoted on commit
    double moment_scale{0.0};          ///< largest |M_macro| handed down
};

// =============================================================================
//  ConjugateDownscalingLocalModel
// =============================================================================

template <LocalModelAdapter Inner>
class ConjugateDownscalingLocalModel {
public:
    using inner_type = Inner;
    using settings_type = ConjugateDownscalingSettings;

    struct checkpoint_type {
        typename Inner::checkpoint_type inner{};
        ConjugateDownscalingDualState dual{};
        SectionalWorkSample work{};
    };

private:
    Inner inner_;
    settings_type settings_{};

    //  Inputs of the next solve.  They are not part of the checkpoint: every
    //  solve is preceded by update_kinematics() and
    //  update_macro_section_state(), and a restore invalidates them.
    SectionKinematics macro_kin_A_{};
    SectionKinematics macro_kin_B_{};
    MacroSectionState macro_state_{};
    bool has_macro_kinematics_{false};
    bool has_macro_state_{false};

    //  Reference length of the span (distance between the face centroids).
    //  Geometry, so it survives a restore.
    double span_length_{0.0};

    ConjugateDownscalingDualState dual_{};
    SectionalWorkSample work_{};

    [[nodiscard]] bool dual_mode_() const noexcept
    {
        return settings_.mode == DownscalingOperator::Dual;
    }

    [[nodiscard]] bool midspan_station_() const noexcept
    {
        return settings_.station == SectionStation::MidSpan;
    }

    void remember_span_(const SectionKinematics& kin_A,
                        const SectionKinematics& kin_B)
    {
        const double length = (kin_B.centroid - kin_A.centroid).norm();
        if (length > 0.0 && std::isfinite(length)) {
            span_length_ = length;
        }
    }

    [[nodiscard]] double station_span_() const
    {
        if (!(span_length_ > 0.0)) {
            throw std::logic_error(
                "ConjugateDownscalingLocalModel: the mid-span station needs "
                "update_kinematics() before the first homogenized response.");
        }
        return span_length_;
    }

    //  Resultants as the wrapper hands them up.
    [[nodiscard]] Eigen::Vector<double, 6>
    station_forces_(const Eigen::Vector<double, 6>& face_b_forces) const
    {
        return midspan_station_()
            ? reduce_resultants_to_midspan(face_b_forces, station_span_())
            : face_b_forces;
    }

    void record_faces_(const SectionKinematics& kin_A,
                       const SectionKinematics& kin_B,
                       double length,
                       double kinematic_curvature,
                       double applied_curvature)
    {
        work_.has_faces = true;
        work_.length = length;
        work_.kinematic_curvature = kinematic_curvature;
        work_.applied_curvature = applied_curvature;
        work_.face_a_dofs = section_face_generalized_dofs(kin_A);
        work_.face_b_dofs = section_face_generalized_dofs(kin_B);
    }

    //  Everything the wrapper does before handing the solve to the wrapped
    //  model.  In Kinematic mode it touches the wrapper's own members only.
    void begin_solve_()
    {
        ++work_.solve_serial;
        work_.has_local_forces = false;
        work_.has_faces = false;
        work_.has_macro_state = has_macro_state_;
        work_.secant_stiffness = dual_.secant_stiffness;
        work_.inner_solves = 1;
        work_.inner_moment_defect = 0.0;
        if (has_macro_state_) {
            work_.macro_strain = macro_state_.strain;
            work_.macro_forces = macro_state_.forces;
        }
        dual_.has_trial_curvature = false;
        dual_.has_trial_moment = false;

        if (!dual_mode_()) {
            if (has_macro_kinematics_) {
                const double length =
                    (macro_kin_B_.centroid - macro_kin_A_.centroid).norm();
                const double k_kin = length > 0.0
                    ? (macro_kin_B_.theta_local[1]
                       - macro_kin_A_.theta_local[1]) / length
                    : 0.0;
                record_faces_(
                    macro_kin_A_, macro_kin_B_, length, k_kin, k_kin);
            }
            return;
        }

        if (dual_hold_) {
            //  Held dual operator: the faces go through unchanged, as in the
            //  kinematic operator, and the chord curvature is the trial of
            //  this solve.  The commit then keeps the accepted (curvature,
            //  moment) pair and the secants current, so the step that
            //  releases the hold starts from the kinematic state.
            work_.secant_stiffness = secant_stiffness();
            if (has_macro_state_ && std::isfinite(macro_state_.forces[1])) {
                dual_.moment_scale = std::max(
                    dual_.moment_scale, std::abs(macro_state_.forces[1]));
            }
            if (has_macro_kinematics_) {
                const double length =
                    (macro_kin_B_.centroid - macro_kin_A_.centroid).norm();
                const double k_kin = length > 0.0
                    ? (macro_kin_B_.theta_local[1]
                       - macro_kin_A_.theta_local[1]) / length
                    : 0.0;
                record_faces_(
                    macro_kin_A_, macro_kin_B_, length, k_kin, k_kin);
                dual_.trial_curvature = k_kin;
                dual_.has_trial_curvature = true;
            }
            return;
        }

        if (!has_macro_kinematics_ || !has_macro_state_) {
            throw std::logic_error(
                "ConjugateDownscalingLocalModel: the dual operator needs "
                "update_kinematics() and update_macro_section_state() before "
                "every solve_step().");
        }

        const double macro_moment = macro_state_.forces[1];
        const double chord_length =
            (macro_kin_B_.centroid - macro_kin_A_.centroid).norm();
        const double chord_curvature = chord_length > 0.0
            ? (macro_kin_B_.theta_local[1] - macro_kin_A_.theta_local[1])
                  / chord_length
            : 0.0;
        if (std::isfinite(macro_moment)) {
            dual_.moment_scale =
                std::max(dual_.moment_scale, std::abs(macro_moment));
        }

        if (incremental_form_()) {
            //  Incremental map from the last accepted state.  A moment that
            //  is not finite leaves the faces unchanged (kinematic fallback).
            const double stiffness = incremental_predictor_stiffness_(
                macro_moment - dual_.committed_moment);
            const double target = std::isfinite(macro_moment)
                ? dual_.committed_curvature
                      + (macro_moment - dual_.committed_moment) / stiffness
                : chord_curvature;
            impose_curvature_(target, stiffness);
            return;
        }

        //  Total-secant map.  Without an admissible secant or a finite
        //  moment the faces go through unchanged (kinematic fallback).
        const double secant = dual_.secant_stiffness;
        const bool admissible =
            secant > 0.0 && std::isfinite(secant)
            && std::isfinite(macro_moment);
        const double target =
            admissible ? macro_moment / secant : chord_curvature;
        impose_curvature_(target, secant);
    }

    [[nodiscard]] bool incremental_form_() const noexcept
    {
        return dual_mode_() && settings_.dual_form == DualForm::Incremental;
    }

    //  Stiffness of the incremental predictor: the incremental secant in
    //  force, raised to the elastic value when the demanded moment increment
    //  opposes the last accepted curvature increment (reversal).
    [[nodiscard]] double
    incremental_predictor_stiffness_(double moment_increment) const noexcept
    {
        double stiffness = dual_.incremental_stiffness;
        if (dual_.commits >= 2) {
            const double last_increment = dual_.committed_curvature
                - dual_.previous_committed_curvature;
            if (moment_increment * last_increment < 0.0) {
                stiffness = std::max(
                    stiffness, settings_.elastic_flexural_stiffness);
            }
        }
        return stiffness;
    }

    //  Remap face B to `target_curvature`, hand the faces to the wrapped
    //  model and record them as the trial of this solve.
    void impose_curvature_(double target_curvature, double stiffness_used)
    {
        const auto remap = remap_faces_to_curvature_y(
            macro_kin_A_, macro_kin_B_, target_curvature);
        inner_.update_kinematics(remap.kin_A, remap.kin_B);
        record_faces_(remap.kin_A,
                      remap.kin_B,
                      remap.length,
                      remap.kinematic_curvature,
                      remap.applied_curvature);
        work_.secant_stiffness = stiffness_used;
        work_.has_local_forces = false;
        dual_.trial_curvature = remap.applied_curvature;
        dual_.has_trial_curvature = true;
        dual_.has_trial_moment = false;
    }

    //  Incremental form with more than one local solve per step: repeat the
    //  solve from the step-start state of the wrapped model, correcting the
    //  curvature with the secant through the two latest (curvature, moment)
    //  points, until the moment defect is below the tolerance.
    auto solve_with_inner_corrections_(double time)
    {
        const auto step_start = inner_.capture_checkpoint();
        auto result = inner_.solve_step(time);
        work_.inner_solves = 1;

        const double macro_moment = macro_state_.forces[1];
        const double tolerance = settings_.incremental_moment_tolerance
            * std::max(dual_.moment_scale, 1.0e-300);
        double previous_curvature = dual_.committed_curvature;
        double previous_moment = dual_.committed_moment;
        double stiffness = work_.secant_stiffness;

        for (int solve = 1; solve < settings_.incremental_max_solves; ++solve)
        {
            if constexpr (requires { result.converged; }) {
                if (!result.converged) {
                    break;
                }
            }
            const double moment = station_forces_(inner_.section_forces(
                settings_.section_width, settings_.section_height))[1];
            const double defect = moment - macro_moment;
            work_.inner_moment_defect = defect;
            if (!std::isfinite(defect) || std::abs(defect) <= tolerance) {
                break;
            }
            const double curvature = dual_.trial_curvature;
            stiffness = bounded_incremental_flexural_stiffness(
                curvature - previous_curvature,
                moment - previous_moment,
                stiffness,
                settings_);
            previous_curvature = curvature;
            previous_moment = moment;

            inner_.restore_checkpoint(step_start);
            inner_.set_auto_commit(auto_commit_);
            impose_curvature_(curvature - defect / stiffness, stiffness);
            result = inner_.solve_step(time);
            ++work_.inner_solves;
        }
        return result;
    }

    //  `face_b_forces` is what the wrapped model returned, `station_forces`
    //  the same resultants at the section station and `returned_forces` what
    //  the wrapper hands up.  The dual map controls the station moment.
    void record_local_forces_(const Eigen::Vector<double, 6>& face_b_forces,
                              const Eigen::Vector<double, 6>& station_forces,
                              const Eigen::Vector<double, 6>& returned_forces)
    {
        work_.local_forces = face_b_forces;
        work_.station_forces = station_forces;
        work_.returned_forces = returned_forces;
        work_.has_local_forces = true;
        dual_.trial_moment = station_forces[1];
        dual_.has_trial_moment = true;
    }

    [[nodiscard]] bool applied_anchor_() const noexcept
    {
        return dual_mode_()
            && settings_.dual_anchor == DualAnchor::AppliedStrain;
    }

    //  Promote the secant of the solve that is being committed.  A second
    //  commit without a new solve leaves it alone.
    void promote_secant_()
    {
        if (!dual_mode_() || !dual_.has_trial_curvature) {
            return;
        }
        double moment = dual_.trial_moment;
        if (!dual_.has_trial_moment) {
            const Eigen::Vector<double, 6> forces =
                station_forces_(inner_.section_forces(
                    settings_.section_width, settings_.section_height));
            moment = forces[1];
        }
        dual_.secant_stiffness = bounded_secant_flexural_stiffness(
            dual_.trial_curvature, moment, settings_);
        //  Incremental bookkeeping, kept in both forms so the recorder can
        //  report it; only the incremental form reads it.
        dual_.incremental_stiffness = bounded_incremental_flexural_stiffness(
            dual_.trial_curvature - dual_.committed_curvature,
            moment - dual_.committed_moment,
            dual_.incremental_stiffness,
            settings_);
        dual_.previous_committed_curvature = dual_.committed_curvature;
        dual_.committed_curvature = dual_.trial_curvature;
        dual_.committed_moment = moment;
        dual_.commits = std::min(dual_.commits + 1, 2);
        dual_.has_trial_curvature = false;
        dual_.has_trial_moment = false;
    }

    //  Last value handed to set_auto_commit(), restored on the wrapped model
    //  after the inner corrections roll it back.
    bool auto_commit_{true};

    //  Driving input, like the kinematics: not part of the checkpoint.
    bool dual_hold_{false};

public:
    explicit ConjugateDownscalingLocalModel(Inner inner,
                                            settings_type settings = {})
        : inner_{std::move(inner)}
        , settings_{settings}
    {
        if (dual_mode_()
            && !(settings_.elastic_flexural_stiffness > 0.0
                 && std::isfinite(settings_.elastic_flexural_stiffness)))
        {
            throw std::invalid_argument(
                "ConjugateDownscalingLocalModel: the dual operator needs a "
                "positive elastic flexural stiffness.");
        }
        if (dual_mode_()) {
            dual_.secant_stiffness = bounded_secant_flexural_stiffness(
                0.0, 0.0, settings_);
            dual_.incremental_stiffness =
                bounded_incremental_flexural_stiffness(
                    0.0, 0.0, 0.0, settings_);
        }
        if (settings_.incremental_max_solves < 1) {
            throw std::invalid_argument(
                "ConjugateDownscalingLocalModel: incremental_max_solves must "
                "be at least 1.");
        }
    }

    // ── Wrapper state ────────────────────────────────────────────────────

    [[nodiscard]] Inner& inner() noexcept { return inner_; }
    [[nodiscard]] const Inner& inner() const noexcept { return inner_; }

    [[nodiscard]] const settings_type& settings() const noexcept
    {
        return settings_;
    }

    [[nodiscard]] DownscalingOperator downscaling_operator() const noexcept
    {
        return settings_.mode;
    }

    [[nodiscard]] SectionStation section_station() const noexcept
    {
        return settings_.station;
    }

    /// Stiffness the next dual solve starts from: the total secant D_hat, or
    /// the incremental secant D in the incremental form (before the reversal
    /// rule of the predictor).
    [[nodiscard]] double secant_stiffness() const noexcept
    {
        return incremental_form_() ? dual_.incremental_stiffness
                                   : dual_.secant_stiffness;
    }

    [[nodiscard]] DualForm dual_form() const noexcept
    {
        return settings_.dual_form;
    }

    [[nodiscard]] DualAnchor dual_anchor() const noexcept
    {
        return settings_.dual_anchor;
    }

    [[nodiscard]] const SectionalWorkSample&
    sectional_work_sample() const noexcept
    {
        return work_;
    }

    /// Holds the dual operator.  While held it hands the macro kinematics
    /// through, like the kinematic operator, and keeps its accepted
    /// (curvature, moment) pair and its secants current, so the dual map
    /// starts from the kinematic state when the hold is released.  Meant for
    /// a one-way warm-up before the dual operator enters the coupled steps.
    /// A driving input: it is not part of the checkpoint, and it has no
    /// effect in Kinematic mode.
    void set_dual_hold(bool held) noexcept { dual_hold_ = held; }

    [[nodiscard]] bool dual_hold() const noexcept
    {
        return dual_mode_() && dual_hold_;
    }

    // ── Driving state ────────────────────────────────────────────────────

    void update_kinematics(const SectionKinematics& kin_A,
                           const SectionKinematics& kin_B)
    {
        macro_kin_A_ = kin_A;
        macro_kin_B_ = kin_B;
        has_macro_kinematics_ = true;
        remember_span_(kin_A, kin_B);
        inner_.update_kinematics(kin_A, kin_B);
    }

    void update_macro_section_state(const MacroSectionState& state)
    {
        macro_state_ = state;
        has_macro_state_ = true;
        if constexpr (requires(Inner& m, const MacroSectionState& s) {
                          m.update_macro_section_state(s);
                      }) {
            inner_.update_macro_section_state(state);
        }
    }

    // ── Optional capabilities, mirrored from the wrapped model ──────────
    //  Declared non-const on purpose: MultiscaleAnalysis probes them on a
    //  mutable local model, and so do these constraints.

    void set_tangent_computation_mode(TangentComputationMode mode)
        requires requires(Inner& m) { m.set_tangent_computation_mode(mode); }
    {
        inner_.set_tangent_computation_mode(mode);
    }

    template <typename SettingsT>
        requires requires(Inner& m, SettingsT s) {
            m.set_finite_difference_tangent_settings(s);
        }
    void set_finite_difference_tangent_settings(SettingsT settings)
    {
        inner_.set_finite_difference_tangent_settings(std::move(settings));
    }

    [[nodiscard]] decltype(auto) uses_interior_kinematics()
        requires requires(Inner& m) { m.uses_interior_kinematics(); }
    {
        return inner_.uses_interior_kinematics();
    }

    [[nodiscard]] decltype(auto) kinematic_sample_stations()
        requires requires(Inner& m) { m.kinematic_sample_stations(); }
    {
        return inner_.kinematic_sample_stations();
    }

    void update_kinematics_profile(std::span<const SectionKinematics> kins)
        requires requires(Inner& m) { m.update_kinematics_profile(kins); }
    {
        if (dual_mode_()) {
            throw std::logic_error(
                "ConjugateDownscalingLocalModel: the dual operator is defined "
                "for the two-face transfer only, not for interior "
                "element-layer kinematics.");
        }
        if (midspan_station_()) {
            throw std::logic_error(
                "ConjugateDownscalingLocalModel: the mid-span station is "
                "defined for the two-face transfer only, not for interior "
                "element-layer kinematics.");
        }
        if (kins.size() >= 2) {
            macro_kin_A_ = kins.front();
            macro_kin_B_ = kins.back();
            has_macro_kinematics_ = true;
            remember_span_(kins.front(), kins.back());
        }
        inner_.update_kinematics_profile(kins);
    }

    // ── Solve and effective operator ─────────────────────────────────────

    decltype(auto) solve_step(double time)
    {
        begin_solve_();
        if (incremental_form_() && !dual_hold_
            && settings_.incremental_max_solves > 1) {
            return solve_with_inner_corrections_(time);
        }
        return inner_.solve_step(time);
    }

    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    section_tangent(double width, double height, double h_pert = 1.0e-6)
    {
        if (!midspan_station_()) {
            return inner_.section_tangent(width, height, h_pert);
        }
        return reduce_tangent_to_midspan(
            inner_.section_tangent(width, height, h_pert), station_span_());
    }

    [[nodiscard]] Eigen::Vector<double, 6>
    section_forces(double width, double height)
    {
        if (!midspan_station_()) {
            return inner_.section_forces(width, height);
        }
        return station_forces_(inner_.section_forces(width, height));
    }

    [[nodiscard]] SectionHomogenizedResponse
    section_response(double width, double height, double h_pert = 1.0e-6)
    {
        SectionHomogenizedResponse response =
            inner_.section_response(width, height, h_pert);
        if (!midspan_station_() && !applied_anchor_()) {
            record_local_forces_(
                response.forces, response.forces, response.forces);
            return response;
        }

        const Eigen::Vector<double, 6> face_b_forces = response.forces;
        if (midspan_station_()) {
            const double length = station_span_();
            response.forces =
                reduce_resultants_to_midspan(face_b_forces, length);
            response.tangent =
                reduce_tangent_to_midspan(response.tangent, length);
            //  The congruence mixes the bending column of each plane with
            //  the shear column of the same plane (kappa_y with gamma_z,
            //  kappa_z with gamma_y), so a bending column is as good as the
            //  worse of the two.
            response.tangent_column_valid[1] =
                response.tangent_column_valid[1]
                && response.tangent_column_valid[4];
            response.tangent_column_valid[2] =
                response.tangent_column_valid[2]
                && response.tangent_column_valid[3];
            response.tangent_column_central[1] =
                response.tangent_column_central[1]
                && response.tangent_column_central[4];
            response.tangent_column_central[2] =
                response.tangent_column_central[2]
                && response.tangent_column_central[3];
            refresh_section_operator_diagnostics(response);
        }
        const Eigen::Vector<double, 6> station_forces = response.forces;

        //  Anchor at the strain the local model was solved at.  The remap
        //  changes kappa_y only, so the shift is the kappa_y column of the
        //  tangent times the curvature gap between the scales.
        if (applied_anchor_() && work_.has_faces) {
            const double gap =
                work_.kinematic_curvature - work_.applied_curvature;
            if (gap != 0.0 && std::isfinite(gap)
                && response.tangent.col(1).allFinite()) {
                response.forces += gap * response.tangent.col(1);
            }
        }
        record_local_forces_(face_b_forces, station_forces, response.forces);
        return response;
    }

    // ── Commit / rollback ────────────────────────────────────────────────

    void commit_state()
    {
        inner_.commit_state();
        promote_secant_();
    }

    void revert_state()
    {
        inner_.revert_state();
        dual_.has_trial_curvature = false;
        dual_.has_trial_moment = false;
    }

    void commit_trial_state()
    {
        inner_.commit_trial_state();
        promote_secant_();
    }

    void end_of_step(double time) { inner_.end_of_step(time); }

    void set_auto_commit(bool enabled)
    {
        auto_commit_ = enabled;
        inner_.set_auto_commit(enabled);
    }

    [[nodiscard]] checkpoint_type capture_checkpoint() const
    {
        return checkpoint_type{inner_.capture_checkpoint(), dual_, work_};
    }

    void restore_checkpoint(const checkpoint_type& checkpoint)
    {
        inner_.restore_checkpoint(checkpoint.inner);
        dual_ = checkpoint.dual;
        work_ = checkpoint.work;
        has_macro_kinematics_ = false;
        has_macro_state_ = false;
    }

    // ── Observation ──────────────────────────────────────────────────────

    [[nodiscard]] std::size_t parent_element_id() const
    {
        return inner_.parent_element_id();
    }

    void finalize()
        requires requires(Inner& m) { m.finalize(); }
    {
        inner_.finalize();
    }
};

}  // namespace fall_n::fe2

#endif // FALL_N_SRC_RECONSTRUCTION_CONJUGATE_DOWNSCALING_LOCAL_MODEL_HH
