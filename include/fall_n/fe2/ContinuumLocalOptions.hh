// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Options of fe2::ContinuumLocal: fe2::ContinuumLocalOptions and its groups (NewtonLimits,
/// SubstepOptions, RescueOptions, LocalTangent, BondOptions and the shared VtkOptions), the
/// driver LocalEngine, the sub-step rule Substep, the interior constraint Interior and the
/// transverse restraint of the end faces FaceRestraint.
/// detail::normalize brings out-of-range values into range as the local model applies them.

#include <algorithm>
#include <cmath>
#include <tuple>

#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/VtkOptions.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>

namespace fall_n::fe2 {

/// Nonlinear driver of each sub-increment of the local solve of ContinuumLocal.
///
/// Both drivers solve the same residual R(u) = f_int(u) + f_tie(u), bar ties included,
/// to the tolerances of NewtonLimits. Acceptance, commit and rollback stay in ContinuumLocal and
/// do not depend on the driver. The finite-difference columns of the section tangent are always
/// solved with the SNES driver.
enum class LocalEngine {
    /// Newton by PETSc SNES with an L2 line search and a direct LU solve (the default).
    snes,
    /// Regularized Newton (Levenberg–Marquardt) with a secant predictor and an energy line search
    /// [Levenberg1944_LeastSquares] [Marquardt1963_Algorithm]; it selects the local branch by
    /// energy descent where the fixed-crack law admits several equilibria.
    regularized
};

/// When ContinuumLocal solves the steps after the first by sub-steps.
///
/// A sub-stepped solve ramps the imposed displacement of the step in sub-steps that grow after
/// easy solves and are halved after failed ones (SubstepOptions); no arc-length constraint is
/// involved.
enum class Substep {
    /// Every later step is one full step. After SubstepOptions::auto_after consecutive failed
    /// full steps the local model switches to always for good.
    never,
    /// A failed full step is retried by sub-steps from its start.
    on_failure,
    /// Every later step goes to sub-steps without a full-step attempt.
    skip_full,
    /// Every later step goes to sub-steps, and the first ramp is adaptive whatever its bisections.
    always
};

/// Dirichlet constraint of the interior of the continuum block.
enum class Interior {
    /// Only the two end faces carry the plane-section values of their macro sections.
    faces,
    /// Every element level also carries the plane-section values of the macro section sampled
    /// at its station (drive_profile); the quadratic mid-levels stay free.
    layers
};

/// Transverse restraint of the concrete nodes of the two end faces of the continuum block.
///
/// The axial component of every face node always takes the plane-section value of its macro
/// section, so both faces stay plane. Along a rigid section axis every node also takes its
/// transverse component, and the face cannot change its shape along that axis. Along a released
/// axis the transverse component is prescribed only on the centroidal line where that
/// coordinate vanishes (u_y on the line y = 0, u_z on the line z = 0, in the section axes of the
/// face): those lines hold the mean translation and the twist of the face and carry its shear,
/// and every other node moves freely along the axis, so the face does not restrain the lateral
/// expansion of the block there. The end nodes of the bars keep their three components.
///
/// A released axis needs the section axes of both faces along the global axes and a face node
/// on its centroidal line; Interior::layers needs FaceRestraint::rigid.
enum class FaceRestraint {
    /// Rigid along both transverse axes: every face node takes its three components and each
    /// face moves as a rigid plane (the default).
    rigid,
    /// Rigid along the section axis y and released along z.
    rigid_y,
    /// Rigid along the section axis z and released along y.
    rigid_z,
    /// Released along both transverse axes: the face stays plane and its nodes move within it.
    plane
};

/// Iteration cap and residual tolerances of one local solve, for both drivers.
///
/// A solve converges when ‖R‖₂ ≤ atol or ‖R‖₂ ≤ rtol·‖R₀‖₂. The SNES driver receives the values
/// when the model is built; the regularized driver reads them again at every restart, without
/// step_rtol. The fields follow the order of solve::RegularizedOptions.
///
/// The Ko–Bathe concrete that ContinuumLocal builds from f'c has the secant material tangent,
/// with which a local solve converges only linearly once a point cracks. The example
/// fe2_column solves its cracking steps with rtol = 10⁻³ and max_iter = 100; with rtol = 10⁻⁶
/// or 10⁻⁸ those steps exhaust their sub-steps, and with max_iter = 50 one of them fails.
struct NewtonLimits {
    /// Iteration cap of a solve [-]; 50 by default. A solve that reaches it without converging
    /// fails.
    int max_iter{50};
    /// Absolute residual tolerance [F]; 10⁻⁶ by default.
    double atol{1.0e-6};
    /// Relative residual tolerance [-]; 10⁻² by default.
    double rtol{1.0e-2};
    /// Relative step tolerance of the SNES engine on ‖Δu‖₂ / ‖u‖₂ [-], that of solve::Profile by
    /// default, 10⁻¹². A solve whose step falls below it with the residual above its tolerances
    /// stops and fails. 0 turns the test off.
    double step_rtol{1.0e-12};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const NewtonLimits&) const = default;
};

/// Sub-stepped solves of the steps after the first.
///
/// A sub-stepped solve starts with the fraction the previous one left (first_fraction before
/// the first), multiplies the next sub-step by grow_factor after an easy sub-step and by
/// cut_factor after a hard one, halves it after a failed one, and stops after max_steps
/// accepted sub-steps or max_cuts halvings of its first sub-step. The fields follow that order
/// of use.
struct SubstepOptions {
    /// When the steps after the first are sub-stepped; Substep::on_failure by default. A face
    /// displacement enters whole at the start of a step, next to an interior that has not moved,
    /// and with a law that yields or cracks the Newton iteration of the full step can stall in the
    /// cells next to the face although the state at its end is mild. A step that converges at once
    /// is the same with Substep::never.
    Substep when{Substep::on_failure};
    /// With Substep::never, consecutive failed full steps that switch the local model to
    /// Substep::always for good [-]; 3 by default.
    int auto_after{3};
    /// First sub-step of the first sub-stepped solve, as a fraction of the step [-]; 1 by
    /// default, clamped to [10⁻¹², 1].
    double first_fraction{1.0};
    /// Factor that enlarges the next sub-step after an easy one [-]; 2 by default, clamped to
    /// [1, 16], NaN counting as 1.
    double grow_factor{2.0};
    /// A sub-step that converges in at most easy_iter iterations is easy [-]; 8 by default,
    /// raised to at least 0.
    int easy_iter{8};
    /// A sub-step that converges in at least hard_iter iterations is hard [-]; 18 by default,
    /// raised to at least easy_iter + 1.
    int hard_iter{18};
    /// Factor that shrinks the next sub-step after a hard one [-]; 0.5 by default, clamped to
    /// [10⁻³, 1].
    double cut_factor{0.5};
    /// Accepted sub-steps allowed in one sub-stepped solve of a later step [-]; 30 by default,
    /// raised to at least 1. The adaptive first ramp allows max(max_steps, N·(b + 1)) for the
    /// N increments and b bisections of ContinuumLocalOptions::first.
    int max_steps{30};
    /// Halvings of the first sub-step allowed in one sub-stepped solve of a later step [-]; 10
    /// by default, raised to at least 1.
    int max_cuts{10};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const SubstepOptions&) const = default;
};

/// Tail rescue of a sub-stepped ramp that stops short, at its smallest sub-step or at its
/// sub-step cap.
///
/// Rescue k = 1, …, max_tries restarts the ramp from where it stopped toward the same target
/// with the first sub-step first_fraction of the remaining span, max_steps + k·extra_steps
/// accepted sub-steps and max_cuts + k·extra_cuts halvings. A ramp is rescued only when it
/// covered at least min_progress of its span. The fields follow that order of use.
struct RescueOptions {
    /// Rescues allowed per ramp [-]; 0, the default, turns them off. Raised to at least 0.
    int max_tries{0};
    /// Share of its span that a ramp must have covered to be rescued [-]; 0.75 by default,
    /// clamped to [0, 1].
    double min_progress{0.75};
    /// Extra accepted sub-steps per rescue [-]; 12 by default, raised to at least 0.
    int extra_steps{12};
    /// Extra halvings per rescue [-]; 4 by default, raised to at least 0.
    int extra_cuts{4};
    /// First sub-step of a rescue as a fraction of the remaining span [-]; 0.5 by default,
    /// clamped to [10⁻¹², 1].
    double first_fraction{0.5};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const RescueOptions&) const = default;
};

/// How ContinuumLocal forms, checks and corrects its section tangent D.
///
/// mode selects the route (ContinuumLocal::tangent). In
/// TangentMode::checked the condensed D is kept when its gaps to the finite-difference D, scaled
/// as norm says, are at most rtol (relative, Frobenius) and col_rtol (largest column). Every D is
/// then symmetrized and corrected as correction says, with the floor `floor`. The fields follow
/// that order of use.
struct LocalTangent {
    /// Route that forms D; TangentMode::condensed (finite differences when the condensation
    /// fails) by default.
    TangentMode mode{TangentMode::condensed};
    /// Largest relative gap between the condensed and the finite-difference D in checked mode
    /// [-]; 0.1 by default, raised to at least 0.
    double rtol{1.0e-1};
    /// Largest column gap between the condensed and the finite-difference D in checked mode
    /// [-]; 0.5 by default, raised to at least 0.
    double col_rtol{5.0e-1};
    /// Scaling of the gaps of checked mode; Norm::state_weighted by default.
    Norm norm{Norm::state_weighted};
    /// Correction of the symmetrized D; Correction::diagonal_floor by default.
    /// Correction::diagonal_floor raises every diagonal entry below the floor to the floor,
    /// Correction::spd_projection every eigenvalue below it; any other value leaves D as it is.
    Correction correction{Correction::diagonal_floor};
    /// Floor of the correction, in the units of the diagonal entries of D it bounds; 1 by
    /// default. One number for entries of different dimensions.
    double floor{1.0};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const LocalTangent&) const = default;
};

/// Ties of the interior bar nodes to their host cells.
///
/// Each tie component carries the force law.evaluate(g, penalty) of its gap g. Both drivers and D
/// read the current stiffness and law, so a change between two steps acts from the next solve.
/// The fields follow the order of the arguments of rc::BondSlip::evaluate.
struct BondOptions {
    /// Tie stiffness α [F/L]; 10⁶ by default. It should be large compared with the stiffness of
    /// the bars and cells it ties (E_s·A/ℓ of a bar element, E_c·h of a host cell of size h).
    double penalty{1.0e6};
    /// Force law of the ties; the linear penalty α g by default. The slip scale is floored at
    /// 10⁻¹² in magnitude, the residual ratio clamped to [0, 1] and the adaptive slip factor
    /// raised to at least 1.
    rc::BondSlip law{};

    /// Equality of the stiffness and of every field of the law.
    [[nodiscard]] bool operator==(const BondOptions& other) const noexcept
    {
        const auto fields = [](const BondOptions& o) {
            return std::tie(o.penalty, o.law.saturating, o.law.slip_scale, o.law.residual_ratio,
                            o.law.adaptive, o.law.max_slip_factor, o.law.min_residual_ratio);
        };
        return fields(*this) == fields(other);
    }
};

/// Options of ContinuumLocal, given to its constructor and read through options().
///
/// The fields follow the order of use: the constraints and ties of the model built by the first
/// solve_step, the local solve (tolerances, driver, first ramp, later steps, rescue, trace), the
/// section response (tangent and forces), and the output (crack threshold and VTK). For
/// example
///     ContinuumLocalOptions{.newton = {.max_iter = 20, .atol = 1e-12, .rtol = 1e-12},
///                           .first = {.count = 1, .max_bisections = 0},
///                           .tangent = {.correction = Correction::none, .floor = 0.0}}.
struct ContinuumLocalOptions {
    /// Dirichlet constraint of the interior; Interior::faces by default. Read when the model is
    /// built: Interior::layers needs drive_profile before the first solve_step.
    Interior interior{Interior::faces};
    /// Transverse restraint of the concrete nodes of the end faces; FaceRestraint::rigid by
    /// default. Read when the model is built.
    FaceRestraint restraint{FaceRestraint::rigid};
    /// Ties of the bars; a linear penalty of 10⁶ by default.
    BondOptions bond{};
    /// Iteration cap and tolerances of every local solve; 50, 10⁻⁶ and 10⁻² by default.
    NewtonLimits newton{};
    /// Driver of every local solve; LocalEngine::snes by default.
    LocalEngine engine{LocalEngine::snes};
    /// First ramp, from zero to the first imposed values: count increments of 1/count; with
    /// max_bisections > 0, or with Substep::always, an adaptive ramp that may halve its first
    /// sub-step max_bisections times, and otherwise count fixed increments that stop at the
    /// first failure. 15 increments and 6 bisections by default.
    solve::Steps first{.count = 15, .max_bisections = 6};
    /// Sub-stepped solves of the later steps; SubstepOptions{} by default.
    SubstepOptions substep{};
    /// Tail rescue of the sub-stepped ramps; off by default.
    RescueOptions rescue{};
    /// solve::Trace::on logs one line per full-step solve (residual norm, iterations, SNES
    /// reason) at util::Level::info under the source "fe2::ContinuumLocal"; it changes no
    /// result. solve::Trace::off by default.
    solve::Trace trace{solve::Trace::off};
    /// Route, check and correction of the section tangent D; LocalTangent{} by default.
    LocalTangent tangent{};
    /// Forces of response(): Homogenization::reaction (the face_b reactions, consistent with D)
    /// by default, or Homogenization::volume_average (average_resultants, flagged not
    /// consistent); D is always the reaction one.
    Homogenization forces{Homogenization::reaction};
    /// Smallest crack opening that the crack summaries count and the VTK crack files show, in
    /// the strain units of the material [-]; 0.5·10⁻³ by default, about 0.5 mm per meter of
    /// band. The records of cracks() are not filtered.
    double min_opening{0.5e-3};
    /// VTK output; VtkOptions{} by default.
    VtkOptions vtk{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const ContinuumLocalOptions&) const = default;
};

} // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Options with every out-of-range value brought into range, as ContinuumLocal applies them.
///
/// - substep: first_fraction clamped to [10⁻¹², 1]; grow_factor clamped to [1, 16] with NaN
///   taken as 1; easy_iter raised to at least 0 and hard_iter to at least easy_iter + 1;
///   cut_factor clamped to [10⁻³, 1]; max_steps and max_cuts raised to at least 1;
/// - rescue: max_tries, extra_steps and extra_cuts raised to at least 0; min_progress clamped
///   to [0, 1]; first_fraction clamped to [10⁻¹², 1];
/// - tangent: rtol and col_rtol raised to at least 0;
/// - bond.law: |slip_scale| floored at 10⁻¹², residual_ratio clamped to [0, 1],
///   max_slip_factor raised to at least 1.
/// The other fields are kept. Nothing is checked or rejected.
///
/// \param options  options as given
/// \return the options that the local model runs with
[[nodiscard]] inline ContinuumLocalOptions normalize(ContinuumLocalOptions options)
{
    auto& substep = options.substep;
    substep.first_fraction = std::clamp(substep.first_fraction, 1.0e-12, 1.0);
    if (!(substep.grow_factor >= 1.0)) {
        substep.grow_factor = 1.0;
    }
    substep.grow_factor = std::min(substep.grow_factor, 16.0);
    substep.easy_iter = std::max(0, substep.easy_iter);
    substep.hard_iter = std::max(substep.easy_iter + 1, substep.hard_iter);
    substep.cut_factor = std::clamp(substep.cut_factor, 1.0e-3, 1.0);
    substep.max_steps = std::max(1, substep.max_steps);
    substep.max_cuts = std::max(1, substep.max_cuts);

    auto& rescue = options.rescue;
    rescue.max_tries = std::max(0, rescue.max_tries);
    rescue.min_progress = std::clamp(rescue.min_progress, 0.0, 1.0);
    rescue.extra_steps = std::max(0, rescue.extra_steps);
    rescue.extra_cuts = std::max(0, rescue.extra_cuts);
    rescue.first_fraction = std::clamp(rescue.first_fraction, 1.0e-12, 1.0);

    options.tangent.rtol = std::max(0.0, options.tangent.rtol);
    options.tangent.col_rtol = std::max(0.0, options.tangent.col_rtol);

    auto& law = options.bond.law;
    law.slip_scale = std::max(std::abs(law.slip_scale), 1.0e-12);
    law.residual_ratio = std::clamp(law.residual_ratio, 0.0, 1.0);
    law.max_slip_factor = std::max(1.0, law.max_slip_factor);

    return options;
}

} // namespace fall_n::fe2::detail
