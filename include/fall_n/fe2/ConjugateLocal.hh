// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::fe2::ConjugateLocal, a local model that wraps another fe2::LocalModel and chooses how
/// the macro section state reaches it: the macro face kinematics as they are (kinematic), a
/// curvature inferred from the macro bending moment through a bounded secant (dual), or the
/// macro rotations with the translations of face B moved until the axial force and the shear
/// forces of the block equal the macro ones (mixed), with the resultants and the tangent read
/// at face B or reduced to mid-span. Also the face remap, the face offset, the secant bounds,
/// the mid-span reduction and the sectional-work bookkeeping that it uses
/// [FeyelChaboche2000_FE2] [Timoshenko1921].

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/LocalModel.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::fe2 {

/// Operator that transfers the macro section state to the local model wrapped by ConjugateLocal.
enum class Downscaling {
    /// The wrapped model receives the macro face kinematics unchanged; the wrapper only
    /// records them.
    kinematic,
    /// The macro bending moment M_y is controlled: the wrapper infers a curvature from it
    /// (DualForm) and moves face B to that curvature before the solve (remap_faces).
    dual,
    /// The macro axial force N and shear forces V_y and V_z are controlled, and the rotations
    /// of the faces stay the macro ones: the wrapper moves the three translations of face B
    /// (offset_faces) and repeats the solve until the face-B forces of the wrapped model equal
    /// the macro ones (MixedOptions).
    mixed
};

/// Label table of Downscaling, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<util::Label<Downscaling>, 3> labels(Downscaling) noexcept
{
    using enum Downscaling;
    return {{{kinematic, "kinematic"}, {dual, "dual"}, {mixed, "mixed"}}};
}
static_assert(util::is_complete(labels(Downscaling{})));

/// Label of a Downscaling value from labels(Downscaling).
///
/// \param op  operator
/// \return "kinematic", "dual" or "mixed"; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(Downscaling op) noexcept
{
    return util::to_string(op);
}

/// Section at which ConjugateLocal hands the resultants and the tangent up to the macro scale.
///
/// A boundary-reaction local model returns the resultants s_B of face B, with moments about the
/// centroid of that face, and the tangent D_B with respect to the face-B DOFs per unit length
/// e_B = (q_B − q_A) / L. A two-node macro element with one section point reads both at mid-span,
/// in terms of the mid-span generalized strain e. midspan_transport, reduce_resultants and
/// reduce_tangent relate the two descriptions.
enum class Station {
    /// s_B and D_B as the wrapped model returns them (Downscaling::kinematic then leaves the
    /// response untouched).
    face_b,
    /// s = Jᵀ s_B and D = Jᵀ D_B J at the mid-span section of the two-node span.
    midspan
};

/// Label table of Station, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<util::Label<Station>, 2> labels(Station) noexcept
{
    using enum Station;
    return {{{face_b, "face_b"}, {midspan, "midspan"}}};
}
static_assert(util::is_complete(labels(Station{})));

/// Label of a Station value from labels(Station).
///
/// \param station  station
/// \return "face_b" or "midspan"; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(Station station) noexcept
{
    return util::to_string(station);
}

/// Map from the macro moment M to the curvature κ imposed on the wrapped model in
/// Downscaling::dual.
enum class DualForm {
    /// κ = M / D̂, with D̂ = |M_loc / κ| of the last accepted solve bounded by bounded_secant;
    /// the total-secant map that XfemPatch applies. One substitution per solve: no residual is
    /// driven to zero. The map loses the sign of the stiffness: after a plastic excursion the
    /// section carries a residual curvature at zero moment, moment and curvature have opposite
    /// signs over part of the unloading, and κ = M / D̂ drives the curvature to zero with the
    /// moment.
    total_secant,
    /// κ = κ_c + (M − M_c) / D_Δ from the last accepted curvature κ_c and local moment M_c,
    /// with D_Δ the incremental secant (M_c − M_cc) / (κ_c − κ_cc) of the last accepted
    /// increment bounded by bounded_increment (the floor when it is not positive). Because M_c
    /// is the local moment of the accepted solve, the moment defect left by one step enters the
    /// next increment. Once two solves have been accepted, a demanded moment increment M − M_c
    /// that opposes the last accepted curvature increment κ_c − κ_cc (a reversal) raises the
    /// predictor stiffness to at least EI_e, which undershoots the curvature instead of
    /// overshooting it. With ConjugateOptions::max_solves > 1 the solve is repeated with secant
    /// corrections of the curvature (ConjugateLocal::solve_step).
    incremental
};

/// Label table of DualForm, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<util::Label<DualForm>, 2> labels(DualForm) noexcept
{
    using enum DualForm;
    return {{{total_secant, "total_secant"}, {incremental, "incremental"}}};
}
static_assert(util::is_complete(labels(DualForm{})));

/// Label of a DualForm value from labels(DualForm).
///
/// \param form  dual form
/// \return "total_secant" or "incremental"; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(DualForm form) noexcept
{
    return util::to_string(form);
}

/// Strain at which the affine law handed up in Downscaling::dual is anchored.
///
/// The two-way loop injects the affine law s(e) = s_ref + D (e − e_ref) and sets e_ref to the
/// macro strain after the local model answers. In Downscaling::kinematic the local model was
/// solved at that strain; in Downscaling::dual it was solved at the dual curvature.
enum class DualAnchor {
    /// The local resultants go up as they are. The loop references them to the macro strain,
    /// so the injected law takes the local moment at the macro curvature although the local
    /// model was solved at the dual curvature: the injected moment equals the macro moment at
    /// the macro curvature, the force gate of the loop closes by construction, and the
    /// curvature gap between the scales is never fed back.
    macro_strain,
    /// The resultants are shifted with the local tangent from the faces applied to the local
    /// model to the macro faces, s_ref = s_loc + D (e_macro − e_applied), with both strains in
    /// the variables of the station tangent D; the mid-span strains differ in κ_y only. The
    /// loop then injects s(e) = s_loc + D (e − e_applied), the linearization of the local
    /// response about the state it was solved at, with no change to the loop. The fixed point
    /// of the two-way iteration becomes M_macro = M_loc with equal curvatures, the fixed point
    /// of the kinematic operator, and the force gate measures D (e_macro − e_applied) +
    /// (s_loc − s_macro). The dual map always controls the unshifted local moment.
    /// ConjugateLocal::response states the shift at each station.
    applied_strain
};

/// Label table of DualAnchor, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<util::Label<DualAnchor>, 2> labels(DualAnchor) noexcept
{
    using enum DualAnchor;
    return {{{macro_strain, "macro"}, {applied_strain, "applied"}}};
}
static_assert(util::is_complete(labels(DualAnchor{})));

/// Label of a DualAnchor value from labels(DualAnchor).
///
/// \param anchor  anchor
/// \return "macro" or "applied"; "unknown" for a value outside the enumeration
[[nodiscard]] constexpr std::string_view to_string(DualAnchor anchor) noexcept
{
    return util::to_string(anchor);
}

/// Controls of Downscaling::mixed, the force-controlled translations of face B.
///
/// Each of the translations u_x, u_y and u_z of face B is corrected by a secant on its own
/// force (N, V_y and V_z of the face-B resultants of the wrapped model). The fields follow the
/// order of use: the reference stiffnesses, the cap of solves, the test, the bounds of the
/// secants and the bounds of the moves.
struct MixedOptions {
    /// Elastic axial stiffness EA of the section [F]. EA / L, with L the span between the
    /// faces, is the secant of u_x until one is measured and the reference of its bounds. Must
    /// be positive and finite in Downscaling::mixed (checked by the constructor).
    double axial_stiffness{0.0};
    /// Elastic shear stiffness GA_s of the section [F], used for u_y and u_z as
    /// axial_stiffness is for u_x and checked like it.
    double shear_stiffness{0.0};
    /// Local solves allowed per solve_step(), the first one included [-]; 13 by default. With
    /// 1 the translations are never corrected. Must be at least 1 in Downscaling::mixed
    /// (checked by the constructor).
    int max_solves{13};
    /// The corrections stop when each of N, V_y and V_z of the wrapped model is within
    /// force_rtol · max(|f|, scale_floor · F) of its macro value f, with F the largest |N|,
    /// |V_y| or |V_z| handed down so far [-]; 10⁻² by default.
    double force_rtol{1.0e-2};
    /// Smallest scale of a controlled force, as a fraction of F [-], at least 0 and finite in
    /// Downscaling::mixed (checked by the constructor). With 1, the default, F is the scale of
    /// the three forces, and a shear force small next to the axial force is left with a defect
    /// that is large for it. A smaller fraction gives each force the tolerance of its own value,
    /// and the fraction bounds it from below where the force passes through zero. With 0 a macro
    /// force equal to zero is never reached.
    double scale_floor{1.0};
    /// A measured secant is admitted when its magnitude is above secant_floor times its
    /// reference stiffness [-]; 2·10⁻³ by default.
    double secant_floor{2.0e-3};
    /// A measured secant is admitted when its magnitude is below secant_ceiling times its
    /// reference stiffness [-]; 20 by default.
    double secant_ceiling{20.0};
    /// Largest move of a translation in one correction while its secant has not been
    /// measured, as a fraction of the span L [-]; 1.6·10⁻⁴ by default.
    double max_first_move{1.6e-4};
    /// Largest move of a translation in one correction once its secant has been measured, as
    /// a fraction of the span L [-]; 1.6·10⁻³ by default.
    double max_move{1.6e-3};
};

/// Options of ConjugateLocal: transfer operator, resultants handed up, anchor, station, dual form,
/// secant bounds and the controls of the mixed operator.
struct ConjugateOptions {
    /// Transfer operator; Downscaling::kinematic passes the macro kinematics through.
    Downscaling downscaling{Downscaling::kinematic};
    /// Resultants that the macro section takes from the response. Upscaling::section, the default,
    /// leaves the choice of the wrapped model, which is the six resultants for the models of the
    /// library. Upscaling::moments hands up the moments and leaves the forces to the law of the
    /// macro section. It needs Downscaling::mixed (checked by the constructor): with the other
    /// operators the forces of the two scales differ at the solution, and the moment handed up
    /// would depend on the tangent.
    Upscaling upscaling{Upscaling::section};

    /// Downscaling::dual: strain at which the law handed up is anchored.
    DualAnchor anchor{DualAnchor::macro_strain};

    /// Section at which the resultants and the tangent are handed up to the macro scale.
    Station station{Station::face_b};

    /// Downscaling::dual: map from the macro moment to the imposed curvature.
    DualForm form{DualForm::total_secant};
    /// DualForm::incremental: local solves allowed per solve_step() [-]. With 1 the map is one
    /// substitution per solve and the moment defect of a step is corrected by the next one.
    /// With more, the wrapper restores the wrapped model to the start of the step and corrects
    /// the curvature until the defect is within moment_rtol or the solves run out. Must be at
    /// least 1 in every mode (checked by the constructor).
    int max_solves{1};
    /// DualForm::incremental: the inner corrections stop when
    /// |M_loc − M_macro| ≤ moment_rtol · max |M_macro|, the largest |M_macro| handed down so
    /// far [-].
    double moment_rtol{1.0e-3};

    /// Elastic flexural stiffness EI_e about the local y axis [F·L²]: initial value of both
    /// secants, fallback when the curvature or its increment vanishes, least predictor
    /// stiffness at a reversal, and reference of the two bounds. Must be positive and finite in
    /// Downscaling::dual (checked by the constructor).
    double bending_stiffness{0.0};
    /// Lower bound of the admitted secants as a fraction of EI_e [-]; the bound is
    /// max(10⁻¹⁰, secant_floor · EI_e) [F·L²].
    double secant_floor{0.02};
    /// Upper bound of the admitted secants as a fraction of EI_e [-]; the bound is
    /// max(lower bound, secant_ceiling · EI_e) [F·L²].
    double secant_ceiling{25.0};

    /// Section width [L] passed to the resultants() of the wrapped model when the wrapper asks
    /// for the local resultants itself: at a commit not preceded by a response() call, in the
    /// inner corrections of DualForm::incremental with max_solves > 1, and after every solve of
    /// Downscaling::mixed. Width and height must be positive and finite for those reads: the
    /// constructor checks them when the inner corrections are on and in Downscaling::mixed,
    /// and commit() before it reads the moment.
    double width{0.0};
    /// Section height [L], used and checked like width.
    double height{0.0};

    /// Downscaling::mixed: reference stiffnesses, cap of solves, test and bounds of the
    /// corrections of the translations of face B.
    MixedOptions mixed{};
};

// =============================================================================
//  Face algebra
// =============================================================================

/// Generalized DOFs q of a rigid section face in the beam local frame.
///
/// The order follows the conjugate resultants [N, M_y, M_z, V_y, V_z, M_x]:
///     q = [u_x, θ_y, θ_z, u_y, u_z, θ_x].
///
/// \param kin  face kinematics (u_local [L], theta_local [rad])
/// \return q, translations [L] and rotations [rad]
[[nodiscard]] inline Eigen::Vector<double, 6> face_dofs(const SectionKinematics& kin)
{
    Eigen::Vector<double, 6> q;
    q << kin.u_local[0], kin.theta_local[1], kin.theta_local[2], kin.u_local[1], kin.u_local[2],
        kin.theta_local[0];
    return q;
}

/// Faces produced by remap_faces and the chord curvatures before and after the remap.
struct FaceRemap {
    /// Face A after the remap: section plane as received, sampled κ_y and γ_z shifted.
    SectionKinematics face_a{};
    /// Face B after the remap: θ_y and u_z moved, sampled κ_y and γ_z shifted.
    SectionKinematics face_b{};
    /// Chord length L = |c_B − c_A| between the face centroids [L], as computed; when it is
    /// not positive or not finite nothing else is set.
    double length{0.0};
    double kinematic_curvature{0.0}; ///< chord curvature (θ_y,B − θ_y,A) / L received [1/L]
    double applied_curvature{0.0};   ///< chord curvature of the faces handed out [1/L]
    double rotation_shift{0.0};      ///< d added to θ_y of face B [rad]; 0 without a remap
    bool remapped{false};            ///< face B was moved (a nonzero finite shift)
};

/// Moves face B so that the chord curvature about local y equals `target_curvature`.
///
/// With L = |c_B − c_A|, κ_kin = (θ_y,B − θ_y,A) / L and d = L (κ_target − κ_kin):
///
///     θ_y,B ← θ_y,B + d,      u_z,B ← u_z,B − L d / 2.
///
/// Face A keeps its section plane. The translation correction keeps the mid-span shear
/// distortion γ_z = du_z/ds + θ_y of the two-node Timoshenko interpolation [Timoshenko1921], so
/// the remap changes the bending demand only. The sampled generalized strains carried by the
/// faces are shifted consistently (κ_y by κ_target − κ_kin on both faces, γ_z by −d/2 on face A
/// and +d/2 on face B), so models that read them see the same remap as models that read the
/// section planes. A length that is not positive or not finite, a target that is not finite, or
/// a shift d that is zero or not finite returns both faces bit for bit with remapped = false.
///
/// \param kin_A             macro face A
/// \param kin_B             macro face B
/// \param target_curvature  κ_target, chord curvature about local y after the remap [1/L]
/// \return the faces and the curvatures before and after the remap
[[nodiscard]] inline FaceRemap
remap_faces(const SectionKinematics& kin_A, const SectionKinematics& kin_B, double target_curvature)
{
    FaceRemap out;
    out.face_a = kin_A;
    out.face_b = kin_B;

    const double length = (kin_B.centroid - kin_A.centroid).norm();
    out.length = length;
    if (!(length > 0.0) || !std::isfinite(length)) {
        return out;
    }

    const double k_kin = (kin_B.theta_local[1] - kin_A.theta_local[1]) / length;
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

    out.face_b.theta_local[1] += d;
    out.face_b.u_local[2] -= 0.5 * length * d;

    out.face_a.kappa_y += curvature_shift;
    out.face_b.kappa_y += curvature_shift;
    out.face_a.gamma_z -= 0.5 * d;
    out.face_b.gamma_z += 0.5 * d;

    out.applied_curvature = (out.face_b.theta_local[1] - out.face_a.theta_local[1]) / length;
    out.rotation_shift = d;
    out.remapped = true;
    return out;
}

/// Faces produced by offset_faces.
struct FaceOffset {
    /// Face A after the offset: section plane as received, sampled ε₀, γ_y and γ_z shifted.
    SectionKinematics face_a{};
    /// Face B after the offset: translated, sampled ε₀, γ_y and γ_z shifted.
    SectionKinematics face_b{};
    /// Chord length L = |c_B − c_A| between the face centroids [L], as computed; when it is
    /// not positive or not finite the faces are those received.
    double length{0.0};
};

/// Translates face B by `offset`, with its rotations and the section plane of face A unchanged.
///
/// With L = |c_B − c_A| the translation of face B changes the chord strains of the span by
/// offset / L, so the sampled generalized strains carried by both faces are shifted by it (ε₀
/// by o_x / L, γ_y by o_y / L and γ_z by o_z / L), and models that read them see the same
/// offset as models that read the section planes. A length that is not positive or not finite,
/// or an offset that is not finite, returns both faces bit for bit.
///
/// \param kin_A   macro face A
/// \param kin_B   macro face B
/// \param offset  translation [o_x, o_y, o_z] added to face B, local components [L]
/// \return the faces and the chord length
[[nodiscard]] inline FaceOffset offset_faces(const SectionKinematics& kin_A,
                                             const SectionKinematics& kin_B,
                                             const Eigen::Vector3d& offset)
{
    FaceOffset out;
    out.face_a = kin_A;
    out.face_b = kin_B;

    const double length = (kin_B.centroid - kin_A.centroid).norm();
    out.length = length;
    if (!(length > 0.0) || !std::isfinite(length) || !offset.allFinite()) {
        return out;
    }

    out.face_b.u_local += offset;
    for (SectionKinematics* face : {&out.face_a, &out.face_b}) {
        face->eps_0 += offset[0] / length;
        face->gamma_y += offset[1] / length;
        face->gamma_z += offset[2] / length;
    }
    return out;
}

/// Total secant flexural stiffness admitted by the dual map: D̂ = clamp(|M / κ|, D_min, D_max).
///
/// D_min = max(10⁻¹⁰, secant_floor · EI_e) and D_max = max(D_min, secant_ceiling · EI_e). EI_e
/// replaces |M / κ| when |κ| ≤ 10⁻¹⁴, M is not finite or the quotient is not finite. Both
/// absolute thresholds are numbers in the caller's units.
///
/// \param curvature  κ [1/L]
/// \param moment     M [F·L]
/// \param options    EI_e (bending_stiffness), secant_floor and secant_ceiling
/// \return D̂ [F·L²]
[[nodiscard]] inline double
bounded_secant(double curvature, double moment, const ConjugateOptions& options) noexcept
{
    constexpr double eps = 1.0e-14;
    const double elastic = options.bending_stiffness;
    double candidate = elastic;
    if (std::abs(curvature) > eps && std::isfinite(moment)) {
        candidate = std::abs(moment / curvature);
    }
    if (!std::isfinite(candidate)) {
        candidate = elastic;
    }
    const double floor = std::max(1.0e-10, options.secant_floor * elastic);
    const double ceiling = std::max(floor, options.secant_ceiling * elastic);
    return std::clamp(candidate, floor, ceiling);
}

/// Incremental flexural stiffness admitted by the incremental dual map:
/// D_Δ = clamp(ΔM / Δκ, D_min, D_max).
///
/// The bounds are those of bounded_secant. A signed quotient ΔM / Δκ ≤ 0 (softening, or a
/// reversal inside the increment) gives D_min. When |Δκ| ≤ 10⁻¹⁴, Δκ or ΔM is not finite, or the
/// quotient is not finite, the result is `previous` clamped to the bounds, or EI_e clamped when
/// `previous` is not positive and finite.
///
/// \param curvature_increment  Δκ [1/L]
/// \param moment_increment     ΔM [F·L]
/// \param previous             incremental stiffness in force [F·L²]; 0 if there is none
/// \param options              EI_e (bending_stiffness), secant_floor and secant_ceiling
/// \return D_Δ [F·L²]
[[nodiscard]] inline double bounded_increment(double curvature_increment,
                                              double moment_increment,
                                              double previous,
                                              const ConjugateOptions& options) noexcept
{
    constexpr double eps = 1.0e-14;
    const double elastic = options.bending_stiffness;
    const double floor = std::max(1.0e-10, options.secant_floor * elastic);
    const double ceiling = std::max(floor, options.secant_ceiling * elastic);
    const double fallback = std::clamp(
        (previous > 0.0 && std::isfinite(previous)) ? previous : elastic, floor, ceiling);
    if (!(std::abs(curvature_increment) > eps) || !std::isfinite(curvature_increment) ||
        !std::isfinite(moment_increment)) {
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

/// Change of basis e_B = J e between the mid-span strain and the face-B DOFs per unit length.
///
/// e = [ε, κ_y, κ_z, γ_y, γ_z, φ'] is the mid-span generalized strain of a two-node span of
/// length L (γ_y = du_y/ds − θ_z, γ_z = du_z/ds + θ_y) [Timoshenko1921], and
/// e_B = (q_B − q_A) / L the relative face DOFs of face_dofs per unit length. J is the identity
/// except for (zero-based indices)
///
///     u_y,B / L = γ_y + κ_z L / 2   (J₃₂ = L/2),     u_z,B / L = γ_z − κ_y L / 2   (J₄₁ = −L/2).
///
/// The relation holds for increments with face A fixed, which is how a boundary-reaction model
/// measures D_B, and for totals when face A does not rotate. Virtual work then gives
/// s = Jᵀ s_B and D = Jᵀ D_B J (reduce_resultants, reduce_tangent).
///
/// \param length  span length L [L]
/// \return J, entries [-] and [L]
[[nodiscard]] inline Eigen::Matrix<double, 6, 6> midspan_transport(double length)
{
    Eigen::Matrix<double, 6, 6> J = Eigen::Matrix<double, 6, 6>::Identity();
    J(3, 2) = +0.5 * length; // u_y,B / L = γ_y + κ_z L / 2
    J(4, 1) = -0.5 * length; // u_z,B / L = γ_z − κ_y L / 2
    return J;
}

/// Face-B resultants reduced to the mid-span section: s = Jᵀ s_B.
///
/// Only the bending moments change, by the moments of the face-B shear forces about the
/// mid-span centroid: M_y = M_y,B − V_z L / 2 and M_z = M_z,B + V_y L / 2.
///
/// \param face_b_resultants  s_B = [N, M_y, M_z, V_y, V_z, M_x], moments about the centroid of
///                           face B ([F], [F·L])
/// \param length             span length L [L]
/// \return s at mid-span ([F], [F·L])
[[nodiscard]] inline Eigen::Vector<double, 6>
reduce_resultants(const Eigen::Vector<double, 6>& face_b_resultants, double length)
{
    Eigen::Vector<double, 6> s = face_b_resultants;
    s[1] -= 0.5 * length * face_b_resultants[4]; // M_y = M_y,B - V_z L / 2
    s[2] += 0.5 * length * face_b_resultants[3]; // M_z = M_z,B + V_y L / 2
    return s;
}

/// Tangent with respect to e_B reduced to the mid-span strain: D = Jᵀ D_B J.
///
/// \param face_b_tangent  D_B = ∂s_B/∂e_B ([F], [F·L], [F·L²])
/// \param length          span length L [L]
/// \return D = ∂s/∂e at mid-span, in the same units
[[nodiscard]] inline Eigen::Matrix<double, 6, 6>
reduce_tangent(const Eigen::Matrix<double, 6, 6>& face_b_tangent, double length)
{
    const Eigen::Matrix<double, 6, 6> J = midspan_transport(length);
    return J.transpose() * face_b_tangent * J;
}

// =============================================================================
//  Sectional work
// =============================================================================

/// What went through ConjugateLocal at its last solve: faces, macro state and local resultants.
///
/// Part of the checkpoint, so after a rollback it describes the last accepted solve again.
/// Resultant vectors are ordered [N, M_y, M_z, V_y, V_z, M_x] ([F], [F·L]); strains
/// [ε, κ_y, κ_z, γ_y, γ_z, φ'] ([-], [1/L]); face DOFs as in face_dofs ([L], [rad]).
struct WorkSample {
    long long solve_serial{0};       ///< solves seen, rolled back with the rest of the checkpoint
    bool has_faces{false};           ///< faces and curvatures of this solve are recorded
    bool has_macro_state{false};     ///< a macro section state was handed down before the solve
    bool has_local_forces{false};    ///< a response() after this solve recorded the resultants
    double length{0.0};              ///< chord length L of the faces [L]
    double kinematic_curvature{0.0}; ///< chord curvature of the macro faces [1/L]
    double applied_curvature{0.0};   ///< chord curvature imposed on the wrapped model [1/L]
    /// Stiffness the dual map used for this solve (D̂, or D_Δ in DualForm::incremental)
    /// [F·L²]; 0 in Downscaling::kinematic.
    double secant_stiffness{0.0};
    /// Macro generalized strain e handed down before the solve.
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    /// Macro resultants s handed down before the solve; entry 1 is the controlled M_y.
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    /// DOFs q_A of face A imposed on the wrapped model.
    Eigen::Vector<double, 6> face_a_dofs{Eigen::Vector<double, 6>::Zero()};
    /// DOFs q_B of face B imposed on the wrapped model.
    Eigen::Vector<double, 6> face_b_dofs{Eigen::Vector<double, 6>::Zero()};
    /// Face-B resultants s_B of the last response(), as the wrapped model returned them, with
    /// moments about the centroid of face B.
    Eigen::Vector<double, 6> local_forces{Eigen::Vector<double, 6>::Zero()};
    /// The same resultants at the station: local_forces with Station::face_b, Jᵀ s_B with
    /// Station::midspan. Entry 1 is the local moment that the dual map controls.
    Eigen::Vector<double, 6> station_forces{Eigen::Vector<double, 6>::Zero()};
    /// What the wrapper handed up: station_forces plus, with DualAnchor::applied_strain, the
    /// anchor shift of ConjugateLocal::response.
    Eigen::Vector<double, 6> returned_forces{Eigen::Vector<double, 6>::Zero()};
    /// Local solves spent by the last solve_step(); more than one only in the inner
    /// corrections of DualForm::incremental and of Downscaling::mixed.
    int num_solves{0};
    /// Moment defect M_loc − M_macro seen by the last correction test [F·L]; 0 if none ran.
    double moment_defect{0.0};
    /// Defect [N, V_y, V_z] of the local forces against the macro ones at the last test of
    /// Downscaling::mixed [F]; 0 if none ran. It belongs to the state that the solve_step()
    /// left, also when a correction was undone.
    Eigen::Vector3d force_defect{Eigen::Vector3d::Zero()};
    /// Corrections of Downscaling::mixed undone by the last solve_step() because their solve
    /// did not converge [-]: 0 or 1, since an undone correction ends the corrections of the
    /// step.
    int num_undone{0};

    /// Lists the fields to be written as bytes (mat::Archivable).
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(solve_serial, has_faces, has_macro_state, has_local_forces, length,
              kinematic_curvature, applied_curvature, secant_stiffness, macro_strain, macro_forces,
              face_a_dofs, face_b_dofs, local_forces, station_forces, returned_forces, num_solves,
              moment_defect, force_defect, num_undone);
    }
};

/// State a work recorder keeps per coupling site between two accepted steps.
struct WorkState {
    /// Macro generalized strain e at the site, read by the recorder once the step is accepted.
    Eigen::Vector<double, 6> macro_strain{Eigen::Vector<double, 6>::Zero()};
    /// Macro resultants s at the site, read with macro_strain.
    Eigen::Vector<double, 6> macro_forces{Eigen::Vector<double, 6>::Zero()};
    /// The wrapper's WorkSample at that step.
    WorkSample local{};
};

/// Work increments between two accepted states (work_increment).
struct WorkIncrement {
    /// ΔW_sec = ½(s_n + s_n+1) · (e_n+1 − e_n), work per unit length [F].
    double sectional{0.0};
    double sectional_span{0.0}; ///< L ΔW_sec, with L of the later state [F·L]
    /// ½(s_B,n + s_B,n+1) · (q_B,n+1 − q_B,n), boundary work of face B [F·L]; 0 unless both
    /// states recorded faces and local forces.
    double local_face_b{0.0};
    /// ‖q_A,n+1 − q_A,n‖ (translations [L] and rotations [rad] summed as numbers); nonzero means
    /// that the face-A term s_A · Δq_A is missing from local_face_b.
    double face_a_motion{0.0};
    bool local_fresh{false}; ///< the wrapped model was solved between the two states
};

/// Trapezoidal work increments between two accepted states.
///
/// sectional_span and local_face_b are the two sides of the scale-transition identity
/// L s · Δe = s_B · Δq_B, the section form of the macro-homogeneity condition
/// [Hill1963_ElasticPropertiesReinforcedSolids]: with face A at rest and local resultants in
/// equilibrium with the section ones they coincide. With rigid faces the boundary work of the
/// local model is s_B · Δq_B + s_A · Δq_A; only the face-B term is measured.
///
/// \param previous  earlier accepted state n
/// \param current   later accepted state n+1
/// \return the increments
[[nodiscard]] inline WorkIncrement work_increment(const WorkState& previous,
                                                  const WorkState& current)
{
    WorkIncrement out;
    out.sectional = 0.5 * (previous.macro_forces + current.macro_forces)
                              .dot(current.macro_strain - previous.macro_strain);
    out.sectional_span = current.local.length * out.sectional;
    out.local_fresh = current.local.solve_serial != previous.local.solve_serial;
    if (current.local.has_faces && previous.local.has_faces && current.local.has_local_forces &&
        previous.local.has_local_forces) {
        out.local_face_b = 0.5 * (previous.local.local_forces + current.local.local_forces)
                                     .dot(current.local.face_b_dofs - previous.local.face_b_dofs);
        out.face_a_motion = (current.local.face_a_dofs - previous.local.face_a_dofs).norm();
    }
    return out;
}

/// Secant bookkeeping of the dual map.
///
/// Part of the checkpoint: a staggered iteration that restores the step-start checkpoint solves
/// again with the secants of the last accepted step, and the secants change only when the trial
/// state is committed.
struct DualState {
    double secant_stiffness{0.0};    ///< D̂ in force, updated on commit [F·L²]
    double trial_curvature{0.0};     ///< curvature imposed by the last solve [1/L]
    double trial_moment{0.0};        ///< local M_y at the station after that solve [F·L]
    bool has_trial_curvature{false}; ///< trial_curvature belongs to a solve not committed yet
    bool has_trial_moment{false};    ///< a response() recorded trial_moment after that solve

    //  Incremental form.
    double committed_curvature{0.0}; ///< κ_c, last accepted curvature [1/L]
    double committed_moment{0.0};    ///< M_c, last accepted local moment [F·L]
    double prior_curvature{0.0};     ///< κ_cc, accepted curvature before κ_c [1/L]
    int num_commits{0};              ///< accepted solves, counted up to 2
    double delta_stiffness{0.0};     ///< D_Δ in force, updated on commit [F·L²]
    double moment_scale{0.0};        ///< largest |M_macro| handed down so far [F·L]
};

/// Translation of face B found by the mixed map, with the secants that found it.
struct FaceTranslation {
    /// [u_x, u_y, u_z] added to the macro translation of face B, local components [L].
    Eigen::Vector3d offset{Eigen::Vector3d::Zero()};
    /// Secants ΔN/Δu_x, ΔV_y/Δu_y and ΔV_z/Δu_z of the last corrections [F/L]; an entry is
    /// read only where `measured` is set.
    Eigen::Vector3d stiffness{Eigen::Vector3d::Zero()};
    /// Whether the secant of each translation has been measured and admitted.
    std::array<bool, 3> measured{};

    /// Lists the fields to be written as bytes (mat::Archivable).
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(offset, stiffness, measured);
    }
};

/// Bookkeeping of the mixed map.
///
/// Part of the checkpoint: a staggered iteration that restores the step-start checkpoint
/// solves again from the translation of the last accepted step.
struct MixedState {
    /// Translation in force: the next solve starts from it and its corrections move it.
    FaceTranslation trial{};
    /// Translation of the last commit; revert() brings it back.
    FaceTranslation committed{};
    /// Largest |N|, |V_y| or |V_z| of the macro states handed down so far [F].
    double force_scale{0.0};
    /// Corrections undone so far because their solve did not converge [-].
    int num_undone{0};

    /// Lists the fields to be written as bytes (mat::Archivable).
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(trial, committed, force_scale, num_undone);
    }
};

// =============================================================================
//  ConjugateLocal
// =============================================================================

/// Local model that wraps another and transfers the macro section state to it by a chosen
/// operator.
///
/// With Downscaling::kinematic the wrapped model receives exactly the calls it would receive
/// without the wrapper, with the same arguments and in the same order, and at Station::face_b
/// its response goes up untouched (shut-off property); the wrapper only records what went
/// through it (work()). The one added call is the set_commit_rule() of a restore whose
/// checkpoint holds another commit rule than the one in force. With Downscaling::dual the
/// macro moment M_y is controlled: before each solve the wrapper infers a curvature from M_y
/// (DualForm), moves face B to it (remap_faces) and drives the wrapped model with the remapped
/// faces, face A staying where the macro scale put it. The secants live in the checkpoint and
/// are updated when the trial state is committed (commit). The station reduction and the
/// anchor shift read the wrapped model as a boundary-reaction model (Station): face-B
/// resultants and a tangent with respect to the face-B DOFs per unit length e_B, as
/// fe2::ContinuumLocal returns them.
///
/// With Downscaling::mixed the macro forces N, V_y and V_z are controlled and the rotations
/// of the faces stay the macro ones. Every solve drives the wrapped model with face B
/// translated by an offset (offset_faces) that starts from the one of the last solve. After
/// each solve the wrapper reads the face-B forces of the wrapped model and, while one of them
/// is off its macro value by more than the tolerance and solves remain, moves each such
/// translation by its defect over its secant and solves again from the state just reached
/// (solve_step). A correction whose solve does not converge is undone: the wrapped model
/// returns to the state of the last converged solve of the step, which stays the result of
/// the step with its defect, and the event is counted (num_undone). The offset and its secants
/// live in the checkpoint, become the accepted ones
/// on commit and return to them on revert. The response handed up is that of the wrapped
/// model at the translated faces: N, V_y and V_z equal the macro ones within the tolerance,
/// the moments are those of the block, and the tangent is the one of the wrapped model with
/// respect to all six face DOFs. No anchor shift is applied, so the law handed up belongs to
/// a strain that differs from the macro one by offset / L in ε₀, γ_y and γ_z. With one-way
/// coupling the response is recorded and that difference does not matter. With two-way coupling
/// Upscaling::moments hands up the moments and leaves the forces to the macro section, and the
/// axial and shear strains of the block do not enter; Upscaling::section injects the six
/// resultants at the macro strain, as if the block had been solved there.
///
/// fe2::Analysis detects optional capabilities of a local model with requires-expressions.
/// Every optional member is constrained on the wrapped type having it, so the analysis compiles
/// the same branches as with the bare model. The exceptions are set_macro_state(), which the
/// wrapper always offers because the dual map needs the macro moment, and guess() and
/// set_guess(), because the mixed map has a translation to keep whatever the wrapped model does.
///
/// \tparam Inner  wrapped local model, a model of fe2::LocalModel, owned by value
template <LocalModel Inner>
class ConjugateLocal {
public:
    /// Type of the wrapped local model.
    using inner_type = Inner;
    /// Options of the wrapper.
    using options_type = ConjugateOptions;

    /// Checkpoint of the wrapper: the wrapped model's checkpoint plus the dual and mixed
    /// bookkeeping, the last work sample and the commit rule. The driving inputs (kinematics,
    /// macro state, hold) are not in it.
    struct Checkpoint {
        typename Inner::checkpoint_type inner{}; ///< checkpoint of the wrapped model
        DualState dual{};                        ///< secants and accepted states of the dual map
        MixedState mixed{};                      ///< translations and secants of the mixed map
        WorkSample work{};                       ///< what went through the last solve
        /// Commit rule of the wrapper, applied to the wrapped model on restore.
        solve::CommitRule commit_rule{solve::CommitRule::automatic};

        /// The name that the checkpoint of the wrapped model gives (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
            requires solve::ArchivableCheckpoint<typename Inner::checkpoint_type>
        {
            return inner.unwritable_type();
        }
        /// Appends the bytes of the state.
        void write(util::ByteWriter& out) const
            requires solve::ArchivableCheckpoint<typename Inner::checkpoint_type>
        {
            inner.write(out);
            out.write(dual);
            mat::detail::write_value(out, mixed);
            mat::detail::write_value(out, work);
            out.write(commit_rule);
        }
        /// Replaces the state with that of the bytes that write appended, as the checkpoint of the
        /// wrapped model does.
        void read(util::ByteReader& in)
            requires solve::ArchivableCheckpoint<typename Inner::checkpoint_type>
        {
            inner.read(in);
            in.read(dual);
            mat::detail::read_value(in, mixed);
            mat::detail::read_value(in, work);
            in.read(commit_rule);
        }
    };

    /// Checkpoint type that the LocalModel concept requires.
    using checkpoint_type = Checkpoint;

    /// What a solve found, as the start of a later solve of the same step (GuessKeeping).
    struct Guess {
        /// Guess of the wrapped model; an empty type when it keeps none.
        detail::GuessValue<Inner> inner{};
        /// Translation of face B and its secants in Downscaling::mixed; unused in the others.
        FaceTranslation shift{};
    };

private:
    /// Wrapped local model.
    Inner inner_;
    /// Options fixed at construction.
    options_type options_{};

    //  Inputs of the next solve. They are not part of the checkpoint: every solve is preceded
    //  by drive() and set_macro_state(), and a restore invalidates them.
    SectionKinematics macro_face_a_{}; ///< macro face A of the last drive()
    SectionKinematics macro_face_b_{}; ///< macro face B of the last drive()
    SectionState macro_state_{};       ///< macro section state of the last set_macro_state()
    bool has_macro_faces_{false};      ///< macro faces were set since the last restore
    bool has_macro_state_{false};      ///< a macro state was set since the last restore

    /// Reference length of the span, the distance between the face centroids [L]. Geometry, so
    /// it survives a restore.
    double span_length_{0.0};

    /// Dual bookkeeping (checkpointed).
    DualState dual_{};
    /// Bookkeeping of the mixed map (checkpointed).
    MixedState mixed_{};
    /// Record of the last solve (checkpointed).
    WorkSample work_{};
    /// Translation of the mixed map that the last set_guess() replaced; empty once a solve or a
    /// restore has used it. Not part of the checkpoint.
    std::optional<FaceTranslation> own_shift_{};

    /// Whether the operator is Downscaling::dual.
    [[nodiscard]] bool dual_mode_() const noexcept
    {
        return options_.downscaling == Downscaling::dual;
    }

    /// Whether the operator is Downscaling::mixed.
    [[nodiscard]] bool mixed_mode_() const noexcept
    {
        return options_.downscaling == Downscaling::mixed;
    }

    /// Whether the station is Station::midspan.
    [[nodiscard]] bool midspan_station_() const noexcept
    {
        return options_.station == Station::midspan;
    }

    /// Stores |c_B − c_A| as the span length when it is positive and finite.
    void remember_span_(const SectionKinematics& kin_A, const SectionKinematics& kin_B)
    {
        const double length = (kin_B.centroid - kin_A.centroid).norm();
        if (length > 0.0 && std::isfinite(length)) {
            span_length_ = length;
        }
    }

    /// Span length L used by the mid-span reduction [L].
    /// \throws fall_n::Error of kind usage if no drive() or drive_profile() has given a positive
    ///         length
    [[nodiscard]] double station_span_() const
    {
        if (!(span_length_ > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::fe2::ConjugateLocal: the mid-span station needs "
                        "update_kinematics() before the first homogenized response."};
        }
        return span_length_;
    }

    /// Face-B resultants read at the station: s_B, or Jᵀ s_B at mid-span (no anchor shift).
    [[nodiscard]] Eigen::Vector<double, 6>
    station_forces_(const Eigen::Vector<double, 6>& face_b_forces) const
    {
        return midspan_station_() ? reduce_resultants(face_b_forces, station_span_())
                                  : face_b_forces;
    }

    /// Records the faces handed to the wrapped model, their length and both chord curvatures.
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
        work_.face_a_dofs = face_dofs(kin_A);
        work_.face_b_dofs = face_dofs(kin_B);
    }

    /// Everything the wrapper does before handing the solve to the wrapped model.
    ///
    /// Opens a WorkSample (solve_serial + 1, the macro state copied, the trial flags cleared).
    /// In Downscaling::kinematic it records the macro faces and touches the wrapper's own
    /// members only. Held, it records the macro faces, takes their chord curvature as the trial
    /// curvature and updates the moment scale. Otherwise it infers the target curvature from
    /// the macro moment M = s_macro[1] by the dual form and imposes it (impose_curvature_):
    /// κ = κ_c + (M − M_c) / D_Δ in DualForm::incremental, κ = M / D̂ in
    /// DualForm::total_secant. A moment that is not finite, or a total secant that is not
    /// positive and finite, keeps the chord curvature of the macro faces (kinematic fallback).
    /// In Downscaling::mixed it updates the force scale with the finite macro N, V_y and V_z
    /// and drives the wrapped model with face B translated by the offset in force
    /// (impose_offset_).
    /// \throws fall_n::Error of kind usage in the unheld dual operator and in the mixed operator
    ///         when drive() or set_macro_state() has not been called since the last restore, and
    ///         in the mixed operator when the centroids of the macro faces coincide
    void begin_solve_()
    {
        ++work_.solve_serial;
        work_.has_local_forces = false;
        work_.has_faces = false;
        work_.has_macro_state = has_macro_state_;
        work_.secant_stiffness = dual_.secant_stiffness;
        work_.num_solves = 1;
        work_.moment_defect = 0.0;
        work_.force_defect.setZero();
        work_.num_undone = 0;
        if (has_macro_state_) {
            work_.macro_strain = macro_state_.strain;
            work_.macro_forces = macro_state_.forces;
        }
        dual_.has_trial_curvature = false;
        dual_.has_trial_moment = false;

        if (mixed_mode_()) {
            if (!has_macro_faces_ || !has_macro_state_) {
                throw Error{ErrorKind::usage,
                            "fall_n::fe2::ConjugateLocal: the mixed operator needs drive() and "
                            "set_macro_state() before every solve_step()."};
            }
            const double length = (macro_face_b_.centroid - macro_face_a_.centroid).norm();
            if (!(length > 0.0) || !std::isfinite(length)) {
                throw Error{ErrorKind::usage,
                            "fall_n::fe2::ConjugateLocal: the mixed operator needs macro faces "
                            "with distinct centroids."};
            }
            for (const Eigen::Index component : controlled_forces_) {
                const double force = macro_state_.forces[component];
                if (std::isfinite(force)) {
                    mixed_.force_scale = std::max(mixed_.force_scale, std::abs(force));
                }
            }
            impose_offset_();
            return;
        }

        if (!dual_mode_()) {
            if (has_macro_faces_) {
                const double length = (macro_face_b_.centroid - macro_face_a_.centroid).norm();
                const double k_kin =
                    length > 0.0
                        ? (macro_face_b_.theta_local[1] - macro_face_a_.theta_local[1]) / length
                        : 0.0;
                record_faces_(macro_face_a_, macro_face_b_, length, k_kin, k_kin);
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
                dual_.moment_scale = std::max(dual_.moment_scale, std::abs(macro_state_.forces[1]));
            }
            if (has_macro_faces_) {
                const double length = (macro_face_b_.centroid - macro_face_a_.centroid).norm();
                const double k_kin =
                    length > 0.0
                        ? (macro_face_b_.theta_local[1] - macro_face_a_.theta_local[1]) / length
                        : 0.0;
                record_faces_(macro_face_a_, macro_face_b_, length, k_kin, k_kin);
                dual_.trial_curvature = k_kin;
                dual_.has_trial_curvature = true;
            }
            return;
        }

        if (!has_macro_faces_ || !has_macro_state_) {
            throw Error{ErrorKind::usage,
                        "fall_n::fe2::ConjugateLocal: the dual operator needs "
                        "update_kinematics() and update_macro_section_state() before "
                        "every solve_step()."};
        }

        const double macro_moment = macro_state_.forces[1];
        const double chord_length = (macro_face_b_.centroid - macro_face_a_.centroid).norm();
        const double chord_curvature =
            chord_length > 0.0
                ? (macro_face_b_.theta_local[1] - macro_face_a_.theta_local[1]) / chord_length
                : 0.0;
        if (std::isfinite(macro_moment)) {
            dual_.moment_scale = std::max(dual_.moment_scale, std::abs(macro_moment));
        }

        if (incremental_form_()) {
            //  Incremental map from the last accepted state.  A moment that
            //  is not finite leaves the faces unchanged (kinematic fallback).
            const double stiffness = predictor_stiffness_(macro_moment - dual_.committed_moment);
            const double target = std::isfinite(macro_moment)
                                      ? dual_.committed_curvature +
                                            (macro_moment - dual_.committed_moment) / stiffness
                                      : chord_curvature;
            impose_curvature_(target, stiffness);
            return;
        }

        //  Total-secant map.  Without an admissible secant or a finite
        //  moment the faces go through unchanged (kinematic fallback).
        const double secant = dual_.secant_stiffness;
        const bool admissible =
            secant > 0.0 && std::isfinite(secant) && std::isfinite(macro_moment);
        const double target = admissible ? macro_moment / secant : chord_curvature;
        impose_curvature_(target, secant);
    }

    /// Whether the operator is Downscaling::dual with DualForm::incremental.
    [[nodiscard]] bool incremental_form_() const noexcept
    {
        return dual_mode_() && options_.form == DualForm::incremental;
    }

    /// Stiffness of the incremental predictor [F·L²]: D_Δ in force, raised to at least EI_e
    /// when two solves have been accepted and the demanded moment increment opposes the last
    /// accepted curvature increment, (M − M_c)(κ_c − κ_cc) < 0 (a reversal).
    [[nodiscard]] double predictor_stiffness_(double moment_increment) const noexcept
    {
        double stiffness = dual_.delta_stiffness;
        if (dual_.num_commits >= 2) {
            const double last_increment = dual_.committed_curvature - dual_.prior_curvature;
            if (moment_increment * last_increment < 0.0) {
                stiffness = std::max(stiffness, options_.bending_stiffness);
            }
        }
        return stiffness;
    }

    /// Remaps face B to `target_curvature`, drives the wrapped model with the remapped faces
    /// and records them, `stiffness_used` and the applied curvature as the trial of this solve.
    void impose_curvature_(double target_curvature, double stiffness_used)
    {
        const auto remap = remap_faces(macro_face_a_, macro_face_b_, target_curvature);
        inner_.drive(remap.face_a, remap.face_b);
        record_faces_(remap.face_a, remap.face_b, remap.length, remap.kinematic_curvature,
                      remap.applied_curvature);
        work_.secant_stiffness = stiffness_used;
        work_.has_local_forces = false;
        dual_.trial_curvature = remap.applied_curvature;
        dual_.has_trial_curvature = true;
        dual_.has_trial_moment = false;
    }

    /// DualForm::incremental with max_solves > 1: solves, then repeats the solve from the
    /// step-start state of the wrapped model with corrected curvatures.
    ///
    /// After each solve it reads the station moment M_loc from resultants(width, height) and
    /// the defect δ = M_loc − M_macro. It stops when the result exposes `converged` and it is
    /// false, when |δ| ≤ moment_rtol · max(moment_scale, 10⁻³⁰⁰) or δ is not finite, or when
    /// max_solves solves were spent (the defect of the last solve is then not measured).
    /// Otherwise it restores the wrapped model to the step start, re-applies the commit rule
    /// and imposes κ ← κ − δ / D_Δ, with D_Δ = bounded_increment through the two latest
    /// (κ, M) points, the first being the accepted (κ_c, M_c).
    ///
    /// \param time  pseudo-time of the step
    /// \return the result of the last solve of the wrapped model
    auto solve_corrected_(double time)
    {
        const auto step_start = inner_.checkpoint();
        auto result = inner_.solve_step(time);
        work_.num_solves = 1;

        const double macro_moment = macro_state_.forces[1];
        const double tolerance = options_.moment_rtol * std::max(dual_.moment_scale, 1.0e-300);
        double last_curvature = dual_.committed_curvature;
        double previous_moment = dual_.committed_moment;
        double stiffness = work_.secant_stiffness;

        for (int solve = 1; solve < options_.max_solves; ++solve) {
            if constexpr (mat::ConvergenceReport<decltype(result)>) {
                if (!result.converged) {
                    break;
                }
            }
            const double moment =
                station_forces_(inner_.resultants(options_.width, options_.height))[1];
            const double defect = moment - macro_moment;
            work_.moment_defect = defect;
            if (!std::isfinite(defect) || std::abs(defect) <= tolerance) {
                break;
            }
            const double curvature = dual_.trial_curvature;
            stiffness = bounded_increment(curvature - last_curvature, moment - previous_moment,
                                          stiffness, options_);
            last_curvature = curvature;
            previous_moment = moment;

            inner_.restore(step_start);
            inner_.set_commit_rule(commit_rule_);
            impose_curvature_(curvature - defect / stiffness, stiffness);
            result = inner_.solve_step(time);
            ++work_.num_solves;
        }
        return result;
    }

    /// Entries of the resultants [N, M_y, M_z, V_y, V_z, M_x] that Downscaling::mixed controls:
    /// N, V_y and V_z, conjugate to the translations u_x, u_y and u_z of face B.
    static constexpr std::array<Eigen::Index, 3> controlled_forces_{0, 3, 4};

    /// Drives the wrapped model with face B translated by the offset in force and records the
    /// faces; the chord curvature is the macro one.
    void impose_offset_()
    {
        const auto faces = offset_faces(macro_face_a_, macro_face_b_, mixed_.trial.offset);
        inner_.drive(faces.face_a, faces.face_b);
        const double curvature =
            faces.length > 0.0
                ? (faces.face_b.theta_local[1] - faces.face_a.theta_local[1]) / faces.length
                : 0.0;
        record_faces_(faces.face_a, faces.face_b, faces.length, curvature, curvature);
        work_.has_local_forces = false;
    }

    /// Downscaling::mixed: solves, then corrects the translations of face B and solves again
    /// until the controlled forces of the wrapped model equal the macro ones.
    ///
    /// After each converged solve it reads f = [N, V_y, V_z] from resultants(width, height) of
    /// the wrapped model, at face B, and the defect δ = f − f_macro, kept in work(). It stops
    /// when δ is not finite, when every |δ_i| is within its tolerance
    /// force_rtol · max(|f_macro,i|, scale_floor · force_scale, 10⁻³⁰⁰), or when
    /// MixedOptions::max_solves solves were spent. Otherwise, for each translation u_i:
    ///
    ///  - when the last correction moved it by more than 10⁻⁹ L, the secant k_i = Δf_i / Δu_i
    ///    replaces the one in force if its magnitude lies between secant_floor and
    ///    secant_ceiling times the reference EA / L (u_x) or GA_s / L (u_y, u_z);
    ///  - when |δ_i| is above its tolerance, u_i moves by −δ_i / k_i, bounded in magnitude by
    ///    max_move · L, or by max_first_move · L while k_i is still the reference.
    ///
    /// The wrapped model is then driven with the new translation and solved again from the
    /// state it has just reached, without returning to the start of the step: a correction is
    /// a small further move of one face, and the first solve of a model that builds itself
    /// there cannot be repeated from a checkpoint taken before the model existed. With
    /// solve::CommitRule::manual and solves that the wrapped model does not sub-step, nothing
    /// is committed between the corrections and the material sees only the last state;
    /// otherwise each correction is committed as the wrapped model commits any solve.
    ///
    /// The first solve of the step decides whether the step converges: when its result exposes
    /// `converged` and it is false, that result goes up and nothing is corrected. When that solve
    /// started from the translation of a guess (set_guess), the wrapped model first returns to
    /// the start of the step and the solve is repeated from the translation that the guess had
    /// replaced.
    ///
    /// A correction that does not converge does not fail the step. The wrapper takes a
    /// checkpoint of the wrapped model before each correction, and when the solve of the
    /// correction does not converge it restores that checkpoint, re-applies the commit rule,
    /// puts back the translation and the secants that the correction started from, and ends
    /// the corrections of the step. The result of the step is then the last converged one,
    /// with its defect in work(), and num_undone counts the event in work() and in the
    /// checkpointed state. The next step corrects from the translation put back.
    ///
    /// \param time  pseudo-time of the step
    /// \return the result of the last converged solve of the wrapped model, or that of the
    ///         first solve when it did not converge
    auto solve_balanced_(double time)
    {
        const auto own_shift = std::exchange(own_shift_, std::nullopt);
        std::optional<typename Inner::checkpoint_type> step_start;
        if (own_shift) {
            step_start.emplace(inner_.checkpoint());
        }
        auto result = inner_.solve_step(time);
        work_.num_solves = 1;
        if constexpr (mat::ConvergenceReport<decltype(result)>) {
            if (own_shift && !result.converged) {
                inner_.restore(*step_start);
                inner_.set_commit_rule(commit_rule_);
                mixed_.trial = *own_shift;
                impose_offset_();
                result = inner_.solve_step(time);
                ++work_.num_solves;
            }
        }

        const MixedOptions& control = options_.mixed;
        const double length = work_.length;
        const Eigen::Vector3d reference{control.axial_stiffness / length,
                                        control.shear_stiffness / length,
                                        control.shear_stiffness / length};
        Eigen::Vector3d target;
        for (std::size_t i = 0; i < 3; ++i) {
            target[static_cast<Eigen::Index>(i)] = macro_state_.forces[controlled_forces_[i]];
        }
        const double smallest_scale = std::max(control.scale_floor * mixed_.force_scale, 1.0e-300);
        const Eigen::Vector3d tolerance =
            control.force_rtol * target.cwiseAbs().cwiseMax(smallest_scale);

        FaceTranslation& shift = mixed_.trial;
        Eigen::Vector3d prior_offset = shift.offset;
        Eigen::Vector3d prior_force = Eigen::Vector3d::Zero();
        bool has_prior = false;

        for (int solve = 1;; ++solve) {
            if constexpr (mat::ConvergenceReport<decltype(result)>) {
                if (!result.converged) {
                    break;
                }
            }
            const Eigen::Vector<double, 6> resultants =
                inner_.resultants(options_.width, options_.height);
            Eigen::Vector3d force;
            for (std::size_t i = 0; i < 3; ++i) {
                force[static_cast<Eigen::Index>(i)] = resultants[controlled_forces_[i]];
            }
            const Eigen::Vector3d defect = force - target;
            work_.force_defect = defect;
            const bool balanced = (defect.array().abs() <= tolerance.array()).all();
            if (!defect.allFinite() || balanced || solve >= control.max_solves) {
                break;
            }

            for (Eigen::Index i = 0; i < 3; ++i) {
                const double moved = shift.offset[i] - prior_offset[i];
                if (!has_prior || !(std::abs(moved) > 1.0e-9 * length)) {
                    continue;
                }
                const double secant = (force[i] - prior_force[i]) / moved;
                const double bound = std::abs(reference[i]);
                if (std::isfinite(secant) && std::abs(secant) > control.secant_floor * bound &&
                    std::abs(secant) < control.secant_ceiling * bound) {
                    shift.stiffness[i] = secant;
                    shift.measured[static_cast<std::size_t>(i)] = true;
                }
            }
            prior_offset = shift.offset;
            prior_force = force;
            has_prior = true;

            //  State to return to if the solve of this correction does not converge.
            const FaceTranslation converged_shift = shift;
            const auto converged_state = inner_.checkpoint();

            for (Eigen::Index i = 0; i < 3; ++i) {
                if (std::abs(defect[i]) <= tolerance[i]) {
                    continue;
                }
                const bool measured = shift.measured[static_cast<std::size_t>(i)];
                const double stiffness = measured ? shift.stiffness[i] : reference[i];
                const double cap = (measured ? control.max_move : control.max_first_move) * length;
                shift.offset[i] += std::clamp(-defect[i] / stiffness, -cap, cap);
            }
            impose_offset_();
            auto corrected = inner_.solve_step(time);
            ++work_.num_solves;

            bool undone = false;
            if constexpr (mat::ConvergenceReport<decltype(corrected)>) {
                undone = !corrected.converged;
            }
            if (undone) {
                inner_.restore(converged_state);
                inner_.set_commit_rule(commit_rule_);
                shift = converged_shift;
                impose_offset_();
                ++work_.num_undone;
                ++mixed_.num_undone;
                break;
            }
            result = std::move(corrected);
        }
        return result;
    }

    /// Records the resultants of a response() and takes the station moment as the trial moment.
    /// `face_b_forces` is what the wrapped model returned, `station_forces` the same resultants
    /// at the station and `returned_forces` what the wrapper hands up. The dual map controls
    /// the station moment.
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

    /// Whether ConjugateOptions::width and height are both positive and finite.
    [[nodiscard]] bool has_section_size_() const noexcept
    {
        return options_.width > 0.0 && std::isfinite(options_.width) && options_.height > 0.0 &&
               std::isfinite(options_.height);
    }

    /// Whether the operator is Downscaling::dual with DualAnchor::applied_strain.
    [[nodiscard]] bool applied_anchor_() const noexcept
    {
        return dual_mode_() && options_.anchor == DualAnchor::applied_strain;
    }

    /// Anchor shift D (e_macro − e_applied) of DualAnchor::applied_strain, with the station
    /// tangent D and g = κ_kin − κ_app of the last recorded faces [F, F·L].
    ///
    /// The remap moves face B by Δq_B = [0, d, 0, 0, −L d/2, 0] with d = −L g (remap_faces), so
    /// the face-B DOFs per unit length differ by e_B,macro − e_B,applied = g [0, 1, 0, 0, −L/2, 0]
    /// and the mid-span strains by g in κ_y only (midspan_transport). The shift is therefore
    ///
    ///     g (D_{:,1} − (L/2) D_{:,4})   at Station::face_b,      g D_{:,1}   at Station::midspan,
    ///
    /// (zero-based column indices), with L the chord length of the recorded faces.
    ///
    /// \param tangent  station tangent D
    /// \return the shift to add to the station resultants; nullopt without
    ///         DualAnchor::applied_strain, without recorded faces, when g is zero or not finite,
    ///         or when the shift is not finite
    [[nodiscard]] std::optional<Eigen::Vector<double, 6>>
    anchor_shift_(const Eigen::Matrix<double, 6, 6>& tangent) const
    {
        if (!applied_anchor_() || !work_.has_faces) {
            return std::nullopt;
        }
        const double gap = work_.kinematic_curvature - work_.applied_curvature;
        if (gap == 0.0 || !std::isfinite(gap)) {
            return std::nullopt;
        }
        Eigen::Vector<double, 6> shift = gap * tangent.col(1);
        if (!midspan_station_()) {
            shift -= (0.5 * work_.length * gap) * tangent.col(4);
        }
        if (!shift.allFinite()) {
            return std::nullopt;
        }
        return shift;
    }

    /// Response of the wrapped model at the station, anchored, with the resultants before the
    /// station reduction and before the anchor shift.
    struct StationResponse {
        /// s_B as the wrapped model returned them.
        Eigen::Vector<double, 6> face_b_forces{Eigen::Vector<double, 6>::Zero()};
        /// The same resultants at the station, before the anchor shift.
        Eigen::Vector<double, 6> station_forces{Eigen::Vector<double, 6>::Zero()};
        /// What the wrapper hands up.
        SectionResponse response{};
    };

    /// The response that response() hands up, without recording it.
    ///
    /// \param width   section width [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step forwarded to the wrapped model
    /// \throws fall_n::Error of kind usage at Station::midspan before the first drive()
    [[nodiscard]] StationResponse station_response_(double width, double height, double h_pert)
    {
        StationResponse out;
        out.response = inner_.response(width, height, h_pert);
        SectionResponse& response = out.response;
        out.face_b_forces = response.forces;
        if (midspan_station_()) {
            const double length = station_span_();
            response.forces = reduce_resultants(out.face_b_forces, length);
            response.tangent = reduce_tangent(response.tangent, length);
            //  The congruence mixes the bending column of each plane with the shear column of
            //  the same plane (κ_y with γ_z, κ_z with γ_y), so a bending column is as good as
            //  the worse of the two.
            response.tangent_column_valid[1] =
                response.tangent_column_valid[1] && response.tangent_column_valid[4];
            response.tangent_column_valid[2] =
                response.tangent_column_valid[2] && response.tangent_column_valid[3];
            response.column_central[1] = response.column_central[1] && response.column_central[4];
            response.column_central[2] = response.column_central[2] && response.column_central[3];
            refresh_spectrum(response);
        }
        out.station_forces = response.forces;
        if (const auto shift = anchor_shift_(response.tangent)) {
            response.forces += *shift;
        }
        return out;
    }

    /// Promotes the secants of the solve that is being committed (Downscaling::dual only).
    ///
    /// The moment M is the recorded trial moment, or the station moment of
    /// resultants(width, height) when no response() followed the solve. Then
    /// D̂ ← bounded_secant(κ_trial, M), D_Δ ← bounded_increment(κ_trial − κ_c, M − M_c, D_Δ),
    /// κ_cc ← κ_c, κ_c ← κ_trial, M_c ← M, and num_commits counts up to 2. Both secants are kept
    /// in both forms; only the incremental form reads D_Δ. The trial flags are cleared, so a
    /// second commit without a solve in between changes nothing.
    void promote_secant_()
    {
        if (!dual_mode_() || !dual_.has_trial_curvature) {
            return;
        }
        double moment = dual_.trial_moment;
        if (!dual_.has_trial_moment) {
            const Eigen::Vector<double, 6> forces =
                station_forces_(inner_.resultants(options_.width, options_.height));
            moment = forces[1];
        }
        dual_.secant_stiffness = bounded_secant(dual_.trial_curvature, moment, options_);
        //  Incremental bookkeeping, kept in both forms so the recorder can
        //  report it; only the incremental form reads it.
        dual_.delta_stiffness =
            bounded_increment(dual_.trial_curvature - dual_.committed_curvature,
                              moment - dual_.committed_moment, dual_.delta_stiffness, options_);
        dual_.prior_curvature = dual_.committed_curvature;
        dual_.committed_curvature = dual_.trial_curvature;
        dual_.committed_moment = moment;
        dual_.num_commits = std::min(dual_.num_commits + 1, 2);
        dual_.has_trial_curvature = false;
        dual_.has_trial_moment = false;
    }

    /// Last rule handed to set_commit_rule(), or the one restore() brought back; applied again
    /// to the wrapped model after the inner corrections restore it. Part of the checkpoint.
    solve::CommitRule commit_rule_{solve::CommitRule::automatic};

    /// Hold of the dual operator (hold, release); a driving input, like the kinematics, and not
    /// part of the checkpoint.
    bool dual_hold_{false};

public:
    /// Wraps `inner` with the given options.
    ///
    /// In Downscaling::dual both secants start at EI_e clamped to the bounds.
    ///
    /// \param inner    local model to wrap, moved into the wrapper
    /// \param options  options of the wrapper
    /// \throws fall_n::Error of kind input in Downscaling::dual if bending_stiffness is not
    ///         positive and finite, in every mode if max_solves < 1, and in Downscaling::mixed if
    ///         MixedOptions::axial_stiffness or shear_stiffness is not positive and finite,
    ///         MixedOptions::max_solves < 1 or MixedOptions::scale_floor is negative or not finite
    /// \throws fall_n::Error of kind usage in DualForm::incremental with max_solves > 1 and in
    ///         Downscaling::mixed if width or height is not positive and finite, since the
    ///         corrections read the local resultants with them, and with Upscaling::moments in
    ///         another mode than Downscaling::mixed
    explicit ConjugateLocal(Inner inner, options_type options = {})
        : inner_{std::move(inner)}, options_{options}
    {
        if (options_.upscaling == Upscaling::moments && !mixed_mode_()) {
            throw Error{ErrorKind::usage,
                        "fall_n::fe2::ConjugateLocal: Upscaling::moments leaves the axial and "
                        "shear forces to the macro section, so the local model has to be solved "
                        "at those forces: set ConjugateOptions::downscaling to "
                        "Downscaling::mixed."};
        }
        if (mixed_mode_()) {
            const auto positive = [](double value) { return value > 0.0 && std::isfinite(value); };
            if (!positive(options_.mixed.axial_stiffness) ||
                !positive(options_.mixed.shear_stiffness)) {
                throw Error{ErrorKind::input,
                            "fall_n::fe2::ConjugateLocal: the mixed operator needs positive "
                            "elastic axial and shear stiffnesses (MixedOptions)."};
            }
            if (options_.mixed.max_solves < 1) {
                throw Error{ErrorKind::input,
                            "fall_n::fe2::ConjugateLocal: MixedOptions::max_solves must be at "
                            "least 1."};
            }
            if (!(options_.mixed.scale_floor >= 0.0) ||
                !std::isfinite(options_.mixed.scale_floor)) {
                throw Error{ErrorKind::input,
                            "fall_n::fe2::ConjugateLocal: MixedOptions::scale_floor must be at "
                            "least 0 and finite."};
            }
            if (!has_section_size_()) {
                throw Error{ErrorKind::usage,
                            "fall_n::fe2::ConjugateLocal: the mixed operator reads the local "
                            "forces at the section size, so ConjugateOptions::width and height "
                            "must be positive."};
            }
        }
        if (dual_mode_() &&
            !(options_.bending_stiffness > 0.0 && std::isfinite(options_.bending_stiffness))) {
            throw Error{ErrorKind::input, "fall_n::fe2::ConjugateLocal: the dual operator needs a "
                                          "positive elastic flexural stiffness."};
        }
        if (dual_mode_()) {
            dual_.secant_stiffness = bounded_secant(0.0, 0.0, options_);
            dual_.delta_stiffness = bounded_increment(0.0, 0.0, 0.0, options_);
        }
        if (options_.max_solves < 1) {
            throw Error{ErrorKind::input,
                        "fall_n::fe2::ConjugateLocal: incremental_max_solves must "
                        "be at least 1."};
        }
        if (incremental_form_() && options_.max_solves > 1 && !has_section_size_()) {
            throw Error{ErrorKind::usage,
                        "fall_n::fe2::ConjugateLocal: the inner corrections (max_solves > 1) read "
                        "the local moment at the section size, so ConjugateOptions::width and "
                        "height must be positive."};
        }
    }

    // ── Wrapper state ────────────────────────────────────────────────────

    /// Wrapped local model.
    [[nodiscard]] Inner& inner() noexcept { return inner_; }
    /// Wrapped local model, read-only.
    [[nodiscard]] const Inner& inner() const noexcept { return inner_; }

    /// Options fixed at construction.
    [[nodiscard]] const options_type& options() const noexcept { return options_; }

    /// Transfer operator of the options.
    [[nodiscard]] Downscaling downscaling() const noexcept { return options_.downscaling; }

    /// Station at which the resultants and the tangent are handed up.
    [[nodiscard]] Station station() const noexcept { return options_.station; }

    /// Stiffness the next dual solve starts from [F·L²]: the total secant D̂, or the
    /// incremental secant D_Δ in DualForm::incremental (before the reversal rule of the
    /// predictor). In Downscaling::kinematic the stored D̂, which stays 0.
    [[nodiscard]] double secant_stiffness() const noexcept
    {
        return incremental_form_() ? dual_.delta_stiffness : dual_.secant_stiffness;
    }

    /// Dual form of the options.
    [[nodiscard]] DualForm form() const noexcept { return options_.form; }

    /// Anchor of the options.
    [[nodiscard]] DualAnchor anchor() const noexcept { return options_.anchor; }

    /// Record of the last solve: faces, macro state, resultants and curvatures.
    [[nodiscard]] const WorkSample& work() const noexcept { return work_; }

    /// Translation [u_x, u_y, u_z] that Downscaling::mixed adds to face B, local components
    /// [L]: the one the next solve starts from. Zero in the other operators.
    [[nodiscard]] const Eigen::Vector3d& face_offset() const noexcept
    {
        return mixed_.trial.offset;
    }

    /// Corrections of Downscaling::mixed undone so far because their solve did not converge
    /// [-]; part of the checkpoint. work().num_undone holds those of the last solve_step(),
    /// and work().force_defect the defect that such a step is left with.
    [[nodiscard]] int num_undone() const noexcept { return mixed_.num_undone; }

    /// Holds the dual operator.
    ///
    /// While held, the dual operator hands the macro kinematics through, like the kinematic
    /// operator, and keeps its accepted (curvature, moment) pair and its secants current, so
    /// the dual map starts from the state of the kinematic operator when the hold is released.
    /// A driver uses it for a one-way warm-up on the kinematic path before the first coupled
    /// step. A driving input: it is not part of the checkpoint, and it has no effect in
    /// Downscaling::kinematic and Downscaling::mixed.
    void hold() noexcept { dual_hold_ = true; }

    /// Releases the dual operator held by hold(); the dual map starts from the accepted state.
    void release() noexcept { dual_hold_ = false; }

    /// Whether the dual operator is held (always false in the other operators).
    [[nodiscard]] bool is_held() const noexcept { return dual_mode_() && dual_hold_; }

    // ── Driving state ────────────────────────────────────────────────────

    /// Sets the macro faces of the next solve and forwards them unchanged to the wrapped model.
    ///
    /// Stores the span length |c_B − c_A| when it is positive and finite. In the unheld dual
    /// operator, solve_step() drives the wrapped model again with face B remapped, and in the
    /// mixed operator with face B translated.
    ///
    /// \param kin_A  macro face A
    /// \param kin_B  macro face B
    void drive(const SectionKinematics& kin_A, const SectionKinematics& kin_B)
    {
        macro_face_a_ = kin_A;
        macro_face_b_ = kin_B;
        has_macro_faces_ = true;
        remember_span_(kin_A, kin_B);
        inner_.drive(kin_A, kin_B);
    }

    /// Sets the macro section state of the next solve; s_macro[1] is the moment M_y that the
    /// dual map controls, and s_macro[0], s_macro[3] and s_macro[4] the forces N, V_y and V_z
    /// that the mixed map controls. Forwarded to the wrapped model when it accepts one.
    ///
    /// \param state  macro generalized strain and resultants at the coupling site
    void set_macro_state(const SectionState& state)
    {
        macro_state_ = state;
        has_macro_state_ = true;
        if constexpr (MacroAware<Inner>) {
            inner_.set_macro_state(state);
        }
    }

    /// What the last solve_step() found: the guess of the wrapped model, when it keeps one, and in
    /// Downscaling::mixed the translation of face B in force with its secants.
    [[nodiscard]] Guess guess()
    {
        Guess found;
        if constexpr (GuessKeeping<Inner>) {
            found.inner = inner_.guess();
        }
        found.shift = mixed_.trial;
        return found;
    }

    /// Gives the start of the next solve_step().
    ///
    /// In Downscaling::mixed the next solve starts from the translation of the guess, and its
    /// corrections from the secants of the guess; the translation of the last commit stays, and
    /// revert() returns to it. When that solve does not converge it is repeated from the
    /// translation that the guess replaced. The guess of the wrapped model goes to it. restore()
    /// drops both.
    ///
    /// \param guess  a guess() of this object
    void set_guess(Guess guess)
    {
        if (mixed_mode_()) {
            if (!own_shift_) {
                own_shift_ = mixed_.trial;
            }
            mixed_.trial = guess.shift;
        }
        if constexpr (GuessKeeping<Inner>) {
            inner_.set_guess(std::move(guess.inner));
        }
    }

    // ── Optional capabilities, mirrored from the wrapped model ──────────
    //  Declared non-const on purpose: fe2::Analysis probes them on a mutable local model, and
    //  so do these constraints.

    /// Forwards the tangent mode (condensed, checked or finite differences) to the wrapped
    /// model. Present only if the wrapped model has set_tangent_mode.
    ///
    /// \param mode  tangent mode requested from the wrapped model
    void set_tangent_mode(TangentMode mode)
        requires TangentSelectable<Inner>
    {
        inner_.set_tangent_mode(mode);
    }

    /// Forwards the finite-difference tangent options to the wrapped model. Present only if the
    /// wrapped model has set_fd_tangent.
    ///
    /// \tparam Options  options type accepted by the wrapped model's set_fd_tangent
    ///                    (FdTangentOptions in the library's local models)
    /// \param options     options, moved to the wrapped model
    template <typename Options>
        requires FdTangentSettable<Inner, Options>
    void set_fd_tangent(Options options)
    {
        inner_.set_fd_tangent(std::move(options));
    }

    /// Whether the wrapped model is driven by interior element-layer kinematics
    /// (drive_profile) instead of two faces. Present only if the wrapped model has has_layers.
    [[nodiscard]] decltype(auto) has_layers()
        requires requires(Inner& m) { m.has_layers(); }
    {
        return inner_.has_layers();
    }

    /// Stations at which the wrapped model samples the macro kinematics. Present only if the
    /// wrapped model has stations.
    [[nodiscard]] decltype(auto) stations()
        requires requires(Inner& m) { m.stations(); }
    {
        return inner_.stations();
    }

    /// Forwards interior element-layer kinematics to the wrapped model, kinematic operator at
    /// Station::face_b only. Present only if the wrapped model has drive_profile.
    ///
    /// The first and the last entries are recorded as the macro faces A and B, and their
    /// distance as the span length, when there are at least two.
    ///
    /// \param kins  section kinematics from face A to face B
    /// \throws fall_n::Error of kind unsupported in Downscaling::dual, in Downscaling::mixed or
    ///         at Station::midspan, all defined for the two-face transfer only
    void drive_profile(std::span<const SectionKinematics> kins)
        requires requires(Inner& m) { m.drive_profile(kins); }
    {
        if (dual_mode_()) {
            throw Error{ErrorKind::unsupported,
                        "fall_n::fe2::ConjugateLocal::drive_profile: the dual operator is defined "
                        "for the two-face transfer only, not for interior "
                        "element-layer kinematics."};
        }
        if (mixed_mode_()) {
            throw Error{ErrorKind::unsupported,
                        "fall_n::fe2::ConjugateLocal::drive_profile: the mixed operator is "
                        "defined for the two-face transfer only, not for interior "
                        "element-layer kinematics."};
        }
        if (midspan_station_()) {
            throw Error{ErrorKind::unsupported,
                        "fall_n::fe2::ConjugateLocal::drive_profile: the mid-span station is "
                        "defined for the two-face transfer only, not for interior "
                        "element-layer kinematics."};
        }
        if (kins.size() >= 2) {
            macro_face_a_ = kins.front();
            macro_face_b_ = kins.back();
            has_macro_faces_ = true;
            remember_span_(kins.front(), kins.back());
        }
        inner_.drive_profile(kins);
    }

    // ── Solve and effective operator ─────────────────────────────────────

    /// Solves the wrapped model for the current macro state.
    ///
    /// Runs the pre-solve work of the operator (the face remap in the unheld dual operator, the
    /// face offset in the mixed one), then one solve of the wrapped model, or the inner
    /// corrections of DualForm::incremental when max_solves > 1 and the operator is not held,
    /// or the corrections of Downscaling::mixed (up to MixedOptions::max_solves solves).
    ///
    /// \param time  pseudo-time of the step
    /// \return the result of the (last) solve of the wrapped model; in Downscaling::mixed that
    ///         of the last converged solve, since a correction that does not converge is undone
    /// \throws fall_n::Error of kind usage in the unheld dual operator and in the mixed operator
    ///         without drive() and set_macro_state() since the last restore, and in the mixed
    ///         operator when the centroids of the macro faces coincide
    decltype(auto) solve_step(double time)
    {
        begin_solve_();
        if (incremental_form_() && !dual_hold_ && options_.max_solves > 1) {
            return solve_corrected_(time);
        }
        if (mixed_mode_()) {
            return solve_balanced_(time);
        }
        return inner_.solve_step(time);
    }

    /// Section tangent of the wrapped model at the station: D_B, or Jᵀ D_B J at mid-span.
    ///
    /// No anchor shift and nothing is recorded.
    ///
    /// \param width   section width [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step forwarded to the wrapped model
    /// \return the tangent ([F], [F·L], [F·L²])
    /// \throws fall_n::Error of kind usage at Station::midspan before the first drive()
    [[nodiscard]] Eigen::Matrix<double, 6, 6>
    tangent(double width, double height, double h_pert = 1.0e-6)
    {
        if (!midspan_station_()) {
            return inner_.tangent(width, height, h_pert);
        }
        return reduce_tangent(inner_.tangent(width, height, h_pert), station_span_());
    }

    /// Section resultants handed up at the station, the forces of response(width, height):
    /// s_B, or Jᵀ s_B at mid-span, plus the anchor shift of DualAnchor::applied_strain.
    ///
    /// Nothing is recorded. With DualAnchor::applied_strain the shift needs the station
    /// tangent, so the call evaluates the response of the wrapped model with the default
    /// finite-difference step of response().
    ///
    /// \param width   section width [L]
    /// \param height  section height [L]
    /// \return [N, M_y, M_z, V_y, V_z, M_x] ([F], [F·L])
    /// \throws fall_n::Error of kind usage at Station::midspan before the first drive()
    [[nodiscard]] Eigen::Vector<double, 6> resultants(double width, double height)
    {
        if (applied_anchor_()) {
            return station_response_(width, height, 1.0e-6).response.forces;
        }
        if (!midspan_station_()) {
            return inner_.resultants(width, height);
        }
        return station_forces_(inner_.resultants(width, height));
    }

    /// Effective section response handed up to the macro scale, recorded in work().
    ///
    /// Starts from the wrapped model's response (s_B, D_B and diagnostics). At Station::midspan
    /// it reduces the forces and the tangent (s = Jᵀ s_B, D = Jᵀ D_B J), marks a bending column
    /// valid (or central) only when the shear column of the same plane is too (κ_y with γ_z,
    /// κ_z with γ_y), and refreshes the spectral diagnostics (refresh_spectrum). With
    /// DualAnchor::applied_strain and recorded faces it then adds the first-order shift
    /// D (e_macro − e_applied) from the faces the wrapped model was solved at to the macro
    /// faces, with g = κ_kin − κ_app:
    ///
    ///     s ← s + g (D_B,{:,1} − (L/2) D_B,{:,4})   at Station::face_b,
    ///     s ← s + g D_{:,1}                          at Station::midspan,
    ///
    /// (zero-based column indices, L the chord length of the faces). At face B the tangent is
    /// D_B with respect to e_B, in which the remap moves θ_y,B / L by −g and u_z,B / L by
    /// (L/2) g; at mid-span it changes only κ_y. The shift is not added when g is zero or not
    /// finite, or when it is not finite. strain_ref is not changed.
    ///
    /// With ConjugateOptions::upscaling = Upscaling::moments the response says so; otherwise it
    /// keeps what the wrapped model declares.
    ///
    /// \param width   section width [L]
    /// \param height  section height [L]
    /// \param h_pert  finite-difference step forwarded to the wrapped model
    /// \return the response at the station, anchored as the options say
    /// \throws fall_n::Error of kind usage at Station::midspan before the first drive()
    [[nodiscard]] SectionResponse response(double width, double height, double h_pert = 1.0e-6)
    {
        SectionResponse response;
        if (!midspan_station_() && !applied_anchor_()) {
            response = inner_.response(width, height, h_pert);
            record_local_forces_(response.forces, response.forces, response.forces);
        } else {
            auto station = station_response_(width, height, h_pert);
            record_local_forces_(station.face_b_forces, station.station_forces,
                                 station.response.forces);
            response = std::move(station.response);
        }
        if (options_.upscaling == Upscaling::moments) {
            response.upscaling = Upscaling::moments;
        }
        return response;
    }

    // ── Commit / rollback ────────────────────────────────────────────────

    /// Commits the wrapped model and promotes the secants of the last solve (Downscaling::dual)
    /// or the translation of face B and its secants (Downscaling::mixed).
    ///
    /// \throws fall_n::Error of kind usage, before anything is committed, when the secants need
    ///         the local moment of a solve that no response() followed and ConjugateOptions::width
    ///         or height is not positive and finite
    void commit()
    {
        if (dual_mode_() && dual_.has_trial_curvature && !dual_.has_trial_moment &&
            !has_section_size_()) {
            throw Error{ErrorKind::usage,
                        "fall_n::fe2::ConjugateLocal::commit: no response() followed the solve, so "
                        "the wrapper reads the local moment itself, at the section size, and "
                        "ConjugateOptions::width and height must be positive."};
        }
        inner_.commit();
        promote_secant_();
        mixed_.committed = mixed_.trial;
    }

    /// Reverts the wrapped model and drops the trial of the last solve; the secants in force
    /// are kept, and in Downscaling::mixed the translation of face B and its secants return to
    /// those of the last commit.
    void revert()
    {
        inner_.revert();
        dual_.has_trial_curvature = false;
        dual_.has_trial_moment = false;
        mixed_.trial = mixed_.committed;
    }

    /// Forwards the end of the step to the wrapped model.
    ///
    /// \param time  pseudo-time of the finished step
    void finish_step(double time) { inner_.finish_step(time); }

    /// Sets who commits the state of the wrapped model after every solve, and remembers the
    /// rule for the inner corrections, which restore the wrapped model.
    ///
    /// \param rule  solve::CommitRule::automatic to commit after every solve
    void set_commit_rule(solve::CommitRule rule)
    {
        commit_rule_ = rule;
        inner_.set_commit_rule(rule);
    }

    /// Last rule handed to set_commit_rule(), or the one a restore brought back.
    [[nodiscard]] solve::CommitRule commit_rule() const noexcept { return commit_rule_; }

    /// Captures the wrapped model's checkpoint, the dual and mixed bookkeeping, the last work
    /// sample and the commit rule.
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return checkpoint_type{inner_.checkpoint(), dual_, mixed_, work_, commit_rule_};
    }

    /// Restores a checkpoint of checkpoint().
    ///
    /// When the commit rule of the checkpoint differs from the rule in force, it becomes the
    /// rule of the wrapper and is set on the wrapped model too, whose own checkpoint may leave
    /// its rule out. The macro kinematics and the macro state are invalidated, so the next
    /// solve needs drive() and set_macro_state() again. The span length and the hold are kept.
    ///
    /// \param checkpoint  state to restore
    void restore(const checkpoint_type& checkpoint)
    {
        inner_.restore(checkpoint.inner);
        if (checkpoint.commit_rule != commit_rule_) {
            commit_rule_ = checkpoint.commit_rule;
            inner_.set_commit_rule(commit_rule_);
        }
        dual_ = checkpoint.dual;
        mixed_ = checkpoint.mixed;
        own_shift_.reset();
        work_ = checkpoint.work;
        has_macro_faces_ = false;
        has_macro_state_ = false;
    }

    // ── Observation ──────────────────────────────────────────────────────

    /// Macro element that the wrapped model belongs to, as the wrapped model reports it.
    [[nodiscard]] std::size_t element_id() const { return inner_.element_id(); }

    /// Forwards the end of the run to the wrapped model. Present only if the wrapped model has
    /// finalize.
    void finalize()
        requires requires(Inner& m) { m.finalize(); }
    {
        inner_.finalize();
    }
};

} // namespace fall_n::fe2
