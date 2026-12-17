// =============================================================================
//  Downscaling wrapper of the local model (CAMP-F1.7, tests T1, T3 and T4)
// =============================================================================
//
//  ConjugateDownscalingLocalModel wraps a local model of the FE2 loop and
//  selects the downscaling operator at run time: kinematic (the macro section
//  planes go through unchanged) or dual (the macro moment is controlled and
//  the curvature M / D_hat is imposed with the bounded local secant).
//
//  T1  Wrapper over local models without PETSc. Shut-off equal to the wrapped
//      model, consistent dual equal to kinematic, dual with a macro of half
//      the stiffness that returns the macro moment, bounds of the secant, and
//      a secant that is reverted on restore and promoted only on commit.
//      Includes the real two-way loop (MultiscaleAnalysis) with a test macro
//      solver.
//  T3  Algebra of the face-B remap. A zero shift is identical bit for bit,
//      and the sign of the translation correction is fixed against the
//      displacement field imposed by the boundary conditions.
//  T4  Identity of the sectional work recorder with an elastic wrapped model.
//
//  The first include is the new header, without a precompiled header, to
//  check that it stands on its own.
//
// =============================================================================

#include "src/reconstruction/ConjugateDownscalingLocalModel.hh"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "src/analysis/MultiscaleAnalysis.hh"
#include "src/analysis/MultiscaleCoordinator.hh"
#include "src/reconstruction/AffineSectionSubscaleModel.hh"

namespace {

using namespace fall_n;

using Vec6 = Eigen::Vector<double, 6>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (cond) {
        ++g_pass;
        std::cout << "  [PASS] " << msg << "\n";
    } else {
        ++g_fail;
        std::cout << "  [FAIL] " << msg << "\n";
    }
}

// Span length other than one, so that a missing factor L cannot hide. The
// stiffnesses are powers of two and the quotients come out exact.
constexpr double kLength = 0.4;
constexpr double kD0 = 4096.0;
constexpr double kWidth = 0.30;
constexpr double kHeight = 0.30;

[[nodiscard]] Mat6 section_stiffness(double bending_y)
{
    Vec6 d;
    d << 65536.0, bending_y, 8192.0, 16384.0, 16384.0, 1024.0;
    return d.asDiagonal();
}

struct Faces {
    fe2::SectionKinematics a{};
    fe2::SectionKinematics b{};
};

// Faces of a two-node span with face A clamped and generalized strain
// e = [eps, kappa_y, kappa_z, gamma_y, gamma_z, twist] at mid-span.
// Convention of the beam element (BeamElement::B_local):
// gamma_y = du_y/ds - theta_z,  gamma_z = du_z/ds + theta_y.
[[nodiscard]] Faces faces_from_strain(double length, const Vec6& e)
{
    Faces f;
    f.a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    f.b.centroid = Eigen::Vector3d{length, 0.0, 0.0};

    f.b.u_local[0] = length * e[0];
    f.b.theta_local[1] = length * e[1];
    f.b.theta_local[2] = length * e[2];
    f.b.theta_local[0] = length * e[5];
    f.b.u_local[1] = length * (e[3] + 0.5 * f.b.theta_local[2]);
    f.b.u_local[2] = length * (e[4] - 0.5 * f.b.theta_local[1]);

    for (auto* kin : {&f.a, &f.b}) {
        kin->eps_0 = e[0];
        kin->kappa_y = e[1];
        kin->kappa_z = e[2];
        kin->twist = e[5];
    }
    f.a.gamma_y = e[3] + 0.5 * f.b.theta_local[2];
    f.b.gamma_y = e[3] - 0.5 * f.b.theta_local[2];
    f.a.gamma_z = e[4] - 0.5 * f.b.theta_local[1];
    f.b.gamma_z = e[4] + 0.5 * f.b.theta_local[1];
    return f;
}

[[nodiscard]] fe2::MacroSectionState macro_state(const Vec6& e, const Mat6& stiffness)
{
    fe2::MacroSectionState state;
    state.strain = e;
    state.forces = stiffness * e;
    return state;
}

[[nodiscard]] Vec6 bending_strain(double kappa_y)
{
    Vec6 e = Vec6::Zero();
    e[1] = kappa_y;
    return e;
}

[[nodiscard]] std::vector<double> flatten(const fe2::SectionKinematics& kin)
{
    std::vector<double> v;
    v.insert(v.end(), kin.centroid.data(), kin.centroid.data() + 3);
    v.insert(v.end(), kin.u_local.data(), kin.u_local.data() + 3);
    v.insert(v.end(), kin.theta_local.data(), kin.theta_local.data() + 3);
    v.insert(v.end(), kin.R.data(), kin.R.data() + 9);
    for (const double x : {kin.eps_0, kin.kappa_y, kin.kappa_z, kin.gamma_y,
                           kin.gamma_z, kin.twist, kin.E, kin.nu, kin.G}) {
        v.push_back(x);
    }
    return v;
}

[[nodiscard]] bool bitwise_equal(const fe2::SectionKinematics& lhs,
                                 const fe2::SectionKinematics& rhs)
{
    const auto a = flatten(lhs);
    const auto b = flatten(rhs);
    return a.size() == b.size()
        && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

[[nodiscard]] bool close(double a, double b, double rel = 1.0e-13)
{
    return std::abs(a - b) <= rel * std::max({1.0e-300, std::abs(a), std::abs(b)});
}

[[nodiscard]] std::string hex(double x)
{
    std::ostringstream os;
    os << std::hexfloat << x;
    return os.str();
}

// =============================================================================
//  Test local model: elastic Timoshenko span in equilibrium
// =============================================================================
//
//  Returns the face-B resultants with the moment about the centroid of that
//  face, M_B = M_mid + V L / 2, which is what a continuum local model in
//  equilibrium returns. It has every optional member that MultiscaleAnalysis
//  detects and logs every call with its arguments.

struct ElasticSegmentResult {
    bool converged{true};
};

struct ElasticSegmentModel {
    struct checkpoint_type {
        fe2::SectionKinematics kin_a{};
        fe2::SectionKinematics kin_b{};
        bool auto_commit{true};
    };

    std::size_t parent_id{0};
    Mat6 stiffness{Mat6::Identity()};
    std::vector<std::string>* calls{nullptr};
    fe2::SectionKinematics kin_a{};
    fe2::SectionKinematics kin_b{};
    bool auto_commit{true};
    bool interior{false};
    // With true the tangent is in the face-B basis (derivative with respect
    // to q_B / L), as the boundary-reaction homogenizer returns it.
    bool face_b_tangent{false};

    void log(const std::string& entry) const
    {
        if (calls) {
            calls->push_back(entry);
        }
    }

    void update_kinematics(const fe2::SectionKinematics& a,
                           const fe2::SectionKinematics& b)
    {
        log("update_kinematics thyB=" + hex(b.theta_local[1]) + " uzB="
            + hex(b.u_local[2]) + " kyA=" + hex(a.kappa_y));
        kin_a = a;
        kin_b = b;
    }

    void update_macro_section_state(const fe2::MacroSectionState& state)
    {
        log("update_macro_section_state My=" + hex(state.forces[1]));
    }

    void set_tangent_computation_mode(fe2::TangentComputationMode mode)
    {
        log("set_tangent_computation_mode "
            + std::to_string(static_cast<int>(mode)));
    }

    void set_finite_difference_tangent_settings(
        fe2::HomogenizedTangentFiniteDifferenceSettings)
    {
        log("set_finite_difference_tangent_settings");
    }

    [[nodiscard]] bool uses_interior_kinematics() const { return interior; }

    [[nodiscard]] std::vector<double> kinematic_sample_stations() const
    {
        return {-1.0, 1.0};
    }

    void update_kinematics_profile(std::span<const fe2::SectionKinematics> kins)
    {
        log("update_kinematics_profile");
        kin_a = kins.front();
        kin_b = kins.back();
    }

    [[nodiscard]] ElasticSegmentResult solve_step(double time)
    {
        log("solve_step t=" + hex(time));
        return {};
    }

    [[nodiscard]] Vec6 midspan_strain() const
    {
        const double length = (kin_b.centroid - kin_a.centroid).norm();
        const Vec6 qa = fe2::section_face_generalized_dofs(kin_a);
        const Vec6 qb = fe2::section_face_generalized_dofs(kin_b);
        Vec6 e = (qb - qa) / length;
        e[3] -= 0.5 * (qa[2] + qb[2]);   // gamma_y = du_y/ds - theta_z
        e[4] += 0.5 * (qa[1] + qb[1]);   // gamma_z = du_z/ds + theta_y
        return e;
    }

    [[nodiscard]] Vec6 face_b_resultants() const
    {
        const double length = (kin_b.centroid - kin_a.centroid).norm();
        Vec6 s = stiffness * midspan_strain();
        const double vy = s[3];
        const double vz = s[4];
        s[1] += 0.5 * length * vz;
        s[2] -= 0.5 * length * vy;
        return s;
    }

    // Tangent of the span with respect to e_B = q_B / L with face A fixed:
    // D_B = J^-T K J^-1, with e_B = J e. It carries the term (L^2 / 4) kGA in
    // bending and the coupling (L / 2) kGA between bending and shear.
    [[nodiscard]] Mat6 reported_tangent() const
    {
        if (!face_b_tangent) {
            return stiffness;
        }
        const double length = (kin_b.centroid - kin_a.centroid).norm();
        Mat6 j_inv = Mat6::Identity();
        j_inv(3, 2) = -0.5 * length;
        j_inv(4, 1) = +0.5 * length;
        return j_inv.transpose() * stiffness * j_inv;
    }

    [[nodiscard]] fe2::SectionHomogenizedResponse
    section_response(double, double, double)
    {
        log("section_response");
        fe2::SectionHomogenizedResponse response;
        response.forces = face_b_resultants();
        response.tangent = reported_tangent();
        response.status = fe2::ResponseStatus::Ok;
        response.tangent_column_valid = {true, true, true, true, true, true};
        response.tangent_column_central = {true, true, true, true, true, true};
        fe2::refresh_section_operator_diagnostics(response);
        return response;
    }

    [[nodiscard]] Mat6 section_tangent(double, double, double)
    {
        return reported_tangent();
    }

    [[nodiscard]] Vec6 section_forces(double, double)
    {
        log("section_forces");
        return face_b_resultants();
    }

    void commit_state() { log("commit_state"); }
    void revert_state() { log("revert_state"); }
    void commit_trial_state() { log("commit_trial_state"); }
    void end_of_step(double time) { log("end_of_step t=" + hex(time)); }

    void set_auto_commit(bool enabled)
    {
        log(std::string{"set_auto_commit "} + (enabled ? "1" : "0"));
        auto_commit = enabled;
    }

    [[nodiscard]] checkpoint_type capture_checkpoint() const
    {
        log("capture_checkpoint");
        return {kin_a, kin_b, auto_commit};
    }

    void restore_checkpoint(const checkpoint_type& checkpoint)
    {
        log("restore_checkpoint thyB=" + hex(checkpoint.kin_b.theta_local[1]));
        kin_a = checkpoint.kin_a;
        kin_b = checkpoint.kin_b;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] std::size_t parent_element_id() const { return parent_id; }
};

using WrappedAffine =
    fe2::ConjugateDownscalingLocalModel<fe2::AffineSectionSubscaleModel>;
using WrappedSegment = fe2::ConjugateDownscalingLocalModel<ElasticSegmentModel>;

// =============================================================================
//  Compile-time checks: the wrapper exposes the same optional members as the
//  wrapped model (the same expressions as MultiscaleAnalysis)
// =============================================================================

template <typename T>
concept HasTangentMode = requires(T& lm, fe2::TangentComputationMode mode) {
    lm.set_tangent_computation_mode(mode);
};
template <typename T>
concept HasFdTangentSettings =
    requires(T& lm, fe2::HomogenizedTangentFiniteDifferenceSettings settings) {
        lm.set_finite_difference_tangent_settings(settings);
    };
template <typename T>
concept HasLayerKinematics =
    requires(T& lm, std::span<const fe2::SectionKinematics> kins) {
        { lm.uses_interior_kinematics() } -> std::convertible_to<bool>;
        { lm.kinematic_sample_stations() }
            -> std::convertible_to<std::vector<double>>;
        lm.update_kinematics_profile(kins);
    };
template <typename T>
concept HasMacroStateHook = requires(T& lm, const fe2::MacroSectionState& state) {
    lm.update_macro_section_state(state);
};

static_assert(fe2::LocalModelAdapter<ElasticSegmentModel>);
static_assert(fe2::LocalModelAdapter<WrappedAffine>);
static_assert(fe2::LocalModelAdapter<WrappedSegment>);

// Wrapped model without optional members: the wrapper has none either.
static_assert(!HasTangentMode<fe2::AffineSectionSubscaleModel>);
static_assert(!HasTangentMode<WrappedAffine>);
static_assert(!HasFdTangentSettings<WrappedAffine>);
static_assert(!HasLayerKinematics<WrappedAffine>);

// Wrapped model with all of them: the wrapper forwards all of them.
static_assert(HasTangentMode<ElasticSegmentModel>);
static_assert(HasFdTangentSettings<ElasticSegmentModel>);
static_assert(HasLayerKinematics<ElasticSegmentModel>);
static_assert(HasTangentMode<WrappedSegment>);
static_assert(HasFdTangentSettings<WrappedSegment>);
static_assert(HasLayerKinematics<WrappedSegment>);

// The declared exception: the macro state hook always exists.
static_assert(!HasMacroStateHook<fe2::AffineSectionSubscaleModel>);
static_assert(HasMacroStateHook<WrappedAffine>);
static_assert(HasMacroStateHook<WrappedSegment>);

// The result of solve_step keeps its type (and with it, result.converged).
static_assert(std::same_as<
    decltype(std::declval<WrappedAffine&>().solve_step(0.0)),
    fe2::AffineSectionSubscaleSolveResult>);
static_assert(std::same_as<
    decltype(std::declval<WrappedSegment&>().solve_step(0.0)),
    ElasticSegmentResult>);

// =============================================================================
//  Sequence of one local solve, as MultiscaleAnalysis does it
// =============================================================================

template <typename ModelT>
[[nodiscard]] fe2::SectionHomogenizedResponse
drive(ModelT& model, const Faces& faces, const fe2::MacroSectionState& state,
      double time = 0.0)
{
    model.update_kinematics(faces.a, faces.b);
    if constexpr (HasMacroStateHook<ModelT>) {
        model.update_macro_section_state(state);
    }
    [[maybe_unused]] const auto result = model.solve_step(time);
    return model.section_response(kWidth, kHeight, 1.0e-6);
}

[[nodiscard]] fe2::ConjugateDownscalingSettings dual_settings(double elastic)
{
    fe2::ConjugateDownscalingSettings settings;
    settings.mode = fe2::DownscalingOperator::Dual;
    settings.elastic_flexural_stiffness = elastic;
    settings.section_width = kWidth;
    settings.section_height = kHeight;
    return settings;
}

// =============================================================================
//  T1
// =============================================================================

void test_t1_shutoff_equals_inner()
{
    std::cout << "\n== T1: shut-off mode equal to the wrapped model ==\n";

    const Mat6 stiffness = section_stiffness(kD0);
    Vec6 bias;
    bias << 1.0, -2.0, 3.0, -4.0, 5.0, -6.0;

    fe2::AffineSectionSubscaleModel bare{3, stiffness, bias};
    WrappedAffine wrapped{fe2::AffineSectionSubscaleModel{3, stiffness, bias}};
    check(wrapped.downscaling_operator() == fe2::DownscalingOperator::Kinematic,
          "the default operator of the wrapper is the kinematic one");

    bool same = true;
    Vec6 e;
    e << 1.0e-4, 2.0e-3, -1.0e-3, 3.0e-4, -2.0e-4, 5.0e-4;
    for (int step = 1; step <= 4; ++step) {
        const Vec6 strain = static_cast<double>(step) * e;
        const auto faces = faces_from_strain(kLength, strain);
        // Deliberately inconsistent macro: in shut-off mode it must not matter.
        const auto state = macro_state(strain, 0.25 * stiffness);

        bare.set_auto_commit(false);
        wrapped.set_auto_commit(false);
        const auto cp_bare = bare.capture_checkpoint();
        const auto cp_wrapped = wrapped.capture_checkpoint();
        for (int iteration = 0; iteration < 2; ++iteration) {
            bare.restore_checkpoint(cp_bare);
            wrapped.restore_checkpoint(cp_wrapped);
            const auto r_bare = drive(bare, faces, state);
            const auto r_wrapped = drive(wrapped, faces, state);
            same = same
                && r_bare.forces == r_wrapped.forces
                && r_bare.tangent == r_wrapped.tangent
                && r_bare.strain_ref == r_wrapped.strain_ref
                && r_bare.status == r_wrapped.status;
        }
        bare.commit_trial_state();
        wrapped.commit_trial_state();
        bare.set_auto_commit(true);
        wrapped.set_auto_commit(true);
        bare.end_of_step(0.0);
        wrapped.end_of_step(0.0);
    }
    check(same, "response identical bit for bit to that of the bare wrapped model");
    check(bare.solve_calls() == wrapped.inner().solve_calls()
              && bare.commit_trial_calls()
                     == wrapped.inner().commit_trial_calls()
              && bare.end_of_step_calls()
                     == wrapped.inner().end_of_step_calls(),
          "the wrapped model receives the same number of solves, "
          "commits and step closures");
    check(wrapped.sectional_work_sample().applied_curvature
              == wrapped.sectional_work_sample().kinematic_curvature,
          "in shut-off mode the applied curvature is the kinematic one");
}

void test_t1_dual_consistent_equals_kinematic()
{
    std::cout << "\n== T1: dual with EI_e = D0 and a consistent macro moment ==\n";

    const Mat6 stiffness = section_stiffness(kD0);
    WrappedAffine kinematic{fe2::AffineSectionSubscaleModel{0, stiffness}};
    WrappedAffine dual{fe2::AffineSectionSubscaleModel{0, stiffness},
                       dual_settings(kD0)};

    double worst = 0.0;
    for (int step = 1; step <= 5; ++step) {
        // Curvatures that are not powers of two: the quotient M / D_hat is
        // rounded and the equality is required to machine precision.
        const Vec6 strain = bending_strain(1.0e-3 * step / 3.0);
        const auto faces = faces_from_strain(kLength, strain);
        const auto state = macro_state(strain, stiffness);
        const auto r_kin = drive(kinematic, faces, state);
        const auto r_dual = drive(dual, faces, state);
        kinematic.commit_trial_state();
        dual.commit_trial_state();
        worst = std::max(
            worst,
            (r_kin.forces - r_dual.forces).norm()
                / std::max(1.0e-300, r_kin.forces.norm()));
    }
    std::cout << "  [T1] largest relative difference of the resultants: " << worst
              << "\n";
    check(worst <= 8.0 * std::numeric_limits<double>::epsilon(),
          "the consistent dual matches the kinematic operator to machine "
          "precision");
    check(close(dual.secant_stiffness(), kD0),
          "the secant stays at the elastic stiffness");
}

void test_t1_dual_returns_macro_moment()
{
    std::cout << "\n== T1: dual with macro stiffness 0.5 D0 ==\n";

    const Mat6 local_stiffness = section_stiffness(kD0);
    const Mat6 macro_stiffness = section_stiffness(0.5 * kD0);
    WrappedAffine kinematic{fe2::AffineSectionSubscaleModel{0, local_stiffness}};
    WrappedAffine dual{fe2::AffineSectionSubscaleModel{0, local_stiffness},
                       dual_settings(kD0)};

    const Vec6 strain = bending_strain(1.0 / 256.0);
    const auto faces = faces_from_strain(kLength, strain);
    const auto state = macro_state(strain, macro_stiffness);
    const double macro_moment = state.forces[1];

    const auto r_kin = drive(kinematic, faces, state);
    const auto r_dual = drive(dual, faces, state);
    std::cout << "  [T1] M_macro " << macro_moment << ", kinematic "
              << r_kin.forces[1] << ", dual " << r_dual.forces[1] << "\n";
    check(close(r_dual.forces[1], macro_moment, 1.0e-15),
          "the dual operator returns the macro moment");
    check(close(r_kin.forces[1], 2.0 * macro_moment, 1.0e-15),
          "the kinematic operator returns twice as much");
    check(close(dual.sectional_work_sample().applied_curvature,
                0.5 * strain[1], 1.0e-15),
          "the curvature imposed by the dual operator is M_macro / D_hat");
    check(dual.sectional_work_sample().kinematic_curvature
              == kinematic.sectional_work_sample().kinematic_curvature,
          "the recorded kinematic curvature does not change with the operator");
}

void test_t1_secant_bounds()
{
    std::cout << "\n== T1: bounds of the secant ==\n";

    const auto settings = dual_settings(kD0);
    check(fe2::bounded_secant_flexural_stiffness(1.0e-3, 100.0 * kD0 * 1.0e-3,
                                            settings)
              == 25.0 * kD0,
          "ceiling at 25 EI_e");
    check(fe2::bounded_secant_flexural_stiffness(1.0e-3, 1.0e-3 * kD0 * 1.0e-3,
                                            settings)
              == 0.02 * kD0,
          "floor at 0.02 EI_e");
    check(fe2::bounded_secant_flexural_stiffness(0.0, 7.0, settings) == kD0,
          "zero curvature: elastic stiffness");
    check(fe2::bounded_secant_flexural_stiffness(
              1.0e-3, std::numeric_limits<double>::quiet_NaN(), settings)
              == kD0,
          "non-finite moment: elastic stiffness");
    check(close(fe2::bounded_secant_flexural_stiffness(-1.0e-3, 0.5 * kD0 * 1.0e-3,
                                                  settings),
                0.5 * kD0),
          "the secant is the absolute value of the quotient");

    // Through the wrapper: a wrapped model 100 times stiffer than the reference.
    WrappedAffine stiff{
        fe2::AffineSectionSubscaleModel{0, section_stiffness(100.0 * kD0)},
        dual_settings(kD0)};
    const Vec6 strain = bending_strain(1.0 / 256.0);
    const auto faces = faces_from_strain(kLength, strain);
    [[maybe_unused]] const auto r_stiff =
        drive(stiff, faces, macro_state(strain, section_stiffness(kD0)));
    stiff.commit_trial_state();
    check(stiff.secant_stiffness() == 25.0 * kD0,
          "the promoted secant is bounded at 25 EI_e");

    WrappedAffine soft{
        fe2::AffineSectionSubscaleModel{0, section_stiffness(kD0 / 1024.0)},
        dual_settings(kD0)};
    [[maybe_unused]] const auto r_soft =
        drive(soft, faces, macro_state(strain, section_stiffness(kD0)));
    soft.commit_trial_state();
    check(soft.secant_stiffness() == 0.02 * kD0,
          "the promoted secant is bounded at 0.02 EI_e");
}

void test_t1_secant_rollback_and_promotion()
{
    std::cout << "\n== T1: the secant is reverted on restore and promoted "
                 "on commit ==\n";

    // Local model with half the reference stiffness: the right secant is
    // 0.5 D0 and with it the dual operator returns the macro moment.
    WrappedAffine dual{
        fe2::AffineSectionSubscaleModel{0, section_stiffness(0.5 * kD0)},
        dual_settings(kD0)};
    const Mat6 macro_stiffness = section_stiffness(kD0);
    const Vec6 strain = bending_strain(1.0 / 256.0);
    const auto faces = faces_from_strain(kLength, strain);
    const auto state = macro_state(strain, macro_stiffness);

    dual.set_auto_commit(false);
    const auto cp0 = dual.capture_checkpoint();
    check(dual.secant_stiffness() == kD0, "initial secant equal to EI_e");

    const auto r_first = drive(dual, faces, state);
    const double applied_first =
        dual.sectional_work_sample().applied_curvature;
    check(dual.secant_stiffness() == kD0,
          "solving and homogenizing do not promote the secant");
    check(close(r_first.forces[1], 0.5 * state.forces[1], 1.0e-15),
          "with the initial secant the local model returns half the moment");

    dual.restore_checkpoint(cp0);
    const auto r_second = drive(dual, faces, state);
    check(dual.sectional_work_sample().applied_curvature == applied_first
              && r_second.forces == r_first.forces,
          "after a restore, the next iteration uses the same secant");

    dual.commit_trial_state();
    check(close(dual.secant_stiffness(), 0.5 * kD0, 1.0e-15),
          "on commit the secant becomes M_local / imposed curvature");
    const double promoted = dual.secant_stiffness();
    dual.commit_trial_state();
    check(dual.secant_stiffness() == promoted,
          "committing twice without a solve does not change the secant");

    const auto cp1 = dual.capture_checkpoint();
    const auto r_third = drive(dual, faces, state);
    check(close(r_third.forces[1], state.forces[1], 1.0e-15),
          "with the promoted secant the local model returns the macro moment");

    dual.restore_checkpoint(cp0);
    check(dual.secant_stiffness() == kD0,
          "restoring the earlier checkpoint brings back the earlier "
          "secant");
    dual.restore_checkpoint(cp1);
    check(dual.secant_stiffness() == promoted,
          "restoring the later checkpoint brings back the promoted one");

    [[maybe_unused]] const auto r_fourth = drive(dual, faces, state);
    dual.revert_state();
    dual.commit_trial_state();
    check(dual.secant_stiffness() == promoted,
          "revert_state discards the pending solve");
}

void test_t1_dual_misuse_is_reported()
{
    std::cout << "\n== T1: undefined uses of the dual operator ==\n";

    bool threw = false;
    try {
        WrappedAffine bad{fe2::AffineSectionSubscaleModel{0, section_stiffness(kD0)},
                          dual_settings(0.0)};
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "dual without a positive elastic stiffness: error on construction");

    threw = false;
    try {
        WrappedAffine dual{
            fe2::AffineSectionSubscaleModel{0, section_stiffness(kD0)},
            dual_settings(kD0)};
        const auto faces = faces_from_strain(kLength, bending_strain(1.0e-3));
        dual.update_kinematics(faces.a, faces.b);
        [[maybe_unused]] const auto r = dual.solve_step(0.0);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "dual without the macro section state: error on solve");

    threw = false;
    try {
        ElasticSegmentModel inner;
        inner.interior = true;
        WrappedSegment dual{inner, dual_settings(kD0)};
        const auto faces = faces_from_strain(kLength, bending_strain(1.0e-3));
        const std::array<fe2::SectionKinematics, 2> kins{faces.a, faces.b};
        dual.update_kinematics_profile(
            std::span<const fe2::SectionKinematics>{kins});
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "dual with layer kinematics: error");
}

// ── Real two-way loop with a test macro solver ──────────────────────────────

struct HarnessSolverCheckpoint {
    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};
};

struct HarnessSolver {
    using checkpoint_type = HarnessSolverCheckpoint;

    int committed_step{0};
    int trial_step{0};
    double committed_time{0.0};
    double trial_time{0.0};
    bool auto_commit{true};

    bool step()
    {
        if (auto_commit) {
            ++committed_step;
            committed_time += 1.0;
            trial_step = committed_step;
            trial_time = committed_time;
        } else {
            trial_step = committed_step + 1;
            trial_time = committed_time + 1.0;
        }
        return true;
    }

    [[nodiscard]] solve::StepVerdict step_n(int n)
    {
        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    [[nodiscard]] solve::StepVerdict step_to(double target)
    {
        while (time() + 1.0e-12 < target) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
        }
        return solve::StepVerdict::proceed;
    }

    void set_commit_rule(bool enabled)
    {
        auto_commit = enabled;
        if (enabled) {
            trial_step = committed_step;
            trial_time = committed_time;
        }
    }

    void commit()
    {
        committed_step = trial_step;
        committed_time = trial_time;
    }

    [[nodiscard]] checkpoint_type checkpoint() const
    {
        return {committed_step, trial_step, committed_time, trial_time,
                auto_commit};
    }

    void restore(const checkpoint_type& checkpoint)
    {
        committed_step = checkpoint.committed_step;
        trial_step = checkpoint.trial_step;
        committed_time = checkpoint.committed_time;
        trial_time = checkpoint.trial_time;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] double time() const noexcept
    {
        return auto_commit ? committed_time : trial_time;
    }

    [[nodiscard]] int num_steps() const noexcept
    {
        return auto_commit ? committed_step : trial_step;
    }

    [[nodiscard]] int converged_reason() const noexcept { return 4; }
    [[nodiscard]] int num_iter() const noexcept { return 1; }
    [[nodiscard]] double residual_norm() const noexcept { return 0.0; }
};

// Pure-bending macro with a fixed elastic law. It does not react to the
// injected response, so the force gate always compares against D_macro.
struct BendingBridge {
    HarnessSolver* solver{nullptr};
    Mat6 macro_stiffness{Mat6::Identity()};
    double curvature_per_step{1.0 / 256.0};
    std::optional<fe2::SectionHomogenizedResponse> injected{};

    [[nodiscard]] Vec6 strain() const
    {
        return bending_strain(curvature_per_step * solver->time());
    }

    [[nodiscard]] fe2::ElementKinematics
    extract_element_kinematics(std::size_t element_id) const
    {
        const auto faces = faces_from_strain(kLength, strain());
        fe2::ElementKinematics ek;
        ek.element_id = element_id;
        ek.kin_A = faces.a;
        ek.kin_B = faces.b;
        return ek;
    }

    [[nodiscard]] fe2::MacroSectionState
    extract_section_state(const fe2::CouplingSite& site) const
    {
        auto state = macro_state(strain(), macro_stiffness);
        state.site = site;
        return state;
    }

    void inject_response(const fe2::SectionHomogenizedResponse& response)
    {
        injected = response;
    }

    void clear_response(const fe2::CouplingSite&) { injected.reset(); }
};

struct LoopOutcome {
    std::vector<fe2::CouplingRegime> regimes{};
    std::vector<int> iterations{};
    std::vector<double> force_residuals{};
    std::vector<Vec6> injected_forces{};
    bool all_steps_ok{true};
};

template <typename LocalModelT>
[[nodiscard]] LoopOutcome run_two_way_loop(
    LocalModelT local_model,
    const Mat6& macro_stiffness,
    int steps,
    std::vector<LocalModelT>* final_models = nullptr)
{
    using ModelT = fe2::MultiscaleModel<BendingBridge, LocalModelT>;
    using AnalysisT = fe2::MultiscaleAnalysis<HarnessSolver, BendingBridge,
                                         LocalModelT>;

    HarnessSolver solver;
    ModelT model{BendingBridge{&solver, macro_stiffness}};
    model.register_local_model(
        fe2::CouplingSite{.macro_element_id = 0, .section_gp = 0, .xi = 0.0},
        std::move(local_model));

    AnalysisT analysis(
        solver,
        std::move(model),
        std::make_unique<fe2::IteratedTwoWayFE2>(3),
        std::make_unique<fe2::ForceAndTangentConvergence>(0.03, 0.03),
        std::make_unique<fe2::NoRelaxation>());
    analysis.set_coupling_start_step(1);
    analysis.set_section_dimensions(kWidth, kHeight);

    // The same policy as the column driver: if the exchange does not
    // close, the step advances through the hybrid window and the local
    // models evolve and commit under the final macro state.
    fe2::TwoWayFailureRecoveryPolicy recovery{};
    recovery.mode = fe2::TwoWayFailureRecoveryMode::HybridObservationWindow;
    recovery.max_hybrid_steps = 0;
    recovery.evolve_locals_in_hybrid = true;
    analysis.set_two_way_failure_recovery_policy(recovery);

    LoopOutcome out;
    out.all_steps_ok = analysis.initialize_local_models();
    for (int step = 0; step < steps; ++step) {
        const bool ok = analysis.step();
        out.all_steps_ok = out.all_steps_ok && ok;
        const auto& report = analysis.last_report();
        out.regimes.push_back(report.coupling_regime);
        out.iterations.push_back(report.iterations);
        out.force_residuals.push_back(report.max_force_residual_rel);
        const auto& injected = analysis.model().macro_bridge().injected;
        out.injected_forces.push_back(
            injected ? injected->forces : Vec6::Constant(-1.0));
    }
    if (final_models) {
        *final_models = std::move(analysis.model().local_models());
    }
    return out;
}

void test_t1_shutoff_inside_two_way_loop()
{
    std::cout << "\n== T1: shut-off inside the two-way loop "
                 "(MultiscaleAnalysis) ==\n";

    // Local model with half the macro stiffness: the exchange does not close
    // and the loop goes through strict iterations, restores and the hybrid
    // window.
    const Mat6 macro_stiffness = section_stiffness(kD0);
    const Mat6 local_stiffness = section_stiffness(0.5 * kD0);

    std::vector<std::string> bare_calls;
    ElasticSegmentModel bare;
    bare.stiffness = local_stiffness;
    bare.calls = &bare_calls;
    const auto bare_out = run_two_way_loop(bare, macro_stiffness, 3);

    std::vector<std::string> wrapped_calls;
    ElasticSegmentModel inner;
    inner.stiffness = local_stiffness;
    inner.calls = &wrapped_calls;
    const auto wrapped_out =
        run_two_way_loop(WrappedSegment{inner}, macro_stiffness, 3);

    std::cout << "  [T1] calls to the wrapped model: " << bare_calls.size()
              << " without the wrapper, " << wrapped_calls.size()
              << " with the wrapper in kinematic mode\n";
    check(!bare_calls.empty() && bare_calls == wrapped_calls,
          "the wrapped model receives the same calls, with the same "
          "arguments and in the same order");
    check(bare_out.regimes == wrapped_out.regimes
              && bare_out.iterations == wrapped_out.iterations
              && bare_out.force_residuals == wrapped_out.force_residuals
              && bare_out.injected_forces == wrapped_out.injected_forces,
          "identical regime, iterations, residual and injected response");

    // And with the affine wrapped model, which has no optional members.
    const auto affine_bare = run_two_way_loop(
        fe2::AffineSectionSubscaleModel{0, local_stiffness}, macro_stiffness, 3);
    const auto affine_wrapped = run_two_way_loop(
        WrappedAffine{fe2::AffineSectionSubscaleModel{0, local_stiffness}},
        macro_stiffness, 3);
    check(affine_bare.regimes == affine_wrapped.regimes
              && affine_bare.iterations == affine_wrapped.iterations
              && affine_bare.force_residuals == affine_wrapped.force_residuals
              && affine_bare.injected_forces == affine_wrapped.injected_forces,
          "affine wrapped model: identical loop with and without the wrapper");
}

void test_t1_dual_inside_two_way_loop()
{
    std::cout << "\n== T1: dual operator inside the two-way loop "
                 "(MultiscaleAnalysis) ==\n";

    const Mat6 macro_stiffness = section_stiffness(kD0);
    const Mat6 local_stiffness = section_stiffness(0.5 * kD0);

    std::vector<WrappedAffine> kinematic_models;
    const auto kinematic = run_two_way_loop(
        WrappedAffine{fe2::AffineSectionSubscaleModel{0, local_stiffness}},
        macro_stiffness, 3, &kinematic_models);

    std::vector<WrappedAffine> dual_models;
    const auto dual = run_two_way_loop(
        WrappedAffine{fe2::AffineSectionSubscaleModel{0, local_stiffness},
                      dual_settings(kD0)},
        macro_stiffness, 3, &dual_models);

    for (std::size_t i = 0; i < dual.regimes.size(); ++i) {
        std::cout << "  [T1] step " << (i + 1) << ": kinematic "
                  << to_string(kinematic.regimes[i]) << " (res_F "
                  << kinematic.force_residuals[i] << "), dual "
                  << to_string(dual.regimes[i]) << " (res_F "
                  << dual.force_residuals[i] << ", iterations "
                  << dual.iterations[i] << ")\n";
    }

    check(kinematic.all_steps_ok && dual.all_steps_ok,
          "the three steps advance with both operators");
    check(kinematic.regimes
              == std::vector<fe2::CouplingRegime>(
                     3, fe2::CouplingRegime::HybridObservationWindow),
          "kinematic: the local model returns half the moment and no step "
          "closes the exchange");
    // The secant starts at EI_e = D0 and the local model is 0.5 D0. Within
    // the first step the iterations restore the checkpoint and the secant
    // does not change, so the step does not close. The hybrid window commits
    // and promotes the secant to 0.5 D0, and from the second step on the
    // local model returns the macro moment: the force gate closes by
    // construction.
    check(dual.regimes
              == std::vector<fe2::CouplingRegime>{
                     fe2::CouplingRegime::HybridObservationWindow,
                     fe2::CouplingRegime::StrictTwoWay,
                     fe2::CouplingRegime::StrictTwoWay},
          "dual: the first step goes through the window and the next ones close");
    check(dual.force_residuals[0] > 0.03
              && dual.force_residuals[1] <= 1.0e-12
              && dual.force_residuals[2] <= 1.0e-12,
          "dual: the force residual drops to zero once the secant is promoted");
    check(dual_models.size() == 1
              && close(dual_models[0].secant_stiffness(), 0.5 * kD0),
          "dual: the final secant is the stiffness of the local model");
    const double macro_moment_last = kD0 * 3.0 / 256.0;
    check(close(dual.injected_forces[2][1], macro_moment_last),
          "dual: the moment injected at the last step is the macro one");
}

// =============================================================================
//  T3
// =============================================================================

// Shear distortion of the span at mid-span, measured on the displacement
// field that the boundary conditions impose on the faces
// (section_displacement_at): gamma_xz = d u_x / d z + d u_z / d x.
[[nodiscard]] double midspan_shear_distortion(const fe2::SectionKinematics& a,
                                              const fe2::SectionKinematics& b)
{
    const double h = 0.1;
    const auto dux_dz = [&](const fe2::SectionKinematics& kin) {
        return (fe2::section_displacement_at(kin, 0.0, +h)[0]
                - fe2::section_displacement_at(kin, 0.0, -h)[0]) / (2.0 * h);
    };
    const double length = (b.centroid - a.centroid).norm();
    const double duz_dx = (fe2::section_displacement_at(b, 0.0, 0.0)[2]
                           - fe2::section_displacement_at(a, 0.0, 0.0)[2]) / length;
    return 0.5 * (dux_dz(a) + dux_dz(b)) + duz_dx;
}

void test_t3_remap_algebra()
{
    std::cout << "\n== T3: algebra of the face-B remap ==\n";

    Vec6 e;
    e << 1.0e-4, 2.0e-3, -1.0e-3, 3.0e-4, -2.0e-4, 5.0e-4;
    auto faces = faces_from_strain(kLength, e);
    // Face A in motion and a negative zero, which adding 0.0 would change.
    faces.a.u_local = Eigen::Vector3d{1.0e-5, -2.0e-5, 3.0e-5};
    faces.a.theta_local = Eigen::Vector3d{-1.0e-4, 2.0e-4, 3.0e-4};
    faces.b.u_local[1] = -0.0;
    faces.b.E = 30000.0;
    faces.b.G = 12500.0;
    faces.b.nu = 0.2;

    const double length = (faces.b.centroid - faces.a.centroid).norm();
    const double k_kin =
        (faces.b.theta_local[1] - faces.a.theta_local[1]) / length;

    // (1) Zero shift.
    const auto same = fe2::remap_faces_to_curvature_y(faces.a, faces.b, k_kin);
    check(!same.remapped && same.rotation_shift == 0.0,
          "d = 0: no remap");
    check(bitwise_equal(same.kin_B, faces.b),
          "d = 0: kin_B identical bit for bit");
    check(bitwise_equal(same.kin_A, faces.a),
          "d = 0: kin_A identical bit for bit");
    check(same.applied_curvature == k_kin && same.kinematic_curvature == k_kin
              && same.length == length,
          "d = 0: recorded curvatures and length");

    // (2) General remap.
    const double target = 3.0 * k_kin + 1.0e-3;
    const auto out = fe2::remap_faces_to_curvature_y(faces.a, faces.b, target);
    const double d = length * (target - k_kin);
    check(out.remapped && out.rotation_shift == d,
          "d = L (kappa_dual - kappa_kin)");
    check(close(out.kin_B.theta_local[1] - faces.b.theta_local[1], d, 1.0e-12),
          "theta_y of face B grows by d");
    check(close(out.kin_B.u_local[2] - faces.b.u_local[2],
                -0.5 * length * d, 1.0e-12),
          "u_z of face B drops by L d / 2");
    check(close(out.applied_curvature, target, 1.0e-14),
          "the resulting chord curvature is the requested one");

    check(std::memcmp(out.kin_A.u_local.data(), faces.a.u_local.data(),
                      3 * sizeof(double)) == 0
              && std::memcmp(out.kin_A.theta_local.data(),
                             faces.a.theta_local.data(),
                             3 * sizeof(double)) == 0
              && out.kin_A.centroid == faces.a.centroid
              && out.kin_A.R == faces.a.R,
          "the section plane of face A does not change, bit for bit");
    check(std::memcmp(&out.kin_B.u_local[0], &faces.b.u_local[0],
                      2 * sizeof(double)) == 0
              && std::memcmp(&out.kin_B.theta_local[0],
                             &faces.b.theta_local[0], sizeof(double)) == 0
              && std::memcmp(&out.kin_B.theta_local[2],
                             &faces.b.theta_local[2], sizeof(double)) == 0
              && out.kin_B.centroid == faces.b.centroid
              && out.kin_B.R == faces.b.R,
          "of face B only theta_y and u_z change");

    // Sign of the translation correction, against the displacement field
    // of the faces.
    const double gamma_before = midspan_shear_distortion(faces.a, faces.b);
    const double gamma_after = midspan_shear_distortion(out.kin_A, out.kin_B);
    std::cout << "  [T3] mid-span distortion: before " << gamma_before
              << ", after " << gamma_after << ", d = " << d << "\n";
    check(std::abs(gamma_after - gamma_before) <= 1.0e-12 * std::abs(d),
          "the mid-span shear distortion is kept");
    auto wrong_sign = out.kin_B;
    wrong_sign.u_local[2] = faces.b.u_local[2] + 0.5 * length * d;
    const double gamma_wrong = midspan_shear_distortion(out.kin_A, wrong_sign);
    check(close(gamma_wrong - gamma_before, d, 1.0e-10),
          "with the opposite sign the distortion would change by d");

    // Generalized strain samples carried by the faces.
    const double dk = target - k_kin;
    check(close(out.kin_A.kappa_y - faces.a.kappa_y, dk, 1.0e-12)
              && close(out.kin_B.kappa_y - faces.b.kappa_y, dk, 1.0e-12),
          "kappa_y of both faces shifts by the curvature "
          "difference");
    check(std::abs((out.kin_A.gamma_z + out.kin_B.gamma_z)
                   - (faces.a.gamma_z + faces.b.gamma_z))
              <= 1.0e-12 * std::abs(d),
          "the mean gamma_z of the faces is kept");
    check(out.kin_A.eps_0 == faces.a.eps_0 && out.kin_B.eps_0 == faces.b.eps_0
              && out.kin_A.kappa_z == faces.a.kappa_z
              && out.kin_B.kappa_z == faces.b.kappa_z
              && out.kin_A.gamma_y == faces.a.gamma_y
              && out.kin_B.gamma_y == faces.b.gamma_y
              && out.kin_A.twist == faces.a.twist
              && out.kin_B.twist == faces.b.twist
              && out.kin_B.E == faces.b.E && out.kin_B.G == faces.b.G
              && out.kin_B.nu == faces.b.nu,
          "the other samples and the properties do not change");

    // (3) Degenerate cases.
    auto coincident = faces;
    coincident.b.centroid = coincident.a.centroid;
    const auto no_span =
        fe2::remap_faces_to_curvature_y(coincident.a, coincident.b, target);
    check(!no_span.remapped && bitwise_equal(no_span.kin_B, coincident.b),
          "coincident faces: no remap");
    const auto not_finite = fe2::remap_faces_to_curvature_y(
        faces.a, faces.b, std::numeric_limits<double>::quiet_NaN());
    check(!not_finite.remapped && bitwise_equal(not_finite.kin_B, faces.b),
          "non-finite curvature: no remap");
}

// =============================================================================
//  T4
// =============================================================================

struct WorkTotals {
    double sectional_span{0.0};   // sum of L dW_sec
    double local_face_b{0.0};     // sum of dW_loc
    double exchanged{0.0};        // sum of |L dW_sec|, scale of the rounding
    double face_a_motion{0.0};
    int fresh_steps{0};
    int steps{0};
};

// Equality to machine precision of two accumulated works. The scale is the
// work exchanged along the history, not the final balance, which in a cyclic
// history can be much smaller.
[[nodiscard]] bool same_work(double lhs, double rhs, const WorkTotals& totals)
{
    return totals.exchanged > 0.0
        && std::abs(lhs - rhs) <= 1.0e-13 * totals.exchanged;
}

template <typename ModelT>
[[nodiscard]] fe2::SectionalWorkState accepted_step(
    ModelT& model, const Mat6& macro_stiffness, const Vec6& strain)
{
    const auto faces = faces_from_strain(kLength, strain);
    const auto state = macro_state(strain, macro_stiffness);
    [[maybe_unused]] const auto response = drive(model, faces, state);
    model.commit_trial_state();
    model.end_of_step(0.0);

    fe2::SectionalWorkState out;
    out.macro_strain = state.strain;
    out.macro_forces = state.forces;
    out.local = model.sectional_work_sample();
    return out;
}

template <typename ModelT>
[[nodiscard]] WorkTotals run_work_history(
    ModelT& model,
    const Mat6& macro_stiffness,
    const std::vector<Vec6>& history)
{
    WorkTotals totals;
    // Unloaded state, as initialize_local_models() leaves it.
    auto previous = accepted_step(model, macro_stiffness, Vec6::Zero());
    for (const auto& strain : history) {
        const auto current = accepted_step(model, macro_stiffness, strain);
        const auto dw = fe2::sectional_work_increment(previous, current);
        totals.sectional_span += dw.sectional_span;
        totals.local_face_b += dw.local_face_b;
        totals.exchanged += std::abs(dw.sectional_span);
        totals.face_a_motion = std::max(totals.face_a_motion, dw.face_a_motion);
        totals.fresh_steps += dw.local_fresh ? 1 : 0;
        ++totals.steps;
        previous = current;
    }
    return totals;
}

// Loading, unloading and reversal with growing amplitude.
[[nodiscard]] std::vector<Vec6> cyclic_history(const Vec6& direction)
{
    std::vector<Vec6> history;
    for (const double factor :
         {0.3, 0.7, 1.0, 0.4, -0.2, -0.9, -1.3, -0.5, 0.6, 1.7, 1.1}) {
        history.push_back(factor * direction);
    }
    return history;
}

void test_t4_recorder_identity()
{
    std::cout << "\n== T4: identity of the sectional work recorder ==\n";

    const Mat6 stiffness = section_stiffness(kD0);

    // (a) Affine wrapped model. It does not carry the transport moment
    //     V L / 2, so the history has no shear: axial, two bendings and
    //     torsion.
    {
        Vec6 direction;
        direction << 1.0e-4, 2.0e-3, -1.0e-3, 0.0, 0.0, 5.0e-4;
        WrappedAffine model{fe2::AffineSectionSubscaleModel{0, stiffness}};
        const auto totals =
            run_work_history(model, stiffness, cyclic_history(direction));
        std::cout << "  [T4] affine, no shear: W_loc " << totals.local_face_b
                  << ", L W_sec " << totals.sectional_span << "\n";
        check(same_work(totals.local_face_b, totals.sectional_span, totals),
              "affine wrapped model: W_loc = L W_sec to machine precision");
        check(totals.face_a_motion == 0.0,
              "face A is at rest and its term is zero");
        check(totals.fresh_steps == totals.steps,
              "every step carries a new local solve");
    }

    // (b) Elastic span in equilibrium, general history with shear. The
    //     face-B resultants carry the moment about its centroid and the
    //     identity holds with the six components.
    {
        Vec6 direction;
        direction << 1.0e-4, 2.0e-3, -1.0e-3, 3.0e-4, -2.0e-4, 5.0e-4;
        ElasticSegmentModel inner;
        inner.stiffness = stiffness;
        WrappedSegment model{inner};
        const auto totals =
            run_work_history(model, stiffness, cyclic_history(direction));
        std::cout << "  [T4] span in equilibrium, with shear: W_loc "
                  << totals.local_face_b << ", L W_sec "
                  << totals.sectional_span << "\n";
        check(same_work(totals.local_face_b, totals.sectional_span, totals),
              "span in equilibrium: W_loc = L W_sec to machine precision");
    }

    // (c) What the recorder measures with the dual operator. Macro of half
    //     the stiffness and local model of stiffness D0: the dual operator
    //     imposes half the curvature with the same moment, and the local
    //     work is half.
    {
        WrappedAffine model{fe2::AffineSectionSubscaleModel{0, stiffness},
                            dual_settings(kD0)};
        const auto totals = run_work_history(
            model, section_stiffness(0.5 * kD0),
            cyclic_history(bending_strain(1.0 / 256.0)));
        std::cout << "  [T4] dual, macro of half the stiffness: W_loc "
                  << totals.local_face_b << ", L W_sec "
                  << totals.sectional_span << ", ratio "
                  << totals.local_face_b / totals.sectional_span << "\n";
        check(same_work(totals.local_face_b, 0.5 * totals.sectional_span,
                        totals),
              "dual: the local boundary work is half the sectional one");
    }

    // (d) The recorder always measures with the face-B resultants, so the
    //     station chosen for the hand-up to the macro scale does not change
    //     it.
    {
        Vec6 direction;
        direction << 1.0e-4, 2.0e-3, -1.0e-3, 3.0e-4, -2.0e-4, 5.0e-4;
        ElasticSegmentModel inner;
        inner.stiffness = stiffness;
        inner.face_b_tangent = true;
        fe2::ConjugateDownscalingSettings settings;
        settings.station = fe2::SectionStation::MidSpan;
        WrappedSegment model{inner, settings};
        const auto totals =
            run_work_history(model, stiffness, cyclic_history(direction));
        check(same_work(totals.local_face_b, totals.sectional_span, totals),
              "with the station at mid-span the identity of the recorder "
              "does not change");
    }
}

// =============================================================================
//  Station of the resultants and of the tangent
// =============================================================================
//
//  The boundary-reaction homogenizer returns the face-B resultants, with the
//  moment about its centroid, and the tangent with respect to q_B / L. The
//  two-node macro element reads both at its only section, at mid-span. The
//  wrapper reduces one description to the other with S = J^T S_B and
//  D = J^T D_B J.

[[nodiscard]] double relative_gap(const Mat6& a, const Mat6& b)
{
    return (a - b).norm() / std::max(1.0e-300, b.norm());
}

[[nodiscard]] double relative_gap(const Vec6& a, const Vec6& b)
{
    return (a - b).norm() / std::max(1.0e-300, b.norm());
}

void test_station_algebra()
{
    std::cout << "\n== Station: algebra of the reduction to mid-span ==\n";

    const Mat6 stiffness = section_stiffness(kD0);
    Vec6 strain;
    strain << 1.0e-4, 2.0e-3, -1.0e-3, 3.0e-4, -2.0e-4, 5.0e-4;
    const auto faces = faces_from_strain(kLength, strain);

    // e_B = J e is what the faces impose.
    const Mat6 jacobian = fe2::midspan_station_transport(kLength);
    const Vec6 face_strain =
        (fe2::section_face_generalized_dofs(faces.b)
         - fe2::section_face_generalized_dofs(faces.a)) / kLength;
    check(relative_gap(Vec6{jacobian * strain}, face_strain) <= 1.0e-15,
          "J e is the relative motion of face B per unit length");

    ElasticSegmentModel segment;
    segment.stiffness = stiffness;
    segment.face_b_tangent = true;
    segment.update_kinematics(faces.a, faces.b);

    const Vec6 midspan_forces = stiffness * strain;
    const Vec6 face_forces = segment.face_b_resultants();
    std::cout << "  [station] M_y at face B " << face_forces[1]
              << ", at mid-span " << midspan_forces[1]
              << ", V_z L / 2 = " << 0.5 * kLength * face_forces[4] << "\n";
    check(!close(face_forces[1], midspan_forces[1], 1.0e-3),
          "with shear the moment of face B is not the mid-span one");
    check(relative_gap(fe2::reduce_resultants_to_midspan(face_forces, kLength),
                       midspan_forces) <= 1.0e-15,
          "J^T S_B returns the mid-span resultants");

    const Mat6 face_tangent = segment.reported_tangent();
    const double shear_z = stiffness(4, 4);
    std::cout << "  [station] bending in the face-B basis "
              << face_tangent(1, 1) << " against EI " << stiffness(1, 1)
              << ", bending-shear coupling " << face_tangent(1, 4) << "\n";
    check(close(face_tangent(1, 1),
                stiffness(1, 1) + 0.25 * kLength * kLength * shear_z, 1.0e-14),
          "the face-B tangent carries EI + (L^2 / 4) kGA in bending");
    check(close(face_tangent(1, 4), 0.5 * kLength * shear_z, 1.0e-14),
          "and the coupling (L / 2) kGA between bending and shear");
    check(relative_gap(fe2::reduce_tangent_to_midspan(face_tangent, kLength),
                       stiffness) <= 1.0e-14,
          "J^T D_B J returns the section stiffness");
    check(relative_gap(Vec6{face_tangent * face_strain}, face_forces)
              <= 1.0e-14,
          "the face-B tangent is the derivative of its resultants");
}

void test_station_wrapper()
{
    std::cout << "\n== Station: what the wrapper hands up to the macro scale ==\n";

    const Mat6 stiffness = section_stiffness(kD0);
    Vec6 strain;
    strain << 1.0e-4, 2.0e-3, -1.0e-3, 3.0e-4, -2.0e-4, 5.0e-4;
    const auto faces = faces_from_strain(kLength, strain);
    const auto state = macro_state(strain, stiffness);

    ElasticSegmentModel inner;
    inner.stiffness = stiffness;
    inner.face_b_tangent = true;

    // By default the station is face B and the response goes through unchanged.
    {
        ElasticSegmentModel bare = inner;
        WrappedSegment wrapped{inner};
        check(wrapped.section_station() == fe2::SectionStation::FaceB,
              "the default station is face B");
        const auto r_bare = drive(bare, faces, state);
        const auto r_wrapped = drive(wrapped, faces, state);
        check(r_bare.forces == r_wrapped.forces
                  && r_bare.tangent == r_wrapped.tangent,
              "with face B the response is identical bit for bit to that of "
              "the wrapped model");
        check(wrapped.sectional_work_sample().returned_forces
                  == wrapped.sectional_work_sample().local_forces,
              "and the resultants handed up are those of face B");
        check(wrapped.section_forces(kWidth, kHeight) == r_bare.forces
                  && wrapped.section_tangent(kWidth, kHeight) == r_bare.tangent,
              "section_forces and section_tangent do not change either");
    }

    // Mid-span: resultants and tangent of the section.
    {
        fe2::ConjugateDownscalingSettings settings;
        settings.station = fe2::SectionStation::MidSpan;
        WrappedSegment wrapped{inner, settings};
        const auto response = drive(wrapped, faces, state);
        const Vec6 midspan_forces = stiffness * strain;
        check(relative_gap(response.forces, midspan_forces) <= 1.0e-15,
              "mid-span: the resultants handed up are those of the section");
        check(relative_gap(response.tangent, stiffness) <= 1.0e-14,
              "mid-span: the tangent handed up is that of the section");
        check(std::abs(response.tangent_symmetry_error) <= 1.0e-12,
              "the operator diagnostics are recomputed after the reduction");
        const auto& sample = wrapped.sectional_work_sample();
        ElasticSegmentModel reference = inner;
        reference.update_kinematics(faces.a, faces.b);
        check(sample.local_forces == reference.face_b_resultants(),
              "the recorder keeps the face-B resultants");
        check(sample.returned_forces == response.forces,
              "and records the ones handed up separately");
        check(relative_gap(wrapped.section_forces(kWidth, kHeight),
                           midspan_forces) <= 1.0e-15
                  && relative_gap(wrapped.section_tangent(kWidth, kHeight),
                                  stiffness) <= 1.0e-14,
              "section_forces and section_tangent carry the same reduction");
    }

    // Undefined uses.
    {
        fe2::ConjugateDownscalingSettings settings;
        settings.station = fe2::SectionStation::MidSpan;

        bool threw = false;
        try {
            WrappedSegment wrapped{inner, settings};
            [[maybe_unused]] const auto r =
                wrapped.section_response(kWidth, kHeight, 1.0e-6);
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(threw, "mid-span without earlier kinematics: error");

        threw = false;
        try {
            ElasticSegmentModel layered = inner;
            layered.interior = true;
            WrappedSegment wrapped{layered, settings};
            const std::array<fe2::SectionKinematics, 2> kins{faces.a, faces.b};
            wrapped.update_kinematics_profile(
                std::span<const fe2::SectionKinematics>{kins});
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(threw, "mid-span with layer kinematics: error");
    }
}

void test_station_dual()
{
    std::cout << "\n== Station: which moment the dual operator controls ==\n";

    // Local model of stiffness D0, macro of half the bending stiffness,
    // history with shear. The remap keeps the mid-span distortion, so the
    // local shear does not change with the imposed curvature.
    const Mat6 local_stiffness = section_stiffness(kD0);
    const Mat6 macro_stiffness = section_stiffness(0.5 * kD0);
    Vec6 strain = Vec6::Zero();
    strain[1] = 1.0 / 256.0;      // kappa_y
    strain[4] = 1.0 / 16384.0;    // gamma_z: V_z L / 2 = M_macro / 40
    const auto faces = faces_from_strain(kLength, strain);
    const auto state = macro_state(strain, macro_stiffness);
    const double macro_moment = state.forces[1];
    const double transport = 0.5 * kLength * local_stiffness(4, 4) * strain[4];

    ElasticSegmentModel inner;
    inner.stiffness = local_stiffness;
    inner.face_b_tangent = true;

    // Mid-span: the controlled moment is the conjugate of the curvature.
    {
        auto settings = dual_settings(kD0);
        settings.station = fe2::SectionStation::MidSpan;
        WrappedSegment dual{inner, settings};
        const auto response = drive(dual, faces, state);
        const auto& sample = dual.sectional_work_sample();
        std::cout << "  [station] dual at mid-span: M_macro "
                  << macro_moment << ", handed up " << response.forces[1]
                  << ", face B " << sample.local_forces[1] << "\n";
        check(close(response.forces[1], macro_moment, 1.0e-14),
              "mid-span: the dual operator returns the macro moment with "
              "shear present");
        check(close(sample.local_forces[1], macro_moment + transport, 1.0e-14),
              "and the moment of face B ends at M_macro + V L / 2");
        check(close(response.forces[4], state.forces[4], 1.0e-14),
              "the shear does not change with the remap");
        dual.commit_trial_state();
        check(close(dual.secant_stiffness(), kD0, 1.0e-14),
              "the promoted secant is the bending stiffness of the local model");
    }

    // Face B: the dual operator matches the moment of face B and the mid-span
    // one is off by V L / 2. The secant mixes bending and shear and the
    // substitution converges linearly with ratio (V L / 2) / M.
    {
        WrappedSegment dual{inner, dual_settings(kD0)};
        double returned = 0.0;
        for (int step = 0; step < 16; ++step) {
            const auto response = drive(dual, faces, state);
            returned = response.forces[1];
            dual.commit_trial_state();
        }
        const auto& sample = dual.sectional_work_sample();
        const double midspan_moment =
            fe2::reduce_resultants_to_midspan(sample.local_forces, kLength)[1];
        std::cout << "  [station] dual at face B after 16 steps: handed up "
                  << returned << ", mid-span " << midspan_moment
                  << ", M_macro " << macro_moment << "\n";
        check(close(returned, macro_moment, 1.0e-12),
              "face B: the dual operator brings the moment of face B to the "
              "macro moment");
        check(close(midspan_moment, macro_moment - transport, 1.0e-12),
              "and the mid-span one ends at M_macro - V L / 2");
        check(!close(dual.secant_stiffness(), kD0, 1.0e-3),
              "the face-B secant is not the bending stiffness of the local model");
    }
}

// =============================================================================
//  Incremental form of the dual operator
// =============================================================================
//
//  Test local model with history: bilinear bending with kinematic hardening
//  in M_y and the other components elastic. It solves from the committed
//  state, like a real local model, so commit, revert and restore matter.

struct BilinearBending {
    double stiffness{kD0};
    double yield_moment{4.0};
    double hardening_ratio{0.125};   // plastic stiffness / elastic stiffness

    struct State {
        double plastic_curvature{0.0};
        double back_moment{0.0};
    };

    struct Outcome {
        State state{};
        double moment{0.0};
        double tangent{0.0};
    };

    [[nodiscard]] Outcome respond(const State& from, double curvature) const
    {
        const double hardening =
            hardening_ratio * stiffness / (1.0 - hardening_ratio);
        Outcome out;
        out.state = from;
        const double trial = stiffness * (curvature - from.plastic_curvature);
        const double relative = trial - from.back_moment;
        const double overshoot = std::abs(relative) - yield_moment;
        if (overshoot <= 0.0) {
            out.moment = trial;
            out.tangent = stiffness;
            return out;
        }
        const double sign = relative > 0.0 ? 1.0 : -1.0;
        const double flow = overshoot / (stiffness + hardening);
        out.state.plastic_curvature += sign * flow;
        out.state.back_moment += sign * hardening * flow;
        out.moment = trial - sign * stiffness * flow;
        out.tangent = hardening_ratio * stiffness;
        return out;
    }
};

struct BilinearBendingResult {
    bool converged{true};
};

struct BilinearBendingModel {
    struct checkpoint_type {
        BilinearBending::State committed{};
        BilinearBending::State trial{};
        fe2::SectionKinematics kin_a{};
        fe2::SectionKinematics kin_b{};
        double moment{0.0};
        double tangent{0.0};
        bool auto_commit{true};
    };

    BilinearBending law{};
    Mat6 elastic{section_stiffness(kD0)};
    BilinearBending::State committed{};
    BilinearBending::State trial{};
    fe2::SectionKinematics kin_a{};
    fe2::SectionKinematics kin_b{};
    double moment{0.0};
    double tangent{kD0};
    bool auto_commit{true};
    int solves{0};     // solve counter, outside the checkpoint

    void update_kinematics(const fe2::SectionKinematics& a,
                           const fe2::SectionKinematics& b)
    {
        kin_a = a;
        kin_b = b;
    }

    [[nodiscard]] Vec6 midspan_strain() const
    {
        const double length = (kin_b.centroid - kin_a.centroid).norm();
        const Vec6 qa = fe2::section_face_generalized_dofs(kin_a);
        const Vec6 qb = fe2::section_face_generalized_dofs(kin_b);
        Vec6 e = (qb - qa) / length;
        e[3] -= 0.5 * (qa[2] + qb[2]);
        e[4] += 0.5 * (qa[1] + qb[1]);
        return e;
    }

    [[nodiscard]] BilinearBendingResult solve_step(double)
    {
        const auto outcome = law.respond(committed, midspan_strain()[1]);
        trial = outcome.state;
        moment = outcome.moment;
        tangent = outcome.tangent;
        if (auto_commit) {
            committed = trial;
        }
        ++solves;
        return {};
    }

    [[nodiscard]] Vec6 section_forces(double, double)
    {
        Vec6 s = elastic * midspan_strain();
        s[1] = moment;
        return s;
    }

    [[nodiscard]] Mat6 section_tangent(double, double, double)
    {
        Mat6 d = elastic;
        d(1, 1) = tangent;
        return d;
    }

    [[nodiscard]] fe2::SectionHomogenizedResponse
    section_response(double width, double height, double h_pert)
    {
        fe2::SectionHomogenizedResponse response;
        response.forces = section_forces(width, height);
        response.tangent = section_tangent(width, height, h_pert);
        response.status = fe2::ResponseStatus::Ok;
        response.tangent_column_valid = {true, true, true, true, true, true};
        response.tangent_column_central = {true, true, true, true, true, true};
        fe2::refresh_section_operator_diagnostics(response);
        return response;
    }

    void commit_state() { committed = trial; }
    void revert_state() { trial = committed; }
    void commit_trial_state() { committed = trial; }
    void end_of_step(double) {}
    void set_auto_commit(bool enabled) { auto_commit = enabled; }

    [[nodiscard]] checkpoint_type capture_checkpoint() const
    {
        return {committed, trial, kin_a, kin_b, moment, tangent, auto_commit};
    }

    void restore_checkpoint(const checkpoint_type& checkpoint)
    {
        committed = checkpoint.committed;
        trial = checkpoint.trial;
        kin_a = checkpoint.kin_a;
        kin_b = checkpoint.kin_b;
        moment = checkpoint.moment;
        tangent = checkpoint.tangent;
        auto_commit = checkpoint.auto_commit;
    }

    [[nodiscard]] std::size_t parent_element_id() const { return 0; }
};

static_assert(fe2::LocalModelAdapter<BilinearBendingModel>);
using WrappedBilinear = fe2::ConjugateDownscalingLocalModel<BilinearBendingModel>;
static_assert(fe2::LocalModelAdapter<WrappedBilinear>);
static_assert(std::same_as<
    decltype(std::declval<WrappedBilinear&>().solve_step(0.0)),
    BilinearBendingResult>);

[[nodiscard]] fe2::ConjugateDownscalingSettings incremental_settings(
    double elastic, int max_solves = 1, double tolerance = 1.0e-3)
{
    auto settings = dual_settings(elastic);
    settings.dual_form = fe2::DualForm::Incremental;
    settings.incremental_max_solves = max_solves;
    settings.incremental_moment_tolerance = tolerance;
    return settings;
}

struct MacroPoint {
    double curvature{0.0};
    double moment{0.0};
};

// Macro history of a bilinear section: loading up to four times the yield
// curvature, unloading to an exact zero moment and reversal up to yield in
// the opposite direction.
struct MacroHistory {
    std::vector<MacroPoint> points{};
    std::size_t zero_moment_index{0};
    double residual_curvature{0.0};
};

[[nodiscard]] MacroHistory bilinear_macro_history(const BilinearBending& law)
{
    const double yield_curvature = law.yield_moment / law.stiffness;
    std::vector<double> curvatures;
    for (int i = 1; i <= 16; ++i) {
        curvatures.push_back(0.25 * i * yield_curvature);     // up to 4 kappa_y
    }
    BilinearBending::State state;
    for (const double k : curvatures) {
        state = law.respond(state, k).state;
    }
    const double peak_curvature = curvatures.back();
    const double peak_moment =
        law.respond(BilinearBending::State{}, peak_curvature).moment;
    // Elastic unloading: zero moment at kappa_max - M_max / EI.
    const double residual = peak_curvature - peak_moment / law.stiffness;
    for (int i = 1; i <= 4; ++i) {
        curvatures.push_back(
            peak_curvature + 0.25 * i * (residual - peak_curvature));
    }
    const std::size_t zero_index = curvatures.size() - 1;
    for (int i = 1; i <= 12; ++i) {
        curvatures.push_back(residual - 0.25 * i * yield_curvature);
    }

    MacroHistory history;
    history.zero_moment_index = zero_index;
    history.residual_curvature = residual;
    BilinearBending::State walk;
    for (const double k : curvatures) {
        const auto outcome = law.respond(walk, k);
        walk = outcome.state;
        history.points.push_back({k, outcome.moment});
    }
    return history;
}

// One accepted one-way step: the macro scale hands down its curvature and
// its moment.
template <typename ModelT>
[[nodiscard]] double accepted_macro_step(ModelT& model, const MacroPoint& point)
{
    const auto faces = faces_from_strain(kLength, bending_strain(point.curvature));
    fe2::MacroSectionState state;
    state.strain = bending_strain(point.curvature);
    state.forces = Vec6::Zero();
    state.forces[1] = point.moment;
    const auto response = drive(model, faces, state);
    model.commit_trial_state();
    model.end_of_step(0.0);
    return response.forces[1];
}

void test_incremental_stiffness_bounds()
{
    std::cout << "\n== Incremental: bounds of the incremental secant ==\n";

    const auto settings = incremental_settings(kD0);
    check(fe2::bounded_incremental_flexural_stiffness(1.0e-3, 0.5 * kD0 * 1.0e-3,
                                                 kD0, settings)
              == 0.5 * kD0,
          "positive quotient within the bounds");
    check(fe2::bounded_incremental_flexural_stiffness(-1.0e-3, -0.5 * kD0 * 1.0e-3,
                                                 kD0, settings)
              == 0.5 * kD0,
          "the quotient is signed: unloading with a positive stiffness");
    check(fe2::bounded_incremental_flexural_stiffness(1.0e-3, -1.0, kD0, settings)
              == 0.02 * kD0,
          "negative quotient (softening): floor");
    check(fe2::bounded_incremental_flexural_stiffness(1.0e-3, 100.0 * kD0 * 1.0e-3,
                                                 kD0, settings)
              == 25.0 * kD0,
          "ceiling at 25 EI_e");
    check(fe2::bounded_incremental_flexural_stiffness(0.0, 1.0, 0.25 * kD0,
                                                 settings)
              == 0.25 * kD0,
          "zero curvature increment: keeps the previous one");
    check(fe2::bounded_incremental_flexural_stiffness(0.0, 1.0, 0.0, settings)
              == kD0,
          "without a previous one: elastic stiffness");
}

void test_incremental_keeps_residual_curvature()
{
    std::cout << "\n== Incremental: residual curvature at the moment crossing "
                 "==\n";

    // Local model and macro with the same law. The kinematic operator is
    // exact, and serves as the reference of what a correct dual operator must
    // reproduce.
    const BilinearBending law;
    const auto history = bilinear_macro_history(law);
    const auto& zero = history.points[history.zero_moment_index];
    std::cout << "  [incremental] macro moment at the crossing " << zero.moment
              << ", residual curvature " << history.residual_curvature << "\n";
    check(std::abs(zero.moment) <= 1.0e-12 * law.yield_moment,
          "the macro history goes through zero moment with a residual curvature");

    WrappedBilinear secant{BilinearBendingModel{}, dual_settings(kD0)};
    WrappedBilinear incremental{BilinearBendingModel{},
                                incremental_settings(kD0)};

    double secant_curvature_at_zero = 0.0;
    double secant_moment_at_zero = 0.0;
    double incremental_curvature_at_zero = 0.0;
    double incremental_moment_at_zero = 0.0;
    double worst_unloading_defect = 0.0;
    double worst_defect = 0.0;
    int steps_off = 0;
    for (std::size_t i = 0; i < history.points.size(); ++i) {
        const auto& point = history.points[i];
        const double m_secant = accepted_macro_step(secant, point);
        const double m_incremental = accepted_macro_step(incremental, point);
        const double defect =
            std::abs(m_incremental - point.moment) / law.yield_moment;
        worst_defect = std::max(worst_defect, defect);
        if (defect > 1.0e-10) {
            ++steps_off;
        }
        if (i > 15 && i <= history.zero_moment_index) {
            worst_unloading_defect = std::max(worst_unloading_defect, defect);
        }
        if (i == history.zero_moment_index) {
            secant_curvature_at_zero =
                secant.sectional_work_sample().applied_curvature;
            secant_moment_at_zero = m_secant;
            incremental_curvature_at_zero =
                incremental.sectional_work_sample().applied_curvature;
            incremental_moment_at_zero = m_incremental;
        }
    }
    std::cout << "  [incremental] at the crossing: total secant imposes "
              << secant_curvature_at_zero << " and returns "
              << secant_moment_at_zero << "; incremental imposes "
              << incremental_curvature_at_zero << " and returns "
              << incremental_moment_at_zero << "\n";
    std::cout << "  [incremental] largest defect / M_y " << worst_defect
              << ", steps with a defect " << steps_off << " of "
              << history.points.size() << "\n";

    check(std::abs(secant_curvature_at_zero)
              < 0.25 * std::abs(history.residual_curvature),
          "the total secant erases the residual curvature at the crossing");
    check(std::abs(secant_moment_at_zero) > 0.5 * law.yield_moment,
          "and the local model returns a moment of the order of the yield "
          "moment where the macro scale asks for zero");
    check(close(incremental_curvature_at_zero, history.residual_curvature,
                1.0e-10),
          "the incremental form reaches the crossing with the residual curvature");
    check(std::abs(incremental_moment_at_zero) <= 1.0e-10 * law.yield_moment,
          "and returns a zero moment");
    check(worst_unloading_defect <= 1.0e-10,
          "the elastic unloading closes the moment at every step (elastic "
          "predictor at the reversal)");
    check(steps_off <= 4,
          "with one substitution per step the defect only shows in the steps "
          "that follow a change of stiffness");
}

void test_incremental_inner_corrections()
{
    std::cout << "\n== Incremental: inner corrections ==\n";

    const BilinearBending law;
    const auto history = bilinear_macro_history(law);

    WrappedBilinear dual{BilinearBendingModel{},
                         incremental_settings(kD0, 6, 1.0e-12)};
    BilinearBendingModel reference;      // direct kinematic path

    double worst_defect = 0.0;
    double worst_curvature_gap = 0.0;
    double worst_state_gap = 0.0;
    int max_inner = 0;
    int extra_solves = 0;
    for (const auto& point : history.points) {
        const double moment = accepted_macro_step(dual, point);
        const auto faces =
            faces_from_strain(kLength, bending_strain(point.curvature));
        reference.update_kinematics(faces.a, faces.b);
        [[maybe_unused]] const auto r = reference.solve_step(0.0);

        const auto& sample = dual.sectional_work_sample();
        worst_defect = std::max(
            worst_defect, std::abs(moment - point.moment) / law.yield_moment);
        worst_curvature_gap = std::max(
            worst_curvature_gap,
            std::abs(sample.applied_curvature - point.curvature));
        worst_state_gap = std::max(
            worst_state_gap,
            std::abs(dual.inner().committed.plastic_curvature
                     - reference.committed.plastic_curvature));
        max_inner = std::max(max_inner, sample.inner_solves);
        extra_solves += sample.inner_solves - 1;
    }
    std::cout << "  [incremental] with corrections: largest defect / M_y "
              << worst_defect << ", solves per step up to " << max_inner
              << ", extra in total " << extra_solves << "\n";
    check(worst_defect <= 1.0e-10,
          "with inner corrections the moment closes at every step");
    check(worst_curvature_gap <= 1.0e-12,
          "and the imposed curvature is the macro one (same law at both "
          "scales)");
    check(worst_state_gap <= 1.0e-12,
          "the committed state of the local model does not accumulate the trials");
    check(max_inner > 1 && max_inner <= 6,
          "the trials are only spent where the stiffness changes");
    check(dual.inner().solves
              == static_cast<int>(history.points.size()) + extra_solves,
          "the wrapped model receives one solve per trial");
}

void test_incremental_rollback_and_first_step()
{
    std::cout << "\n== Incremental: first step, restore and commit ==\n";

    const BilinearBending law;
    const double yield_curvature = law.yield_moment / law.stiffness;

    // In the elastic range and with EI_e equal to the local stiffness, the
    // first incremental step is the kinematic one.
    {
        WrappedBilinear kinematic{BilinearBendingModel{}};
        WrappedBilinear dual{BilinearBendingModel{},
                             incremental_settings(kD0)};
        const MacroPoint point{0.5 * yield_curvature, 0.5 * law.yield_moment};
        const double m_kin = accepted_macro_step(kinematic, point);
        const double m_dual = accepted_macro_step(dual, point);
        check(close(m_kin, m_dual, 1.0e-15)
                  && close(dual.sectional_work_sample().applied_curvature,
                           point.curvature, 1.0e-15),
              "in the elastic range the incremental form matches the "
              "kinematic operator");
    }

    // A restore brings back the accepted state and the next iteration
    // repeats the same trial. A commit advances the accepted state.
    {
        WrappedBilinear dual{BilinearBendingModel{},
                             incremental_settings(kD0)};
        [[maybe_unused]] const double m0 = accepted_macro_step(
            dual, MacroPoint{0.5 * yield_curvature, 0.5 * law.yield_moment});

        dual.set_auto_commit(false);
        const auto checkpoint = dual.capture_checkpoint();
        const MacroPoint next{0.75 * yield_curvature, 0.75 * law.yield_moment};
        const auto faces =
            faces_from_strain(kLength, bending_strain(next.curvature));
        fe2::MacroSectionState state;
        state.strain = bending_strain(next.curvature);
        state.forces = Vec6::Zero();
        state.forces[1] = next.moment;

        const auto r_first = drive(dual, faces, state);
        const double applied_first =
            dual.sectional_work_sample().applied_curvature;
        dual.restore_checkpoint(checkpoint);
        const auto r_second = drive(dual, faces, state);
        check(dual.sectional_work_sample().applied_curvature == applied_first
                  && r_second.forces == r_first.forces,
              "after a restore, the next iteration imposes the same "
              "curvature");

        // Without a commit, another macro moment starts from the same
        // accepted state.
        dual.restore_checkpoint(checkpoint);
        fe2::MacroSectionState other = state;
        other.forces[1] = 0.625 * law.yield_moment;
        [[maybe_unused]] const auto r_other = drive(dual, faces, other);
        check(close(dual.sectional_work_sample().applied_curvature,
                    0.625 * yield_curvature, 1.0e-14),
              "the increment starts from the last accepted state, not from "
              "the last trial");
    }

    bool threw = false;
    try {
        auto settings = incremental_settings(kD0);
        settings.incremental_max_solves = 0;
        WrappedBilinear bad{BilinearBendingModel{}, settings};
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "fewer than one solve per step: error on construction");
}

// =============================================================================
//  Anchor of the law the dual operator hands up to the macro scale
// =============================================================================

void test_anchor_algebra()
{
    std::cout << "\n== Anchor: law handed up by the dual operator ==\n";

    // Linear local model of stiffness D0 and macro of half the stiffness.
    // The dual operator imposes half the curvature. With the anchor at the
    // applied strain, the law handed up takes at the macro curvature the
    // value the local model would give there, which is the moment of the
    // kinematic operator.
    const Mat6 local_stiffness = section_stiffness(kD0);
    const Mat6 macro_stiffness = section_stiffness(0.5 * kD0);
    const Vec6 strain = bending_strain(1.0 / 256.0);
    const auto faces = faces_from_strain(kLength, strain);
    const auto state = macro_state(strain, macro_stiffness);
    const double macro_moment = state.forces[1];

    WrappedAffine kinematic{fe2::AffineSectionSubscaleModel{0, local_stiffness}};
    WrappedAffine unanchored{fe2::AffineSectionSubscaleModel{0, local_stiffness},
                             dual_settings(kD0)};
    auto settings = dual_settings(kD0);
    settings.dual_anchor = fe2::DualAnchor::AppliedStrain;
    WrappedAffine anchored{fe2::AffineSectionSubscaleModel{0, local_stiffness},
                           settings};
    check(unanchored.dual_anchor() == fe2::DualAnchor::MacroStrain,
          "the default anchor is the macro strain");

    const auto r_kin = drive(kinematic, faces, state);
    const auto r_free = drive(unanchored, faces, state);
    const auto r_anchored = drive(anchored, faces, state);
    const auto& sample = anchored.sectional_work_sample();
    std::cout << "  [anchor] M_macro " << macro_moment << ", dual without anchor "
              << r_free.forces[1] << ", with anchor " << r_anchored.forces[1]
              << ", kinematic " << r_kin.forces[1] << "\n";
    check(close(r_free.forces[1], macro_moment, 1.0e-15),
          "without the anchor the dual operator hands up the macro moment");
    check(close(r_anchored.forces[1], r_kin.forces[1], 1.0e-14),
          "with the anchor it hands up the moment the local model gives at "
          "the macro curvature");
    check(close(sample.station_forces[1], macro_moment, 1.0e-15),
          "the moment the dual operator controls is still the unshifted "
          "local one");
    check(sample.returned_forces == r_anchored.forces,
          "the recorder records what was handed up separately");
    check(r_anchored.tangent == r_free.tangent,
          "the anchor does not touch the tangent");
    anchored.commit_trial_state();
    check(close(anchored.secant_stiffness(), kD0, 1.0e-15),
          "the secant is promoted with the unshifted moment");

    // In kinematic mode the option does nothing.
    fe2::ConjugateDownscalingSettings kinematic_settings;
    kinematic_settings.dual_anchor = fe2::DualAnchor::AppliedStrain;
    WrappedAffine kinematic_flag{
        fe2::AffineSectionSubscaleModel{0, local_stiffness}, kinematic_settings};
    const auto r_flag = drive(kinematic_flag, faces, state);
    check(r_flag.forces == r_kin.forces && r_flag.tangent == r_kin.tangent,
          "in kinematic mode the anchor plays no part");
}

void test_anchor_inside_two_way_loop()
{
    std::cout << "\n== Anchor: force gate of the two-way loop ==\n";

    // The case of T1: a macro that does not react and a local model of half
    // the stiffness. Without the anchor the dual operator closes the gate by
    // construction from the second step on. With the anchor the gate sees
    // the curvature gap and gives the residual of the kinematic operator.
    const Mat6 macro_stiffness = section_stiffness(kD0);
    const Mat6 local_stiffness = section_stiffness(0.5 * kD0);

    const auto kinematic = run_two_way_loop(
        WrappedAffine{fe2::AffineSectionSubscaleModel{0, local_stiffness}},
        macro_stiffness, 3);
    auto settings = dual_settings(kD0);
    settings.dual_anchor = fe2::DualAnchor::AppliedStrain;
    const auto anchored = run_two_way_loop(
        WrappedAffine{fe2::AffineSectionSubscaleModel{0, local_stiffness},
                      settings},
        macro_stiffness, 3);

    double worst = 0.0;
    for (std::size_t i = 0; i < anchored.regimes.size(); ++i) {
        std::cout << "  [anchor] step " << (i + 1) << ": kinematic res_F "
                  << kinematic.force_residuals[i] << ", dual with anchor "
                  << to_string(anchored.regimes[i]) << " res_F "
                  << anchored.force_residuals[i] << "\n";
        worst = std::max(worst,
                         std::abs(anchored.force_residuals[i]
                                  - kinematic.force_residuals[i]));
    }
    check(anchored.all_steps_ok, "the three steps advance");
    check(anchored.regimes
              == std::vector<fe2::CouplingRegime>(
                     3, fe2::CouplingRegime::HybridObservationWindow),
          "with the anchor the dual operator no longer closes the gate by "
          "construction");
    check(worst <= 1.0e-12,
          "and the force residual is that of the kinematic operator");
}

// Reacting macro with one degree of freedom: the coupled section, of length
// L, in series with an elastic spring. The total rotation is imposed. The
// equilibrium is M = k (Theta - L kappa) with M given by the injected affine
// law M_ref + D (kappa - kappa_ref), as the two-way loop builds it (kappa_ref
// is the macro curvature of the previous trial).
struct SeriesPath {
    std::vector<double> curvature{};         // accepted macro curvature
    std::vector<double> moment{};            // accepted macro moment
    std::vector<double> applied{};           // curvature imposed on the local model
    int max_iterations{0};
    bool converged{true};
};

template <typename ModelT>
[[nodiscard]] SeriesPath run_series_loop(ModelT model,
                                         const std::vector<double>& rotations)
{
    constexpr double spring = 8192.0;
    constexpr int max_iterations = 60;
    const double scale = 4.0 / kD0;           // yield curvature

    SeriesPath path;
    double law_moment = 0.0;
    double law_tangent = kD0;
    double law_curvature = 0.0;

    model.set_auto_commit(false);
    for (const double theta : rotations) {
        const auto step_start = model.capture_checkpoint();
        double kappa = 0.0;
        double moment = 0.0;
        double previous = std::numeric_limits<double>::quiet_NaN();
        int iteration = 0;
        bool closed = false;
        for (; iteration < max_iterations; ++iteration) {
            kappa = (spring * theta - law_moment + law_tangent * law_curvature)
                / (law_tangent + spring * kLength);
            moment = law_moment + law_tangent * (kappa - law_curvature);
            if (iteration > 0 && std::abs(kappa - previous) <= 1.0e-13 * scale) {
                closed = true;
                break;
            }
            previous = kappa;

            model.restore_checkpoint(step_start);
            const auto faces =
                faces_from_strain(kLength, bending_strain(kappa));
            fe2::MacroSectionState state;
            state.strain = bending_strain(kappa);
            state.forces = Vec6::Zero();
            state.forces[1] = moment;
            const auto response = drive(model, faces, state);
            law_moment = response.forces[1];
            law_tangent = response.tangent(1, 1);
            law_curvature = kappa;
        }
        path.converged = path.converged && closed;
        path.max_iterations = std::max(path.max_iterations, iteration);
        model.commit_trial_state();
        model.end_of_step(0.0);
        path.curvature.push_back(kappa);
        path.moment.push_back(moment);
        path.applied.push_back(
            model.sectional_work_sample().applied_curvature);
    }
    return path;
}

[[nodiscard]] double worst_gap(const std::vector<double>& a,
                               const std::vector<double>& b)
{
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    return worst;
}

void test_anchor_fixed_point()
{
    std::cout << "\n== Anchor: fixed point of the loop with a reacting macro "
                 "==\n";

    const BilinearBending law;
    const double yield_curvature = law.yield_moment / law.stiffness;

    // Imposed total rotation: loading up to several times yield, unloading
    // and reversal. The step does not coincide with yield.
    std::vector<double> rotations;
    const double increment = 2.3e-4;
    for (int i = 1; i <= 16; ++i) {
        rotations.push_back(increment * i);
    }
    for (int i = 1; i <= 28; ++i) {
        rotations.push_back(increment * (16 - i));
    }

    const auto kinematic =
        run_series_loop(WrappedBilinear{BilinearBendingModel{}}, rotations);

    auto exact_settings = incremental_settings(kD0, 8, 1.0e-13);
    exact_settings.dual_anchor = fe2::DualAnchor::AppliedStrain;
    const auto anchored_exact = run_series_loop(
        WrappedBilinear{BilinearBendingModel{}, exact_settings}, rotations);

    auto single_settings = incremental_settings(kD0);
    single_settings.dual_anchor = fe2::DualAnchor::AppliedStrain;
    const auto anchored_single = run_series_loop(
        WrappedBilinear{BilinearBendingModel{}, single_settings}, rotations);

    const auto free_exact = run_series_loop(
        WrappedBilinear{BilinearBendingModel{},
                        incremental_settings(kD0, 8, 1.0e-13)},
        rotations);

    const double peak_curvature = *std::max_element(
        kinematic.curvature.begin(), kinematic.curvature.end());
    std::cout << "  [anchor] kinematic: peak curvature "
              << peak_curvature / yield_curvature
              << " times the yield curvature, up to " << kinematic.max_iterations
              << " iterations per step\n";

    const double exact_moment_gap =
        worst_gap(anchored_exact.moment, kinematic.moment) / law.yield_moment;
    const double exact_curvature_gap =
        worst_gap(anchored_exact.curvature, kinematic.curvature)
        / yield_curvature;
    const double exact_scale_gap =
        worst_gap(anchored_exact.applied, anchored_exact.curvature)
        / yield_curvature;
    const double single_moment_gap =
        worst_gap(anchored_single.moment, kinematic.moment) / law.yield_moment;
    const double single_scale_gap =
        worst_gap(anchored_single.applied, anchored_single.curvature)
        / yield_curvature;
    const double free_moment_gap =
        worst_gap(free_exact.moment, kinematic.moment) / law.yield_moment;
    const double free_scale_gap =
        worst_gap(free_exact.applied, free_exact.curvature) / yield_curvature;

    std::cout << "  [anchor] dual with anchor and corrections: moment at "
              << exact_moment_gap
              << " M_y from the kinematic one, macro curvature at "
              << exact_curvature_gap << " kappa_y, gap between the scales "
              << exact_scale_gap << " kappa_y, up to "
              << anchored_exact.max_iterations << " iterations\n";
    std::cout << "  [anchor] dual with anchor, one substitution: moment at "
              << single_moment_gap << " M_y, gap between the scales "
              << single_scale_gap << " kappa_y, up to "
              << anchored_single.max_iterations << " iterations\n";
    std::cout << "  [anchor] dual without anchor, with corrections: moment at "
              << free_moment_gap << " M_y, gap between the scales "
              << free_scale_gap << " kappa_y, up to "
              << free_exact.max_iterations << " iterations\n";

    check(kinematic.converged && peak_curvature > 2.0 * yield_curvature,
          "the kinematic loop closes at every step and the history enters "
          "the plastic range");
    check(anchored_exact.converged,
          "the dual loop with the anchor closes at every step");
    check(exact_moment_gap <= 1.0e-8 && exact_curvature_gap <= 1.0e-8,
          "with the anchor and corrections the dual operator reaches the "
          "fixed point of the kinematic one");
    check(exact_scale_gap <= 1.0e-8,
          "and at that fixed point both scales have the same curvature");
    check(anchored_single.converged && single_moment_gap <= 0.10,
          "with one substitution per step the loop with the anchor closes "
          "and stays close to the kinematic one");
    check(free_moment_gap > 0.05,
          "without the anchor the macro scale integrates the local tangent "
          "and departs from the kinematic one");
    check(free_scale_gap > 0.05,
          "and the curvature gap between the scales does not close");
}

// =============================================================================
//  Hold of the dual operator (kinematic warm-up)
// =============================================================================

void test_dual_hold()
{
    std::cout << "\n== Hold of the dual operator: kinematic warm-up ==\n";

    const BilinearBending law;
    const auto history = bilinear_macro_history(law);
    const double yield_curvature = law.yield_moment / law.stiffness;

    auto macro_point_state = [](const MacroPoint& point) {
        fe2::MacroSectionState state;
        state.strain = bending_strain(point.curvature);
        state.forces = Vec6::Zero();
        state.forces[1] = point.moment;
        return state;
    };

    // (a) Held, it is the kinematic operator, call for call, even though the
    // dual operator has the anchor and allows four solves per step.
    auto held_settings = incremental_settings(kD0, 4, 1.0e-6);
    held_settings.dual_anchor = fe2::DualAnchor::AppliedStrain;
    WrappedBilinear kinematic{BilinearBendingModel{}};
    WrappedBilinear held{BilinearBendingModel{}, held_settings};
    held.set_dual_hold(true);
    kinematic.set_dual_hold(true);
    check(held.dual_hold(), "the hold is recorded in dual mode");
    check(!kinematic.dual_hold(), "and does not apply in kinematic mode");

    bool same_faces = true;
    bool same_response = true;
    bool tracks_macro = true;
    for (const auto& point : history.points) {
        const auto faces =
            faces_from_strain(kLength, bending_strain(point.curvature));
        const auto state = macro_point_state(point);
        const auto from_kinematic = drive(kinematic, faces, state);
        const auto from_held = drive(held, faces, state);
        same_faces = same_faces
            && bitwise_equal(kinematic.inner().kin_a, held.inner().kin_a)
            && bitwise_equal(kinematic.inner().kin_b, held.inner().kin_b);
        same_response = same_response
            && (from_kinematic.forces.array() == from_held.forces.array()).all()
            && (from_kinematic.tangent.array()
                    == from_held.tangent.array()).all();
        const auto& sample = held.sectional_work_sample();
        tracks_macro = tracks_macro
            && sample.applied_curvature == sample.kinematic_curvature
            && sample.inner_solves == 1;
        kinematic.commit_trial_state();
        kinematic.end_of_step(0.0);
        held.commit_trial_state();
        held.end_of_step(0.0);
    }
    check(same_faces, "held, it hands the local model the same faces as the "
                      "kinematic operator");
    check(same_response, "and returns the same resultants and the same "
                         "tangent");
    check(tracks_macro, "the imposed curvature is the macro one");
    check(held.inner().solves == kinematic.inner().solves,
          "one local solve per step although four are allowed");

    // (b) On release, the dual map starts from the kinematic state. The local
    // and the macro laws are the same and the release falls on the plastic
    // branch, of constant stiffness, so the dual operator must be exact from
    // its first step.
    WrappedBilinear released{BilinearBendingModel{}, incremental_settings(kD0)};
    const std::size_t release_at = 10;
    double worst_defect = 0.0;
    double worst_gap = 0.0;
    for (std::size_t i = 0; i < 16; ++i) {
        released.set_dual_hold(i < release_at);
        const auto& point = history.points[i];
        const double moment = accepted_macro_step(released, point);
        if (i >= release_at) {
            worst_defect = std::max(
                worst_defect,
                std::abs(moment - point.moment) / law.yield_moment);
            worst_gap = std::max(
                worst_gap,
                std::abs(released.sectional_work_sample().applied_curvature
                         - point.curvature) / yield_curvature);
        }
    }
    std::cout << "  [hold] after release: moment defect / M_y "
              << worst_defect << ", curvature gap / kappa_y "
              << worst_gap << "\n";
    check(!released.dual_hold(), "the hold is released");
    check(worst_defect <= 1.0e-10,
          "released on the plastic branch, the dual operator returns the "
          "macro moment from its first step");
    check(worst_gap <= 1.0e-10, "with the macro curvature");

    // (c) Without the hold, the same dual operator lags behind in the steps
    // that follow yield. That is what the hold avoids in the warm-up.
    WrappedBilinear unheld{BilinearBendingModel{}, incremental_settings(kD0)};
    double unheld_worst = 0.0;
    for (std::size_t i = 0; i < release_at; ++i) {
        const auto& point = history.points[i];
        const double moment = accepted_macro_step(unheld, point);
        unheld_worst = std::max(
            unheld_worst, std::abs(moment - point.moment) / law.yield_moment);
    }
    check(unheld_worst > 1.0e-3,
          "without the hold the one-substitution dual operator lags behind "
          "at yield");

    // (d) The hold is a driving input: a rollback does not change it.
    const auto checkpoint = released.capture_checkpoint();
    released.set_dual_hold(true);
    released.restore_checkpoint(checkpoint);
    check(released.dual_hold(), "a rollback does not release the hold");

    // (e) Held, it does not require the macro moment.
    WrappedBilinear bare{BilinearBendingModel{}, incremental_settings(kD0)};
    bare.set_dual_hold(true);
    const auto faces = faces_from_strain(kLength, bending_strain(1.0e-4));
    bare.update_kinematics(faces.a, faces.b);
    bool threw = false;
    try {
        [[maybe_unused]] const auto result = bare.solve_step(0.0);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(!threw, "held, it does not require update_macro_section_state()");
}

} // namespace

int main()
{
    test_t1_shutoff_equals_inner();
    test_t1_dual_consistent_equals_kinematic();
    test_t1_dual_returns_macro_moment();
    test_t1_secant_bounds();
    test_t1_secant_rollback_and_promotion();
    test_t1_dual_misuse_is_reported();
    test_t1_shutoff_inside_two_way_loop();
    test_t1_dual_inside_two_way_loop();
    test_t3_remap_algebra();
    test_t4_recorder_identity();
    test_station_algebra();
    test_station_wrapper();
    test_station_dual();
    test_incremental_stiffness_bounds();
    test_incremental_keeps_residual_curvature();
    test_incremental_inner_corrections();
    test_incremental_rollback_and_first_step();
    test_anchor_algebra();
    test_anchor_inside_two_way_loop();
    test_anchor_fixed_point();
    test_dual_hold();

    std::cout << "\n  Summary: " << g_pass << " passed, " << g_fail
              << " failed\n";
    return (g_fail == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
