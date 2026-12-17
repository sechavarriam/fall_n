// =============================================================================
//  Dual operator on the real evolver (CAMP-F1.7, dual half of T2)
// =============================================================================
//
//  The test plan asked in T2 that, with the real evolver in the elastic range
//  and pure bending, the kinematic and the dual downscaling agree to the
//  solver tolerance. That half could not run until the wrapper existed. Here
//  it runs with a 0.4 m span:
//
//    1. Kinematic through the wrapper: pure bending about y. The face-B shear
//       must be negligible, which is what fixes the sign of the translation
//       that goes with the rotation (gamma_z = du_z/ds + theta_y).
//    2. Dual with the measured elastic secant and the moment of step 1: it
//       matches the kinematic operator.
//    3. Dual with half that moment: the local model returns half, stays in
//       pure bending, and the secant is promoted on commit and reverted on
//       restoring the checkpoint (which here carries PETSc vectors).
//
// =============================================================================

#include "header_files.hh"

#include "src/reconstruction/ConjugateDownscalingLocalModel.hh"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>

#include <Eigen/Dense>
#include <petsc.h>

using namespace fall_n;

namespace {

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

constexpr double kLength = 0.4;
constexpr double kWidth = 0.20;
constexpr double kHeight = 0.20;
constexpr double kCurvature = 1.0e-4;

using WrappedEvolver = fe2::ConjugateDownscalingLocalModel<fe2::NonlinearSubModelEvolver>;

// Pure bending about y with face A clamped: face B rotates by kappa L and
// moves down by kappa L^2 / 2 in z, so there is no distortion.
[[nodiscard]] fe2::ElementKinematics make_ek(double curvature)
{
    fe2::ElementKinematics ek;
    ek.element_id = 0;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {kLength, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};

    ek.kin_A.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.kin_A.R = Eigen::Matrix3d::Identity();
    ek.kin_A.E = 200.0;
    ek.kin_A.G = 80.0;
    ek.kin_A.nu = 0.25;
    ek.kin_A.kappa_y = curvature;

    ek.kin_B = ek.kin_A;
    ek.kin_B.centroid = Eigen::Vector3d{kLength, 0.0, 0.0};
    ek.kin_B.theta_local = Eigen::Vector3d{0.0, curvature * kLength, 0.0};
    ek.kin_B.u_local =
        Eigen::Vector3d{0.0, 0.0, -0.5 * curvature * kLength * kLength};
    return ek;
}

struct LocalRun {
    bool converged{false};
    fe2::SectionHomogenizedResponse response{};
    double applied_curvature{0.0};
    double secant_before_commit{0.0};
    double secant_after_commit{0.0};
    double secant_after_restore{0.0};
};

// One solve through the wrapper with the sequence of MultiscaleAnalysis:
// checkpoint, kinematics, macro state, solve, homogenization, commit and
// restore.
[[nodiscard]] LocalRun run_local(fe2::ConjugateDownscalingSettings settings,
                                 double macro_moment)
{
    fe2::MultiscaleCoordinator coord;
    coord.add_critical_element(make_ek(kCurvature));
    coord.build_sub_models(fe2::SubModelSpec{kWidth, kHeight, 2, 2, 4});

    fe2::NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(fe2::RegularizationPolicyKind::None, 0.0);
    // Tight local tolerances. With the default ones (rtol 1e-2) the residual
    // shear of pure bending sits at the level of the admitted imbalance, near
    // 1 % of M_y / L, and hides what the test wants to read.
    ev.set_snes_params(50, 1.0e-12, 1.0e-10);
    WrappedEvolver model{std::move(ev), settings};

    const auto ek = make_ek(kCurvature);
    fe2::MacroSectionState state;
    state.strain[1] = kCurvature;
    state.forces[1] = macro_moment;

    LocalRun out;
    model.set_auto_commit(false);
    const auto checkpoint = model.capture_checkpoint();
    model.set_tangent_computation_mode(
        fe2::TangentComputationMode::PreferLinearizedCondensation);
    model.update_kinematics(ek.kin_A, ek.kin_B);
    model.update_macro_section_state(state);
    const auto solve = model.solve_step(0.0);
    out.converged = solve.converged;
    if (!out.converged) {
        return out;
    }
    out.response = model.section_response(kWidth, kHeight, 1.0e-6);
    out.applied_curvature = model.sectional_work_sample().applied_curvature;
    out.secant_before_commit = model.secant_stiffness();
    model.commit_trial_state();
    out.secant_after_commit = model.secant_stiffness();
    model.restore_checkpoint(checkpoint);
    out.secant_after_restore = model.secant_stiffness();
    return out;
}

void test_dual_on_real_evolver()
{
    std::cout << "\n== Kinematic and dual on the real evolver, "
                 "L = 0.4 m, pure bending ==\n";
    std::cout << std::setprecision(8);

    // 1. Kinematic.
    const auto kinematic = run_local(fe2::ConjugateDownscalingSettings{}, 0.0);
    check(kinematic.converged, "kinematic: the local model converges");
    if (!kinematic.converged) {
        return;
    }
    const double m_kin = kinematic.response.forces[1];
    const double v_kin = kinematic.response.forces[4];
    const double secant = m_kin / kCurvature;
    std::cout << "  [T2] kinematic: M_y " << m_kin << " MN m, V_z " << v_kin
              << " MN, secant M / kappa " << secant << " MN m2\n";
    check(m_kin > 0.0, "kinematic: moment of the sign of the curvature");
    check(std::abs(v_kin) * kLength <= 1.0e-3 * std::abs(m_kin),
          "kinematic: pure bending, V_z L negligible against M_y");
    check(std::abs(kinematic.applied_curvature - kCurvature)
              <= 1.0e-12 * kCurvature,
          "kinematic: the applied curvature is the chord curvature");

    // 2. Consistent dual.
    fe2::ConjugateDownscalingSettings settings;
    settings.mode = fe2::DownscalingOperator::Dual;
    settings.elastic_flexural_stiffness = secant;
    settings.section_width = kWidth;
    settings.section_height = kHeight;

    const auto dual = run_local(settings, m_kin);
    check(dual.converged, "consistent dual: the local model converges");
    if (!dual.converged) {
        return;
    }
    const double gap = (dual.response.forces - kinematic.response.forces).norm()
                     / kinematic.response.forces.norm();
    std::cout << "  [T2] consistent dual: M_y " << dual.response.forces[1]
              << " MN m, relative difference of the resultants " << gap << "\n";
    check(gap <= 1.0e-6,
          "consistent dual: the resultants match the kinematic ones");
    check(std::abs(dual.applied_curvature - kCurvature)
              <= 1.0e-12 * kCurvature,
          "consistent dual: the imposed curvature is the kinematic one");

    // 3. Dual with half the moment.
    const auto half = run_local(settings, 0.5 * m_kin);
    check(half.converged, "dual at half the moment: the local model converges");
    if (!half.converged) {
        return;
    }
    const double m_half = half.response.forces[1];
    const double v_half = half.response.forces[4];
    std::cout << "  [T2] dual at half the moment: imposed curvature "
              << half.applied_curvature << " 1/m, M_y " << m_half
              << " MN m (requested " << 0.5 * m_kin << "), V_z " << v_half
              << " MN\n";
    check(std::abs(half.applied_curvature - 0.5 * kCurvature)
              <= 1.0e-12 * kCurvature,
          "dual at half the moment: the imposed curvature is M / D_hat");
    check(std::abs(m_half - 0.5 * m_kin) <= 1.0e-2 * std::abs(0.5 * m_kin),
          "dual at half the moment: the local model returns the requested moment");
    check(std::abs(v_half) * kLength <= 1.0e-3 * std::abs(m_half),
          "dual at half the moment: the remap keeps pure bending");
    check(half.secant_before_commit == secant,
          "the secant does not change before the commit");
    std::cout << "  [T2] secant: initial " << secant << ", promoted "
              << half.secant_after_commit << ", after restore "
              << half.secant_after_restore << "\n";
    check(std::abs(half.secant_after_commit - secant) <= 1.0e-2 * secant,
          "on commit, the promoted secant is that of the elastic local model");
    check(half.secant_after_restore == secant,
          "restoring the checkpoint brings back the earlier secant");
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel", "");

    test_dual_on_real_evolver();

    std::cout << "\n  Summary: " << g_pass << " passed, " << g_fail
              << " failed\n";

    PetscFinalize();
    return (g_fail == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
