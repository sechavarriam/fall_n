// Tests for NonlinearSubModelEvolver: reinforcement, adaptive sub-stepping and first-solve
// ramps, homogenized responses per load mode, linearization and energy consistency,
// crack summaries, checkpoints, the Ko-Bathe material factory, and the condensed tangent
// operator with its finite-difference validation and norm family.

#include "header_files.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

// Silences solver monitors for every test case; PETSc options are global.
struct QuietSolvers {
    QuietSolvers()
    {
        PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
        PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel", "");
    }
};

[[nodiscard]] double relative_norm(const Eigen::Vector<double, 6>& a,
                                   const Eigen::Vector<double, 6>& b)
{
    const double denom = std::max({1.0, a.norm(), b.norm()});
    return (a - b).norm() / denom;
}

[[nodiscard]] double relative_norm(const Eigen::Matrix<double, 6, 6>& a,
                                   const Eigen::Matrix<double, 6, 6>& b)
{
    const double denom = std::max({1.0, a.norm(), b.norm()});
    return (a - b).norm() / denom;
}

[[nodiscard]] ElementKinematics make_ek(
    std::size_t id,
    const Eigen::Vector3d& u_B,
    const Eigen::Vector3d& theta_B)
{
    ElementKinematics ek;
    ek.element_id = id;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {1.0, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};

    const Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

    ek.kin_A.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.kin_A.R = R;
    ek.kin_A.u_local = Eigen::Vector3d::Zero();
    ek.kin_A.theta_local = Eigen::Vector3d::Zero();
    ek.kin_A.E = 200.0;
    ek.kin_A.G = 80.0;
    ek.kin_A.nu = 0.25;

    ek.kin_B.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    ek.kin_B.R = R;
    ek.kin_B.u_local = u_B;
    ek.kin_B.theta_local = theta_B;
    ek.kin_B.E = 200.0;
    ek.kin_B.G = 80.0;
    ek.kin_B.nu = 0.25;

    return ek;
}

struct SolvedCase {
    SubModelSolverResult result{};
    SectionHomogenizedResponse response{};
    Eigen::Vector<double, 6> volume_average{
        Eigen::Vector<double, 6>::Zero()};
};

[[nodiscard]] SolvedCase solve_case(const Eigen::Vector3d& u_B,
                                    const Eigen::Vector3d& theta_B,
                                    double width,
                                    double height,
                                    double h_pert = 1.0e-6)
{
    MultiscaleCoordinator coord;
    coord.add_critical_element(make_ek(0, u_B, theta_B));
    coord.build_sub_models(SubModelSpec{width, height, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    SolvedCase solved;
    solved.result = ev.solve_step(0.0);
    solved.response = ev.section_response(width, height, h_pert);
    solved.volume_average = ev.compute_volume_average_forces(width, height);
    return solved;
}

}  // namespace

TEST_CASE_FIXTURE(QuietSolvers, "reinforced evolver is stiffer than plain concrete")
{
    const double fc = 30.0;
    const double W = 0.30;
    const double H = 0.40;
    // Elastic amplitude: comparing the apparent stiffness E_eff with and
    // without reinforcement is a property of the elastic composite and loses
    // meaning if the case crosses the cracking onset (~1e-4 with fc=30).
    const double eps = 5.0e-5;

    auto ek = make_ek(0, Eigen::Vector3d{eps, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord_plain;
    coord_plain.add_critical_element(ElementKinematics{ek});
    coord_plain.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver plain_ev(coord_plain.sub_models()[0], fc, ".", 9999);
    plain_ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    const auto r_plain = plain_ev.solve_step(0.0);
    // plain evolver converges
    CHECK(r_plain.converged);

    MultiscaleCoordinator coord_rebar;
    coord_rebar.add_critical_element(ElementKinematics{ek});

    SubModelSpec spec{W, H, 2, 2, 4};
    spec.rebar_bars = {
        {-W / 2 + 0.04, -H / 2 + 0.04, 3.14e-4},
        { W / 2 - 0.04, -H / 2 + 0.04, 3.14e-4},
        {-W / 2 + 0.04,  H / 2 - 0.04, 3.14e-4},
        { W / 2 - 0.04,  H / 2 - 0.04, 3.14e-4},
    };
    coord_rebar.build_sub_models(spec);

    NonlinearSubModelEvolver rebar_ev(coord_rebar.sub_models()[0], fc, ".", 9999);
    rebar_ev.set_rebar_material(200000.0, 420.0, 0.01);
    rebar_ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    const auto r_rebar = rebar_ev.solve_step(0.0);

    // reinforced evolver converges
    CHECK(r_rebar.converged);
    // reinforcement increases the apparent axial stiffness
    CHECK(r_rebar.E_eff > r_plain.E_eff);
    // reinforced axial stiffness stays positive
    CHECK(r_rebar.E_eff > 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "adaptive sub-stepping converges for larger increments")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    const auto r0 = ev.solve_step(0.0);
    // initial solve converges
    REQUIRE(r0.converged);

    ev.enable_arc_length(true);
    // arc-length mode can be enabled
    CHECK(ev.arc_length_active());

    SectionKinematics kin_B = coord.sub_models()[0].kin_B;
    kin_B.u_local[0] = 5.0e-4;
    ev.update_kinematics(coord.sub_models()[0].kin_A, kin_B);

    const auto r1 = ev.solve_step(0.02);
    // adaptive sub-stepping converges for a larger increment
    CHECK(r1.converged);
    // displacement grows after the larger increment
    CHECK(r1.max_displacement > r0.max_displacement);

    kin_B.u_local[0] = 8.0e-4;
    ev.update_kinematics(coord.sub_models()[0].kin_A, kin_B);

    const auto r2 = ev.solve_step(0.04);
    // a second adaptive increment also converges
    CHECK(r2.converged);
    // displacement continues to grow monotonically
    CHECK(r2.max_displacement > r1.max_displacement);
}

TEST_CASE_FIXTURE(QuietSolvers, "adaptive sub-stepping accepts completion exactly at the budget")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    const auto r0 = ev.solve_step(0.0);
    // initial solve converges
    REQUIRE(r0.converged);

    ev.enable_arc_length(true);
    ev.set_adaptive_substepping_limits(2, 10);

    SectionKinematics kin_B = coord.sub_models()[0].kin_B;
    kin_B.u_local[0] = 5.0e-4;
    ev.update_kinematics(coord.sub_models()[0].kin_A, kin_B);

    const auto r1 = ev.solve_step(0.02);
    INFO("adaptive_substeps = " << r1.adaptive_substeps << " (budget 2)");
    // adaptive solve that reaches the target at the substep budget stays converged
    CHECK(r1.converged);
    // the budget-completion case exercises the adaptive path
    CHECK(r1.used_arc_length);
    // The exact count depends on the step memory of the adaptive controller.
    // Completion that uses up the budget must not be reported as a failure;
    // converged + fraction == 1 within the budget guards that.
    CHECK((r1.adaptive_substeps >= 1 && r1.adaptive_substeps <= 2));
    // achieved fraction reports full completion
    CHECK(std::abs(r1.achieved_fraction - 1.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "first solve honours the initial bisection contract")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    ev.set_incremental_params(4, 3);

    const auto solve = ev.solve_step(0.0);
    // first solve converges under the configured ramp contract
    CHECK(solve.converged);
    // first solve still reports the ramp stage
    CHECK(solve.stage == SubModelSolveStage::FirstSolveRamp);
    // first solve reports the number of accepted ramp substeps
    CHECK(solve.adaptive_substeps >= 1);
    // first solve reports the number of ramp bisections
    CHECK(solve.adaptive_bisections >= 0);
    // first solve minimum fraction reflects increments times configured bisections
    CHECK(std::abs(solve.minimum_step_fraction - 1.0 / 32.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "first solve can start in arc-length mode")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    ev.set_incremental_params(2, 2);
    ev.enable_arc_length(true);

    const auto solve = ev.solve_step(0.0);
    // first solve converges when adaptive mode is enabled from the start
    CHECK(solve.converged);
    // first solve reports the from-start adaptive mode
    CHECK(solve.used_arc_length);
    // from-start adaptive mode exposes the expected first-ramp minimum fraction
    CHECK(std::abs(solve.minimum_step_fraction - 1.0 / 8.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "tail rescue policy stays dormant on an easy first ramp")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    ev.set_incremental_params(2, 2);
    ev.enable_arc_length(true);
    ev.set_adaptive_tail_rescue_policy(2, 0.75, 8, 2, 0.5);

    const auto solve = ev.solve_step(0.0);
    // easy first ramp still converges when tail rescue policy is enabled
    CHECK(solve.converged);
    // tail rescue metadata stays dormant when the base adaptive ramp already converges
    CHECK(solve.adaptive_tail_rescue_attempts == 0);
    // no tail rescue trigger fraction is reported on an easy ramp
    CHECK(solve.adaptive_tail_rescue_trigger_fraction == 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "mode-specific homogenized responses")
{
    struct LoadCase {
        const char* name;
        Eigen::Vector3d u_B;
        Eigen::Vector3d theta_B;
        int dominant_force;
        int tangent_diag;
        double dominance_ratio;
    };

    const double W = 0.20;
    const double H = 0.20;
    const std::array<LoadCase, 6> cases{{
        {"axial",   Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero(), 0, 0, 2.0},
        {"bend_y",  Eigen::Vector3d::Zero(),            Eigen::Vector3d{0.0, 1.0e-4, 0.0}, 1, 1, 1.05},
        {"bend_z",  Eigen::Vector3d::Zero(),            Eigen::Vector3d{0.0, 0.0, 1.0e-4}, 2, 2, 1.05},
        // Shear at 5e-5: the octahedral tau_o (Eq. 2b) brings the cracking
        // onset forward in pure shear, and at 1e-4 the case is no longer elastic.
        {"shear_y", Eigen::Vector3d{0.0, 5.0e-5, 0.0},  Eigen::Vector3d::Zero(), 3, 3, 2.0},
        {"shear_z", Eigen::Vector3d{0.0, 0.0, 5.0e-5},  Eigen::Vector3d::Zero(), 4, 4, 2.0},
        {"torsion", Eigen::Vector3d::Zero(),            Eigen::Vector3d{1.0e-4, 0.0, 0.0}, 5, 5, 2.0},
    }};

    for (const auto& load_case : cases) {
        INFO("case: " << load_case.name);
        const auto solved = solve_case(
            load_case.u_B, load_case.theta_B, W, H, 1.0e-6);

        // sub-model converges for the pure load case
        CHECK(solved.result.converged);
        // homogenized response is available
        CHECK(solved.response.status != ResponseStatus::SolveFailed);
        // elastic reference cases use the condensed linearized tangent
        CHECK(solved.response.tangent_scheme
                  == TangentLinearizationScheme::LinearizedCondensation);
        // condensed linearisation leaves perturbation sizes at zero
        CHECK(std::all_of(solved.response.perturbation_sizes.begin(),
                          solved.response.perturbation_sizes.end(),
                          [](double h) { return h == 0.0; }));
        // all tangent columns are valid in the elastic reference cases
        CHECK(std::all_of(solved.response.tangent_column_valid.begin(),
                          solved.response.tangent_column_valid.end(),
                          [](bool valid) { return valid; }));
        // condensed tangent marks every generalized direction as directly resolved
        CHECK(std::all_of(solved.response.tangent_column_central.begin(),
                          solved.response.tangent_column_central.end(),
                          [](bool central) { return central; }));
        // condensed linearisation requires no perturbation solves
        CHECK(solved.response.failed_perturbations == 0);
        // elastic reference cases expose a force/tangent pair flagged as consistent
        CHECK(solved.response.forces_consistent_with_tangent);
        // the tangent diagonal of the excited mode stays positive
        CHECK(solved.response.tangent(load_case.tangent_diag, load_case.tangent_diag) > 0.0);

        const double dominant = std::abs(
            solved.response.forces[load_case.dominant_force]);
        double runner_up = 0.0;
        int runner_idx = -1;
        for (int i = 0; i < 6; ++i) {
            if (i == load_case.dominant_force) {
                continue;
            }
            if (std::abs(solved.response.forces[i]) > runner_up) {
                runner_up = std::abs(solved.response.forces[i]);
                runner_idx = i;
            }
        }
        INFO("forces = " << solved.response.forces.transpose()
             << ", dominant[" << load_case.dominant_force << "] = "
             << dominant << ", runner_up[" << runner_idx << "] = "
             << runner_up << ", ratio = "
             << (runner_up > 0.0 ? dominant / runner_up : 0.0));

        // the expected resultant is non-zero
        CHECK(dominant > 0.0);
        if (load_case.dominant_force == 1 || load_case.dominant_force == 2) {
            const int cross_bending =
                (load_case.dominant_force == 1) ? 2 : 1;
            // the expected bending moment exceeds the cross-bending coupling
            CHECK(dominant > std::abs(solved.response.forces[cross_bending]));
        } else if (load_case.dominant_force == 3
                   || load_case.dominant_force == 4) {
            // By equilibrium the imposed shear carries its coupled bending
            // moment M = Q (L/2), with Q/M ~ 2 set by the statics of the
            // sub-model (not by the material). Dominance is required over the
            // other components, as in bending.
            const int coupled_moment =
                (load_case.dominant_force == 3) ? 2 : 1;
            double other = 0.0;
            for (int i = 0; i < 6; ++i) {
                if (i != load_case.dominant_force && i != coupled_moment) {
                    other = std::max(other,
                                     std::abs(solved.response.forces[i]));
                }
            }
            // the expected resultant dominates the force vector
            CHECK(dominant > load_case.dominance_ratio * other);
            // the statically coupled moment stays below the imposed shear
            CHECK(std::abs(solved.response.forces[coupled_moment]) < dominant);
        } else {
            // the expected resultant dominates the force vector
            CHECK(dominant > load_case.dominance_ratio * runner_up);
        }
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "linearized consistency, energy and operator comparison")
{
    const double W = 0.20;
    const double H = 0.20;
    const double eps0 = 1.0e-4;
    const double eps1 = 1.2e-4;

    const auto base = solve_case(
        Eigen::Vector3d{eps0, 0.0, 0.0}, Eigen::Vector3d::Zero(), W, H, 1.0e-6);
    const auto perturbed = solve_case(
        Eigen::Vector3d{eps1, 0.0, 0.0}, Eigen::Vector3d::Zero(), W, H, 1.0e-6);

    // base and perturbed axial reference cases converge
    REQUIRE((base.result.converged && perturbed.result.converged));

    Eigen::Vector<double, 6> delta_e = Eigen::Vector<double, 6>::Zero();
    delta_e[0] = eps1 - eps0;

    const Eigen::Vector<double, 6> delta_s_actual =
        perturbed.response.forces - base.response.forces;
    const Eigen::Vector<double, 6> delta_s_pred =
        base.response.tangent * delta_e;

    const double linearization_error =
        relative_norm(delta_s_actual, delta_s_pred);
    // boundary-reaction tangent predicts the axial force increment
    CHECK(linearization_error < 0.20);

    const double operator_gap =
        relative_norm(base.response.forces, base.volume_average);
    // boundary reactions and volume averaging stay close in the elastic axial case
    CHECK(operator_gap < 0.10);

    const double macro_power = base.response.forces[0] * eps0;
    const double micro_power =
        base.result.avg_stress[0] * base.result.avg_strain[0] * W * H;
    const double power_gap = std::abs(macro_power - micro_power)
        / std::max({1.0, std::abs(macro_power), std::abs(micro_power)});

    INFO("linearization_error = " << linearization_error
         << ", operator_gap = " << operator_gap
         << ", power_gap = " << power_gap);

    // macro axial power and micro average power remain consistent
    CHECK(power_gap < 0.15);
}

TEST_CASE_FIXTURE(QuietSolvers, "crack summary reports a missing damage scalar as absent")
{
    const double W = 0.20;
    const double H = 0.20;
    auto ek = make_ek(
        0, Eigen::Vector3d{8.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    ev.set_min_crack_opening(0.0);

    const auto solve = ev.solve_step(0.0);
    const auto attempted = ev.last_attempted_crack_summary();
    ev.end_of_step(0.0);
    const auto summary = ev.crack_summary();

    // cracking reference case converges
    CHECK(solve.converged);
    // last attempted crack summary matches the committed summary after an accepted step
    CHECK(attempted.total_cracks == summary.total_cracks);
    // attempted crack summary preserves cracked GP counts
    CHECK(attempted.num_cracked_gps == summary.num_cracked_gps);
    // crack summary does not invent a scalar damage metric for Ko-Bathe 3D
    CHECK(!summary.damage_scalar_available);
    // missing scalar damage is encoded as NaN rather than zero
    CHECK(std::isnan(summary.max_damage_scalar));
    if (summary.total_cracks > 0) {
        // when cracks are recorded, crack summary exposes fracture-history invariants
        CHECK(summary.fracture_history_available);
        // fracture-history shear invariant remains non-negative
        CHECK(summary.max_tau_o_max >= 0.0);
    } else {
        // without recorded cracks, fracture-history aggregates stay absent
        CHECK(!summary.fracture_history_available);
    }
}

TEST_CASE_FIXTURE(QuietSolvers, "local solver reports no-flow material diagnostics")
{
    const double W = 0.20;
    const double H = 0.20;
    auto ek = make_ek(
        0, Eigen::Vector3d{8.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    ev.set_min_crack_opening(0.0);

    const auto cracked = ev.solve_step(0.0);
    // cracked axial-tension reference step converges
    CHECK(cracked.converged);
    // successful cracked step reports no failure cause
    CHECK(cracked.failure_cause == SubModelFailureCause::None);

    SectionKinematics unload_kin = coord.sub_models()[0].kin_B;
    unload_kin.u_local[0] = 4.0e-4;
    ev.update_kinematics(coord.sub_models()[0].kin_A, unload_kin);

    const auto unloaded = ev.solve_step(0.1);
    // unloading from a cracked state converges in the local solver
    CHECK(unloaded.converged);
    // successful unloading step keeps the failure cause clear
    CHECK(unloaded.failure_cause == SubModelFailureCause::None);
    // local solve result reports no-flow stabilization iterations
    CHECK(unloaded.max_no_flow_stabilization_iterations >= 1);
    // local solve result reports stabilized no-flow crack histories
    CHECK(!unloaded.no_flow_unstabilized_detected);
    // local solve result exposes the largest Eq. (26b) coupling update norm
    CHECK(unloaded.max_material_no_flow_coupling_update_norm > 0.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "local checkpoint restores the path-dependent state")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    ev.set_min_crack_opening(0.0);

    const auto elastic = ev.solve_step(0.0);
    const auto elastic_response = ev.section_response(W, H, 1.0e-6);
    const auto elastic_checkpoint = ev.capture_checkpoint();

    // elastic reference step converges before checkpoint capture
    REQUIRE(elastic.converged);

    SectionKinematics cracked_kin = coord.sub_models()[0].kin_B;
    cracked_kin.u_local[0] = 8.0e-4;
    ev.update_kinematics(coord.sub_models()[0].kin_A, cracked_kin);

    const auto cracked = ev.solve_step(0.1);
    const auto cracked_response = ev.section_response(W, H, 1.0e-6);
    // path-dependent cracked step converges before restore
    REQUIRE(cracked.converged);

    ev.restore_checkpoint(elastic_checkpoint);
    const auto restored_response = ev.section_response(W, H, 1.0e-6);

    const double restored_gap =
        relative_norm(restored_response.forces, elastic_response.forces);
    const double damaged_gap =
        relative_norm(cracked_response.forces, elastic_response.forces);

    INFO("restored_gap = " << restored_gap << ", damaged_gap = " << damaged_gap);

    // restored checkpoint recovers the pre-cracking homogenized response
    CHECK(restored_gap < 1.0e-12);
    // post-cracking response differs measurably from the restored elastic state
    CHECK(damaged_gap > restored_gap + 1.0e-8);
}

TEST_CASE_FIXTURE(QuietSolvers, "trial-mode adaptive checkpoint restores the committed state")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto base = ev.solve_step(0.0);
    const auto base_response = ev.section_response(W, H, 1.0e-6);
    const auto checkpoint = ev.capture_checkpoint();

    // reference state converges before the trial adaptive rollback audit
    REQUIRE(base.converged);

    ev.enable_arc_length(true);
    ev.set_auto_commit(false);
    ev.set_adaptive_substepping_limits(2, 10);

    SectionKinematics kin_B = coord.sub_models()[0].kin_B;
    kin_B.u_local[0] = 5.0e-4;
    ev.update_kinematics(coord.sub_models()[0].kin_A, kin_B);

    const auto trial = ev.solve_step(0.02);
    const auto trial_response = ev.section_response(W, H, 1.0e-6);

    // trial-mode adaptive solve converges without auto-commit
    CHECK(trial.converged);
    // trial-mode solve enters the adaptive sub-stepping path
    CHECK(trial.used_arc_length);

    ev.restore_checkpoint(checkpoint);
    const auto restored_response = ev.section_response(W, H, 1.0e-6);

    const double restored_gap =
        relative_norm(restored_response.forces, base_response.forces);
    const double trial_gap =
        relative_norm(trial_response.forces, base_response.forces);

    INFO("restored_gap = " << restored_gap << ", trial_gap = " << trial_gap);

    // full local checkpoint restores the committed constitutive state after a trial adaptive solve
    CHECK(restored_gap < 1.0e-12);
    // trial adaptive solve produces a measurably different homogenized response before rollback
    CHECK(trial_gap > restored_gap + 1.0e-8);
}

TEST_CASE_FIXTURE(QuietSolvers, "uninitialized checkpoint resets the persistent local model")
{
    const double W = 0.20;
    const double H = 0.20;

    auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero());

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto virgin_checkpoint = ev.capture_checkpoint();
    const auto first = ev.solve_step(0.0);
    // first solve converges before restoring the virgin checkpoint
    REQUIRE(first.converged);

    ev.restore_checkpoint(virgin_checkpoint);
    const auto restored = ev.section_response(W, H, 1.0e-6);
    // restoring a pre-build checkpoint clears the persistent local model state
    CHECK(restored.status == ResponseStatus::NotReady);

    const auto rerun = ev.solve_step(0.0);
    // after restoring the virgin checkpoint the sub-model can be rebuilt and solved again
    CHECK(rerun.converged);
    // restoring a pre-build checkpoint re-enters the first-solve path
    CHECK((rerun.stage == SubModelSolveStage::FirstSolveRamp
              || rerun.stage == SubModelSolveStage::FirstSolveSingleStep));
}

TEST_CASE_FIXTURE(QuietSolvers, "Ko-Bathe factory maps fracture energy and length scale")
{
    KoBatheConcreteMaterialFactory defaults(30.0, 240.0);
    const auto default_params = defaults.parameters();

    INFO("default Gf = " << default_params.Gf << " N/mm, lb = "
         << default_params.lb << " mm, tp = " << default_params.tp);

    // default factory keeps Ko-Bathe fracture energy at 0.06 N/mm
    CHECK(std::abs(default_params.Gf - 0.06) < 1.0e-12);
    // default factory maps the provided crack-band length to lb
    CHECK(std::abs(default_params.lb - 240.0) < 1.0e-12);

    KoBatheConcreteMaterialFactory explicit_params(30.0, 180.0, 0.11, 0.08);
    const auto explicit_kb = explicit_params.parameters();

    // factory exposes an explicit fracture-energy override
    CHECK(std::abs(explicit_kb.Gf - 0.11) < 1.0e-12);
    // factory exposes an explicit crack-band length override
    CHECK(std::abs(explicit_kb.lb - 180.0) < 1.0e-12);
    // factory passes the explicit tensile-strength ratio into Ko-Bathe parameters
    CHECK(std::abs(explicit_kb.tp - 0.08) < 1.0e-12);

    KoBatheConcreteMaterialFactory paper_like_factory(
        30.0,
        180.0,
        0.11,
        0.08,
        mat::KoBathe3DCrackStabilization::paper_reference());
    const auto& paper_stab = paper_like_factory.crack_stabilization();
    // factory can request the paper-reference normal crack retention
    CHECK(std::abs(paper_stab.eta_N - mat::KoBatheParameters::eta_N) < 1.0e-12);
    // factory can request the paper-reference shear crack retention
    CHECK(std::abs(paper_stab.eta_S - mat::KoBatheParameters::eta_S) < 1.0e-12);
    // factory preserves the requested hard closure semantics
    CHECK(!paper_stab.smooth_closure);
    // factory keeps the default material tangent mode unless requested
    CHECK(!paper_like_factory.use_consistent_tangent());
    // default factory mode remains the fracture-sec tangent
    CHECK(paper_like_factory.material_tangent_mode()
              == mat::KoBathe3DMaterialTangentMode::FractureSecant);

    KoBatheConcreteMaterialFactory consistent_factory(
        30.0,
        180.0,
        0.11,
        0.08,
        mat::KoBathe3DCrackStabilization::stabilized_default(),
        true);
    // factory can request the adaptive numerical tangent audit mode for 3D Ko-Bathe
    CHECK(consistent_factory.use_consistent_tangent());
    // factory maps the requested tangent audit mode to the validated adaptive path
    CHECK(consistent_factory.material_tangent_mode()
              == mat::KoBathe3DMaterialTangentMode::
                  AdaptiveCentralDifferenceWithSecantFallback);

    const double W = 0.20;
    const double H = 0.20;
    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{
        make_ek(0, Eigen::Vector3d{1.0e-4, 0.0, 0.0}, Eigen::Vector3d::Zero())});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    const double lb_local =
        NonlinearSubModelEvolver::default_local_length_scale_mm(
            coord.sub_models()[0]);
    // default local crack-band length follows Ko-Bathe's max-side interpretation
    CHECK(std::abs(lb_local - 250.0) < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "condensed operator matches forced finite differences")
{
    const double W = 0.20;
    const double H = 0.20;
    // The amplitude must stay well inside the elastic domain
    // (eps_cr ~ ft/E ~ 1e-4 with fc=30, and the octahedral tau_o of Eq. 2b
    // brings the onset forward in shear). At the onset the FD probes cross
    // the branch switch and the gap to the condensation no longer measures
    // the linearization (0.39 against 9e-15 when elastic).
    const auto ek = make_ek(
        0, Eigen::Vector3d{5.0e-5, 1.25e-5, -0.75e-5},
        Eigen::Vector3d{1.0e-5, 0.5e-5, -0.75e-5});

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before operator comparison
    REQUIRE(solve.converged);

    const auto condensed = ev.section_response(W, H, 1.0e-6);
    // production path uses linearized condensation in the comparison case
    CHECK(condensed.tangent_scheme
              == TangentLinearizationScheme::LinearizedCondensation);
    // production path reports the preferred tangent computation mode
    CHECK(condensed.tangent_mode_requested
              == TangentComputationMode::PreferLinearizedCondensation);
    // production path reports a successful condensed operator
    CHECK(condensed.condensed_tangent_status
              == CondensedTangentStatus::Success);

    ev.set_tangent_computation_mode(
        TangentComputationMode::ForceAdaptiveFiniteDifference);
    const auto forced_fd = ev.section_response(W, H, 1.0e-6);

    // validation path can force the adaptive finite-difference tangent
    CHECK(forced_fd.tangent_scheme
              == TangentLinearizationScheme::AdaptiveFiniteDifference);
    // forced validation path reports the requested tangent mode
    CHECK(forced_fd.tangent_mode_requested
              == TangentComputationMode::ForceAdaptiveFiniteDifference);
    // forced validation path records that condensation was intentionally skipped
    CHECK(forced_fd.condensed_tangent_status
              == CondensedTangentStatus::ForcedAdaptiveFiniteDifference);
    // forced FD comparison case resolves all perturbations
    CHECK(forced_fd.failed_perturbations == 0);

    const double tangent_gap =
        (condensed.tangent - forced_fd.tangent).norm()
        / std::max({1.0, condensed.tangent.norm(), forced_fd.tangent.norm()});
    const double force_gap =
        relative_norm(condensed.forces, forced_fd.forces);

    INFO("tangent_gap = " << tangent_gap << ", force_gap = " << force_gap);

    // condensed tangent stays close to forced adaptive FD in the elastic case
    CHECK(tangent_gap < 6.0e-2);
    // condensed and forced FD paths read the same boundary forces
    CHECK(force_gap < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "validated condensed operator accepts the elastic case")
{
    const double W = 0.20;
    const double H = 0.20;
    // Same elastic-domain guard as in the forced comparison.
    const auto ek = make_ek(
        0, Eigen::Vector3d{5.0e-5, 1.25e-5, -0.75e-5},
        Eigen::Vector3d{1.0e-5, 0.5e-5, -0.75e-5});

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before validated acceptance
    REQUIRE(solve.converged);

    ev.set_tangent_computation_mode(
        TangentComputationMode::
            ValidateCondensationAgainstAdaptiveFiniteDifference);
    ev.set_tangent_validation_norm(
        TangentValidationNormKind::StateWeightedFrobenius);
    ev.set_tangent_validation_relative_tolerance(7.5e-2);
    const auto validated = ev.section_response(W, H, 1.0e-6);

    INFO("validation_norm = " << to_string(validated.tangent_validation_norm)
         << ", validation_relative_gap = "
         << validated.tangent_validation_relative_gap
         << ", validation_max_column_gap = "
         << validated.tangent_validation_max_column_gap);

    // validated path reports the requested runtime audit mode
    CHECK(validated.tangent_mode_requested
              == TangentComputationMode::
                  ValidateCondensationAgainstAdaptiveFiniteDifference);
    // validated path reports the state-weighted norm
    CHECK(validated.tangent_validation_norm
              == TangentValidationNormKind::StateWeightedFrobenius);
    // accepted runtime audit keeps the condensed tangent in production
    CHECK(validated.tangent_scheme
              == TangentLinearizationScheme::LinearizedCondensation);
    // accepted runtime audit preserves the condensed success status
    CHECK(validated.condensed_tangent_status
              == CondensedTangentStatus::Success);
    // accepted runtime audit reports a successful FD validation
    CHECK(validated.tangent_validation_status
              == TangentValidationStatus::Accepted);
    // accepted runtime audit remains a production-quality response
    CHECK(validated.status == ResponseStatus::Ok);
    // validated condensed operator satisfies the matrix-gap tolerance
    CHECK(validated.tangent_validation_relative_gap
              <= validated.tangent_validation_relative_tolerance);
    // validated runtime audit exposes the worst per-column gap as a diagnostic
    CHECK(validated.tangent_validation_max_column_gap
              >= validated.tangent_validation_relative_gap);
    // state-weighted norm keeps identity output scaling
    CHECK(validated.tangent_validation_row_scales[1] == 1.0);
    // state-weighted norm downweights less active generalized directions
    CHECK(validated.tangent_validation_column_scales[1] < 1.0);
}

TEST_CASE_FIXTURE(QuietSolvers, "validated condensed operator rejects with a strict tolerance")
{
    const double W = 0.20;
    const double H = 0.20;
    const auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 2.5e-5, -1.5e-5},
        Eigen::Vector3d{2.0e-5, 1.0e-5, -1.5e-5});

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before validated rejection
    REQUIRE(solve.converged);

    ev.set_tangent_computation_mode(
        TangentComputationMode::
            ValidateCondensationAgainstAdaptiveFiniteDifference);
    ev.set_tangent_validation_norm(
        TangentValidationNormKind::RelativeFrobenius);
    ev.set_tangent_validation_relative_tolerance(1.0e-8);
    const auto validated = ev.section_response(W, H, 1.0e-6);

    ev.set_tangent_computation_mode(
        TangentComputationMode::ForceAdaptiveFiniteDifference);
    const auto forced_fd = ev.section_response(W, H, 1.0e-6);

    const double tangent_gap =
        relative_norm(validated.tangent, forced_fd.tangent);

    INFO("rejected validation_relative_gap = "
         << validated.tangent_validation_relative_gap
         << ", validation_max_column_gap = "
         << validated.tangent_validation_max_column_gap);

    // rejected runtime audit falls back to adaptive finite differences
    CHECK(validated.tangent_scheme
              == TangentLinearizationScheme::AdaptiveFiniteDifference);
    // the strict rejection case keeps the relative Frobenius norm available
    CHECK(validated.tangent_validation_norm
              == TangentValidationNormKind::RelativeFrobenius);
    // rejected runtime audit exposes validation rejection explicitly
    CHECK(validated.condensed_tangent_status
              == CondensedTangentStatus::ValidationRejected);
    // rejected runtime audit reports the failed validation
    CHECK(validated.tangent_validation_status
              == TangentValidationStatus::Rejected);
    // rejected runtime audit degrades the response instead of hiding the fallback
    CHECK(validated.status == ResponseStatus::Degraded);
    // strict runtime audit rejects because the measured gap exceeds tolerance
    CHECK(validated.tangent_validation_relative_gap
              > validated.tangent_validation_relative_tolerance);
    // rejected runtime audit returns the same tangent as the forced FD reference
    CHECK(tangent_gap < 1.0e-12);
}

TEST_CASE_FIXTURE(QuietSolvers, "validation norm family exposes gap tradeoffs")
{
    const double W = 0.20;
    const double H = 0.20;
    const auto ek = make_ek(
        0, Eigen::Vector3d{1.0e-4, 2.5e-5, -1.5e-5},
        Eigen::Vector3d{2.0e-5, 1.0e-5, -1.5e-5});

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before norm comparison
    REQUIRE(solve.converged);

    ev.set_tangent_computation_mode(
        TangentComputationMode::
            ValidateCondensationAgainstAdaptiveFiniteDifference);
    ev.set_tangent_validation_relative_tolerance(1.0);

    ev.set_tangent_validation_norm(
        TangentValidationNormKind::RelativeFrobenius);
    const auto frobenius = ev.section_response(W, H, 1.0e-6);

    ev.set_tangent_validation_norm(
        TangentValidationNormKind::StateWeightedFrobenius);
    const auto state_weighted = ev.section_response(W, H, 1.0e-6);

    ev.set_tangent_validation_norm(
        TangentValidationNormKind::SectionPowerScaledFrobenius);
    const auto section_power = ev.section_response(W, H, 1.0e-6);

    ev.set_tangent_validation_norm(
        TangentValidationNormKind::DualEnergyScaled);
    ev.set_tangent_validation_max_column_tolerance(1.0);
    const auto dual_energy = ev.section_response(W, H, 1.0e-6);

    INFO("relative gaps: frobenius = "
         << frobenius.tangent_validation_relative_gap
         << ", state_weighted = "
         << state_weighted.tangent_validation_relative_gap
         << ", section_power = "
         << section_power.tangent_validation_relative_gap
         << ", dual_energy = "
         << dual_energy.tangent_validation_relative_gap);
    INFO("max column gaps: frobenius = "
         << frobenius.tangent_validation_max_column_gap
         << ", state_weighted = "
         << state_weighted.tangent_validation_max_column_gap
         << ", section_power = "
         << section_power.tangent_validation_max_column_gap
         << ", dual_energy = "
         << dual_energy.tangent_validation_max_column_gap);

    // the relative Frobenius path reports its norm kind
    CHECK(frobenius.tangent_validation_norm
              == TangentValidationNormKind::RelativeFrobenius);
    // state-weighted path reports its norm kind
    CHECK(state_weighted.tangent_validation_norm
              == TangentValidationNormKind::StateWeightedFrobenius);
    // section-power path reports its norm kind
    CHECK(section_power.tangent_validation_norm
              == TangentValidationNormKind::SectionPowerScaledFrobenius);
    // dual-energy path reports its norm kind
    CHECK(dual_energy.tangent_validation_norm
              == TangentValidationNormKind::DualEnergyScaled);
    // the relative Frobenius norm keeps identity row scaling
    CHECK(std::all_of(frobenius.tangent_validation_row_scales.begin(),
                      frobenius.tangent_validation_row_scales.end(),
                      [](double x) { return std::abs(x - 1.0) < 1.0e-14; }));
    // state-weighted norm does not increase the mixed-state validation gap
    CHECK(state_weighted.tangent_validation_relative_gap
              <= frobenius.tangent_validation_relative_gap);
    // section-power audit remains more conservative than the state-weighted norm
    CHECK(section_power.tangent_validation_relative_gap
              >= state_weighted.tangent_validation_relative_gap);
    // section-power audit exposes force-equivalent scaling on bending resultants
    CHECK(section_power.tangent_validation_row_scales[1] > 1.0);
    // dual-energy norm keeps positive finite row scales
    CHECK((std::all_of(dual_energy.tangent_validation_row_scales.begin(),
                      dual_energy.tangent_validation_row_scales.end(),
                      [](double x) { return std::isfinite(x) && x > 0.0; })));
    // dual-energy norm redistributes row weights according to conjugate force-state activity
    CHECK(std::any_of(dual_energy.tangent_validation_row_scales.begin(),
                      dual_energy.tangent_validation_row_scales.end(),
                      [](double x) { return std::abs(x - 1.0) > 1.0e-6; }));
    // dual-energy norm does not worsen the worst per-column gap relative to the state-weighted audit
    CHECK(dual_energy.tangent_validation_max_column_gap
              <= state_weighted.tangent_validation_max_column_gap + 1.0e-12);
    // dual-energy norm remains no more conservative than section-power audit on the mixed elastic state
    CHECK(dual_energy.tangent_validation_relative_gap
              <= section_power.tangent_validation_relative_gap);
}

TEST_CASE_FIXTURE(QuietSolvers, "condensed operator reuses the symbolic pattern")
{
    const double W = 0.20;
    const double H = 0.20;
    const auto ek = make_ek(
        0, Eigen::Vector3d{8.0e-5, -1.5e-5, 1.0e-5},
        Eigen::Vector3d{1.0e-5, -2.0e-5, 1.5e-5});

    MultiscaleCoordinator coord;
    coord.add_critical_element(ElementKinematics{ek});
    coord.build_sub_models(SubModelSpec{W, H, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    const auto solve = ev.solve_step(0.0);
    // mixed elastic reference case converges before pattern reuse audit
    REQUIRE(solve.converged);

    const auto first = ev.section_response(W, H, 1.0e-6);
    const auto second = ev.section_response(W, H, 1.0e-6);

    // first condensed response is available
    CHECK(first.condensed_tangent_status == CondensedTangentStatus::Success);
    // second condensed response is available
    CHECK(second.condensed_tangent_status == CondensedTangentStatus::Success);
    // first condensed call performs the initial symbolic analysis
    CHECK(!first.condensed_pattern_reused);
    // second condensed call reuses the symbolic factorization pattern
    CHECK(second.condensed_pattern_reused);
    // first condensed call reports one symbolic factorization
    CHECK(first.condensed_symbolic_factorizations == 1);
    // second condensed call does not trigger a second symbolic factorization
    CHECK(second.condensed_symbolic_factorizations == 1);
    // pattern reuse leaves the condensed tangent unchanged
    CHECK((first.tangent - second.tangent).norm()
              / std::max({1.0, first.tangent.norm(), second.tangent.norm()})
          < 1.0e-14);
}

namespace {

// Reinforced prism with interior rebar nodes.  The persistent-SNES residual
// and Jacobian then read Context::penalty_couplings: a context left at the
// address of a moved-from evolver sees an empty coupling list, the interior
// truss nodes lose all transverse stiffness and the subsequent solve fails,
// whether or not the freed memory has been reused.
constexpr double kMoveW = 0.30;
constexpr double kMoveH = 0.40;

void build_reinforced_site(MultiscaleCoordinator& coord)
{
    coord.add_critical_element(make_ek(
        0, Eigen::Vector3d{5.0e-5, 0.0, 0.0}, Eigen::Vector3d::Zero()));
    SubModelSpec spec{kMoveW, kMoveH, 2, 2, 4};
    spec.rebar_bars = {
        {-kMoveW / 2 + 0.04, -kMoveH / 2 + 0.04, 3.14e-4},
        { kMoveW / 2 - 0.04, -kMoveH / 2 + 0.04, 3.14e-4},
        {-kMoveW / 2 + 0.04,  kMoveH / 2 - 0.04, 3.14e-4},
        { kMoveW / 2 - 0.04,  kMoveH / 2 - 0.04, 3.14e-4},
    };
    coord.build_sub_models(spec);
}

void configure_reinforced(NonlinearSubModelEvolver& ev)
{
    ev.set_rebar_material(200000.0, 420.0, 0.01);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
}

// Subsequent macro step in the elastic range (cracking starts near 1e-4).
[[nodiscard]] SubModelSolverResult solve_axial_step(
    NonlinearSubModelEvolver& ev,
    MultiscaleCoordinator& coord,
    double axial_u,
    double time)
{
    SectionKinematics kin_B = coord.sub_models()[0].kin_B;
    kin_B.u_local[0] = axial_u;
    ev.update_kinematics(coord.sub_models()[0].kin_A, kin_B);
    return ev.solve_step(time);
}

void check_same_response(NonlinearSubModelEvolver& moved,
                         const SubModelSolverResult& r_moved,
                         NonlinearSubModelEvolver& twin,
                         const SubModelSolverResult& r_twin)
{
    // the unmoved twin converges
    REQUIRE(r_twin.converged);
    // the relocated evolver converges too
    REQUIRE(r_moved.converged);
    // same Newton path
    CHECK(r_moved.snes_iterations == r_twin.snes_iterations);
    // same averaged stress
    CHECK(relative_norm(r_moved.avg_stress, r_twin.avg_stress) < 1.0e-12);
    // same section forces
    CHECK(relative_norm(moved.compute_volume_average_forces(kMoveW, kMoveH),
                        twin.compute_volume_average_forces(kMoveW, kMoveH))
          < 1.0e-12);
}

}  // namespace

TEST_CASE_FIXTURE(QuietSolvers, "evolver relocated by vector growth after its first solve keeps solving")
{
    MultiscaleCoordinator coord_twin;
    MultiscaleCoordinator coord_moved;
    MultiscaleCoordinator coord_filler;
    build_reinforced_site(coord_twin);
    build_reinforced_site(coord_moved);
    build_reinforced_site(coord_filler);

    NonlinearSubModelEvolver twin(coord_twin.sub_models()[0], 30.0, ".", 9999);
    configure_reinforced(twin);

    std::vector<NonlinearSubModelEvolver> pool;
    pool.reserve(1);
    pool.emplace_back(coord_moved.sub_models()[0], 30.0, ".", 9999);
    configure_reinforced(pool.front());

    // both first solves converge
    REQUIRE(twin.solve_step(0.0).converged);
    REQUIRE(pool.front().solve_step(0.0).converged);

    // Growing past the reserved capacity move-constructs the solved evolver
    // into new storage and destroys the old element, SNES context included.
    const auto capacity_before = pool.capacity();
    pool.emplace_back(coord_filler.sub_models()[0], 30.0, ".", 9999);
    // the vector reallocated
    REQUIRE(pool.capacity() > capacity_before);

    const auto r_twin = solve_axial_step(twin, coord_twin, 8.0e-5, 0.01);
    const auto r_moved =
        solve_axial_step(pool.front(), coord_moved, 8.0e-5, 0.01);
    check_same_response(pool.front(), r_moved, twin, r_twin);
}

TEST_CASE_FIXTURE(QuietSolvers, "move-constructed and move-assigned evolvers solve like an unmoved twin")
{
    MultiscaleCoordinator coord_twin;
    MultiscaleCoordinator coord_moved;
    MultiscaleCoordinator coord_spare;
    build_reinforced_site(coord_twin);
    build_reinforced_site(coord_moved);
    build_reinforced_site(coord_spare);

    NonlinearSubModelEvolver twin(coord_twin.sub_models()[0], 30.0, ".", 9999);
    configure_reinforced(twin);
    NonlinearSubModelEvolver source(
        coord_moved.sub_models()[0], 30.0, ".", 9999);
    configure_reinforced(source);

    // both first solves converge
    REQUIRE(twin.solve_step(0.0).converged);
    REQUIRE(source.solve_step(0.0).converged);

    // The source stays alive, so a context left at its address would still
    // be readable; its coupling list, however, has been moved out.
    NonlinearSubModelEvolver moved{std::move(source)};
    const auto r_twin_1 = solve_axial_step(twin, coord_twin, 8.0e-5, 0.01);
    const auto r_moved_1 =
        solve_axial_step(moved, coord_moved, 8.0e-5, 0.01);
    check_same_response(moved, r_moved_1, twin, r_twin_1);

    // Move assignment over an evolver that owns a live SNES of its own.
    NonlinearSubModelEvolver target(
        coord_spare.sub_models()[0], 30.0, ".", 9999);
    configure_reinforced(target);
    // the overwritten evolver had solved before
    REQUIRE(target.solve_step(0.0).converged);
    target = std::move(moved);

    const auto r_twin_2 = solve_axial_step(twin, coord_twin, 6.5e-5, 0.02);
    const auto r_target_2 =
        solve_axial_step(target, coord_moved, 6.5e-5, 0.02);
    check_same_response(target, r_target_2, twin, r_twin_2);
}
