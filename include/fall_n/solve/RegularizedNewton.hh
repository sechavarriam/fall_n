// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once
/// \file
/// Natural-parameter continuation with a shifted Newton iteration per step:
/// solve::RegularizedNewton solves (K_T + μI) δu = −R with μ scheduled by a solve::ShiftSchedule
/// (solve::LevenbergMarquardt, solve::NoShift) and an optional solve::Deflation
/// (solve::PowerDeflation), over a solve::Backend such as solve::AnalysisAdapter; an
/// EnergyBackend adds the incremental potential that the energy line search reads
/// [Levenberg1944_LeastSquares] [Marquardt1963_Algorithm] [KelleyKeyes1998_PseudoTransient].
/// solve::ContinuationReport records a step of this engine and of solve::EnergyMinimizer.

#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/Error.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::solve {

/// Schedule of the diagonal shift μ [F/L] across the iterations of one step.
///
/// initial() gives μ at the start of a step, on_accept(μ) the shift after an accepted
/// iteration and on_reject(μ, μ_max) the shift after a rejected one, at most μ_max (see
/// RegularizedNewton for the acceptance test). The solver also clamps μ to μ_max before every
/// solve.
/// \tparam P  schedule type; the three members are called on a const object and return a value
///            convertible to double
template <typename P>
concept ShiftSchedule = requires(const P p, double mu, double mu_max) {
    { p.initial() } -> std::convertible_to<double>;
    { p.on_accept(mu) } -> std::convertible_to<double>;
    { p.on_reject(mu, mu_max) } -> std::convertible_to<double>;
};

/// Multiplicative Levenberg–Marquardt schedule [Levenberg1944_LeastSquares]
/// [Marquardt1963_Algorithm] [More1978_LevenbergMarquardt].
///
/// μ ← max(floor, drop μ) after an accepted iteration and μ ← min(grow μ, μ_max) after a
/// rejected one. With start = 0 a rejection keeps μ = 0, because the updates are
/// multiplicative.
struct LevenbergMarquardt {
    /// Shift μ₀ at the start of every step, absolute rather than scaled by K_T [F/L].
    ///
    /// Unlike RegularizedOptions::shift_cap, which is relative to ‖diag K_T‖₂, start is in the
    /// units of the stiffness, so the default 10⁻² is a different shift in each unit system
    /// and, for a structural model in N–mm or MN–m, far below the diagonal entries of K_T. A
    /// run of rejected iterations multiplies μ by at most grow^max_stall (4¹² ≈ 1.7 × 10⁷ with
    /// the defaults) before the stall rule of RegularizedNewton stops the step, so from a start
    /// that small the shift can stay negligible against K_T until the step stalls. Choose
    /// start from the stiffness of the model, for example a fraction of a typical diagonal
    /// entry of K_T.
    double start{1.0e-2};
    double grow{4.0};  ///< factor after a rejected iteration, > 1 (not checked) [-]
    double drop{0.3};  ///< factor after an accepted iteration, in (0, 1) (not checked) [-]
    double floor{0.0}; ///< lower bound of μ after a drop [F/L]
    /// μ₀ = start.
    [[nodiscard]] constexpr double initial() const noexcept { return start; }
    /// max(floor, drop μ).
    [[nodiscard]] constexpr double on_accept(double mu) const noexcept
    {
        return std::max(floor, mu * drop);
    }
    /// min(grow μ, μ_max).
    [[nodiscard]] constexpr double on_reject(double mu, double mu_max) const noexcept
    {
        return std::min(mu * grow, mu_max);
    }
};

/// Zero shift: plain Newton on K_T, for well-conditioned paths.
struct NoShift {
    /// 0.
    [[nodiscard]] static constexpr double initial() noexcept { return 0.0; }
    /// 0.
    [[nodiscard]] static constexpr double on_accept(double) noexcept { return 0.0; }
    /// 0.
    [[nodiscard]] static constexpr double on_reject(double, double) noexcept { return 0.0; }
};

static_assert(ShiftSchedule<LevenbergMarquardt>);
static_assert(ShiftSchedule<NoShift>);

/// Deflation that repels the iterate from registered roots, for branch selection.
///
/// After a load reversal a softening law with a fixed smeared crack admits several equilibria,
/// and the shifted Newton iteration can settle on a spurious one with a higher force. The
/// deflated residual G(u) = η(u) R(u) keeps the other roots of R and loses the registered
/// roots u_i. Its Newton direction is the undeflated one scaled by
/// τ = 1 / (1 − (∇η/η)·δu_N), a rank-one Sherman–Morrison update
/// [GolubVanLoan2013_MatrixComputations]. This is the deflation of Farrell, Birkisson and Funke
/// (2015).
///
/// Requirements: D::enabled is a compile-time bool, and with false the solver discards every
/// deflation branch through if constexpr; d.factor(u, δu, roots, work) returns τ and
/// d.multiplier(u, roots, work) returns η(u), where roots are the registered states and work is
/// a scratch vector of the layout of u.
/// \tparam D  deflation type
template <typename D>
concept Deflation = requires(const D d,
                             petsc::detail::AsUnknowns u,
                             petsc::detail::AsUnknowns du,
                             const std::vector<petsc::OwnedUnknowns>& roots,
                             petsc::detail::AsUnknowns work) {
    { D::enabled } -> std::convertible_to<bool>;
    { d.factor(u, du, roots, work) } -> std::convertible_to<double>;
    { d.multiplier(u, roots, work) } -> std::convertible_to<double>;
};

/// No deflation: enabled is false and both members return 1.
struct NoDeflation {
    static constexpr bool enabled = false; ///< the solver compiles no deflation branch
    /// τ = 1.
    [[nodiscard]] double factor(petsc::Unknowns,
                                petsc::Unknowns,
                                const std::vector<petsc::OwnedUnknowns>&,
                                petsc::Unknowns) const noexcept
    {
        return 1.0;
    }
    /// η = 1.
    [[nodiscard]] double multiplier(petsc::Unknowns,
                                    const std::vector<petsc::OwnedUnknowns>&,
                                    petsc::Unknowns) const noexcept
    {
        return 1.0;
    }
};

/// Power deflation operator η(u) = Π_i (‖u − u_i‖^(−p) + σ) of Farrell, Birkisson and Funke
/// (2015), with p = power and σ = offset.
struct PowerDeflation {
    static constexpr bool enabled = true; ///< the solver compiles its deflation branches
    double power{2.0};                    ///< exponent p of the distance to each root [-]
    /// Additive constant σ of each factor; σ = 1 makes η → 1 far from the roots [L^(−p)].
    double offset{1.0};
    double max_factor{50.0}; ///< bound τ_max on |τ| [-]

    /// Value of η(u), a plain product over the registered roots; distances below 1e-30 are
    /// raised to 1e-30.
    ///
    /// The solver compares ‖R(u_t)‖ η(u_t) with ‖R(u)‖ η(u) across an iteration, so it accepts
    /// a move that leaves a spurious basin even when ‖R‖ rises.
    /// \param u      state [L]
    /// \param roots  registered roots u_i [L]
    /// \param work   scratch vector of the layout of u; overwritten
    /// \return η(u), 1 without roots
    /// \throws petsc::Error when a PETSc call fails
    [[nodiscard]] double multiplier(petsc::Unknowns u,
                                    const std::vector<petsc::OwnedUnknowns>& roots,
                                    petsc::Unknowns work) const
    {
        double e = 1.0;
        for (const auto& ri : roots) {
            FALL_N_PETSC_CHECK(VecWAXPY(work, -1.0, ri.get(), u)); // u - u_i
            PetscReal d = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(work, NORM_2, &d));
            const double dd = std::max<double>(static_cast<double>(d), 1.0e-30);
            e *= std::pow(dd, -power) + offset;
        }
        return e;
    }

    /// Scale factor τ = 1 / (1 − s) of the deflated direction, s = (∇η/η)·δu.
    ///
    /// With d_i = ‖u − u_i‖ and m_i = d_i^(−p) + σ,
    /// s = Σ_i −p d_i^(−p−2) (u − u_i)·δu / m_i. A root closer than 1e-30 is skipped, a
    /// denominator |1 − s| < 1e-30 becomes ±1e-30 with its sign, and τ is clamped to
    /// ±max_factor with its sign.
    /// \param u      current iterate [L]
    /// \param du_N   undeflated direction δu [L]
    /// \param roots  registered roots u_i [L]
    /// \param work   scratch vector of the layout of u; overwritten
    /// \return τ, 1 without roots
    /// \throws petsc::Error when a PETSc call fails
    [[nodiscard]] double factor(petsc::Unknowns u,
                                petsc::Unknowns du_N,
                                const std::vector<petsc::OwnedUnknowns>& roots,
                                petsc::Unknowns work) const
    {
        if (roots.empty())
            return 1.0;
        double s = 0.0; // (grad eta / eta) . du_N
        for (const auto& ri : roots) {
            FALL_N_PETSC_CHECK(VecWAXPY(work, -1.0, ri.get(), u)); // u - u_i
            PetscReal d = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(work, NORM_2, &d));
            const double dd = static_cast<double>(d);
            if (dd < 1.0e-30)
                continue;                                   // at the root; skip
            const double m = std::pow(dd, -power) + offset; // m_i
            PetscScalar dot = 0.0;
            FALL_N_PETSC_CHECK(VecDot(work, du_N, &dot)); // (u-u_i).du_N
            s +=
                (-power * std::pow(dd, -power - 2.0) * static_cast<double>(PetscRealPart(dot))) / m;
        }
        double denom = 1.0 - s;
        if (std::abs(denom) < 1.0e-30)
            denom = (denom < 0.0 ? -1.0e-30 : 1.0e-30);
        double tau = 1.0 / denom;
        if (std::abs(tau) > max_factor)
            tau = (tau < 0.0 ? -max_factor : max_factor);
        return tau;
    }
};

static_assert(Deflation<NoDeflation>);
static_assert(Deflation<PowerDeflation>);

/// Physics that a continuation engine drives: factories, control, residual, tangent and commit.
///
/// - b.make_vector() returns a global vector in the layout of the unknowns, b.make_matrix() a
///   matrix for K_T;
/// - b.apply_control(p) sets the control parameter p (load factor or prescribed displacement)
///   without committing anything;
/// - b.residual(u, r) writes R(u) at the applied control into r [F];
/// - b.K_T(u, k) writes the tangent stiffness K_T(u) into k [F/L];
/// - b.commit(u, p) installs u as the converged state at p and commits the material history.
///
/// residual and K_T may throw fall_n::DomainError for a trial state outside a material's
/// domain; the engines treat it as a failed step. solve::AnalysisAdapter models this concept
/// over NonlinearAnalysis.
/// \tparam B  backend type, used through a non-const reference
template <typename B>
concept Backend =
    requires(B& b, petsc::detail::AsUnknowns u, petsc::detail::AsUnknowns r, Mat k, double p) {
        { b.make_vector() } -> std::convertible_to<petsc::OwnedUnknowns>;
        { b.make_matrix() } -> std::convertible_to<petsc::OwnedMat>;
        b.apply_control(p);
        b.residual(u, r);
        b.K_T(u, k);
        b.commit(u, p);
    };

/// A solve::Backend that also reports the incremental potential between two states.
///
/// b.incremental_energy(u, u_ref) returns Π(u) − Π(u_ref) [F·L] at the applied control, with the
/// committed history frozen, so that R = ∇Π and K_T = ∇²Π within a step. solve::EnergyMinimizer
/// requires it, and solve::RegularizedNewton runs its energy line search over such a backend.
/// \tparam B  backend type, used through a non-const reference
template <typename B>
concept EnergyBackend =
    Backend<B> && requires(B& b, petsc::detail::AsUnknowns u, petsc::detail::AsUnknowns u_ref) {
        { b.incremental_energy(u, u_ref) } -> std::convertible_to<double>;
    };

/// Options of solve::RegularizedNewton.
struct RegularizedOptions {
    /// Iteration budget of a step. With the proximal pass, stage A gets max(10, max_iter/2) and
    /// stage B the iterations left (all of them after a fallback).
    int max_iter{120};
    double atol{1.0e-6}; ///< the step converges when ‖R‖₂ ≤ atol [F]
    /// The step converges when ‖R‖₂ ≤ rtol ‖R₀‖₂, R₀ the residual at the warm start, after the
    /// secant predictor [-].
    double rtol{1.0e-6};
    double shift_cap{1.0e-1}; ///< μ_max = shift_cap ‖diag K_T‖₂, with K_T at the warm start [-]
    /// The step stops after more than max_stall consecutive iterations that do not lower the
    /// best ‖R‖₂ of the step by 0.01 %.
    int max_stall{12};
    /// A step that stops without converging (stall or budget) but ends with ‖R‖₂ ≤ accept_atol
    /// is reported converged and committed; see RegularizedNewton [F].
    double accept_atol{1.0e-5};
    /// Secant predictor: the warm start becomes u_k + s (u_k − u_{k−1}) with
    /// s = (p − p_k)/(p_k − p_{k−1}) clamped to ±secant_cap. It needs two accepted steps and a
    /// gap |p_k − p_{k−1}| > 1e-30, and it is dropped when its residual exceeds that of the plain
    /// warm start u_k. At a load reversal the plain warm start sits on the softened extreme and
    /// the shifted iteration can relax onto a spurious equilibrium with a higher force; the
    /// secant guess already points down the elastic unloading branch. Off by default.
    bool secant{false};
    /// Bound on |s|, so that a small gap p_k − p_{k−1} cannot blow up the guess [-].
    double secant_cap{4.0};
    /// Energy line search, active only when the Physics also has incremental_energy(u, u_ref)
    /// (solve::EnergyBackend) and ignored otherwise. With K_T + μI positive definite the shifted
    /// direction descends the incremental potential Π, R = ∇Π, so a full step that raises Π
    /// jumps a barrier into another basin. After an iteration passes the residual test, its
    /// length α is halved up to max_cuts times while Π(u + α δu) − Π(u) > 0 (plus the proximal
    /// term in stage A); the iteration is rejected, and μ grows, when Π still rises or the
    /// residual test then fails. For large μ the direction tends to −R/μ, gradient descent on Π
    /// [NocedalWright2006_NumericalOptimization]. Off by default.
    /// Deviation from [Armijo1966_Minimization]: the test is plain decrease (c₁ = 0) with
    /// backtracking factor ½.
    bool energy_search{false};
    int max_cuts{4}; ///< maximum halvings of α in the energy line search
    /// Proximal pass for branch selection by continuity, off when 0 [-].
    ///
    /// With proximal > 0 the step first runs stage A, a proximal-point flow: each sub-step
    /// solves argmin Π(u) + κ/2 ‖u − a‖² (residual R + κ(u − a), matrix K_T + (μ + κ)I) with
    /// κ = proximal ‖diag K_T‖₂ / √N, the RMS of the diagonal of K_T at the warm start, a
    /// per-DOF scale (the 2-norm grows with √N). The anchor a starts at the warm start and moves
    /// to each converged sub-step, a backward Euler step of the gradient flow u' = −∇Π with step
    /// 1/κ, until a sub-step moves by at most 1e-8 max(1, ‖u‖). Stage B (κ = 0) then polishes to
    /// equilibrium. If stage A spends its budget or stalls first, u goes back to the warm start
    /// and stage B runs as a plain solve with the full budget and μ₀.
    double proximal{0.0};
};

/// Outcome of one step of solve::RegularizedNewton or solve::EnergyMinimizer.
struct ContinuationReport {
    /// True when the step met its tolerance or ended with ‖R‖₂ ≤ accept_atol; exactly the steps
    /// with true are committed.
    bool converged{false};
    /// Iterations of the step: shifted Newton iterations (both proximal stages counted unless
    /// stage A fell back) or TAO iterations.
    int num_iter{0};
    double residual{0.0}; ///< ‖R‖₂ at the end of the step; infinity after a domain error [F]
    double shift{0.0};    ///< shift μ at the end of the step; always 0 for EnergyMinimizer [F/L]
    /// The step failed because a trial state left a material's domain
    /// (fall_n::DomainError from the residual or tangent assembly).
    bool domain_error{false};
};

/// Natural-parameter continuation that solves each step with a shifted Newton iteration.
///
/// advance(p) applies the control p and iterates (K_T + μI) δu = −R from the warm start
/// [Levenberg1944_LeastSquares] [Marquardt1963_Algorithm]. An iteration is accepted when ‖R‖₂
/// decreases (the deflated residual when roots are registered); μ then relaxes by
/// Reg::on_accept. Otherwise u is kept and μ grows by Reg::on_reject, up to
/// μ_max = shift_cap ‖diag K_T‖₂ at the warm start. μ > 0 makes a near-singular K_T solvable,
/// so the step crosses limit points where plain Newton stalls; μ → 0 on well-conditioned
/// branches recovers the local Newton step, which from the last converged state stays on the
/// continuous branch at a load reversal. The shifted step is a linearized backward Euler step
/// of the gradient flow u' = −R with pseudo-time step 1/μ, the pseudo-transient continuation
/// of [KelleyKeyes1998_PseudoTransient]. Options add a secant predictor, an energy line search
/// and a proximal pass (see RegularizedOptions), and Defl adds deflation from registered roots.
///
/// When a step is committed. The iteration stops when ‖R‖₂ ≤ atol or ‖R‖₂ ≤ rtol ‖R₀‖₂
/// (converged), after more than max_stall iterations without progress, or when the budget is
/// spent. A step that stopped for a stall or the budget is still reported converged when its
/// final ‖R‖₂ ≤ accept_atol, and advance commits through Physics::commit exactly the steps
/// reported converged. With the defaults (atol 1e-6, accept_atol 1e-5) a step whose residual stalls
/// between the two bounds becomes committed history, and the report does not tell it apart
/// from a step that met the tolerance (known limitation). Every other step is rolled back.
///
/// The linear solver is a direct LU (KSPPREONLY with PCLU) on the communicator of the backend's
/// vectors; the PETSc options database is not read.
/// \tparam Physics  physics; models solve::Backend
/// \tparam Reg      shift schedule; models solve::ShiftSchedule, LevenbergMarquardt by default
/// \tparam Defl     deflation; models solve::Deflation, NoDeflation by default, with which every
///                  deflation branch is discarded at compile time
template <Backend Physics, ShiftSchedule Reg = LevenbergMarquardt, Deflation Defl = NoDeflation>
class RegularizedNewton {
public:
    /// Allocates the work vectors and K_T through the backend and creates the LU solver; the
    /// solution starts at u = 0.
    /// \param backend  physics, moved into the solver
    /// \param cfg      options
    /// \param reg      shift schedule
    /// \param defl     deflation operator
    /// \throws petsc::Error when a PETSc call fails
    explicit RegularizedNewton(Physics backend,
                               RegularizedOptions cfg = {},
                               Reg reg = {},
                               Defl defl = {})
        : backend_(std::move(backend)), cfg_(cfg), reg_(reg), defl_(defl)
    {
        u_ = backend_.make_vector();
        R_ = backend_.make_vector();
        du_ = backend_.make_vector();
        ut_ = backend_.make_vector();
        dg_ = backend_.make_vector();
        u_prev_ = backend_.make_vector(); // second-last accepted (secant)
        u_hold_ = backend_.make_vector(); // step start / rejected iterate
        pv_ = backend_.make_vector();     // proximal work vector (u - a)
        pa_ = backend_.make_vector();     // proximal flow anchor a
        p0_ = backend_.make_vector();     // proximal restore point (warm start)
        w_ = backend_.make_vector();      // deflation work vector
        K_ = backend_.make_matrix();
        FALL_N_PETSC_CHECK(
            KSPCreate(PetscObjectComm(reinterpret_cast<PetscObject>(u_.get())), ksp_.ptr()));
        FALL_N_PETSC_CHECK(KSPSetType(ksp_.get(), KSPPREONLY));
        PC pc{};
        FALL_N_PETSC_CHECK(KSPGetPC(ksp_.get(), &pc));
        FALL_N_PETSC_CHECK(PCSetType(pc, PCLU));
        FALL_N_PETSC_CHECK(VecSet(u_, 0.0));
    }

    /// Advances the path to the control parameter p, warm-started from the current solution.
    ///
    /// A step reported converged (see the class description) is committed through
    /// Physics::commit and shifts the secant history. Any other step commits nothing: the
    /// secant history and solution() stay as before the call, the backend's control stays at
    /// p until the next apply_control, and last_iterate() gives the rejected iterate, so the
    /// caller can cut the step and retry. A fall_n::DomainError from the assembly fails the
    /// step the same way, with domain_error set.
    /// \param p  control parameter of the step
    /// \return the report of the step
    /// \throws petsc::Error when a PETSc call fails; solution() may then hold a trial iterate
    ContinuationReport advance(double p)
    {
        ContinuationReport result{};
        try {
            result = solve_step_(p);
        } catch (const DomainError&) {
            result.converged = false;
            result.residual = std::numeric_limits<double>::infinity();
            result.domain_error = true;
        }
        last_converged_ = result.converged;
        if (!result.converged) {
            // Nothing is committed and the secant history is left as it was:
            //  u_ goes back to the state the step started from, and u_hold_
            //  keeps the rejected iterate for last_iterate().
            FALL_N_PETSC_CHECK(VecSwap(u_, u_hold_));
            return result;
        }

        backend_.commit(u_, p);

        // Shift the secant history: the state we started from (u_hold_ = u_k)
        //  becomes u_{k-1}; the just-accepted u_ becomes u_k at p.
        FALL_N_PETSC_CHECK(VecCopy(u_hold_, u_prev_));
        p_prev_ = p_curr_;
        p_curr_ = p;
        if (accepted_ < 2)
            ++accepted_;

        return result;
    }

private:
    /// Solves the step to p without committing it; the body of advance().
    ///
    /// The step start is copied to u_hold_ before any assembly, so a failed step can always be
    /// undone. The reported residual and the accept_atol test use the true residual R(u), also
    /// after the proximal pass.
    /// \throws fall_n::DomainError from the backend's residual or tangent
    ContinuationReport solve_step_(double p)
    {
        // The step start u_k: u_{k-1} of the next secant, and the fallback when the secant
        //  guess is worse than the plain warm start.
        FALL_N_PETSC_CHECK(VecCopy(u_, u_hold_));

        backend_.apply_control(p);

        // Secant predictor (see RegularizedOptions::secant): extrapolate u along the control
        //  parameter, with two accepted states and a bounded scale. If the guess raises the
        //  residual over the plain warm start, fall back to u_k.
        if (cfg_.secant && accepted_ >= 2 && std::abs(p_curr_ - p_prev_) > 1.0e-30) {
            double s = (p - p_curr_) / (p_curr_ - p_prev_);
            s = std::clamp(s, -cfg_.secant_cap, cfg_.secant_cap);
            FALL_N_PETSC_CHECK(VecWAXPY(du_, -1.0, u_prev_, u_)); // u_k-u_{k-1}
            backend_.residual(u_, R_);
            const double r_warm = norm_(R_);
            FALL_N_PETSC_CHECK(VecAXPY(u_, s, du_)); // u_k + s*(Δ)
            backend_.residual(u_, R_);
            if (norm_(R_) > r_warm) { // the guess did not help
                FALL_N_PETSC_CHECK(VecCopy(u_hold_, u_));
            }
        }

        // mu_max from the stiffness scale ||diag(K_T)||_2 at the warm-start.
        backend_.K_T(u_, K_.get());
        FALL_N_PETSC_CHECK(MatGetDiagonal(K_.get(), dg_));
        PetscReal diagn = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(dg_, NORM_2, &diagn));
        const double mu_max = cfg_.shift_cap * std::max<double>(diagn, 1.0e-30);

        backend_.residual(u_, R_);
        const double r0 = std::max(norm_(R_), 1.0e-30);
        double mu = reg_.initial();
        int it = 0;
        bool converged = false;

        // Proximal pass (see RegularizedOptions::proximal). Stage A solves
        //     argmin_u  Pi(u) + kappa/2 ||u - a||^2
        //  (residual R + kappa (u - a), matrix K_T + kappa I). kappa convexifies the
        //  incremental potential and biases the solution toward the basin connected to the
        //  last accepted state: branch selection by continuity, the per-step counterpart of the
        //  per-iteration mu, pseudo-transient continuation in proximal-point form. Stage B
        //  (kappa = 0) polishes from that basin to equilibrium. With proximal = 0 stage A does
        //  not run. kappa scales with the RMS of diag(K_T), a per-DOF stiffness; the full
        //  2-norm grows with sqrt(N). mu_max keeps the 2-norm scale.
        PetscInt prox_n = 1;
        FALL_N_PETSC_CHECK(VecGetSize(dg_, &prox_n));
        const double diag_rms =
            diagn / std::sqrt(static_cast<double>(std::max<PetscInt>(prox_n, 1)));
        const double kappa_full =
            cfg_.proximal > 0.0 ? cfg_.proximal * std::max<double>(diag_rms, 1.0e-30) : 0.0;
        // The anchor a advances with each converged sub-step (backward Euler on the gradient
        //  flow u' = -grad Pi with step 1/kappa): one proximal step anchored at the warm start
        //  stops halfway when the basin is far, and the flow walks the rest.
        if (kappa_full > 0.0) {
            FALL_N_PETSC_CHECK(VecCopy(u_, pa_));
            FALL_N_PETSC_CHECK(VecCopy(u_, p0_)); // restore point
        }
        // Residual at x, plus the proximal term kappa (x - a) when kappa > 0.
        const auto eval_residual = [&](petsc::Unknowns x, petsc::Unknowns r, double kappa) {
            backend_.residual(x, r);
            if (kappa > 0.0) {
                FALL_N_PETSC_CHECK(VecWAXPY(pv_, -1.0, pa_, x)); // x - a
                FALL_N_PETSC_CHECK(VecAXPY(r, kappa, pv_));
            }
        };
        // Proximal part of the stage-A energy merit, kappa/2 (||xt - a||^2 - ||x - a||^2).
        const auto prox_energy_delta = [&](petsc::Unknowns xt, petsc::Unknowns x, double kappa) {
            FALL_N_PETSC_CHECK(VecWAXPY(pv_, -1.0, pa_, xt));
            PetscReal nt = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(pv_, NORM_2, &nt));
            FALL_N_PETSC_CHECK(VecWAXPY(pv_, -1.0, pa_, x));
            PetscReal nx = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(pv_, NORM_2, &nx));
            return 0.5 * kappa *
                   (static_cast<double>(nt) * static_cast<double>(nt) -
                    static_cast<double>(nx) * static_cast<double>(nx));
        };

        // The loop runs stage A (proximal) and then stage B (plain); without the proximal pass
        //  only stage B runs.
        for (int phase = (kappa_full > 0.0 ? 0 : 1); phase < 2; ++phase) {
            const double kappa = (phase == 0) ? kappa_full : 0.0;
            const int it_cap = (phase == 0) ? std::max(10, cfg_.max_iter / 2) : cfg_.max_iter;
            if (phase == 0) {
                eval_residual(u_, R_, kappa);
            } else if (kappa_full > 0.0) {
                eval_residual(u_, R_, 0.0); // true residual
            }
            bool phase_conv = false;
            bool flow_stationary = false;
            for (;;) { // proximal flow loop; a single pass when kappa = 0
                double r_best = std::max(norm_(R_), 1.0e-30);
                int stag = 0;
                phase_conv = false;
                for (; it < it_cap; ++it) {
                    const double rn = norm_(R_);
                    if (rn <= cfg_.atol || rn <= cfg_.rtol * r0) {
                        phase_conv = true;
                        break;
                    }
                    if (rn < r_best * 0.9999) {
                        r_best = rn;
                        stag = 0;
                    } else if (++stag > cfg_.max_stall)
                        break; // stalled: stop here

                    backend_.K_T(u_, K_.get());
                    mu = std::min(mu, mu_max);
                    if (mu + kappa > 0.0) {
                        FALL_N_PETSC_CHECK(MatShift(K_.get(), mu + kappa)); // K + (mu+kappa) I
                    }
                    FALL_N_PETSC_CHECK(KSPSetOperators(ksp_.get(), K_.get(), K_.get()));
                    FALL_N_PETSC_CHECK(VecScale(R_, -1.0)); // -R
                    FALL_N_PETSC_CHECK(KSPSolve(ksp_.get(), R_, du_));
                    if constexpr (Defl::enabled) {
                        if (!roots_.empty()) {
                            // The factor scales the shifted direction, so the step solves
                            //  (eta (K_T + (mu + kappa) I) + R grad(eta)^T) du_G = -eta R, with
                            //  R the residual of the stage: the shifted system of the deflated
                            //  residual with the shift scaled by eta.
                            const double tau = defl_.factor(u_, du_, roots_, w_);
                            FALL_N_PETSC_CHECK(VecScale(du_, tau)); // du_G = tau du_N
                        }
                    }
                    FALL_N_PETSC_CHECK(VecWAXPY(ut_, 1.0, du_, u_)); // u+du
                    eval_residual(ut_, R_, kappa);
                    double rnew = norm_(R_);
                    // Residual test of the trial iterate against the current one.
                    const auto residual_accept = [&](double rnew_) {
                        if constexpr (Defl::enabled) {
                            if (!roots_.empty()) {
                                // Compare the DEFLATED residual so LM keeps the
                                //  step that escapes a spurious basin even if
                                //  ||F|| ticks up locally.
                                const double eu = defl_.multiplier(u_, roots_, w_);
                                const double et = defl_.multiplier(ut_, roots_, w_);
                                return (rnew_ * et) < (rn * eu);
                            }
                            return rnew_ < rn;
                        } else {
                            return rnew_ < rn;
                        }
                    };
                    bool accept_step = residual_accept(rnew);
                    // Energy line search (see RegularizedOptions::energy_search), compiled only
                    //  for an EnergyBackend.
                    if constexpr (EnergyBackend<Physics>) {
                        if (cfg_.energy_search && accept_step) {
                            double alpha = 1.0;
                            double e = backend_.incremental_energy(ut_, u_);
                            if (kappa > 0.0) {
                                e += prox_energy_delta(ut_, u_, kappa);
                            }
                            int bt = 0;
                            while (e > 0.0 && bt < cfg_.max_cuts) {
                                alpha *= 0.5;
                                FALL_N_PETSC_CHECK(VecWAXPY(ut_, alpha, du_, u_));
                                eval_residual(ut_, R_, kappa);
                                rnew = norm_(R_);
                                ++bt;
                                e = backend_.incremental_energy(ut_, u_);
                                if (kappa > 0.0) {
                                    e += prox_energy_delta(ut_, u_, kappa);
                                }
                            }
                            accept_step = (e <= 0.0) && residual_accept(rnew);
                        }
                    }
                    if (accept_step) {
                        FALL_N_PETSC_CHECK(VecCopy(ut_, u_));
                        mu = reg_.on_accept(mu);
                    } else {
                        mu = reg_.on_reject(mu, mu_max);
                        eval_residual(u_, R_, kappa); // R back at u
                    }
                }
                if (phase != 0 || !phase_conv || it >= it_cap)
                    break;
                // Is the flow stationary? When the proximal sub-step converged with
                //  ||u - a|| ~ 0, grad Pi ~ 0 at a point the flow reaches, which is not a maximum
                //  or saddle (those repel the iteration); otherwise the anchor advances (backward
                //  Euler) and the next sub-step is solved.
                {
                    FALL_N_PETSC_CHECK(VecWAXPY(pv_, -1.0, pa_, u_));
                    PetscReal step_n = 0.0, u_n = 0.0;
                    FALL_N_PETSC_CHECK(VecNorm(pv_, NORM_2, &step_n));
                    FALL_N_PETSC_CHECK(VecNorm(u_, NORM_2, &u_n));
                    if (static_cast<double>(step_n) <=
                        1.0e-8 * std::max(1.0, static_cast<double>(u_n))) {
                        flow_stationary = true;
                        break; // stationary: the flow reached a minimum
                    }
                    FALL_N_PETSC_CHECK(VecCopy(u_, pa_));
                    eval_residual(u_, R_, kappa); // re-anchored
                }
            }
            if (phase == 0 && !flow_stationary) {
                // Fallback: the flow ran out of budget or stalled halfway. That intermediate
                //  state is biased by kappa and must not be committed, so the warm start is
                //  restored and stage B runs as a plain solve with the full budget.
                FALL_N_PETSC_CHECK(VecCopy(p0_, u_));
                it = 0;
                mu = reg_.initial();
                continue;
            }
            converged = phase_conv;
        }
        // The acceptance floor and the reported residual always use the true residual
        //  (stage A converges on the proximal one).
        if (kappa_full > 0.0) {
            backend_.residual(u_, R_);
        }
        const double rfinal = norm_(R_);
        // Known limitation: a stalled or budget-limited step below accept_atol counts as
        //  converged, and advance commits it.
        if (!converged && rfinal <= cfg_.accept_atol)
            converged = true;
        return {converged, it, rfinal, mu};
    }

public:
    /// Current solution u in the backend's global layout [L]: the last committed state, or the
    /// state injected by set_solution() or restore(). Owned by the solver.
    [[nodiscard]] petsc::Unknowns solution() const noexcept { return u_; }
    /// Iterate the last advance ended at: the committed solution after a converged step,
    /// the rejected iterate after a failed one [L]. Read it before any other call that changes
    /// the solver. Owned by the solver.
    [[nodiscard]] petsc::Unknowns last_iterate() const noexcept
    {
        return last_converged_ ? u_ : u_hold_;
    }
    /// The backend the solver drives.
    [[nodiscard]] Physics& backend() noexcept { return backend_; }

    // Branch selection and retry. A driver detects a spurious step, restores a checkpoint and
    //  retries with the spurious root registered. Registered roots act only when Defl is
    //  enabled; with NoDeflation these members change nothing in the iteration.

    /// Registers a root to deflate.
    /// \param r  state to repel [L]; copied into a vector made by the backend
    /// \throws petsc::Error when a PETSc call fails
    void add_root(petsc::Unknowns r)
    {
        petsc::OwnedUnknowns v = backend_.make_vector();
        FALL_N_PETSC_CHECK(VecCopy(r, v));
        roots_.push_back(std::move(v));
    }
    /// Drops every registered root.
    void clear_roots() noexcept { roots_.clear(); }
    /// Number of registered roots.
    [[nodiscard]] std::size_t num_roots() const noexcept { return roots_.size(); }

    /// Overwrites the current solution and clears the secant history, so the next advance
    /// warm-starts from u without extrapolation. The backend is not touched.
    /// \param u  state to start from [L]; copied
    /// \throws petsc::Error when a PETSc call fails
    void set_solution(petsc::Unknowns u)
    {
        FALL_N_PETSC_CHECK(VecCopy(u, u_));
        accepted_ = 0;
    }

    /// Replaces the options; they apply from the next advance.
    void set_options(const RegularizedOptions& cfg) noexcept { cfg_ = cfg; }
    /// Replaces the shift schedule; it applies from the next advance.
    void set_schedule(const Reg& reg) noexcept { reg_ = reg; }

    /// Copy of the solver vectors of the continuation (solution and secant history), so a
    /// spurious step can be rolled back and retried. It holds no material history.
    struct NewtonCheckpoint {
        ///@{
        /// u: the solution; u_prev: the second-last accepted state of the secant history [L].
        /// Both are owned copies.
        petsc::OwnedUnknowns u{}, u_prev{};
        ///@}
        double time{0.0};       ///< control parameter p_k of the last accepted state
        double prior_time{0.0}; ///< control parameter p_{k−1} of the state before it
        int num_accepted{0};    ///< accepted steps in the secant history, at most 2
    };
    /// Captures the solution and the secant history in a NewtonCheckpoint.
    /// \throws petsc::Error when a PETSc call fails
    [[nodiscard]] NewtonCheckpoint checkpoint()
    {
        NewtonCheckpoint s;
        s.u = backend_.make_vector();
        s.u_prev = backend_.make_vector();
        FALL_N_PETSC_CHECK(VecCopy(u_, s.u));
        FALL_N_PETSC_CHECK(VecCopy(u_prev_, s.u_prev));
        s.time = p_curr_;
        s.prior_time = p_prev_;
        s.num_accepted = accepted_;
        return s;
    }
    /// Restores the solution and the secant history from a checkpoint.
    ///
    /// The committed material history of the backend is not restored; the caller restores it
    /// separately. Roots, options and last_iterate() are left as they are.
    /// \param s  checkpoint made by checkpoint() of a solver on the same backend layout
    /// \throws petsc::Error when a PETSc call fails
    void restore(const NewtonCheckpoint& s)
    {
        FALL_N_PETSC_CHECK(VecCopy(s.u, u_));
        FALL_N_PETSC_CHECK(VecCopy(s.u_prev, u_prev_));
        p_curr_ = s.time;
        p_prev_ = s.prior_time;
        accepted_ = s.num_accepted;
    }

private:
    /// ‖v‖₂; the PETSc return code is not checked.
    [[nodiscard]] double norm_(petsc::Unknowns v) const
    {
        PetscReal n = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(v, NORM_2, &n));
        return static_cast<double>(n);
    }

    Physics backend_;        ///< physics, owned
    RegularizedOptions cfg_; ///< options
    Reg reg_;                ///< shift schedule
    Defl defl_;              ///< deflation operator
    /// Work vectors: u_ solution, R_ residual, du_ direction, ut_ trial iterate, dg_ diagonal
    /// of K_T, u_prev_ second-last accepted state, u_hold_ step start (then rejected iterate),
    /// w_ deflation scratch, pv_ proximal scratch, pa_ proximal anchor, p0_ warm start kept by
    /// the proximal pass.
    petsc::OwnedUnknowns u_{}, R_{}, du_{}, ut_{}, dg_{}, u_prev_{}, u_hold_{}, w_{}, pv_{}, pa_{},
        p0_{};
    petsc::OwnedMat K_{};   ///< tangent stiffness K_T, shifted in place before each solve
    petsc::OwnedKSP ksp_{}; ///< direct LU solver
    std::vector<petsc::OwnedUnknowns> roots_{}; // registered spurious roots (deflation)
    double p_curr_{0.0};                        // control of the last accepted state (secant u_k)
    double p_prev_{0.0};                        // control of the state before that (secant u_{k-1})
    int accepted_{0};                           // number of accepted steps (capped at 2)
    bool last_converged_{true};                 // outcome of the last advance
};

/// Adapts a NonlinearAnalysis to solve::Backend, header-only and without a virtual layer.
///
/// Each member forwards to the analysis: make_vector to make_vector, make_matrix to make_K_T,
/// apply_control to apply_control, residual to assemble_residual, K_T to assemble_K_T and
/// commit to accept. accept installs u as the analysis solution, commits the material state
/// when the analysis's commit rule is on, records the step at p as converged and notifies the
/// observers.
/// \tparam Analysis  NonlinearAnalysis instantiation, or any type with those members; it must
///                    outlive the adapter
template <typename Analysis>
class AnalysisAdapter {
public:
    /// Binds the adapter to an analysis, kept by pointer.
    /// \pre begin_incremental() has run on the analysis before apply_control is called
    ///      (checked by the analysis, which throws fall_n::Error of kind usage)
    explicit AnalysisAdapter(Analysis& analysis) noexcept : analysis_(&analysis) {}

    /// Global vector of the analysis's unknown layout, set to 0.
    [[nodiscard]] petsc::OwnedUnknowns make_vector() const { return analysis_->make_vector(); }
    /// Matrix for K_T in the layout of the analysis's DM.
    [[nodiscard]] petsc::OwnedMat make_matrix() const { return analysis_->make_K_T(); }
    /// Applies the analysis's control law at p without committing anything.
    void apply_control(double p) const { analysis_->apply_control(p); }
    /// Writes R(u) at the applied control into r [F].
    /// \throws fall_n::DomainError for a trial state outside a material's domain
    void residual(petsc::Unknowns u, petsc::Unknowns r) const
    {
        analysis_->assemble_residual(u, r);
    }
    /// Writes K_T(u) into k [F/L].
    /// \throws fall_n::DomainError for a trial state outside a material's domain
    void K_T(petsc::Unknowns u, Mat k) const { analysis_->assemble_K_T(u, k); }
    /// Accepts u at p through NonlinearAnalysis::accept (see the class description).
    void commit(petsc::Unknowns u, double p) const { analysis_->accept(u, p); }

private:
    Analysis* analysis_; ///< analysis driven; not owned
};

} // namespace fall_n::solve
