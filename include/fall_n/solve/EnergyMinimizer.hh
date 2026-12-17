#pragma once
/// \file
/// Continuation by minimization of the incremental potential Π with PETSc TAO:
/// solve::EnergyMinimizer solves each step as argmin Π, with R = ∇Π and K_T = ∇²Π, over a
/// solve::EnergyBackend such as solve::EnergyAdapter, which integrates Π from the residual with a
/// three-point Gauss rule [OrtizStainier1999_VariationalUpdates] [ConnGouldToint2000_TrustRegion]
/// [PETScUsersManual2026].

#include <petsctao.h>
#include <petscmat.h>
#include <petscvec.h>

#include <concepts>
#include <limits>
#include <string>
#include <utility>

#include <fall_n/solve/RegularizedNewton.hh>  // Backend, ContinuationReport
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/util/DomainError.hh>

namespace fall_n::solve {

/// A solve::Backend that also reports the incremental potential between two states.
///
/// b.incremental_energy(u, u_ref) returns Π(u) − Π(u_ref) [F·L] at the applied control, with the
/// committed history frozen, so that R = ∇Π and K_T = ∇²Π within a step.
/// \tparam B  backend type, used through a non-const reference
template <typename B>
concept EnergyBackend =
    Backend<B> &&
    requires(B& b, Vec u, Vec u_ref) {
        { b.incremental_energy(u, u_ref) } -> std::convertible_to<double>;
    };

/// Options of solve::EnergyMinimizer.
struct EnergyOptions {
    /// TAO type name; "bntr" (TAOBNTR, the bounded Newton trust-region method, run here without
    /// bounds) by default [PETScUsersManual2026].
    std::string method{"bntr"};
    int    max_iter{200};          ///< TAO iteration budget of a step
    double atol{1.0e-8};           ///< TAO gatol: stop when ‖R‖₂ ≤ atol, the gradient being R [F]
    double rtol{1.0e-8};           ///< TAO grtol: stop when ‖R‖₂ / |Π(u) − Π(u_ref)| ≤ rtol [1/L]
    /// The step converges, and is committed, when ‖R‖₂ ≤ accept_atol after TAO returns [F].
    double accept_atol{1.0e-6};
};

/// Continuation that minimizes the incremental potential Π at each control value with PETSc TAO.
///
/// At a load reversal a softening law makes R(u) = 0 have several solutions, and a Newton step
/// can land on a spurious one with a higher force: a stationary point of Π that is typically a
/// saddle or a maximum along the reversal. A trust-region minimizer descends Π to a local
/// minimizer and so selects a stable branch [ConnGouldToint2000_TrustRegion]
/// [OrtizStainier1999_VariationalUpdates]. The backend supplies Π through incremental_energy, its
/// gradient through residual (R = ∇Π) and its Hessian through K_T (K_T = ∇²Π, valid within a step
/// with the material state frozen). TAO runs with the type EnergyOptions::method and the
/// tolerances gatol = atol, grtol = rtol and gttol = 0; the PETSc options database is not read
/// [PETScUsersManual2026].
///
/// When a step is committed. Once TaoSolve returns without an error, whatever its stop reason,
/// the step converges when the true residual satisfies ‖R(u)‖₂ ≤ accept_atol;
/// TaoGetConvergedReason is not consulted. A step that TAO stopped at its iteration budget or on
/// a failed trust-region update is therefore committed when its residual lies below
/// accept_atol, and a step that met TAO's relative test with ‖R‖₂ > accept_atol is rolled back
/// (known limitation).
/// \tparam Backend  physics; models solve::EnergyBackend
/// \pre K_T is symmetric, as a Hessian must be (not checked)
template <EnergyBackend Backend>
class EnergyMinimizer {
    /// Data that the TAO callbacks read.
    struct Context {
        Backend* backend;  ///< physics; not owned
        Vec      u_ref;    ///< reference state of the step, from which Π is measured; not owned
    };

    /// TAO objective callback: f = Π(x) − Π(u_ref). An exception is kept by petsc::guard and
    /// raised again after TaoSolve.
    static PetscErrorCode objective(Tao, Vec x, PetscReal* f, void* ctx) {
        return petsc::guard([&] {
            auto* c = static_cast<Context*>(ctx);
            *f = static_cast<PetscReal>(c->backend->incremental_energy(x, c->u_ref));
        });
    }
    /// TAO gradient callback: g = R(x) = ∇Π(x). Exceptions as in objective().
    static PetscErrorCode gradient(Tao, Vec x, Vec g, void* ctx) {
        return petsc::guard([&] {
            auto* c = static_cast<Context*>(ctx);
            c->backend->residual(x, g);          // g = R = grad Pi
        });
    }
    /// TAO Hessian callback: H = K_T(x) = ∇²Π(x); the preconditioning matrix is the same
    /// matrix. Exceptions as in objective().
    static PetscErrorCode hessian(Tao, Vec x, Mat H, Mat /*Hpre*/, void* ctx) {
        return petsc::guard([&] {
            auto* c = static_cast<Context*>(ctx);
            c->backend->K_T(x, H);           // H = K = Hess Pi
        });
    }

public:
    /// Allocates the solution, the reference state, the gradient and the Hessian through the
    /// backend; the solution starts at u = 0.
    /// \param backend  physics, moved into the solver
    /// \param cfg      options
    /// \throws petsc::Error when a PETSc call fails
    explicit EnergyMinimizer(Backend backend, EnergyOptions cfg = {})
        : backend_(std::move(backend)), cfg_(std::move(cfg))
    {
        u_    = backend_.make_vector();
        uref_ = backend_.make_vector();
        R_    = backend_.make_vector();
        H_    = backend_.make_matrix();
        FALL_N_PETSC_CHECK(VecSet(u_.get(), 0.0));
    }

    /// Overwrites the current solution, as a warm start (for instance the solution of a
    /// RegularizedNewton step in a hybrid step).
    /// \param u  state to start from [L]; copied
    /// \throws petsc::Error when a PETSc call fails
    void set_solution(Vec u) { FALL_N_PETSC_CHECK(VecCopy(u, u_.get())); }

    /// Current solution u in the backend's global layout [L]: the last committed state or the
    /// state given to set_solution(). Owned by the solver.
    [[nodiscard]] Vec solution() const noexcept { return u_.get(); }
    /// Iterate the last advance_to ended at: the committed solution after a converged step,
    /// the rejected iterate after a failed one [L]. Read it before any other call that changes
    /// the solver. Owned by the solver.
    [[nodiscard]] Vec last_iterate() const noexcept {
        return last_converged_ ? u_.get() : uref_.get();
    }
    /// The backend the solver drives.
    [[nodiscard]] Backend& backend() noexcept { return backend_; }

    /// Incremental energy Π(u) − Π(u_ref) of the last advance_to [F·L].
    ///
    /// It is measured before the commit, with the material state still frozen, so it compares
    /// candidate branches of the same step. After a failed step it is the value at the rejected
    /// iterate; after a domain error it keeps the value of the previous call.
    [[nodiscard]] double energy() const noexcept { return last_energy_; }

    /// Minimizes the incremental energy at the control parameter p from the current solution.
    ///
    /// The current solution becomes the reference state u_ref of the step. A step that
    /// converges (see the class description) is committed through Backend::commit. Any other
    /// step commits nothing: solution() is the starting guess again, last_iterate() gives the
    /// rejected iterate and the backend's control stays at p until the next apply_control. A
    /// trial state outside a material's domain (fall_n::DomainError) fails the step, with
    /// domain_error set: TAO has no domain error, so the exception kept by the callback guard
    /// ends the TAO solve and is raised again here.
    /// \param p  control parameter of the step
    /// \return the report of the step, with shift = 0
    /// \throws petsc::Error when a PETSc call fails
    ContinuationReport advance_to(double p)
    {
        FALL_N_PETSC_CHECK(VecCopy(u_.get(), uref_.get()));  // reference state

        ContinuationReport result{};
        try {
            result = minimise_(p);
        } catch (const util::DomainError&) {
            // An error inside TaoSolve may leave u_ locked for reading, so
            //  the starting guess goes back in a fresh vector and uref_ takes
            //  the rejected iterate for last_iterate().
            petsc::OwnedVec start = backend_.make_vector();
            FALL_N_PETSC_CHECK(VecCopy(uref_.get(), start.get()));
            FALL_N_PETSC_CHECK(VecCopy(u_.get(), uref_.get()));
            u_ = std::move(start);
            last_converged_ = false;
            result.converged = false;
            result.residual = std::numeric_limits<double>::infinity();
            result.domain_error = true;
            return result;
        }

        last_converged_ = result.converged;
        if (result.converged) {
            backend_.commit(u_.get(), p);
        } else {
            // Nothing is committed: u_ goes back to the starting guess of the
            //  step, and uref_ keeps the rejected iterate for last_iterate().
            FALL_N_PETSC_CHECK(VecSwap(u_.get(), uref_.get()));
        }
        return result;
    }

private:
    /// Minimizes from u_ at control p without committing anything; the body of advance_to().
    ///
    /// A TAO object is created for the step and destroyed at its end. The step converges when
    /// ‖R(u)‖₂ ≤ accept_atol after TaoSolve, whatever TAO's stop reason (see the class
    /// description).
    /// \throws fall_n::DomainError raised again from a callback, or from the final residual
    ContinuationReport minimise_(double p)
    {
        backend_.apply_control(p);

        Context ctx{&backend_, uref_.get()};

        PetscInt it = 0;
        {
            // Owned, so an exception raised again by TaoSolve destroys it.
            petsc::OwnedHandle<Tao, TaoDestroy> tao;
            FALL_N_PETSC_CHECK(TaoCreate(
                PetscObjectComm(reinterpret_cast<PetscObject>(u_.get())),
                tao.ptr()));
            FALL_N_PETSC_CHECK(TaoSetType(tao.get(), cfg_.method.c_str()));
            FALL_N_PETSC_CHECK(TaoSetSolution(tao.get(), u_.get()));
            FALL_N_PETSC_CHECK(TaoSetObjective(tao.get(), objective, &ctx));
            FALL_N_PETSC_CHECK(TaoSetGradient(tao.get(), R_.get(), gradient, &ctx));
            FALL_N_PETSC_CHECK(
                TaoSetHessian(tao.get(), H_.get(), H_.get(), hessian, &ctx));
            FALL_N_PETSC_CHECK(
                TaoSetTolerances(tao.get(), cfg_.atol, cfg_.rtol, 0.0));
            FALL_N_PETSC_CHECK(TaoSetMaximumIterations(tao.get(), cfg_.max_iter));
            FALL_N_PETSC_CHECK(TaoSolve(tao.get()));
            FALL_N_PETSC_CHECK(TaoGetIterationNumber(tao.get(), &it));
        }

        // Convergence is judged on the true residual norm, not on the energy or on TAO's
        //  stop reason (known limitation, see the class description).
        backend_.residual(u_.get(), R_.get());
        PetscReal rn = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(R_.get(), NORM_2, &rn));
        const bool converged = static_cast<double>(rn) <= cfg_.accept_atol;

        last_energy_ = backend_.incremental_energy(u_.get(), uref_.get());
        return {converged, static_cast<int>(it), static_cast<double>(rn), 0.0};
    }

    Backend         backend_;  ///< physics, owned
    EnergyOptions cfg_;        ///< options
    /// u_ solution and TAO iterate; uref_ reference state of the step, then the rejected
    /// iterate; R_ gradient work vector.
    petsc::OwnedVec u_{}, uref_{}, R_{};
    petsc::OwnedMat H_{};                   ///< Hessian K_T
    double          last_energy_{0.0};      ///< see energy() [F·L]
    bool            last_converged_{true};  // outcome of the last advance_to
};

/// Adds the incremental potential to solve::AnalysisAdapter by line quadrature of the residual.
///
/// Π(u) − Π(u_ref) = ∫₀¹ R(u_ref + s (u − u_ref))·(u − u_ref) ds, evaluated with the three-point
/// Gauss–Legendre rule on [0, 1] (nodes ½ − √(3/5)/2, ½, ½ + √(3/5)/2 and weights 5/18, 8/18,
/// 5/18), which is exact when the integrand is a polynomial of degree at most 5 in s.
/// NonlinearAnalysis::assemble_residual commits nothing, so the material state stays frozen
/// within a step. The integral is the potential difference when R is the gradient of an
/// incremental potential with the committed history fixed, as for variational constitutive
/// updates [OrtizStainier1999_VariationalUpdates] [Miehe2002_IncrementalVariational]; for a law
/// without one (a nonsymmetric K_T) it is the work of R along the straight segment from u_ref
/// to u. No material, element or Model change is needed.
/// \tparam AnalysisT  as in AnalysisAdapter
template <typename AnalysisT>
class EnergyAdapter : public AnalysisAdapter<AnalysisT> {
public:
    /// Binds the adapter to an analysis and allocates its three work vectors.
    /// \param analysis  analysis to drive; must outlive the adapter
    explicit EnergyAdapter(AnalysisT& analysis)
        : AnalysisAdapter<AnalysisT>(analysis)
    {
        du_ = this->make_vector();
        us_ = this->make_vector();
        r_  = this->make_vector();
    }

    /// Π(u) − Π(u_ref) at the applied control by the three-point rule of the class [F·L].
    /// \param u      state [L]
    /// \param u_ref  reference state [L]
    /// \return the quadrature of R·(u − u_ref) along the segment from u_ref to u
    /// \throws fall_n::DomainError when a quadrature point leaves a material's domain
    /// \throws petsc::Error when a PETSc call fails
    [[nodiscard]] double incremental_energy(Vec u, Vec u_ref)
    {
        FALL_N_PETSC_CHECK(VecWAXPY(du_.get(), -1.0, u_ref, u));  // u - u_ref
        static constexpr double half = 0.3872983346207417;        // sqrt(3/5)/2
        static constexpr double xs[3] = {0.5 - half, 0.5, 0.5 + half};
        static constexpr double ws[3] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
        double e = 0.0;
        for (int q = 0; q < 3; ++q) {
            FALL_N_PETSC_CHECK(
                VecWAXPY(us_.get(), xs[q], du_.get(), u_ref));  // u_ref + s du
            this->residual(us_.get(), r_.get());
            PetscScalar dot = 0.0;
            FALL_N_PETSC_CHECK(VecDot(r_.get(), du_.get(), &dot));
            e += ws[q] * static_cast<double>(PetscRealPart(dot));
        }
        return e;
    }

private:
    /// Work vectors: du_ = u − u_ref, us_ the quadrature point, r_ the residual there.
    petsc::OwnedVec du_{}, us_{}, r_{};
};

}  // namespace fall_n::solve
