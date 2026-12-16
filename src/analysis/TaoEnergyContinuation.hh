#ifndef FALL_N_SRC_ANALYSIS_TAO_ENERGY_CONTINUATION_HH
#define FALL_N_SRC_ANALYSIS_TAO_ENERGY_CONTINUATION_HH
// =============================================================================
//  TaoEnergyContinuation
// -----------------------------------------------------------------------------
//  Continuation by ENERGY MINIMISATION instead of residual root-finding. At a
//  load reversal the softening branch makes the equilibrium residual R(u)=0 have
//  several solutions, and a Newton/LM step can land on a spurious HIGH-force one
//  (which is a stationary point of the incremental potential, typically a saddle
//  or maximum along the reversal, not a minimum). A trust-region optimiser driven
//  by the incremental energy Pi descends to a MINIMISER, so it selects the
//  physical branch by construction.
//
//  The backend supplies Pi through incremental_energy(u, u_ref); its gradient is
//  the existing residual R = grad Pi and its Hessian the tangent K = Hess Pi
//  (valid within a step with the material state frozen). PETSc TAO (BNTR by
//  default) does the optimisation; no physics or SNES is re-implemented here.
// =============================================================================

#include <petsctao.h>
#include <petscmat.h>
#include <petscvec.h>

#include <concepts>
#include <limits>
#include <string>
#include <utility>

#include "src/analysis/RegularizedNewtonContinuation.hh"  // ContinuationBackend, StepResult
#include <fall_n/petsc/OwnedHandle.hh>
#include "src/petsc/PetscRaii.hh"
#include <fall_n/petsc/check.hh>
#include <fall_n/util/DomainError.hh>

namespace fall_n::solve {

// ── Energy backend (compile-time) ────────────────────────────────────────────
//  A ContinuationBackend that can also report the incremental potential between
//  the current iterate and the reference (last accepted) state.
template <typename B>
concept EnergyContinuationBackend =
    ContinuationBackend<B> &&
    requires(B& b, Vec u, Vec u_ref) {
        { b.incremental_energy(u, u_ref) } -> std::convertible_to<double>;
    };

struct TaoEnergyConfig {
    std::string tao_type{"bntr"};   // trust-region Newton (TAOBNTR)
    int    max_it{200};
    double gatol{1.0e-8};           // absolute gradient tolerance
    double grtol{1.0e-8};           // relative gradient tolerance
    double accept_floor{1.0e-6};    // ||R|| below this => step accepted
};

template <EnergyContinuationBackend Backend>
class TaoEnergyContinuation {
    struct Ctx {
        Backend* backend;
        Vec      u_ref;
    };

    static PetscErrorCode obj_cb(Tao, Vec x, PetscReal* f, void* ctx) {
        return petsc::guard([&] {
            auto* c = static_cast<Ctx*>(ctx);
            *f = static_cast<PetscReal>(c->backend->incremental_energy(x, c->u_ref));
        });
    }
    static PetscErrorCode grad_cb(Tao, Vec x, Vec g, void* ctx) {
        return petsc::guard([&] {
            auto* c = static_cast<Ctx*>(ctx);
            c->backend->residual(x, g);          // g = R = grad Pi
        });
    }
    static PetscErrorCode hess_cb(Tao, Vec x, Mat H, Mat /*Hpre*/, void* ctx) {
        return petsc::guard([&] {
            auto* c = static_cast<Ctx*>(ctx);
            c->backend->tangent(x, H);           // H = K = Hess Pi
        });
    }

public:
    explicit TaoEnergyContinuation(Backend backend, TaoEnergyConfig cfg = {})
        : backend_(std::move(backend)), cfg_(std::move(cfg))
    {
        u_    = backend_.create_vector();
        uref_ = backend_.create_vector();
        R_    = backend_.create_vector();
        H_    = backend_.create_matrix();
        FALL_N_PETSC_CHECK(VecSet(u_.get(), 0.0));
    }

    // Warm-start handoff (e.g. from the LM continuation in a hybrid step).
    void set_initial_guess(Vec u) { FALL_N_PETSC_CHECK(VecCopy(u, u_.get())); }

    [[nodiscard]] Vec solution() const noexcept { return u_.get(); }
    // Iterate the last advance_to ended at: the committed solution after a
    //  converged step, the rejected iterate after a failed one. Read it
    //  before any other call that changes the solver.
    [[nodiscard]] Vec last_iterate() const noexcept {
        return last_converged_ ? u_.get() : uref_.get();
    }
    [[nodiscard]] Backend& backend() noexcept { return backend_; }

    // Incremental energy Pi(u)-Pi(u_ref) of the LAST advance_to, measured
    //  before the commit (material state still frozen), so it is comparable
    //  across candidate branches of the SAME step.
    [[nodiscard]] double last_energy() const noexcept { return last_energy_; }

    // Minimise the incremental energy at control parameter p from the current
    //  solution. Only a converged step is committed through the backend; after
    //  a failed step solution() is the starting guess again. A trial state
    //  outside a material's domain (fall_n::DomainError) fails the step, with
    //  domain_error set: TAO has no domain error, so the exception kept by the
    //  callback guard ends the TAO solve and is raised again here.
    RegularizedNewtonStepResult advance_to(double p)
    {
        FALL_N_PETSC_CHECK(VecCopy(u_.get(), uref_.get()));  // reference state

        RegularizedNewtonStepResult result{};
        try {
            result = minimise_(p);
        } catch (const util::DomainError&) {
            // An error inside TaoSolve may leave u_ locked for reading, so
            //  the starting guess goes back in a fresh vector and uref_ takes
            //  the rejected iterate for last_iterate().
            petsc::OwnedVec start = backend_.create_vector();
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
            backend_.accept(u_.get(), p);
        } else {
            // Nothing is committed: u_ goes back to the starting guess of the
            //  step, and uref_ keeps the rejected iterate for last_iterate().
            FALL_N_PETSC_CHECK(VecSwap(u_.get(), uref_.get()));
        }
        return result;
    }

private:
    // Minimises from u_ at control p without committing anything.
    RegularizedNewtonStepResult minimise_(double p)
    {
        backend_.apply_control(p);

        Ctx ctx{&backend_, uref_.get()};

        PetscInt it = 0;
        {
            // Owned, so an exception raised again by TaoSolve destroys it.
            petsc::OwnedHandle<Tao, TaoDestroy> tao;
            FALL_N_PETSC_CHECK(TaoCreate(
                PetscObjectComm(reinterpret_cast<PetscObject>(u_.get())),
                tao.ptr()));
            FALL_N_PETSC_CHECK(TaoSetType(tao.get(), cfg_.tao_type.c_str()));
            FALL_N_PETSC_CHECK(TaoSetSolution(tao.get(), u_.get()));
            FALL_N_PETSC_CHECK(TaoSetObjective(tao.get(), obj_cb, &ctx));
            FALL_N_PETSC_CHECK(TaoSetGradient(tao.get(), R_.get(), grad_cb, &ctx));
            FALL_N_PETSC_CHECK(
                TaoSetHessian(tao.get(), H_.get(), H_.get(), hess_cb, &ctx));
            FALL_N_PETSC_CHECK(
                TaoSetTolerances(tao.get(), cfg_.gatol, cfg_.grtol, 0.0));
            FALL_N_PETSC_CHECK(TaoSetMaximumIterations(tao.get(), cfg_.max_it));
            FALL_N_PETSC_CHECK(TaoSolve(tao.get()));
            FALL_N_PETSC_CHECK(TaoGetIterationNumber(tao.get(), &it));
        }

        // Convergence is judged on the PURE residual norm, not the energy.
        backend_.residual(u_.get(), R_.get());
        PetscReal rn = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(R_.get(), NORM_2, &rn));
        const bool converged = static_cast<double>(rn) <= cfg_.accept_floor;

        last_energy_ = backend_.incremental_energy(u_.get(), uref_.get());
        return {converged, static_cast<int>(it), static_cast<double>(rn), 0.0};
    }

    Backend         backend_;
    TaoEnergyConfig cfg_;
    petsc::OwnedVec u_{}, uref_{}, R_{};
    petsc::OwnedMat H_{};
    double          last_energy_{0.0};
    bool            last_converged_{true};  // outcome of the last advance_to
};

// ── Adapter: NonlinearAnalysis -> EnergyContinuationBackend ──────────────────
//  Extends the residual/tangent adapter with the incremental potential through
//  a LINE QUADRATURE of the existing residual,
//    Pi(u) - Pi(u_ref) = \int_0^1 R(u_ref + s (u - u_ref))^T (u - u_ref) ds,
//  with a 3-point Gauss-Legendre rule on [0,1].  The integral is honest
//  because within a step the material state is FROZEN (evaluate_residual_at
//  does not advance the crack ratchet), so R = grad Pi and the line integral
//  is path-independent.  No material/element/Model change is needed.
template <typename AnalysisT>
class NLAnalysisEnergyBackend : public NLAnalysisContinuationBackend<AnalysisT> {
public:
    explicit NLAnalysisEnergyBackend(AnalysisT& analysis)
        : NLAnalysisContinuationBackend<AnalysisT>(analysis)
    {
        du_ = this->create_vector();
        us_ = this->create_vector();
        r_  = this->create_vector();
    }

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
    petsc::OwnedVec du_{}, us_{}, r_{};
};

}  // namespace fall_n::solve

#endif  // FALL_N_SRC_ANALYSIS_TAO_ENERGY_CONTINUATION_HH
