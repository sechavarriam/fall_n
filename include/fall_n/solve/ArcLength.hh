// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Arc-length continuation of a discrete problem: solve::ArcLength traces an equilibrium path
/// under a proportional load through limit points and snap-back, with the spherical or the
/// normal-plane constraint of solve::ArcConstraint, and solve::ArcReport tells what a step took
/// [Riks1979_IncrementalSnappingBuckling] [Crisfield1991_NLFEA_Vol1].

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <petscksp.h>
#include <petscmat.h>
#include <petscvec.h>

#include <fall_n/Error.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/vec_bytes.hh>
#include <fall_n/petsc/ksp.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/multigrid.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::solve {

/// Constraint that closes the system of an arc-length step, with (Δu, Δλ) the increment of the
/// step, f the reference force, ψ the load weight and Δℓ the arc length.
enum class ArcConstraint {
    /// Every iterate lies on the sphere ‖Δu‖² + ψ² ‖f‖² Δλ² = Δℓ² [Crisfield1991_NLFEA_Vol1].
    /// The default.
    spherical,
    /// Every correction is orthogonal to the increment accumulated so far,
    /// Δu · δu + ψ² ‖f‖² Δλ δλ = 0. Deviation from [Riks1979_IncrementalSnappingBuckling]: the
    /// plane is normal to the accumulated increment and not to the predictor, the updated normal
    /// plane attributed to Ramm. Δℓ enters through the predictor, so the chord of the step is
    /// not exactly Δℓ.
    normal_plane
};

/// What one requested step of solve::ArcLength took.
///
/// A step that is not accepted leaves the analysis and its problem at the start of the step, so
/// lambda is then the load factor there, and dlambda and arc_length are 0.
struct ArcReport {
    bool converged{false}; ///< the step was accepted
    double lambda{0.0};    ///< load factor λ after the step [-]
    double dlambda{0.0};   ///< load increment of the step [-]
    /// Chord of the step in the metric of the path, summed over its accepted parts [L]. It is
    /// the arc length asked for with ArcConstraint::spherical.
    double arc_length{0.0};
    int num_substeps{0};    ///< accepted parts: 1 for a step that needed no halves
    int bisection_depth{0}; ///< deepest level of halves of any attempt; 0 without halves
    int num_iter{0};        ///< corrections summed over the accepted parts
    int num_failures{0};    ///< attempts that failed
    /// ‖r‖₂ at the last iterate evaluated, in the units of the residual.
    double residual_norm{0.0};
};

/// Arc-length analysis of a discrete problem under a proportional load.
///
/// The equilibrium path is the curve (u, λ) with r(u, λ) = f_int(u) − λ f − f₀ = 0, where f is
/// the reference force of the loads that λ scales and f₀ the actions that stay as they are. The
/// analysis advances in the length of that curve, as a dynamic analysis advances in time, and
/// solves for u and λ together. The path can then go through a limit point, where the load
/// falls, and through a snap-back, where the displacement falls too. The length of an increment
/// is measured in
///
///     ‖(Δu, Δλ)‖² = ‖Δu‖² + ψ² ‖f‖² Δλ² ,
///
/// with ψ = 0 by default, the cylindrical form, which measures displacements only and does not
/// depend on the unit of force [Crisfield1991_NLFEA_Vol1]. ‖Δu‖ mixes the displacements and the
/// rotations of a problem that has both, each in its own unit.
///
/// Predictor. At the accepted state K_T δu_f = f, and the increment along the tangent of the
/// path is Δλ = ± Δℓ / ‖(δu_f, 1)‖, Δu = Δλ δu_f. The sign keeps the direction of travel: the
/// inner product with the increment of the step before is positive. The first step goes towards
/// a growing λ, and reverse() turns the path around.
///
/// Corrector. Each iteration solves K_T δu_r = −r and K_T δu_f = f with one factorization, sets
/// δu = δu_r + δλ δu_f and takes δλ from the constraint of ArcConstraint. The spherical one is
/// a quadratic equation in δλ. Of its two roots the analysis takes the one that keeps the
/// smaller angle between the increment before the correction and after it, as
/// [Crisfield1991_NLFEA_Vol1] does. Without a real root the attempt fails.
///
/// Convergence. An iterate is accepted when it fulfills the constraint and
///
///     ‖r‖₂ ≤ max(atol, rtol · max(‖r₀‖₂, |Δλ₀| ‖f‖₂)) ,
///
/// with r₀ and Δλ₀ the residual and the load increment of the predictor.
///
/// Failure. An attempt fails when the corrector runs out of iterations, a linear solve fails,
/// the sphere has no real root, a value is not finite, or a trial state leaves the domain of a
/// material (fall_n::DomainError). The failure callback then sees the failed iterate as the
/// trial state of the problem, the problem goes back, and the step is split in two halves of its
/// length, up to set_max_bisections levels. The first half is committed before the second one is
/// tried. A step that still fails is undone as a whole, and step() returns false with the
/// analysis and the problem at the start of the step. The observers hear of the requested steps
/// alone. This is the protocol of NonlinearAnalysis and DynamicAnalysis.
///
/// Loads. λ scales every load case of the problem, or the cases of set_combination, each with
/// its coefficient; the other cases hold their accepted factor. Every step starts from the
/// accepted state of the problem and reads λ there, so a path can follow a preload that another
/// analysis solved:
///
/// \code
/// NonlinearAnalysis gravity{model};
/// gravity.solve_incremental({.count = 5}, solve::LoadControl{{{"dead", 1.0}}});
///
/// solve::ArcLength push{model};
/// push.set_combination({{"push", 1.0}});   // "dead" stays at 1
/// push.set_arc_length(0.002);
/// push.set_observer(recorder);
/// push.solve(80);                          // through the peak and down the other side
/// \endcode
///
/// Imposed displacements and loads in time keep the value that the problem holds. The start must
/// be an equilibrium state (not checked): the first corrector would otherwise take up its
/// residual inside the constraint.
///
/// Known limitations. The tangent at the accepted state must be regular, so an analysis cannot
/// start exactly at a limit point. The analysis goes past a bifurcation point on the path it is
/// on and does not switch to another branch.
///
/// The analysis asks its problem for its tangent (solve::TangentAssembling), its state in two
/// slots with a checkpoint (solve::StateCheckpointing) and a load factor (solve::LoadScalable).
/// It is built in place from a reference to the problem, keeps its address, and is neither
/// default-constructible, copyable nor movable. The problem must outlive it (not checked). The
/// template argument deduces from the problem.
///
/// \tparam ModelType  problem whose path the analysis traces: a Model, a solve::Problem, or any
///                    type with the capabilities of the requires clause
template <typename ModelType>
    requires TangentAssembling<ModelType> && StateCheckpointing<ModelType> &&
             LoadScalable<ModelType>
class ArcLength {
public:
    /// Problem type whose path the analysis traces, ModelType.
    using model_type = ModelType;
    /// Failure callback: the problem at the failed iterate, and the report so far.
    using FailureCallback = std::function<void(const ModelType&, const ArcReport&)>;

    /// Copy of the state of the analysis and of its problem.
    struct Checkpoint {
        /// State of the problem, its load factors included.
        typename ModelType::checkpoint_type model;
        petsc::OwnedUnknowns increment{}; ///< Δu of the last accepted part; null before one
        double dlambda{0.0};              ///< Δλ of the last accepted part [-]
        double direction{1.0};            ///< sense of λ in the first step, 1 or −1
        double path_length{0.0};          ///< length travelled [L]
        double arc_length{0.0};           ///< arc length of a step [L]
        PetscInt num_steps{0};            ///< steps taken
        /// A vector with the layout of the unknowns, of the analysis and not owned; null before
        /// setup(). It gives read() the layout of an increment that this checkpoint lacks.
        petsc::Unknowns layout{};

        /// Name of a type of the state without a form as bytes; empty when there is none
        /// (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
            requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
        {
            return model.unwritable_type();
        }

        /// Appends the bytes of the state.
        void write(util::ByteWriter& out) const
            requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
        {
            model.write(out);
            petsc::detail::write_vec(out, increment);
            for (const double value : {dlambda, direction, path_length, arc_length}) {
                out.write(value);
            }
            out.write(num_steps);
        }

        /// Replaces the state with that of the bytes that write appended. The checkpoint is one
        /// just taken from the analysis that will take the state, set up.
        ///
        /// \throws fall_n::Error of kind io when the bytes are of another problem or end early
        void read(util::ByteReader& in)
            requires solve::ArchivableCheckpoint<typename ModelType::checkpoint_type>
        {
            model.read(in);
            petsc::detail::read_vec(in, increment, layout);
            for (double* const value : {&dlambda, &direction, &path_length, &arc_length}) {
                in.read(*value);
            }
            in.read(num_steps);
        }
    };
    /// Type of the checkpoint, as solve::Checkpointable asks.
    using checkpoint_type = Checkpoint;

private:
    ModelType* model_; ///< problem whose path is traced; not owned, never null

    petsc::OwnedUnknowns u_{};        ///< iterate u; the accepted one between steps [L], [rad]
    petsc::OwnedUnknowns r_{};        ///< residual r(u, λ), and −r as a right-hand side [F]
    petsc::OwnedUnknowns f_{};        ///< reference force f of the loads that λ scales [F]
    petsc::OwnedUnknowns du_{};       ///< increment Δu of the attempt [L]
    petsc::OwnedUnknowns du_r_{};     ///< residual correction δu_r = −K_T⁻¹ r [L]
    petsc::OwnedUnknowns du_f_{};     ///< load sensitivity δu_f = K_T⁻¹ f [L]
    petsc::OwnedUnknowns du_prior_{}; ///< Δu of the last accepted part; read with has_prior_
    petsc::OwnedMat K_{};             ///< tangent stiffness K_T [F/L]
    petsc::OwnedKSP ksp_{};           ///< linear solver of the two systems

    double lambda_{0.0};        ///< load factor λ of the iterate [-]
    double dlambda_{0.0};       ///< increment Δλ of the attempt [-]
    double prior_dlambda_{0.0}; ///< Δλ of the last accepted part [-]
    bool has_prior_{false};     ///< a part was accepted, and du_prior_ holds its increment
    double direction_{1.0};     ///< sense of λ in the first step: 1 grows, −1 falls
    double path_{0.0};          ///< length travelled [L]
    PetscInt steps_{0};         ///< steps taken

    bc::LoadCombination combination_{};                  ///< loads that λ scales; empty for all
    ArcConstraint constraint_{ArcConstraint::spherical}; ///< constraint of the corrector
    double length_{0.0};                                 ///< arc length Δℓ of a step [L]
    double psi_{0.0};                                    ///< load weight ψ of the metric [L/F]
    double f_sq_{0.0};                                   ///< ‖f‖² of the attempt [F²]
    double rtol_{1.0e-8};                                ///< relative residual tolerance [-]
    double atol_{1.0e-10};                               ///< absolute residual tolerance [F]
    int max_iter_{50};                                   ///< corrections of an attempt
    int max_bisections_{4};                              ///< levels of halves of a step
    bool is_setup_{false};                               ///< setup() has run

    ArcReport report_{};                      ///< report of the last requested step
    FailureCallback failure_callback_{};      ///< failure callback; empty for none
    detail::Callbacks<ModelType> observer_{}; ///< observer; empty callbacks for none
    StepDirector<ModelType> director_{};      ///< director of step_until, step_n and solve
    detail::RestartWriter restart_{};         ///< restart file; none by default

    /// Name of the analysis in a restart file.
    static constexpr std::string_view restart_kind = "solve::ArcLength";

    /// Inner product of two vectors of unknowns.
    [[nodiscard]] static double dot(petsc::Unknowns a, petsc::Unknowns b)
    {
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(VecDot(a, b, &value));
        return static_cast<double>(value);
    }

    /// Inner product a · b + ψ² ‖f‖² p q of two increments (a, p) and (b, q) in the metric of
    /// the path.
    [[nodiscard]] double inner(petsc::Unknowns a, double p, petsc::Unknowns b, double q) const
    {
        return dot(a, b) + psi_ * psi_ * f_sq_ * p * q;
    }

    /// Sets the trial load factors of the problem for the level λ of the iterate.
    void apply_load()
    {
        if (combination_.empty()) {
            detail::load_every_case(*model_, lambda_);
        } else {
            detail::load_combination(*model_, combination_, lambda_);
        }
    }

    /// Reads the accepted state of the problem into u and λ.
    void read_state()
    {
        const ModelType& fixed = *model_;
        lambda_ = detail::accepted_level(fixed, combination_);
        fixed.unknowns(u_);
    }

    /// Solves K_T x = b with the current factorization.
    ///
    /// \return true when the solver reported convergence
    [[nodiscard]] bool back_solve(petsc::Unknowns b, petsc::Unknowns x)
    {
        KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
        FALL_N_PETSC_CHECK(KSPSolve(ksp_, b, x));
        FALL_N_PETSC_CHECK(KSPGetConvergedReason(ksp_, &reason));
        return reason > 0;
    }

    /// Adds δλ δu_f to the iterate and to the increment of the attempt, with δλ.
    void add_load_part(double dlambda)
    {
        FALL_N_PETSC_CHECK(VecAXPY(u_, dlambda, du_f_));
        FALL_N_PETSC_CHECK(VecAXPY(du_, dlambda, du_f_));
        lambda_ += dlambda;
        dlambda_ += dlambda;
    }

    /// Moves the iterate along the tangent of the path at the accepted state.
    ///
    /// \param length  arc length of the attempt [L]
    /// \return false when the linear solve failed or gave a value that is not finite
    [[nodiscard]] bool predict(double length)
    {
        apply_load();
        model_->assemble_K_T(u_, K_);
        if (!back_solve(f_, du_f_)) {
            return false;
        }
        const double norm = std::sqrt(inner(du_f_, 1.0, du_f_, 1.0));
        if (!std::isfinite(norm) || !(norm > 0.0)) {
            return false;
        }
        const double along = has_prior_ ? inner(du_prior_, prior_dlambda_, du_f_, 1.0) : direction_;
        add_load_part(std::copysign(length / norm, along));
        return true;
    }

    /// δλ of one correction, from δu_r, δu_f and the increment so far.
    ///
    /// \param length  arc length of the attempt [L]
    /// \return the load correction; empty when the constraint has no solution
    [[nodiscard]] std::optional<double> constrain(double length) const
    {
        // Growth of the inner product with the increment so far, per unit of δλ.
        const double slope = inner(du_, dlambda_, du_f_, 1.0);

        if (constraint_ == ArcConstraint::normal_plane) {
            const double dlambda = -dot(du_, du_r_) / slope;
            return std::isfinite(dlambda) ? std::optional{dlambda} : std::nullopt;
        }

        // a δλ² + 2 b δλ + c = 0, the sphere at Δu + δu_r + δλ δu_f.
        const double a = inner(du_f_, 1.0, du_f_, 1.0);
        const double b = slope + dot(du_r_, du_f_);
        const double c = inner(du_, dlambda_, du_, dlambda_) + 2.0 * dot(du_, du_r_) +
                         dot(du_r_, du_r_) - length * length;
        const double disc = b * b - a * c;
        if (!(disc >= 0.0) || !(a > 0.0)) {
            return std::nullopt;
        }
        // The two roots without the cancellation of −b + √disc.
        const double q = -(b + std::copysign(std::sqrt(disc), b));
        const double one = q / a;
        const double other = q != 0.0 ? c / q : 0.0;
        if (slope == 0.0) {
            return std::abs(one) < std::abs(other) ? one : other;
        }
        // The inner product of the increments before and after the correction is linear in δλ,
        // so the smaller angle is at the larger root when the slope is positive.
        return slope > 0.0 ? std::max(one, other) : std::min(one, other);
    }

    /// True when the increment fulfills the constraint: always on the normal plane, where the
    /// correction solves a linear equation.
    [[nodiscard]] bool on_path(double length) const
    {
        constexpr double tol = 1.0e-8;
        const double target = length * length;
        return constraint_ == ArcConstraint::normal_plane ||
               std::abs(inner(du_, dlambda_, du_, dlambda_) - target) <= tol * target;
    }

    /// Corrects the iterate until it converges.
    ///
    /// \param length  arc length of the attempt [L]
    /// \return true when the iterate converged
    [[nodiscard]] bool correct(double length)
    {
        double scale = std::abs(dlambda_) * std::sqrt(f_sq_);
        for (int iter = 0;; ++iter) {
            apply_load();
            model_->assemble_residual(u_, r_);
            PetscReal norm = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(r_, NORM_2, &norm));
            report_.residual_norm = static_cast<double>(norm);
            if (!std::isfinite(report_.residual_norm)) {
                return false;
            }
            if (iter == 0) {
                scale = std::max(scale, report_.residual_norm);
            }
            if (report_.residual_norm <= std::max(atol_, rtol_ * scale) && on_path(length)) {
                report_.num_iter += iter;
                return true;
            }
            if (iter >= max_iter_) {
                return false;
            }

            // K_T δu_r = −r and K_T δu_f = f with one factorization.
            model_->assemble_K_T(u_, K_);
            FALL_N_PETSC_CHECK(VecScale(r_, -1.0));
            if (!back_solve(r_, du_r_) || !back_solve(f_, du_f_)) {
                return false;
            }
            const std::optional<double> dlambda = constrain(length);
            if (!dlambda) {
                return false;
            }
            FALL_N_PETSC_CHECK(VecAXPY(u_, 1.0, du_r_));
            FALL_N_PETSC_CHECK(VecAXPY(du_, 1.0, du_r_));
            add_load_part(*dlambda);
        }
    }

    /// Travels an arc length from the accepted state and leaves the converged iterate in u and
    /// λ, without accepting it.
    ///
    /// \param length  arc length of the attempt [L]
    /// \return true when the iterate converged
    /// \throws fall_n::Error of kind usage when no load grows with λ, or when the accepted
    ///         factors of the loads are not in the proportion of the combination
    [[nodiscard]] bool attempt(double length)
    {
        read_state();
        detail::reference_force(*model_, combination_, f_);
        f_sq_ = dot(f_, f_);
        if (!(f_sq_ > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::solve::ArcLength: the load that the load factor scales is zero; "
                        "add a load, or name its load case with set_combination"};
        }
        FALL_N_PETSC_CHECK(VecSet(du_, 0.0));
        dlambda_ = 0.0;
        try {
            return predict(length) && correct(length);
        } catch (const DomainError&) {
            // A trial state left the domain of a material, with K_T possibly half assembled.
            FALL_N_PETSC_CHECK(MatAssemblyBegin(K_, MAT_FINAL_ASSEMBLY));
            FALL_N_PETSC_CHECK(MatAssemblyEnd(K_, MAT_FINAL_ASSEMBLY));
            return false;
        }
    }

    /// Accepts the converged iterate: the problem commits it, and its increment gives the
    /// direction of the next predictor.
    ///
    /// \param length  arc length of the attempt [L]
    void accept_attempt(double length)
    {
        model_->commit(u_);
        path_ += length;
        report_.num_substeps += 1;
        report_.dlambda += dlambda_;
        report_.arc_length += std::sqrt(inner(du_, dlambda_, du_, dlambda_));
        std::swap(du_, du_prior_);
        prior_dlambda_ = dlambda_;
        has_prior_ = true;
        read_state();
    }

    /// Shows the failed iterate to the failure callback and returns to the accepted state.
    void reject_attempt()
    {
        report_.num_failures += 1;
        model_->set_trial(u_);
        if (failure_callback_) {
            failure_callback_(*model_, report_);
        }
        model_->revert();
        read_state();
    }

    /// Travels an arc length, in halves when it fails.
    ///
    /// The halves already accepted stay committed; advance undoes them on failure.
    ///
    /// \param length  arc length to travel [L]
    /// \param level   depth of this call, 1 for a half of a step
    /// \return true when the whole length was accepted
    [[nodiscard]] bool travel(double length, int level)
    {
        report_.bisection_depth = std::max(report_.bisection_depth, level);
        if (attempt(length)) {
            accept_attempt(length);
            return true;
        }
        reject_attempt();
        const double half = 0.5 * length;
        return level < max_bisections_ && travel(half, level + 1) && travel(half, level + 1);
    }

    /// Advances one requested step of a given arc length and notifies it.
    ///
    /// \param length  arc length of the step [L]
    /// \return true when the step was accepted
    bool advance(double length)
    {
        report_ = ArcReport{};
        bool done = attempt(length);
        if (done) {
            accept_attempt(length);
        } else {
            reject_attempt();
            if (max_bisections_ > 0) {
                // The state is still the one at the start of the step.
                const checkpoint_type start = checkpoint();
                const double half = 0.5 * length;
                done = travel(half, 1) && travel(half, 1);
                if (!done) {
                    restore(start);
                }
            }
        }
        report_.converged = done;
        report_.lambda = lambda_;
        if (!done) {
            report_.dlambda = 0.0;
            report_.arc_length = 0.0;
            return false;
        }
        ++steps_;
        if (observer_.on_step) {
            observer_.on_step(event(), *model_);
        }
        if constexpr (StateArchiving<ArcLength>) {
            restart_.write(*this, detail::comm_of(std::as_const(*model_)), restart_kind, steps_);
        }
        return true;
    }

    /// Event of the last accepted step, with the length travelled as its position.
    [[nodiscard]] StepEvent event() const { return {steps_, path_, petsc::Unknowns{u_}, {}}; }

    /// Verdict of a director on the last accepted step; proceed without one.
    [[nodiscard]] StepVerdict consult(const StepDirector<ModelType>& director) const
    {
        return director ? director(event(), *model_) : StepVerdict::proceed;
    }

    /// Checks that a step has an arc length.
    void require_length() const
    {
        if (!(length_ > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::solve::ArcLength: no arc length; call set_arc_length"};
        }
    }

public:
    /// The problem whose path the analysis traces.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// The problem whose path the analysis traces, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Keeps the address of the problem; nothing else happens until setup().
    ///
    /// \param model  problem to trace; not owned, it must outlive the analysis
    explicit ArcLength(ModelType& model) : model_{std::addressof(model)} {}

    /// An analysis needs a problem.
    ArcLength() = delete;
    /// Releases the vectors, the matrix and the linear solver.
    ~ArcLength() = default;

    // Built in place from the problem, like the other analyses.
    ArcLength(const ArcLength&) = delete;
    ArcLength& operator=(const ArcLength&) = delete;
    ArcLength(ArcLength&&) = delete;
    ArcLength& operator=(ArcLength&&) = delete;

    // =================================================================
    //  Configuration
    // =================================================================

    /// Sets the arc length Δℓ of a step.
    ///
    /// \param length  arc length in the metric of the path [L], positive
    /// \throws fall_n::Error of kind usage when length is not positive
    void set_arc_length(double length)
    {
        if (!(length > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::solve::ArcLength::set_arc_length: the arc length must be "
                        "positive; reverse() turns the path around"};
        }
        length_ = length;
    }
    /// Arc length Δℓ of a step [L]; 0 before it is set.
    [[nodiscard]] double arc_length() const noexcept { return length_; }

    /// Sets the load weight ψ of the metric of the path.
    ///
    /// \param psi  ψ [L/F]; 0, the default, measures displacements only
    void set_psi(double psi) { psi_ = psi; }

    /// Chooses the constraint of the corrector, ArcConstraint::spherical by default.
    void set_constraint(ArcConstraint constraint) { constraint_ = constraint; }

    /// Chooses the load cases that λ scales, each times its coefficient.
    ///
    /// The other cases hold their accepted factor. The accepted factors of the cases that are
    /// named must be in the proportion of the combination, which a step checks: all at zero, or
    /// as a run of solve::LoadControl with the same combination leaves them.
    ///
    /// \param combination  cases and coefficients; empty, the default, for every case
    void set_combination(bc::LoadCombination combination) { combination_ = std::move(combination); }

    /// Sets the tolerances of the residual.
    ///
    /// \param rtol  bound relative to the residual and to the load increment of the predictor [-]
    /// \param atol  absolute bound, in the units of the residual
    void set_tolerances(double rtol, double atol)
    {
        rtol_ = rtol;
        atol_ = atol;
    }

    /// Sets the largest number of corrections of an attempt, 50 by default.
    void set_max_iterations(int count) { max_iter_ = count; }

    /// Sets the levels of halves of a step that fails, 4 by default: a step is split in up to
    /// 2^levels parts. 0 turns the halves off.
    ///
    /// \throws fall_n::Error of kind usage when levels is negative
    void set_max_bisections(int levels)
    {
        if (levels < 0) {
            throw Error{ErrorKind::usage, "fall_n::solve::ArcLength::set_max_bisections: a "
                                          "negative number of levels"};
        }
        max_bisections_ = levels;
    }
    /// Levels of halves of a step that fails.
    [[nodiscard]] int max_bisections() const noexcept { return max_bisections_; }

    /// Turns the path around: the next step goes back towards where the last one came from.
    /// Before the first step it makes that step go towards a falling λ.
    void reverse()
    {
        direction_ = -direction_;
        if (has_prior_) {
            FALL_N_PETSC_CHECK(VecScale(du_prior_, -1.0));
            prior_dlambda_ = -prior_dlambda_;
        }
    }

    /// Sets an observer of the path: on_step after every accepted step, with the length
    /// travelled as the time of the event, and on_start and on_end around solve().
    ///
    /// \tparam Obs  type with on_start(const ModelType&), on_step(const StepEvent&, const
    ///              ModelType&) and on_end(const ModelType&), such as solve::Observers or
    ///              solve::ObserverList (checked at compile time)
    /// \param obs   observer, kept by reference; it must outlive the analysis or the next call
    ///              of set_observer (not checked)
    template <typename Obs>
    void set_observer(Obs& obs)
    {
        observer_ = detail::make_callbacks<ModelType>(obs);
    }

    /// Sets the failure callback; an empty function removes it.
    ///
    /// It runs when an attempt failed, before the problem goes back, with the failed iterate as
    /// the trial state of the problem and the report so far.
    void set_failure_callback(FailureCallback callback) { failure_callback_ = std::move(callback); }

    /// Sets the director that step_until, step_n and solve evaluate after every step; empty for
    /// none.
    ///
    /// A path has no natural end, and a director gives it one:
    ///
    /// \code
    /// path.set_director(solve::stop_on([](const auto&, const auto& model) {
    ///     return model.load_factor() >= 1.0;
    /// }));
    /// \endcode
    void set_director(StepDirector<ModelType> director) { director_ = std::move(director); }

    // =================================================================
    //  Path
    // =================================================================

    /// Prepares the analysis; the stepping members call it, and later calls return at once.
    ///
    /// It sets the problem up when it has a setup, creates the vectors, the tangent and the
    /// linear solver, and reads the accepted state of the problem. The solver is a direct LU
    /// factorization, and the PETSc options database is read after it, without a prefix, so
    /// -ksp_type, -pc_type and the KSP tolerances given there replace it.
    ///
    /// \throws fall_n::Error of kind usage when a problem of erased type does not offer the
    ///         checkpoint or the load factor, or when the accepted factors of the loads are not
    ///         in the proportion of the combination
    void setup()
    {
        if (is_setup_) {
            return;
        }
        detail::prepare(*model_);
        detail::require_capabilities(*model_, "solve::ArcLength",
                                     {Capability::checkpoint, Capability::load});

        const ModelType& fixed = *model_;
        u_ = fixed.make_vector();
        r_ = fixed.make_vector();
        f_ = fixed.make_vector();
        du_ = fixed.make_vector();
        du_r_ = fixed.make_vector();
        du_f_ = fixed.make_vector();
        du_prior_ = fixed.make_vector();
        K_ = fixed.make_matrix();

        MPI_Comm comm = MPI_COMM_NULL;
        FALL_N_PETSC_CHECK(PetscObjectGetComm(reinterpret_cast<PetscObject>(K_.get()), &comm));
        FALL_N_PETSC_CHECK(KSPCreate(comm, ksp_.ptr()));
        FALL_N_PETSC_CHECK(KSPSetType(ksp_, KSPPREONLY));
        PC pc = nullptr;
        FALL_N_PETSC_CHECK(KSPGetPC(ksp_, &pc));
        FALL_N_PETSC_CHECK(petsc::set_factorization(pc));
        FALL_N_PETSC_CHECK(KSPSetFromOptions(ksp_));
        FALL_N_PETSC_CHECK(KSPSetOperators(ksp_, K_, K_));
        detail::prepare_multigrid(fixed, ksp_, K_);

        read_state();
        is_setup_ = true;
    }

    /// Advances one step of the arc length that was set.
    ///
    /// \return true when the step was accepted; false when it failed, with the analysis and the
    ///         problem at the start of the step
    /// \throws fall_n::Error of kind usage when no arc length is set, when the load that λ
    ///         scales is zero, or when the accepted factors of the loads are not in the
    ///         proportion of the combination
    bool step()
    {
        setup();
        require_length();
        return advance(length_);
    }

    /// Advances until the length travelled reaches a target, with the director that was set.
    StepVerdict step_until(double target) { return step_until(target, director_); }

    /// Advances until the length travelled reaches a target; the last step is shortened to it.
    ///
    /// \param target    length to reach [L]
    /// \param director  evaluated after every accepted step; empty for none
    /// \return proceed when the target was reached, pause or stop when the director returned it,
    ///         stop when a step failed
    StepVerdict step_until(double target, const StepDirector<ModelType>& director)
    {
        setup();
        require_length();
        while (path_ < target - 1.0e-12 * length_) {
            if (!advance(std::min(length_, target - path_))) {
                return StepVerdict::stop;
            }
            const StepVerdict verdict = consult(director);
            if (verdict != StepVerdict::proceed) {
                return verdict;
            }
        }
        return StepVerdict::proceed;
    }

    /// Advances n steps with the director that was set.
    StepVerdict step_n(int n) { return step_n(n, director_); }

    /// Advances n steps, evaluating a director after each one.
    ///
    /// \param n         number of steps
    /// \param director  evaluated after every accepted step; empty for none
    /// \return proceed after n steps, pause or stop when the director returned it, stop when a
    ///         step failed
    StepVerdict step_n(int n, const StepDirector<ModelType>& director)
    {
        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return StepVerdict::stop;
            }
            const StepVerdict verdict = consult(director);
            if (verdict != StepVerdict::proceed) {
                return verdict;
            }
        }
        return StepVerdict::proceed;
    }

    /// Runs up to n steps, with on_start and on_end of the observer around them.
    ///
    /// The director that was set can end the run before.
    ///
    /// \param n  number of steps
    /// \return false when a step failed; true otherwise, also when the director ended the run
    bool solve(int n)
    {
        setup();
        if (observer_.on_start) {
            observer_.on_start(*model_);
        }
        const StepVerdict verdict = step_n(n);
        if (observer_.on_end) {
            observer_.on_end(*model_);
        }
        return verdict == StepVerdict::proceed || report_.converged;
    }

    /// Load factor λ of the accepted state [-]; 0 before setup().
    [[nodiscard]] double load_factor() const noexcept { return lambda_; }
    /// Length travelled along the path [L], the sum of the arc lengths of the accepted steps. It
    /// grows with every step, also after reverse().
    [[nodiscard]] double path_length() const noexcept { return path_; }
    /// Position of the analysis as solve::Steppable reads it, path_length().
    [[nodiscard]] double time() const noexcept { return path_; }
    /// Number of steps taken.
    [[nodiscard]] PetscInt num_steps() const noexcept { return steps_; }
    /// Report of the last requested step.
    [[nodiscard]] const ArcReport& report() const noexcept { return report_; }

    /// Accepted unknowns u, a vector owned by the analysis; null before setup(). Prescribed
    /// values are not in it.
    [[nodiscard]] petsc::Unknowns solution() const { return u_; }

    // =================================================================
    //  State
    // =================================================================

    /// Copy of the state of the analysis and of its problem.
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type kept{.model = std::as_const(*model_).checkpoint()};
        if (has_prior_) {
            kept.increment = petsc::duplicate(petsc::Unknowns{du_prior_});
            FALL_N_PETSC_CHECK(VecCopy(du_prior_, kept.increment));
        }
        kept.dlambda = prior_dlambda_;
        kept.direction = direction_;
        kept.path_length = path_;
        kept.arc_length = length_;
        kept.num_steps = steps_;
        kept.layout = petsc::Unknowns{du_prior_};
        return kept;
    }

    /// Puts back a state made by checkpoint(). The path then goes on as it did after the
    /// checkpoint, bit by bit. The configuration is kept, except the arc length.
    ///
    /// \param kept  copy taken from this analysis, or from one on the same layout of unknowns
    ///              (not checked)
    void restore(const checkpoint_type& kept)
    {
        setup();
        model_->revert();
        model_->restore(kept.model);
        has_prior_ = static_cast<bool>(kept.increment);
        if (has_prior_) {
            FALL_N_PETSC_CHECK(VecCopy(kept.increment, du_prior_));
        }
        prior_dlambda_ = kept.dlambda;
        direction_ = kept.direction;
        path_ = kept.path_length;
        length_ = kept.arc_length;
        steps_ = kept.num_steps;
        read_state();
    }

    /// Writes a restart file at the accepted steps, from which another run of the program goes on
    /// with resume().
    ///
    /// The checkpoints with which the analysis undoes a step stay in memory, with the file or
    /// without it. The file takes the place of the one of the write before only when it is
    /// complete, so a cut during a write leaves that one.
    ///
    /// \param options  path, and steps between two writes
    /// \throws fall_n::Error of kind usage when the path is empty, or when a law, a criterion, an
    ///         element or a term of the problem has a state without a form as bytes
    ///         (mat::Archivable, elem::StateListing), with its name
    void set_restart(RestartOptions options)
        requires ArchivableCheckpoint<typename ModelType::checkpoint_type>
    {
        restart_.set(std::move(options), detail::comm_of(std::as_const(*model_)),
                     std::as_const(*model_).checkpoint().unwritable_type());
    }

    /// Goes on along the path of a restart file (set_restart), with the same bits as without the
    /// stop.
    ///
    /// The program builds the same model and analysis as the one that wrote the file. The file
    /// holds the state and the arc length, and no other part of the configuration.
    ///
    /// \param path  path given to set_restart in the run that wrote the file
    /// \throws fall_n::Error of kind io when the file cannot be read, was cut, or is of another
    ///         analysis or problem
    void resume(const std::string& path)
        requires ArchivableCheckpoint<typename ModelType::checkpoint_type>
    {
        setup();
        (void)detail::restore_run(*this, detail::comm_of(std::as_const(*model_)), restart_kind,
                                  path);
    }
};

} // namespace fall_n::solve
