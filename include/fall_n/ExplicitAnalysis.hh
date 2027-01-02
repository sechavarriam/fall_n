// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// fall_n::ExplicitAnalysis, the explicit dynamic analysis of a discrete problem: the central
/// difference method with a lumped mass, with no system to solve
/// [Hughes2000_FEMlinearStaticDynamic].
#pragma once

#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/vec_bytes.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/TimeSpan.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n {

/// Explicit dynamic analysis of a discrete problem by central differences with a lumped mass.
///
/// The equation of motion is M_L ü + r(u, t) = 0, with M_L the lumped mass of the problem, one
/// positive entry per unknown, and r(u, t) = f_int(u) − f_ext(t) its residual at the time t of
/// its actions. One step of size Δt from (u_n, u̇_n, ü_n) is the velocity form of the central
/// difference method [Hughes2000_FEMlinearStaticDynamic]:
///
///     u̇_{n+1/2} = u̇_n + Δt/2 ü_n
///     u_{n+1}   = u_n + Δt u̇_{n+1/2}
///     ü_{n+1}   = −M_L⁻¹ r(u_{n+1}, t_{n+1})
///     u̇_{n+1}   = u̇_{n+1/2} + Δt/2 ü_{n+1}
///
/// with one evaluation of the residual and no system to solve. The method is second-order
/// accurate and conditionally stable: Δt ≤ 2/ω_max, with ω_max the largest natural frequency
/// of the discrete problem. The caller chooses Δt, and critical_time_step() estimates that
/// bound for a problem that assembles its tangent stiffness. A step above the bound makes the
/// solution grow without limit, and step() then returns false at the first value that is not
/// finite.
///
/// The analysis asks its problem for four capabilities: its residual
/// (solve::ResidualAssembling), its state in two slots (solve::HistoryCommitting), its lumped
/// mass (solve::MassLumping) and the time of its actions (solve::TimeDependent). Every
/// accepted step sets the time of the problem and commits it at the new unknowns. The problem
/// has no damping in this analysis: a problem with a damping set is rejected in setup().
///
/// The analysis is built in place from a reference to the problem, keeps its address, and is
/// neither default-constructible, copyable nor movable. The problem must outlive it (not
/// checked). The template argument deduces from the problem:
///
/// \code
/// ExplicitAnalysis analysis{model};  // ExplicitAnalysis<decltype(model)>
/// analysis.solve({.end = 1.0e-3, .dt = 0.9 * analysis.critical_time_step()});
/// \endcode
///
/// \tparam ModelType  problem that the analysis integrates: a Model, a solve::Problem, or any
///                    type with the capabilities of the requires clause
template <typename ModelType>
    requires solve::ResidualAssembling<ModelType> && solve::HistoryCommitting<ModelType> &&
             solve::MassLumping<ModelType> && solve::TimeDependent<ModelType>
class ExplicitAnalysis {
public:
    /// Problem type that the analysis integrates, ModelType.
    using model_type = ModelType;
    /// Monitor callback: (number of steps taken, t, u, u̇), after every accepted step.
    using MonitorCallback = std::function<void(PetscInt, double, petsc::Unknowns, petsc::Unknowns)>;

    /// Copy of the state of the analysis and of its problem, made by checkpoint() and put back by
    /// restore().
    struct Checkpoint {
        /// State of the problem; empty for one without checkpoints.
        typename solve::detail::CheckpointOf<ModelType>::type model;
        petsc::OwnedUnknowns displacement{}; ///< copy of u; null before setup()
        petsc::OwnedUnknowns velocity{};     ///< copy of u̇; null before setup()
        petsc::OwnedUnknowns acceleration{}; ///< copy of ü; null before setup()
        double time{0.0};                    ///< time reached [T]
        double time_step{0.0};               ///< step size Δt [T]
        PetscInt num_steps{0};               ///< steps taken

        /// Name of a type of the state without a form as bytes; empty when there is none
        /// (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
            requires solve::ArchivableCheckpoint<decltype(model)>
        {
            return model.unwritable_type();
        }

        /// Appends the bytes of the state.
        void write(util::ByteWriter& out) const
            requires solve::ArchivableCheckpoint<decltype(model)>
        {
            model.write(out);
            petsc::detail::write_vec(out, displacement);
            petsc::detail::write_vec(out, velocity);
            petsc::detail::write_vec(out, acceleration);
            out.write(time);
            out.write(time_step);
            out.write(num_steps);
        }

        /// Replaces the state with that of the bytes that write appended. The checkpoint is one
        /// just taken from the analysis that will take the state, set up.
        ///
        /// \throws fall_n::Error of kind io when the bytes are of another problem or end early
        void read(util::ByteReader& in)
            requires solve::ArchivableCheckpoint<decltype(model)>
        {
            model.read(in);
            petsc::detail::read_vec(in, displacement);
            petsc::detail::read_vec(in, velocity);
            petsc::detail::read_vec(in, acceleration);
            in.read(time);
            in.read(time_step);
            in.read(num_steps);
        }
    };
    /// Type of the checkpoint, as solve::Checkpointable asks.
    using checkpoint_type = Checkpoint;

private:
    ModelType* model_; ///< problem being integrated; not owned, never null

    petsc::OwnedUnknowns u_{};       ///< displacement u_n [L], [rad]
    petsc::OwnedUnknowns v_{};       ///< velocity u̇_n [L/T], [rad/T]
    petsc::OwnedUnknowns a_{};       ///< acceleration ü_n [L/T²], [rad/T²]
    petsc::OwnedUnknowns r_{};       ///< residual r(u, t) [F]; a work vector between steps
    petsc::OwnedUnknowns kept_{};    ///< ü_n, kept to undo a step that is not accepted
    petsc::OwnedUnknowns mass_{};    ///< lumped mass M_L, one entry per unknown [M]
    petsc::OwnedUnknowns inverse_{}; ///< 1/M_L, entry by entry [1/M]

    double time_{0.0};          ///< time t_n reached [T]
    double dt_{0.0};            ///< step size Δt of step() [T]
    PetscInt steps_{0};         ///< steps taken
    bool is_setup_{false};      ///< setup() has run
    MonitorCallback monitor_{}; ///< monitor callback; empty for none
    /// Director of step_until and step_n; empty for none.
    solve::StepDirector<ModelType> director_{};
    solve::detail::RestartWriter restart_{}; ///< restart file; none by default

    /// Name of the analysis in a restart file.
    static constexpr std::string_view restart_kind = "ExplicitAnalysis";

    /// Writes ü = −M_L⁻¹ r(u, t) into a_, with the problem at the time t.
    void accelerate(double t)
    {
        model_->set_time(t);
        model_->assemble_residual(u_, r_);
        FALL_N_PETSC_CHECK(VecPointwiseMult(a_, inverse_, r_));
        FALL_N_PETSC_CHECK(VecScale(a_, -1.0));
    }

    /// True when the largest entry of v is finite.
    [[nodiscard]] static bool finite(Vec v)
    {
        PetscReal norm = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(v, NORM_INFINITY, &norm));
        return std::isfinite(static_cast<double>(norm));
    }

public:
    /// The problem that the analysis integrates.
    [[nodiscard]] ModelType& model() noexcept { return *model_; }
    /// The problem that the analysis integrates, read only.
    [[nodiscard]] const ModelType& model() const noexcept { return *model_; }

    /// Keeps the address of the problem; nothing else happens until setup().
    ///
    /// \param model  problem to integrate; not owned, it must outlive the analysis
    explicit ExplicitAnalysis(ModelType& model) : model_{std::addressof(model)} {}

    /// An analysis needs a problem.
    ExplicitAnalysis() = delete;
    /// Releases the vectors.
    ~ExplicitAnalysis() = default;

    // Built in place from the problem, like the other analyses.
    ExplicitAnalysis(const ExplicitAnalysis&) = delete;
    ExplicitAnalysis& operator=(const ExplicitAnalysis&) = delete;
    ExplicitAnalysis(ExplicitAnalysis&&) = delete;
    ExplicitAnalysis& operator=(ExplicitAnalysis&&) = delete;

    /// Sets the displacement u from a vector of unknowns, creating u if needed.
    ///
    /// Before setup() it is the initial displacement. After setup() it replaces the current
    /// one: the acceleration is evaluated again at it and the problem is committed there.
    ///
    /// \param u0  vector of unknowns [L], [rad]; copied, not owned
    void set_initial_displacement(petsc::Unknowns u0)
    {
        solve::detail::prepare(*model_);
        if (!u_) {
            u_ = model_->make_vector();
        }
        FALL_N_PETSC_CHECK(VecCopy(u0, u_));
        if (is_setup_) {
            accelerate(time_);
            model_->commit(u_);
        }
    }

    /// Sets the velocity u̇ from a vector of unknowns, creating it if needed; as
    /// set_initial_displacement.
    ///
    /// \param v0  vector of unknowns [L/T], [rad/T]; copied, not owned
    void set_initial_velocity(petsc::Unknowns v0)
    {
        solve::detail::prepare(*model_);
        if (!v_) {
            v_ = model_->make_vector();
        }
        FALL_N_PETSC_CHECK(VecCopy(v0, v_));
    }

    /// Sets a callback called after every accepted step with (steps taken, t, u, u̇).
    void set_monitor(MonitorCallback monitor) { monitor_ = std::move(monitor); }

    /// Sets the director that step_until and step_n evaluate after every step.
    void set_director(solve::StepDirector<ModelType> director) { director_ = std::move(director); }

    /// Sets the step size Δt of step().
    ///
    /// \param dt  step size [T], positive
    /// \throws fall_n::Error of kind usage when dt is not positive
    void set_time_step(double dt)
    {
        if (!(dt > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::ExplicitAnalysis::set_time_step: the step size must be "
                        "positive"};
        }
        dt_ = dt;
    }

    /// Step size Δt of step() [T]; 0 before it is set.
    [[nodiscard]] double time_step() const noexcept { return dt_; }
    /// Time t_n reached [T].
    [[nodiscard]] double time() const noexcept { return time_; }
    /// Number of steps taken.
    [[nodiscard]] PetscInt num_steps() const noexcept { return steps_; }

    /// Displacement u_n, a vector of unknowns; null before setup() unless
    /// set_initial_displacement made it.
    [[nodiscard]] petsc::Unknowns solution() const { return u_; }
    /// Velocity u̇_n, a vector of unknowns; as solution().
    [[nodiscard]] petsc::Unknowns velocity() const { return v_; }
    /// Acceleration ü_n, a vector of unknowns; null before setup().
    [[nodiscard]] petsc::Unknowns acceleration() const { return a_; }
    /// Lumped mass M_L, one entry per unknown; null before setup().
    [[nodiscard]] petsc::Unknowns lumped_mass() const { return mass_; }

    /// Prepares the analysis; the stepping and solve members call it, and later calls return
    /// at once.
    ///
    /// It sets the problem up when it has a setup, takes its lumped mass and checks that every
    /// entry is positive, gives u and u̇ the initial state of the problem
    /// (solve::StateInitializing) unless set_initial_* made them, or zero for a problem without
    /// one, and evaluates the acceleration ü_0 = −M_L⁻¹ r(u_0, t_0) at the time of the
    /// analysis.
    ///
    /// \throws fall_n::Error of kind usage when the problem has a damping set, when an unknown
    ///         has a lumped mass that is not positive, or when a problem of erased type does not
    ///         offer the lumped mass or the time
    void setup()
    {
        if (is_setup_) {
            return;
        }
        solve::detail::prepare(*model_);
        solve::detail::require_capabilities(
            *model_, "ExplicitAnalysis", {solve::Capability::lumped_mass, solve::Capability::time});
        if (solve::detail::damped(std::as_const(*model_))) {
            throw Error{ErrorKind::usage,
                        "fall_n::ExplicitAnalysis::setup: the problem has a damping set, and this "
                        "analysis integrates without damping"};
        }

        // The lumped mass and its inverse.
        mass_ = model_->make_vector();
        inverse_ = model_->make_vector();
        model_->lumped_mass(mass_);
        PetscReal least = 0.0;
        PetscInt where = 0;
        FALL_N_PETSC_CHECK(VecMin(mass_, &where, &least));
        if (!(least > 0.0)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::ExplicitAnalysis::setup: the lumped mass of unknown "
                                    "{} is {:.6e}, and every unknown needs a positive mass; set "
                                    "the density, and use elements that lump the mass of all "
                                    "their degrees of freedom",
                                    static_cast<long long>(where), static_cast<double>(least))};
        }
        FALL_N_PETSC_CHECK(VecCopy(mass_, inverse_));
        FALL_N_PETSC_CHECK(VecReciprocal(inverse_));

        // The base excitations of the problem act on this mass. A diagonal matrix couples no
        // unknown with a prescribed value, so an imposed motion adds no inertia of its own.
        Mat diagonal = nullptr;
        FALL_N_PETSC_CHECK(MatCreateDiagonal(mass_, &diagonal));
        const petsc::OwnedMat lent{diagonal};
        solve::prepare_excitation(*model_, lent);

        // The initial state: what the program set, and the one of the problem for the rest.
        if (!u_ || !v_) {
            petsc::OwnedUnknowns u_start = model_->make_vector();
            petsc::OwnedUnknowns v_start = model_->make_vector();
            if constexpr (solve::StateInitializing<ModelType>) {
                model_->initial_state(u_start, v_start);
            }
            if (!u_) {
                u_ = std::move(u_start);
            }
            if (!v_) {
                v_ = std::move(v_start);
            }
        }
        a_ = model_->make_vector();
        r_ = model_->make_vector();
        kept_ = model_->make_vector();

        accelerate(time_);
        model_->commit(u_);
        is_setup_ = true;
    }

    /// Advances one step of size time_step().
    ///
    /// The step is accepted, and committed in the problem at its new time, when its
    /// displacement and its acceleration are finite. Otherwise the problem is reverted, the
    /// state of the analysis stays at the last accepted step, and the result is false: the
    /// step size is above the stability bound, or the problem failed.
    ///
    /// \return true when the step was accepted
    /// \throws fall_n::Error of kind usage when no step size is set; the exception of the
    ///         problem when its residual throws
    bool step()
    {
        setup();
        if (!(dt_ > 0.0)) {
            throw Error{ErrorKind::usage,
                        "fall_n::ExplicitAnalysis::step: no step size; call set_time_step"};
        }
        const double half = 0.5 * dt_;

        // u̇_{n+1/2} and u_{n+1}, with ü_n kept to undo the step.
        FALL_N_PETSC_CHECK(VecCopy(a_, kept_));
        FALL_N_PETSC_CHECK(VecAXPY(v_, half, a_));
        FALL_N_PETSC_CHECK(VecAXPY(u_, dt_, v_));

        const double t_next = time_ + dt_;
        accelerate(t_next);

        if (!finite(u_) || !finite(a_)) {
            // Undo the two updates and return to the accepted state.
            FALL_N_PETSC_CHECK(VecAXPY(u_, -dt_, v_));
            FALL_N_PETSC_CHECK(VecCopy(kept_, a_));
            FALL_N_PETSC_CHECK(VecAXPY(v_, -half, a_));
            model_->revert();
            return false;
        }

        FALL_N_PETSC_CHECK(VecAXPY(v_, half, a_));
        model_->commit(u_);
        time_ = t_next;
        ++steps_;
        if (monitor_) {
            monitor_(steps_, time_, u_, v_);
        }
        if constexpr (solve::StateArchiving<ExplicitAnalysis>) {
            restart_.write(*this, solve::detail::comm_of(std::as_const(*model_)), restart_kind,
                           steps_);
        }
        return true;
    }

    /// Advances until time() ≥ t_target with the director of set_director, if any.
    ///
    /// \return proceed when t_target is reached, pause or stop when the director returned it,
    ///         stop when a step failed
    solve::StepVerdict step_until(double t_target) { return step_until(t_target, director_); }

    /// Advances until time() ≥ t_target, evaluating director after every step.
    ///
    /// The last step is not shortened: the run ends at the first step whose time reaches
    /// t_target within 10⁻¹² Δt, which can pass it by less than one Δt.
    ///
    /// \param t_target  time to reach [T]
    /// \param director  called after every accepted step; empty for none
    solve::StepVerdict step_until(double t_target, const solve::StepDirector<ModelType>& director)
    {
        setup();
        while (time_ < t_target - 1.0e-12 * dt_) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
            if (director) {
                const solve::StepEvent event{steps_, time_, petsc::Unknowns{u_},
                                             petsc::Unknowns{v_}};
                const auto verdict = director(event, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }

    /// Advances n steps with the director of set_director, if any.
    solve::StepVerdict step_n(int n) { return step_n(n, director_); }

    /// Advances n steps, evaluating director after every step.
    ///
    /// \param n         number of steps
    /// \param director  called after every accepted step; empty for none
    /// \return proceed after n steps, pause or stop when the director returned it, stop when a
    ///         step failed
    solve::StepVerdict step_n(int n, const solve::StepDirector<ModelType>& director)
    {
        setup();
        for (int i = 0; i < n; ++i) {
            if (!step()) {
                return solve::StepVerdict::stop;
            }
            if (director) {
                const solve::StepEvent event{steps_, time_, petsc::Unknowns{u_},
                                             petsc::Unknowns{v_}};
                const auto verdict = director(event, *model_);
                if (verdict != solve::StepVerdict::proceed) {
                    return verdict;
                }
            }
        }
        return solve::StepVerdict::proceed;
    }

    /// Integrates over a time span with its step size.
    ///
    /// It sets the time of the analysis to span.start when given, which must come before
    /// setup() has evaluated the first acceleration, sets the step size and advances until
    /// span.end is reached.
    ///
    /// \param span  final time, step size and, optionally, initial time [T]
    /// \return true when every step was accepted
    /// \throws fall_n::Error of kind usage when span.dt is not positive, or when span.start is
    ///         given after the analysis was set up at another time
    bool solve(const solve::TimeSpan& span)
    {
        if (span.start) {
            if (is_setup_ && *span.start != time_) {
                throw Error{ErrorKind::usage,
                            "fall_n::ExplicitAnalysis::solve: the analysis is set up at another "
                            "time; give the start before the first step"};
            }
            time_ = *span.start;
        }
        set_time_step(span.dt);
        return step_until(span.end, solve::StepDirector<ModelType>{}) ==
               solve::StepVerdict::proceed;
    }

    /// Copy of the state: u, u̇, ü, the problem with its history, the time, the step size and the
    /// steps taken.
    ///
    /// \return owned copies, independent of the analysis once the call returns
    [[nodiscard]] checkpoint_type checkpoint() const
        requires solve::StateCheckpointing<ModelType>
    {
        const auto copy = [](const petsc::OwnedUnknowns& from, petsc::OwnedUnknowns& to) {
            if (from) {
                FALL_N_PETSC_CHECK(VecDuplicate(from, to.ptr()));
                FALL_N_PETSC_CHECK(VecCopy(from, to));
            }
        };
        checkpoint_type kept{.model = std::as_const(*model_).checkpoint()};
        copy(u_, kept.displacement);
        copy(v_, kept.velocity);
        copy(a_, kept.acceleration);
        kept.time = time_;
        kept.time_step = dt_;
        kept.num_steps = steps_;
        return kept;
    }

    /// Puts back a state made by checkpoint(). The run then goes on as it did after the
    /// checkpoint, bit by bit. The monitor and the director are kept.
    ///
    /// \param kept  copy taken from this analysis after setup(), or from one on the same layout of
    ///              unknowns (not checked)
    void restore(const checkpoint_type& kept)
        requires solve::StateCheckpointing<ModelType>
    {
        setup();
        model_->revert();
        model_->restore(kept.model);
        FALL_N_PETSC_CHECK(VecCopy(kept.displacement, u_));
        FALL_N_PETSC_CHECK(VecCopy(kept.velocity, v_));
        FALL_N_PETSC_CHECK(VecCopy(kept.acceleration, a_));
        time_ = kept.time;
        dt_ = kept.time_step;
        steps_ = kept.num_steps;
    }

    /// Writes a restart file at the accepted steps, from which another run of the program goes on
    /// with resume().
    ///
    /// The file takes the place of the one of the write before only when it is complete, so a cut
    /// during a write leaves that one. It is written after the monitor. An explicit run takes many
    /// steps, so leave many between two writes.
    ///
    /// \param options  path, and steps between two writes
    /// \throws fall_n::Error of kind usage when the path is empty, or when a law, a criterion, an
    ///         element or a term of the problem has a state without a form as bytes
    ///         (mat::Archivable, elem::StateListing), with its name
    void set_restart(solve::RestartOptions options)
        requires solve::ArchivableCheckpoint<typename solve::detail::CheckpointOf<ModelType>::type>
    {
        restart_.set(std::move(options), solve::detail::comm_of(std::as_const(*model_)),
                     std::as_const(*model_).checkpoint().unwritable_type());
    }

    /// Goes on with the run of a restart file (set_restart), with the same bits as without the
    /// stop.
    ///
    /// The program builds the same model and analysis as the one that wrote the file. The file
    /// holds the state and the step size.
    ///
    /// \param path  path given to set_restart in the run that wrote the file
    /// \throws fall_n::Error of kind io when the file cannot be read, was cut, or is of another
    ///         analysis or problem
    void resume(const std::string& path)
        requires solve::ArchivableCheckpoint<typename solve::detail::CheckpointOf<ModelType>::type>
    {
        setup();
        (void)solve::detail::restore_run(*this, solve::detail::comm_of(std::as_const(*model_)),
                                         restart_kind, path);
    }

    /// Estimates the stability bound Δt_cr = 2/ω_max of the central difference method at the
    /// current displacement.
    ///
    /// ω_max² is the largest eigenvalue of K_T(u) x = ω² M_L x, estimated by the power
    /// iteration on M_L⁻¹ K_T with the Rayleigh quotient xᵀ K_T x / xᵀ M_L x, which never
    /// exceeds ω_max² for a symmetric K_T. The estimate of Δt_cr is therefore an upper bound
    /// of the true one, and a step size should stay below it by a margin, such as 0.9 Δt_cr.
    /// A nonlinear problem that stiffens along the run lowers the bound.
    ///
    /// \param iterations  power iterations, 40 by default
    /// \return the estimate of Δt_cr [T]; infinity for a problem without stiffness
    [[nodiscard]] double critical_time_step(int iterations = 40)
        requires solve::TangentAssembling<ModelType>
    {
        setup();
        const petsc::OwnedMat K = model_->make_matrix();
        model_->assemble_K_T(u_, K);
        model_->revert();

        const petsc::OwnedUnknowns x = model_->make_vector();
        const petsc::OwnedUnknowns y = model_->make_vector();
        // A start with every unknown excited, and alternating signs for the highest mode.
        PetscInt low = 0;
        PetscInt high = 0;
        FALL_N_PETSC_CHECK(VecGetOwnershipRange(x, &low, &high));
        for (PetscInt i = low; i < high; ++i) {
            FALL_N_PETSC_CHECK(VecSetValue(x, i, (i % 2 == 0) ? 1.0 : -1.0, INSERT_VALUES));
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(x));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(x));

        double eigenvalue = 0.0;
        for (int k = 0; k < iterations; ++k) {
            PetscReal norm = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(x, NORM_2, &norm));
            if (!(norm > 0.0)) {
                break;
            }
            FALL_N_PETSC_CHECK(VecScale(x, 1.0 / norm));
            FALL_N_PETSC_CHECK(MatMult(K, x, y));
            FALL_N_PETSC_CHECK(VecPointwiseMult(r_, mass_, x));
            PetscScalar stiffness = 0.0;
            PetscScalar inertia = 0.0;
            FALL_N_PETSC_CHECK(VecDot(y, x, &stiffness));
            FALL_N_PETSC_CHECK(VecDot(r_, x, &inertia));
            eigenvalue = static_cast<double>(stiffness) / static_cast<double>(inertia);
            FALL_N_PETSC_CHECK(VecPointwiseMult(x, inverse_, y));
        }
        if (!(eigenvalue > 0.0)) {
            return std::numeric_limits<double>::infinity();
        }
        return 2.0 / std::sqrt(eigenvalue);
    }
};

} // namespace fall_n
