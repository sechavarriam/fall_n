// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// solve::Problem, the type-erased handle of a discrete problem.
///
/// The analyses are templates of their problem and reject at compile time one that lacks an
/// operation they use (the concepts of <fall_n/solve/capabilities.hh>). solve::Problem is for
/// the caller that does not know the type of its problem when it compiles: a program that
/// chooses between problems at run time, or the boundary of an interpreter. It has every
/// operation of the capabilities, with one virtual call each, and says at run time which of
/// the optional ones the problem behind it offers.
#pragma once

#include <concepts>
#include <cstddef>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/RestartOptions.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/type_name.hh>

namespace fall_n::solve {

/// Type-erased handle of a discrete problem: one type for any problem that assembles its
/// residual and its tangent stiffness and keeps its state in two slots.
///
/// The handle borrows the problem. It keeps its address, so the problem must outlive the
/// handle and every analysis built on it, and a handle of a temporary does not compile. A
/// copy of the handle is another handle of the same problem.
///
/// The handle has the operations of every capability. The ones that every problem offers
/// forward to it: make_vector, make_matrix, assemble_residual, assemble_K_T, set_trial,
/// commit, revert and unknowns. An optional one forwards when the problem offers it and
/// throws a fall_n::Error of kind usage, which names the capability, when it does not.
/// offers(capability) tells which is the case, and an analysis asks it in its setup, before
/// it solves anything.
///
/// \code
/// fall_n::Model model{domain, material};
/// solve::Problem problem{model};                       // borrows model
/// fall_n::NonlinearAnalysis<solve::Problem> analysis{problem};
/// if (problem.offers(solve::Capability::mass)) { /* a dynamic analysis is possible */ }
/// \endcode
class Problem {
    /// Copy of the state of the problem behind a handle, with its type erased.
    class Kept {
    public:
        /// Virtual, so that the checkpoint of the handle deletes it through this base.
        virtual ~Kept() = default;
        /// Name of a type without a form as bytes; empty when there is none.
        [[nodiscard]] virtual std::string_view unwritable_type() const = 0;
        /// Appends the bytes of the state.
        virtual void write(util::ByteWriter& out) const = 0;
        /// Replaces the state with that of the bytes.
        virtual void read(util::ByteReader& in) = 0;
    };

    /// The checkpoint of a problem of type P, kept as P made it.
    ///
    /// \tparam P  problem type, a StateCheckpointing
    template <typename P>
    class KeptAs final : public Kept {
    public:
        typename P::checkpoint_type state; ///< the checkpoint of the problem

        /// Takes the checkpoint by value.
        explicit KeptAs(typename P::checkpoint_type kept) : state{std::move(kept)} {}

        /// Forwards to the checkpoint, or names its type when it has no form as bytes.
        [[nodiscard]] std::string_view unwritable_type() const override
        {
            return detail::unwritable_type_of(state);
        }
        /// Forwards to the checkpoint.
        ///
        /// \throws fall_n::Error of kind usage when it has no form as bytes
        void write(util::ByteWriter& out) const override { detail::write_kept(out, state); }
        /// Forwards to the checkpoint.
        ///
        /// \throws fall_n::Error of kind usage when it has no form as bytes
        void read(util::ByteReader& in) override { detail::read_kept(in, state); }
    };

public:
    /// Checkpoint of the problem behind a handle; Problem::checkpoint makes it and
    /// Problem::restore puts it back. It owns the copy and moves, and does not copy.
    class Checkpoint {
        std::unique_ptr<Kept> kept_; ///< the checkpoint of the problem; null when empty

        friend Problem;
        /// Takes the erased checkpoint.
        explicit Checkpoint(std::unique_ptr<Kept> kept) noexcept : kept_{std::move(kept)} {}

    public:
        /// An empty checkpoint, which no restore accepts.
        Checkpoint() noexcept = default;

        /// Name of a type of the state without a form as bytes; empty when there is none, also
        /// for an empty checkpoint (solve::ArchivableCheckpoint).
        [[nodiscard]] std::string_view unwritable_type() const
        {
            return kept_ ? kept_->unwritable_type() : std::string_view{};
        }
        /// Appends the bytes of the state.
        ///
        /// \throws fall_n::Error of kind usage when the checkpoint is empty or its state has no
        ///         form as bytes
        void write(util::ByteWriter& out) const
        {
            if (!kept_) {
                detail::refuse_bytes("an empty checkpoint");
            }
            kept_->write(out);
        }
        /// Replaces the state with that of the bytes that write appended.
        ///
        /// \throws fall_n::Error of kind usage when the checkpoint is empty or its state has no
        ///         form as bytes, and of kind io when the bytes are of another problem
        void read(util::ByteReader& in)
        {
            if (!kept_) {
                detail::refuse_bytes("an empty checkpoint");
            }
            kept_->read(in);
        }
    };

    /// Type of the checkpoint of the handle, as solve::StateCheckpointing asks.
    using checkpoint_type = Checkpoint;

private:
    /// Throws the error of an optional operation that the problem does not offer.
    ///
    /// \param capability  the capability of the operation
    /// \throws fall_n::Error of kind usage, always
    [[noreturn]] static void refuse(Capability capability)
    {
        throw Error{ErrorKind::usage,
                    std::format("fall_n::solve::Problem: the problem does not offer the "
                                "capability '{}'",
                                to_string(capability))};
    }

    /// Virtual interface of the problem behind the handle: one call per operation.
    class Interface {
    public:
        /// Virtual, so that the handle deletes its holder through the interface.
        virtual ~Interface() = default;
        /// Another holder of the same problem.
        [[nodiscard]] virtual std::unique_ptr<Interface> clone() const = 0;
        /// True when the problem offers the optional capability.
        [[nodiscard]] virtual bool offers(Capability capability) const = 0;

        /// Sets the problem up, when it has a setup.
        virtual void setup() = 0;
        /// The DM of the problem, or null when it has none.
        [[nodiscard]] virtual DM dm() const = 0;
        /// Communicator of the vectors and the matrices of the problem.
        [[nodiscard]] virtual MPI_Comm comm() const = 0;
        /// A zero vector of unknowns of the problem.
        [[nodiscard]] virtual petsc::OwnedUnknowns make_vector() const = 0;
        /// A matrix in the layout of the problem.
        [[nodiscard]] virtual petsc::OwnedMat make_matrix() const = 0;

        /// Writes the finished residual at u into r (ResidualAssembling).
        virtual void assemble_residual(petsc::Unknowns u, petsc::Unknowns r) = 0;
        /// Writes the finished tangent stiffness at u into K (TangentAssembling).
        virtual void assemble_K_T(petsc::Unknowns u, Mat K) = 0;
        /// Leaves u as the trial state (HistoryCommitting).
        virtual void set_trial(petsc::Unknowns u) = 0;
        /// Accepts u with the history (HistoryCommitting).
        virtual void commit(petsc::Unknowns u) = 0;
        /// Discards the trial state (HistoryCommitting).
        virtual void revert() = 0;
        /// Writes the accepted unknowns into u (HistoryCommitting).
        virtual void unknowns(petsc::Unknowns u) const = 0;

        /// Writes the finished linear stiffness into K (StiffnessAssembling).
        virtual void assemble_K(Mat K) = 0;
        /// Writes the finished mass matrix into M (MassAssembling).
        virtual void assemble_M(Mat M) = 0;
        /// Writes the lumped mass into m (MassLumping).
        virtual void lumped_mass(petsc::Unknowns m) = 0;
        /// Writes the damping matrix into C from M and K_0 (OperatorDamped, DampingAssembling).
        virtual void assemble_C(Mat M, Mat K_0, Mat C) = 0;
        /// Builds what the excitations of the problem need from M (MassExcited).
        virtual void prepare_excitation(Mat M) = 0;
        /// Writes the geometric stiffness at u into K (GeometricAssembling).
        virtual void assemble_K_sigma(petsc::Unknowns u, Mat K) = 0;
        /// A copy of the state of the problem (StateCheckpointing).
        [[nodiscard]] virtual std::unique_ptr<Kept> checkpoint() const = 0;
        /// Puts a copy of the state back (StateCheckpointing).
        virtual void restore(const Kept& kept) = 0;

        /// Sets the trial load factor of the default case (LoadScalable).
        virtual void set_load_factor(double lambda) = 0;
        /// Sets the trial load factor of a load case with a name.
        virtual void set_load_factor(std::string_view name, double lambda) = 0;
        /// Names of the load cases of the problem.
        [[nodiscard]] virtual std::vector<std::string_view> load_cases() const = 0;
        /// Accepted load factor of the default case (LoadScalable).
        [[nodiscard]] virtual double load_factor() const = 0;
        /// Accepted load factor of a load case with a name.
        [[nodiscard]] virtual double load_factor(std::string_view name) const = 0;
        /// Trial load factor of the default case (LoadScalable).
        [[nodiscard]] virtual double trial_load_factor() const = 0;
        /// Writes the reference force into f (LoadScalable).
        virtual void reference_force(petsc::Unknowns f) const = 0;
        /// True when the load cases are the only action of the problem.
        [[nodiscard]] virtual bool load_driven() const = 0;
        /// Writes the external force of the load cases into f.
        virtual void external_force(petsc::Unknowns f) = 0;

        /// Sets the trial time of the actions (TimeDependent).
        virtual void set_time(double t) = 0;
        /// Sets the trial time of the actions, with the time step of the analysis.
        virtual void set_time(double t, double step) = 0;
        /// Writes the initial state of the actions into u and v (StateInitializing).
        virtual void initial_state(petsc::Unknowns u, petsc::Unknowns v) = 0;
        /// Writes the unit rigid translation along an axis into g (RigidMoving).
        virtual void rigid_translation(std::size_t axis, petsc::Unknowns g) const = 0;
        /// The rigid motions of the problem (RigidMotionListing).
        [[nodiscard]] virtual std::vector<petsc::OwnedUnknowns> rigid_motions() const = 0;
    };

    /// Implementation of Interface for one problem type P: keeps the address of the problem
    /// and forwards every call that P offers.
    ///
    /// \tparam P  problem type
    template <typename P>
    class Holder final : public Interface {
        P* problem_; ///< the problem; not owned, never null

    public:
        /// Keeps the address of the problem.
        explicit Holder(P& problem) noexcept : problem_{std::addressof(problem)} {}

        /// Another holder of the same problem.
        [[nodiscard]] std::unique_ptr<Interface> clone() const override
        {
            return std::make_unique<Holder>(*problem_);
        }

        /// What P offers. The damping also depends on the state of a problem that reports
        /// whether one is set.
        [[nodiscard]] bool offers(Capability capability) const override
        {
            switch (capability) {
            case Capability::stiffness:
                return StiffnessAssembling<P>;
            case Capability::mass:
                return MassAssembling<P>;
            case Capability::lumped_mass:
                return MassLumping<P>;
            case Capability::damping:
                return detail::damped(std::as_const(*problem_));
            case Capability::geometric:
                return GeometricAssembling<P>;
            case Capability::checkpoint:
                return StateCheckpointing<P>;
            case Capability::load:
                return LoadScalable<P>;
            case Capability::time:
                return TimeDependent<P>;
            }
            return false;
        }

        /// Forwards to P::setup when P has one.
        void setup() override { detail::prepare(*problem_); }
        /// The DM of P, or null.
        [[nodiscard]] DM dm() const override { return detail::dm_of(std::as_const(*problem_)); }
        /// The communicator that P names, that of its DM, or PETSC_COMM_SELF.
        [[nodiscard]] MPI_Comm comm() const override
        {
            return detail::comm_of(std::as_const(*problem_));
        }
        /// Forwards to P::make_vector.
        [[nodiscard]] petsc::OwnedUnknowns make_vector() const override
        {
            return std::as_const(*problem_).make_vector();
        }
        /// Forwards to P::make_matrix.
        [[nodiscard]] petsc::OwnedMat make_matrix() const override
        {
            return std::as_const(*problem_).make_matrix();
        }

        /// Forwards to P::assemble_residual.
        void assemble_residual(petsc::Unknowns u, petsc::Unknowns r) override
        {
            problem_->assemble_residual(u, r);
        }
        /// Forwards to P::assemble_K_T.
        void assemble_K_T(petsc::Unknowns u, Mat K) override { problem_->assemble_K_T(u, K); }
        /// Forwards to P::set_trial.
        void set_trial(petsc::Unknowns u) override { problem_->set_trial(u); }
        /// Forwards to P::commit.
        void commit(petsc::Unknowns u) override { problem_->commit(u); }
        /// Forwards to P::revert.
        void revert() override { problem_->revert(); }
        /// Forwards to P::unknowns.
        void unknowns(petsc::Unknowns u) const override { std::as_const(*problem_).unknowns(u); }

        /// Forwards to P::assemble_K, or refuses.
        void assemble_K(Mat K) override
        {
            if constexpr (StiffnessAssembling<P>) {
                problem_->assemble_K(K);
            } else {
                refuse(Capability::stiffness);
            }
        }
        /// Forwards to P::assemble_M, or refuses.
        void assemble_M(Mat M) override
        {
            if constexpr (MassAssembling<P>) {
                problem_->assemble_M(M);
            } else {
                refuse(Capability::mass);
            }
        }
        /// Forwards to P::lumped_mass, or refuses.
        void lumped_mass(petsc::Unknowns m) override
        {
            if constexpr (MassLumping<P>) {
                problem_->lumped_mass(m);
            } else {
                refuse(Capability::lumped_mass);
            }
        }
        /// Forwards to the damping of P through solve::assemble_damping, or refuses.
        void assemble_C(Mat M, Mat K_0, Mat C) override
        {
            if constexpr (detail::Damped<P>) {
                assemble_damping(*problem_, M, K_0, C);
            } else {
                refuse(Capability::damping);
            }
        }
        /// Forwards to P::prepare_excitation when P has one.
        void prepare_excitation(Mat M) override { solve::prepare_excitation(*problem_, M); }
        /// Forwards to P::assemble_K_sigma, or refuses.
        void assemble_K_sigma(petsc::Unknowns u, Mat K) override
        {
            if constexpr (GeometricAssembling<P>) {
                problem_->assemble_K_sigma(u, K);
            } else {
                refuse(Capability::geometric);
            }
        }
        /// The checkpoint of P with its type erased, or refuses.
        [[nodiscard]] std::unique_ptr<Kept> checkpoint() const override
        {
            if constexpr (StateCheckpointing<P>) {
                return std::make_unique<KeptAs<P>>(std::as_const(*problem_).checkpoint());
            } else {
                refuse(Capability::checkpoint);
            }
        }
        /// Puts a checkpoint of P back, or refuses.
        ///
        /// \throws fall_n::Error of kind usage when the checkpoint is of another problem type
        void restore(const Kept& kept) override
        {
            if constexpr (StateCheckpointing<P>) {
                if (typeid(kept) != typeid(KeptAs<P>)) {
                    throw Error{ErrorKind::usage,
                                "fall_n::solve::Problem::restore: the checkpoint was made by a "
                                "problem of another type"};
                }
                problem_->restore(static_cast<const KeptAs<P>&>(kept).state);
            } else {
                refuse(Capability::checkpoint);
            }
        }

        /// Forwards to P::set_load_factor, or refuses.
        void set_load_factor(double lambda) override
        {
            if constexpr (LoadScalable<P>) {
                problem_->set_load_factor(lambda);
            } else {
                refuse(Capability::load);
            }
        }
        /// Forwards to the load case of P. A problem without load cases with a name has the
        /// default case alone, which the empty name gives.
        void set_load_factor(std::string_view name, double lambda) override
        {
            if constexpr (detail::CaseLoaded<P>) {
                problem_->set_load_factor(name, lambda);
            } else {
                if (!name.empty()) {
                    throw Error{ErrorKind::usage,
                                std::format("fall_n::solve::Problem::set_load_factor: the problem "
                                            "has no load case named '{}'",
                                            name)};
                }
                set_load_factor(lambda);
            }
        }
        /// The load cases of P, or none.
        [[nodiscard]] std::vector<std::string_view> load_cases() const override
        {
            if constexpr (detail::CaseLoaded<P>) {
                return std::as_const(*problem_).load_cases();
            } else {
                return {};
            }
        }
        /// Forwards to P::load_factor, or refuses.
        [[nodiscard]] double load_factor() const override
        {
            if constexpr (LoadScalable<P>) {
                return std::as_const(*problem_).load_factor();
            } else {
                refuse(Capability::load);
            }
        }
        /// Forwards to the load case of P; as set_load_factor for a problem without load cases
        /// with a name.
        [[nodiscard]] double load_factor(std::string_view name) const override
        {
            if constexpr (detail::CaseLoaded<P>) {
                return std::as_const(*problem_).load_factor(name);
            } else {
                if (!name.empty()) {
                    throw Error{ErrorKind::usage,
                                std::format("fall_n::solve::Problem::load_factor: the problem has "
                                            "no load case named '{}'",
                                            name)};
                }
                return load_factor();
            }
        }
        /// Forwards to P::trial_load_factor, or refuses.
        [[nodiscard]] double trial_load_factor() const override
        {
            if constexpr (LoadScalable<P>) {
                return std::as_const(*problem_).trial_load_factor();
            } else {
                refuse(Capability::load);
            }
        }
        /// Forwards to P::reference_force, or refuses.
        void reference_force(petsc::Unknowns f) const override
        {
            if constexpr (LoadScalable<P>) {
                std::as_const(*problem_).reference_force(f);
            } else {
                refuse(Capability::load);
            }
        }

        /// The answer of a problem that reports it; false for one that does not, whose
        /// residual is then evaluated.
        [[nodiscard]] bool load_driven() const override
        {
            if constexpr (detail::LoadReporting<P>) {
                return std::as_const(*problem_).load_driven();
            } else {
                return false;
            }
        }
        /// Forwards to P::external_force, or refuses.
        void external_force(petsc::Unknowns f) override
        {
            if constexpr (detail::LoadReporting<P>) {
                problem_->external_force(f);
            } else {
                refuse(Capability::load);
            }
        }

        /// Forwards to P::set_time, or refuses.
        void set_time(double t) override
        {
            if constexpr (TimeDependent<P>) {
                problem_->set_time(t);
            } else {
                refuse(Capability::time);
            }
        }
        /// Forwards the step to a P that takes it, and the time alone to the others.
        void set_time(double t, double step) override
        {
            if constexpr (TimeDependent<P>) {
                detail::set_time(*problem_, t, step);
            } else {
                refuse(Capability::time);
            }
        }
        /// Forwards to P::initial_state, or leaves u and v at zero.
        void initial_state(petsc::Unknowns u, petsc::Unknowns v) override
        {
            if constexpr (StateInitializing<P>) {
                problem_->initial_state(u, v);
            } else {
                FALL_N_PETSC_CHECK(VecSet(u, 0.0));
                FALL_N_PETSC_CHECK(VecSet(v, 0.0));
            }
        }
        /// Forwards to P::rigid_translation, or refuses.
        void rigid_translation(std::size_t axis, petsc::Unknowns g) const override
        {
            if constexpr (RigidMoving<P>) {
                std::as_const(*problem_).rigid_translation(axis, g);
            } else {
                throw Error{ErrorKind::usage,
                            "fall_n::solve::Problem::rigid_translation: the problem does not "
                            "give its rigid translations"};
            }
        }
        /// Forwards to P::rigid_motions, or returns none.
        [[nodiscard]] std::vector<petsc::OwnedUnknowns> rigid_motions() const override
        {
            if constexpr (RigidMotionListing<P>) {
                return std::as_const(*problem_).rigid_motions();
            } else {
                return {};
            }
        }
    };

    std::unique_ptr<Interface> impl_; ///< the holder of the problem; never null

public:
    /// Handle of a problem, which it borrows.
    ///
    /// \tparam P        problem type: it assembles its residual and its tangent stiffness and
    ///                  keeps its state in two slots; any type other than Problem itself
    /// \param problem   the problem; not owned, it must outlive the handle
    template <typename P>
        requires(!std::same_as<std::remove_cv_t<P>, Problem>) && TangentAssembling<P> &&
                HistoryCommitting<P>
    explicit Problem(P& problem) : impl_{std::make_unique<Holder<P>>(problem)}
    {
    }

    /// A handle of a temporary would dangle: it does not compile.
    template <typename P>
        requires(!std::is_lvalue_reference_v<P>)
    explicit Problem(P&& problem) = delete;

    /// Another handle of the problem of other.
    Problem(const Problem& other) : impl_{other.impl_->clone()} {}
    /// Makes this a handle of the problem of other.
    Problem& operator=(const Problem& other)
    {
        if (this != &other) {
            impl_ = other.impl_->clone();
        }
        return *this;
    }
    /// Takes the holder of other, which must not be used afterwards.
    Problem(Problem&&) noexcept = default;
    /// Takes the holder of other, which must not be used afterwards.
    Problem& operator=(Problem&&) noexcept = default;
    /// Releases the holder; the problem is not touched.
    ~Problem() = default;

    /// True when the problem offers the optional capability.
    ///
    /// The answer is of the type of the problem, except for the damping of a problem that
    /// reports whether one is set (has_damping), which is asked at each call.
    [[nodiscard]] bool offers(Capability capability) const { return impl_->offers(capability); }

    /// Sets the problem up, when it has a setup; otherwise nothing.
    void setup() { impl_->setup(); }
    /// The DM of the problem, or null when it has none.
    [[nodiscard]] DM dm() const { return impl_->dm(); }
    /// Communicator of the vectors and the matrices of the problem: the one that its comm()
    /// names, or that of its DM. Without either it is PETSC_COMM_SELF.
    [[nodiscard]] MPI_Comm comm() const { return impl_->comm(); }
    /// A zero vector of unknowns of the problem.
    [[nodiscard]] petsc::OwnedUnknowns make_vector() const { return impl_->make_vector(); }
    /// A matrix in the layout of the problem.
    [[nodiscard]] petsc::OwnedMat make_matrix() const { return impl_->make_matrix(); }

    /// Writes the finished residual of the problem at u into r.
    ///
    /// \param u  vector of unknowns; borrowed
    /// \param r  vector of unknowns, overwritten; borrowed
    void assemble_residual(petsc::Unknowns u, petsc::Unknowns r) { impl_->assemble_residual(u, r); }
    /// Writes the finished tangent stiffness of the problem at u into K.
    ///
    /// \param u  vector of unknowns; borrowed
    /// \param K  matrix of make_matrix(); not owned
    void assemble_K_T(petsc::Unknowns u, Mat K) { impl_->assemble_K_T(u, K); }
    /// Leaves u as the trial state of the problem, without evaluating it.
    void set_trial(petsc::Unknowns u) { impl_->set_trial(u); }
    /// Accepts u with the history of the problem.
    void commit(petsc::Unknowns u) { impl_->commit(u); }
    /// Discards the trial state of the problem.
    void revert() { impl_->revert(); }
    /// Writes the accepted unknowns of the problem into u.
    void unknowns(petsc::Unknowns u) const { impl_->unknowns(u); }

    /// Writes the finished linear stiffness into K.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer
    ///         Capability::stiffness
    void assemble_K(Mat K) { impl_->assemble_K(K); }
    /// Writes the finished mass matrix into M.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer Capability::mass
    void assemble_M(Mat M) { impl_->assemble_M(M); }
    /// Writes the lumped mass into m.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer
    ///         Capability::lumped_mass
    void lumped_mass(petsc::Unknowns m) { impl_->lumped_mass(m); }
    /// True when the problem has a damping to assemble: offers(Capability::damping).
    [[nodiscard]] bool has_damping() const { return impl_->offers(Capability::damping); }
    /// Writes the damping matrix into C from the mass M and the initial stiffness K_0 of the
    /// caller.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer Capability::damping
    void assemble_C(Mat M, Mat K_0, Mat C) { impl_->assemble_C(M, K_0, C); }
    /// Builds what the excitations of the problem need from the mass M of the caller; nothing
    /// for a problem without them.
    void prepare_excitation(Mat M) { impl_->prepare_excitation(M); }
    /// Writes the geometric stiffness at u into K.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer
    ///         Capability::geometric
    void assemble_K_sigma(petsc::Unknowns u, Mat K) { impl_->assemble_K_sigma(u, K); }

    /// A copy of the state of the problem.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer
    ///         Capability::checkpoint
    [[nodiscard]] Checkpoint checkpoint() const { return Checkpoint{impl_->checkpoint()}; }
    /// Puts a copy of the state back.
    ///
    /// \param kept  checkpoint made by a handle of a problem of the same type
    /// \throws fall_n::Error of kind usage when kept is empty or of another problem type, or
    ///         when the problem does not offer Capability::checkpoint
    void restore(const Checkpoint& kept)
    {
        if (!kept.kept_) {
            throw Error{ErrorKind::usage,
                        "fall_n::solve::Problem::restore: the checkpoint is empty"};
        }
        impl_->restore(*kept.kept_);
    }

    /// Sets the trial load factor of the default load case.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer Capability::load
    void set_load_factor(double lambda) { impl_->set_load_factor(lambda); }
    /// Sets the trial load factor of the load case `name`; the empty name is the default case.
    ///
    /// \throws fall_n::Error of kind usage when the problem has no load case of that name
    void set_load_factor(std::string_view name, double lambda)
    {
        impl_->set_load_factor(name, lambda);
    }
    /// Sets the trial load factor of every case of a combination to p times its coefficient.
    ///
    /// \throws fall_n::Error of kind usage when the problem has no load case of a name
    void set_load_factors(const bc::LoadCombination& combination, double p = 1.0)
    {
        for (const auto& [name, coefficient] : combination.factors) {
            impl_->set_load_factor(std::string_view{name}, p * coefficient);
        }
    }
    /// Names of the load cases of the problem; empty for a problem without load cases with a
    /// name.
    [[nodiscard]] std::vector<std::string_view> load_cases() const { return impl_->load_cases(); }
    /// Accepted load factor of the default load case [-].
    [[nodiscard]] double load_factor() const { return impl_->load_factor(); }
    /// Accepted load factor of the load case `name` [-]; the empty name is the default case.
    ///
    /// \throws fall_n::Error of kind usage when the problem has no load case of that name
    [[nodiscard]] double load_factor(std::string_view name) const
    {
        return impl_->load_factor(name);
    }
    /// Trial load factor of the default load case [-].
    [[nodiscard]] double trial_load_factor() const { return impl_->trial_load_factor(); }
    /// Writes the reference force of the default load case into f.
    void reference_force(petsc::Unknowns f) const { impl_->reference_force(f); }
    /// True when the load cases are the only action of the problem, so that its residual at
    /// zero unknowns is minus external_force(f). False for a problem that does not report it.
    [[nodiscard]] bool load_driven() const { return impl_->load_driven(); }
    /// Writes the external force of the load cases of the problem into f.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not write it; load_driven()
    ///         is then false
    void external_force(petsc::Unknowns f) { impl_->external_force(f); }

    /// Sets the trial time of the actions of the problem.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer Capability::time
    void set_time(double t) { impl_->set_time(t); }
    /// Sets the trial time of the actions of the problem, with the time step of the analysis.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not offer Capability::time
    void set_time(double t, double step) { impl_->set_time(t, step); }
    /// Writes the initial state of the actions of the problem into u and v; zero for a problem
    /// without initial conditions.
    void initial_state(petsc::Unknowns u, petsc::Unknowns v) { impl_->initial_state(u, v); }
    /// Writes the unit rigid translation of the problem along a global axis into g.
    ///
    /// \throws fall_n::Error of kind usage when the problem does not give it
    void rigid_translation(std::size_t axis, petsc::Unknowns g) const
    {
        impl_->rigid_translation(axis, g);
    }
    /// The rigid motions of the problem as vectors of unknowns; none for a problem that does not
    /// list them (RigidMotionListing).
    [[nodiscard]] std::vector<petsc::OwnedUnknowns> rigid_motions() const
    {
        return impl_->rigid_motions();
    }
};

} // namespace fall_n::solve
