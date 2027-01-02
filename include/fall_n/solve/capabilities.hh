// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// What a discrete problem can offer to an analysis, one concept per operation:
/// solve::ResidualAssembling, solve::TangentAssembling, solve::StiffnessAssembling,
/// solve::MassAssembling, solve::MassLumping, solve::DampingAssembling,
/// solve::GeometricAssembling, solve::HistoryCommitting, solve::StateCheckpointing,
/// solve::LoadScalable, solve::TimeDependent and solve::StateInitializing, with
/// solve::OperatorDamped and solve::MassExcited for a problem that takes the matrices of its
/// caller. An analysis constrains its problem with the conjunction of the capabilities it
/// uses and with nothing else. solve::Capability names the optional ones for a problem whose
/// type is erased (solve::Problem), which answers at run time.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <petsc.h>

#include <fall_n/Error.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::solve {

/// Problem that assembles its residual r(u) = f_int(u) − f_ext, at the level that its actions
/// have, and makes the vectors of its unknowns.
///
/// The discrete problem that an analysis solves is the map (u, α_n) ↦ (r, α_{n+1}, K_T) with
/// its commit, the triplet of residual, tangent and history. This concept is its first member.
///
/// - `make_vector()`, on a const problem, returns a vector in the layout of the unknowns, set
///   to zero;
/// - `assemble_residual(u, r)` writes the finished r(u) into r. It may write the trial state of
///   the problem and never its committed state. It may throw fall_n::DomainError for a u outside
///   the domain of a material, which an analysis treats as a failed attempt.
///
/// The names follow the operators of the library: `add_` adds into an object that the caller
/// zeroes and assembles, which is what an element or a term does, and `assemble_` delivers the
/// finished operator.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept ResidualAssembling =
    requires(P& problem, const P& fixed, petsc::detail::AsUnknowns u, petsc::detail::AsUnknowns r) {
        { fixed.make_vector() } -> std::convertible_to<petsc::OwnedUnknowns>;
        problem.assemble_residual(u, r);
    };

/// Problem that also assembles its tangent stiffness K_T(u) = ∂r/∂u as a matrix.
///
/// - `make_matrix()`, on a const problem, returns a matrix with the layout of K_T;
/// - `assemble_K_T(u, K)` writes the finished K_T(u) into K.
///
/// An analysis that needs no tangent, such as an explicit time integration, does not ask for
/// this capability.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept TangentAssembling =
    ResidualAssembling<P> &&
    requires(P& problem, const P& fixed, petsc::detail::AsUnknowns u, Mat K) {
        { fixed.make_matrix() } -> std::convertible_to<petsc::OwnedMat>;
        problem.assemble_K_T(u, K);
    };

/// Problem that assembles its linear stiffness K, the tangent of the virgin problem at u = 0.
///
/// - `make_matrix()`, on a const problem, returns a matrix with the layout of K;
/// - `assemble_K(K)` writes the finished K into K.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept StiffnessAssembling = requires(P& problem, const P& fixed, Mat K) {
    { fixed.make_matrix() } -> std::convertible_to<petsc::OwnedMat>;
    problem.assemble_K(K);
};

/// Problem that assembles its mass matrix M.
///
/// - `make_matrix()`, on a const problem, returns a matrix with the layout of M;
/// - `assemble_M(M)` writes the finished M into M.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept MassAssembling = requires(P& problem, const P& fixed, Mat M) {
    { fixed.make_matrix() } -> std::convertible_to<petsc::OwnedMat>;
    problem.assemble_M(M);
};

/// Problem that gives its mass lumped on the unknowns, as the diagonal of M in a vector.
///
/// - `make_vector()`, on a const problem, returns a vector in the layout of the unknowns;
/// - `lumped_mass(m)` writes the diagonal mass into m.
///
/// An explicit time integration divides by it and assembles no matrix.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept MassLumping = requires(P& problem, const P& fixed, petsc::detail::AsUnknowns m) {
    { fixed.make_vector() } -> std::convertible_to<petsc::OwnedUnknowns>;
    problem.lumped_mass(m);
};

/// Problem that assembles the matrix C of its physical damping.
///
/// - `assemble_C(C)` writes the finished C into C, a matrix of make_matrix().
///
/// The numerical damping of a time integrator is not a capability of the problem.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept DampingAssembling = requires(P& problem, Mat C) { problem.assemble_C(C); };

/// Problem whose physical damping is built from its mass and its initial stiffness.
///
/// - `assemble_C(M, K_0, C)` writes the finished C into C, from the mass matrix M and the
///   initial stiffness K_0 that the caller assembled.
///
/// An analysis that has M and K_0 lends them, so the problem assembles neither again. A
/// problem may offer this form, the one of DampingAssembling, or both.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept OperatorDamped =
    requires(P& problem, Mat M, Mat K_0, Mat C) { problem.assemble_C(M, K_0, C); };

/// Writes the damping matrix of a problem into C, with the mass and the initial stiffness
/// that the caller has: the form that takes them when the problem offers it.
///
/// \param problem  the problem
/// \param M        assembled mass matrix; borrowed
/// \param K_0      assembled initial stiffness; borrowed
/// \param C        matrix of the problem; not owned
template <OperatorDamped P>
void assemble_damping(P& problem, Mat M, Mat K_0, Mat C)
{
    problem.assemble_C(M, K_0, C);
}

/// Writes the damping matrix of a problem into C: the form of a problem that builds it by
/// itself, which does not read M and K_0.
///
/// \param problem  the problem
/// \param C        matrix of the problem; not owned
template <DampingAssembling P>
    requires(!OperatorDamped<P>)
void assemble_damping(P& problem, Mat /*M*/, Mat /*K_0*/, Mat C)
{
    problem.assemble_C(C);
}

/// Problem with actions that need its mass matrix, such as a uniform base excitation.
///
/// - `prepare_excitation(M)` builds what those actions need from the mass matrix M that the
///   caller assembled.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept MassExcited = requires(P& problem, Mat M) { problem.prepare_excitation(M); };

/// Lends the mass matrix of the caller to a problem whose actions need it.
///
/// \param problem  the problem
/// \param M        assembled mass matrix; borrowed for the call
template <MassExcited P>
void prepare_excitation(P& problem, Mat M)
{
    problem.prepare_excitation(M);
}

/// A problem without actions that need the mass: nothing to prepare.
template <typename P>
    requires(!MassExcited<P>)
void prepare_excitation(P& /*problem*/, Mat /*M*/)
{
}

/// Problem that assembles its geometric stiffness K_σ at a state u.
///
/// - `assemble_K_sigma(u, K)` writes the finished K_σ(u) into K, a matrix of make_matrix().
///
/// A linearized buckling analysis asks for it. A problem whose elements have no nonlinear
/// kinematics does not offer it.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept GeometricAssembling =
    requires(P& problem, petsc::detail::AsUnknowns u, Mat K) { problem.assemble_K_sigma(u, K); };

/// Problem with a state in two slots, the accepted one and the trial one: it takes a trial
/// state, accepts it, discards it and reports the accepted one.
///
/// - `set_trial(u)` leaves u as the trial state, without evaluating anything. An analysis
///   calls it for a solution that it does not commit and for a failed iterate;
/// - `commit(u)` accepts u as the converged state, whatever state was evaluated last, and
///   commits the history of the problem;
/// - `revert()` discards the trial state and returns to the last committed one. It does not
///   undo a commit;
/// - `unknowns(u)`, on a const problem, writes the accepted unknowns into u.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept HistoryCommitting = requires(P& problem, const P& fixed, petsc::detail::AsUnknowns u) {
    problem.set_trial(u);
    problem.commit(u);
    problem.revert();
    fixed.unknowns(u);
};

/// Problem whose state can be copied and put back, across any number of commits.
///
/// - a nested type `checkpoint_type`, the copy of the state, which needs no default constructor;
/// - `checkpoint()`, on a const problem, returns a `checkpoint_type`;
/// - `restore(kept)` takes a `const checkpoint_type&` and puts that state back.
///
/// \tparam P  problem type; cv-qualifiers and references are removed before the nested type is
///            looked up
template <typename P>
concept StateCheckpointing =
    HistoryCommitting<P> && requires(P& problem,
                                     const P& fixed,
                                     const typename std::remove_cvref_t<P>::checkpoint_type& kept) {
        typename std::remove_cvref_t<P>::checkpoint_type;
        { fixed.checkpoint() } -> std::same_as<typename std::remove_cvref_t<P>::checkpoint_type>;
        problem.restore(kept);
    };

/// Problem whose reference actions scale with a load factor λ, which is part of its state.
///
/// - `set_load_factor(lambda)` sets the trial factor;
/// - `load_factor()`, on a const problem, returns the accepted factor, convertible to double;
/// - `trial_load_factor()`, on a const problem, returns the trial one;
/// - `reference_force(f)`, on a const problem, writes the reference force f_ref into f, a vector
///   of make_vector(), so that f_ext = λ f_ref.
///
/// The analyses of a static path act through it: load control sets λ, and solve::ArcLength
/// solves for it together with u.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept LoadScalable =
    requires(P& problem, const P& fixed, double lambda, petsc::detail::AsUnknowns f) {
        problem.set_load_factor(lambda);
        { fixed.load_factor() } -> std::convertible_to<double>;
        { fixed.trial_load_factor() } -> std::convertible_to<double>;
        fixed.reference_force(f);
    };

/// Problem whose actions depend on the time: loads with a history, prescribed motions, a base
/// excitation.
///
/// - `set_time(t)` sets the time at which the actions are evaluated from then on.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept TimeDependent = requires(P& problem, double t) { problem.set_time(t); };

/// Problem whose actions fix the state at the start of a dynamic analysis.
///
/// - `initial_state(u, v)` writes the initial unknowns and their rates into u and v, both
///   overwritten, with zero where the problem fixes nothing.
///
/// DynamicAnalysis calls it in its setup for the vectors that the program did not set.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept StateInitializing =
    requires(P& problem, petsc::detail::AsUnknowns u, petsc::detail::AsUnknowns v) {
        problem.initial_state(u, v);
    };

/// Problem that knows its rigid translations, for the participation factors of its modes.
///
/// - `rigid_translation(axis, g)`, on a const problem, writes the unit translation along a
///   global axis into g: 1 at the unknowns that are displacements along the axis, 0 at the
///   others.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept RigidMoving = requires(const P& fixed, std::size_t axis, petsc::detail::AsUnknowns g) {
    fixed.rigid_translation(axis, g);
};

/// Problem that lists its rigid motions, for the algebraic multigrid of its linear solver.
///
/// - `rigid_motions()`, on a const problem, returns the motions that deform nothing as vectors of
///   unknowns: the rigid translations and rotations of a structure, or the constant of a
///   diffusion problem. It may return none. The block size of the first vector is the number of
///   unknowns of a node when every node with unknowns has the same number, and 1 otherwise.
///
/// An analysis whose preconditioner is PCGAMG attaches them to its matrix. Without them the
/// multigrid of an elastic solid takes many iterations, and on several ranks it may not converge.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept RigidMotionListing = requires(const P& fixed) {
    { fixed.rigid_motions() } -> std::same_as<std::vector<petsc::OwnedUnknowns>>;
};

/// The optional capabilities of a discrete problem, one per concept that an analysis
/// constrains its problem with.
///
/// A problem of a concrete type shows them in its type, and an analysis rejects at compile
/// time one that lacks a capability it uses. A problem whose type is erased, solve::Problem,
/// answers at run time through offers(capability).
enum class Capability {
    stiffness,   ///< StiffnessAssembling: assemble_K
    mass,        ///< MassAssembling: assemble_M
    lumped_mass, ///< MassLumping: lumped_mass
    damping,     ///< OperatorDamped or DampingAssembling: assemble_C, with a damping set
    geometric,   ///< GeometricAssembling: assemble_K_sigma
    checkpoint,  ///< StateCheckpointing: checkpoint and restore
    load,        ///< LoadScalable: set_load_factor and its readers
    time         ///< TimeDependent: set_time
};

/// Labels of the capabilities, one per enumerator, equal to the enumerator names.
[[nodiscard]] constexpr std::array<util::Label<Capability>, 8> labels(Capability) noexcept
{
    using enum Capability;
    return {{{stiffness, "stiffness"},
             {mass, "mass"},
             {lumped_mass, "lumped_mass"},
             {damping, "damping"},
             {geometric, "geometric"},
             {checkpoint, "checkpoint"},
             {load, "load"},
             {time, "time"}}};
}
static_assert(util::is_complete(labels(Capability{})));

/// Label of a capability, as labels(Capability) lists it.
[[nodiscard]] constexpr std::string_view to_string(Capability capability) noexcept
{
    return util::to_string(capability);
}

namespace detail {

/// Problem with a setup of its own, which an analysis runs before it uses the problem.
template <typename P>
concept Preparable = requires(P& problem) { problem.setup(); };

/// Sets the problem up.
template <Preparable P>
void prepare(P& problem)
{
    problem.setup();
}

/// A problem without a setup is ready as it is.
template <typename P>
    requires(!Preparable<P>)
void prepare(P& /*problem*/)
{
}

/// Problem that takes the time step of the analysis with the time, to derive the rates of an
/// imposed motion.
template <typename P>
concept StepTimed = requires(P& problem, double t, double step) { problem.set_time(t, step); };

/// Sets the time of the problem, with the time step of the analysis.
template <StepTimed P>
void set_time(P& problem, double t, double step)
{
    problem.set_time(t, step);
}

/// A problem that has no use for the step takes the time alone.
template <typename P>
    requires(!StepTimed<P>)
void set_time(P& problem, double t, double /*step*/)
{
    problem.set_time(t);
}

/// Problem that lives on a DM, which it lends to the PETSc solver of an analysis.
template <typename P>
concept DMHosted = requires(const P& fixed) {
    { fixed.dm() } -> std::convertible_to<DM>;
};

/// The DM of the problem. It is null for a handle of a problem without one.
template <DMHosted P>
[[nodiscard]] DM dm_of(const P& problem)
{
    return problem.dm();
}

/// A problem without a DM: null, and the solver works with the vectors and the matrices
/// that the analysis gives it.
template <typename P>
    requires(!DMHosted<P>)
[[nodiscard]] DM dm_of(const P& /*problem*/)
{
    return nullptr;
}

/// Checkpoint type of a problem; std::monostate for one without checkpoints.
template <typename P>
struct CheckpointOf {
    using type = std::monostate; ///< nothing to keep
};
template <StateCheckpointing P>
struct CheckpointOf<P> {
    using type = typename P::checkpoint_type; ///< that of the problem
};

/// Problem that names the communicator of its vectors and matrices.
template <typename P>
concept CommHosted = requires(const P& fixed) {
    { fixed.comm() } -> std::convertible_to<MPI_Comm>;
};

/// Communicator of the solver of a problem: the one that the problem names, or that of its DM.
/// Without either it is PETSC_COMM_SELF, so a problem on several ranks names it.
template <typename P>
[[nodiscard]] MPI_Comm comm_of(const P& problem)
{
    if constexpr (CommHosted<P>) {
        return problem.comm();
    } else {
        const DM dm = dm_of(problem);
        return dm != nullptr ? PetscObjectComm(reinterpret_cast<PetscObject>(dm)) : PETSC_COMM_SELF;
    }
}

/// Problem that assembles a damping matrix, in either form.
template <typename P>
concept Damped = OperatorDamped<P> || DampingAssembling<P>;

/// Problem that tells at run time whether a damping is set.
template <typename P>
concept DampingReporting = requires(const P& fixed) {
    { fixed.has_damping() } -> std::convertible_to<bool>;
};

/// True when the problem has a damping to assemble: the answer of a problem that reports it.
template <typename P>
    requires Damped<P> && DampingReporting<P>
[[nodiscard]] bool damped(const P& problem)
{
    return problem.has_damping();
}

/// A problem that assembles a damping and does not report: it always has one.
template <typename P>
    requires Damped<P> && (!DampingReporting<P>)
[[nodiscard]] bool damped(const P& /*problem*/)
{
    return true;
}

/// A problem that assembles no damping has none.
template <typename P>
    requires(!Damped<P>)
[[nodiscard]] bool damped(const P& /*problem*/)
{
    return false;
}

/// Problem that tells at run time which optional capabilities it offers: solve::Problem.
template <typename P>
concept CapabilityReporting = requires(const P& fixed, Capability capability) {
    { fixed.offers(capability) } -> std::convertible_to<bool>;
};

/// Checks that a problem of erased type offers the capabilities that an analysis needs.
///
/// \param problem   the problem
/// \param analysis  name of the analysis, for the message
/// \param needed    capabilities that the analysis uses
/// \throws fall_n::Error of kind usage, naming the first capability that the problem does
///         not offer
template <CapabilityReporting P>
void require_capabilities(const P& problem,
                          std::string_view analysis,
                          std::initializer_list<Capability> needed)
{
    for (const Capability capability : needed) {
        if (!problem.offers(capability)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::{}: the problem does not offer the capability '{}'",
                                    analysis, to_string(capability))};
        }
    }
}

/// A problem of a concrete type was checked at compile time by the concepts of the analysis.
template <typename P>
    requires(!CapabilityReporting<P>)
void require_capabilities(const P& /*problem*/,
                          std::string_view /*analysis*/,
                          std::initializer_list<Capability> /*needed*/)
{
}

/// Problem that tells whether its load cases are its only action and writes their force, so
/// that its residual at zero unknowns need not be evaluated: load_driven() and
/// external_force(f).
template <typename P>
concept LoadReporting = requires(P& problem, const P& fixed, petsc::detail::AsUnknowns f) {
    { fixed.load_driven() } -> std::convertible_to<bool>;
    problem.external_force(f);
};

/// Problem with load cases that have a name: it lists them, takes the trial load factor of each
/// and gives the accepted one.
template <typename M>
concept CaseLoaded = requires(M& model, const M& fixed, std::string_view name, double lambda) {
    fixed.load_cases();
    model.set_load_factor(name, lambda);
    { fixed.load_factor(name) } -> std::convertible_to<double>;
};

/// Sets the trial load factor of every load case of a model to p: the default case and each
/// case with a name.
template <CaseLoaded M>
void load_every_case(M& model, double p)
{
    model.set_load_factor(p);
    for (const std::string_view name : model.load_cases()) {
        model.set_load_factor(name, p);
    }
}

/// A problem with one load factor: that factor is set to p.
template <typename M>
    requires(!CaseLoaded<M>)
void load_every_case(M& model, double p)
{
    model.set_load_factor(p);
}

/// Sets the trial load factor of every case of a combination to p times its coefficient.
///
/// \throws fall_n::Error of kind usage when the combination names a case that the model does
///         not have
template <CaseLoaded M>
void load_combination(M& model, const bc::LoadCombination& combination, double p)
{
    for (const auto& [name, coefficient] : combination.factors) {
        model.set_load_factor(std::string_view{name}, p * coefficient);
    }
}

/// A problem with one load factor has the default case alone, which the empty name gives.
///
/// \throws fall_n::Error of kind usage when the combination names a case
template <typename M>
    requires(!CaseLoaded<M>)
void load_combination(M& model, const bc::LoadCombination& combination, double p)
{
    for (const auto& [name, coefficient] : combination.factors) {
        if (!name.empty()) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::solve: the problem has no load case named '{}'", name)};
        }
        model.set_load_factor(p * coefficient);
    }
}

/// Level p at which the accepted state of a problem holds the loads of a combination: the one
/// for which load_combination(problem, combination, p) gives its accepted load factors.
///
/// \param model        the problem
/// \param combination  cases and coefficients; empty for every case, each with coefficient 1
/// \return the level [-]; 0 when no case has a coefficient other than 0
/// \throws fall_n::Error of kind usage when the accepted factors are not in the proportion of
///         the combination, or when it names a case that the problem does not have
template <typename M>
[[nodiscard]] double accepted_level(const M& model, const bc::LoadCombination& combination)
{
    std::optional<double> level;
    const auto read = [&level](std::string_view name, double factor, double coefficient) {
        if (factor == 0.0 && coefficient == 0.0) {
            return;
        }
        // A coefficient of 0 with a load that is not at 0 gives an infinite level.
        const double here = factor / coefficient;
        const double tol = 1.0e-12 * std::max(1.0, std::abs(level.value_or(here)));
        if (!std::isfinite(here) || std::abs(here - level.value_or(here)) > tol) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::solve: the load case '{}' is held at {:.6g}, which "
                                    "is not in the proportion of the loads that grow together; "
                                    "name the cases that grow in a combination",
                                    name, factor)};
        }
        level = level.value_or(here);
    };

    if constexpr (CaseLoaded<M>) {
        if (combination.empty()) {
            read("", model.load_factor(), 1.0);
            for (const std::string_view name : model.load_cases()) {
                read(name, model.load_factor(name), 1.0);
            }
        } else {
            for (const auto& [name, coefficient] : combination.factors) {
                read(name, model.load_factor(std::string_view{name}), coefficient);
            }
        }
    } else {
        double coefficient = 1.0;
        for (const auto& [name, value] : combination.factors) {
            if (!name.empty()) {
                throw Error{
                    ErrorKind::usage,
                    std::format("fall_n::solve: the problem has no load case named '{}'", name)};
            }
            coefficient = value;
        }
        read("", model.load_factor(), coefficient);
    }
    return level.value_or(0.0);
}

/// Writes into f the force that the loads of a combination gain per unit of their level,
/// Σ γ_c f_c.
///
/// The trial state of the problem is discarded.
///
/// \param model        the problem
/// \param combination  cases and coefficients; empty for every case, each with coefficient 1
/// \param f            vector of unknowns [F], overwritten; borrowed
/// \throws fall_n::Error of kind usage when the combination names a case that the problem does
///         not have
template <typename M>
void reference_force(M& model, const bc::LoadCombination& combination, petsc::Unknowns f)
{
    if constexpr (CaseLoaded<M> && LoadReporting<M>) {
        if (!std::as_const(model).load_cases().empty()) {
            // The force of the named cases at level 1, with every other case at 0.
            load_every_case(model, combination.empty() ? 1.0 : 0.0);
            load_combination(model, combination, 1.0);
            model.external_force(f);
            model.revert();
            return;
        }
    }
    // The default case alone, which the empty name gives.
    std::as_const(model).reference_force(f);
    if (!combination.empty()) {
        FALL_N_PETSC_CHECK(VecScale(f, combination.factors.back().second));
    }
    model.revert();
}

} // namespace detail

} // namespace fall_n::solve
