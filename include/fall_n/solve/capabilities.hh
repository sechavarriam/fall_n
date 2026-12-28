// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// What a discrete problem can offer to an analysis, one concept per operation:
/// solve::ResidualAssembling, solve::TangentAssembling, solve::StiffnessAssembling,
/// solve::MassAssembling, solve::MassLumping, solve::DampingAssembling,
/// solve::GeometricAssembling, solve::HistoryCommitting, solve::StateCheckpointing,
/// solve::LoadScalable and solve::TimeDependent, with solve::OperatorDamped and
/// solve::MassExcited for a problem that takes the matrices of its caller. An analysis constrains its problem with the
/// conjunction of the capabilities it uses and with nothing else.

#include <concepts>
#include <type_traits>

#include <petsc.h>

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>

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

/// Problem with a history: it accepts a converged state and discards a trial one.
///
/// - `commit(u)` accepts u as the converged state, whatever state was evaluated last, and
///   commits the history of the problem;
/// - `revert()` discards the trial state and returns to the last committed one. It does not
///   undo a commit.
///
/// \tparam P  problem type, used through a reference
template <typename P>
concept HistoryCommitting = requires(P& problem, petsc::detail::AsUnknowns u) {
    problem.commit(u);
    problem.revert();
};

/// Problem whose state can be copied and put back, across any number of commits.
///
/// - a nested type `checkpoint_type`, the copy of the state;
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
/// The controls of a static path act through it: load control sets λ, and an arc-length
/// control solves for it together with u.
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

} // namespace fall_n::solve
