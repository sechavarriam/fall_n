// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::ResidualTerm, the concept of an object that contributes to the residual and to the
/// tangent of a discrete model, and elem::Term, the type-erased handle of one. A finite
/// element is a residual term bound to a mesh cell (fall_n::FiniteElement). A tie between two
/// bodies, a weak boundary condition or a term on the face between two cells is a residual
/// term without a cell of its own.

#include <fall_n/DofMap.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/petsc/vec.hh>

#include <concepts>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <petsc.h>

namespace fall_n::elem {

/// An object that contributes to the residual and to the tangent of a discrete model.
///
/// The discrete problem that a model states is the sum of its terms: the internal force
/// f_int(u) = Σ_τ f_τ(u) and its derivative, the tangent stiffness K_T(u) = Σ_τ ∂f_τ/∂u, with
/// the history that each term keeps. A term gives its share through five operations:
///
/// - `add_K(K)` adds its linear stiffness, the tangent of the virgin term at u = 0, into K;
/// - `add_internal_force(u, f)` adds its internal force at u into f. It may write the trial
///   state of the term and never its committed state;
/// - `add_K_T(u, K)` adds its tangent stiffness at u into K;
/// - `commit(u)` accepts u as the converged state and commits the history of the term;
/// - `revert()` discards the trial state and returns to the last committed one.
///
/// The vectors are local vectors of the DM of the model, with the prescribed values included
/// in u. A term adds with ADD_VALUES and assembles nothing: the caller assembles f and K
/// [PETScUsersManual2026]. A term decides by itself which degrees of freedom it touches, so its
/// list of unknowns need not be the nodes of a cell.
///
/// fall_n::FiniteElement refines this concept with the topology of a cell and the declaration
/// of the degrees of freedom of its nodes. fall_n::Model models it too: a model is the sum of
/// its elements and of the terms registered with Model::add_term.
///
/// \tparam T  term type; in the requirements t is a mutable term
template <typename T>
concept ResidualTerm =
    requires(T t, Mat K, petsc::detail::AsDofField u, petsc::detail::AsDofField f) {
        t.add_K(K);
        t.add_internal_force(u, f);
        t.add_K_T(u, K);
        t.commit(u);
        t.revert();
    };

/// A term that reads the indices of its unknowns from the map of the model.
///
/// The operation is optional for a term. Model calls it once the unknowns are numbered: in
/// Model::setup(), or in Model::add_term() for a term registered later. A term without it finds
/// its indices by its own means.
///
/// \tparam T  term type; in the requirement t is a mutable term and map the DofMap of the model
template <typename T>
concept DofIndexing = requires(T t, const DofMap& map) { t.index_dofs(map); };

/// A term that lists the degrees of freedom that it couples.
///
/// The stiffness of the term is a sum of couplings, each one a dense block:
///
/// - `num_couplings()` is their number;
/// - `dofs(i)` lists the local indices of the DM that coupling i relates to each other.
///
/// Both are asked after `index_dofs(map)`. The operation is optional. Model::make_matrix gives
/// the matrices of the model room for the listed blocks. A term without lists works too, and
/// each of its entries outside the blocks of the elements costs an allocation when it is
/// inserted.
///
/// \tparam T  term type
template <typename T>
concept DofCoupling = requires(const T& t, std::size_t i) {
    { t.num_couplings() } -> std::convertible_to<std::size_t>;
    { t.dofs(i) } -> std::convertible_to<std::vector<PetscInt>>;
};

/// Type-erased handle of a residual term, a value that owns the term it holds.
///
/// Model keeps the terms registered with Model::add_term in handles of this type, so that
/// terms of unrelated classes share one container. Each operation forwards to the held term
/// through one virtual call. The handle is a regular value: a copy holds a copy of the term,
/// with its own history, which is how a checkpoint of a model keeps the terms.
///
/// The constructor is explicit: a function that takes an elem::Term is never called with a
/// term of another type by an implicit conversion.
class Term {
    /// Virtual interface of the held term: the five operations of ResidualTerm, the optional ones
    /// of DofIndexing and DofCoupling and the copy.
    class Interface {
    public:
        /// Virtual, so that the handle deletes the term through the interface.
        virtual ~Interface() = default;
        /// A copy of the held term, with its state.
        [[nodiscard]] virtual std::unique_ptr<Interface> clone() const = 0;
        /// Reads the indices of the unknowns of the term, when it is DofIndexing.
        virtual void index_dofs(const DofMap& map) = 0;
        /// Number of couplings that the term lists, when it is DofCoupling.
        [[nodiscard]] virtual std::size_t num_couplings() const = 0;
        /// The degrees of freedom of coupling i, when the term is DofCoupling.
        [[nodiscard]] virtual std::vector<PetscInt> dofs(std::size_t i) const = 0;
        /// Adds the linear stiffness of the term into K (ResidualTerm).
        virtual void save_state(SavedState& out) const = 0;
        virtual void load_state(StateReader& in) = 0;
        virtual void add_K(Mat K) = 0;
        /// Adds the internal force of the term at u into f (ResidualTerm).
        virtual void add_internal_force(petsc::DofField u, petsc::DofField f) = 0;
        /// Adds the tangent stiffness of the term at u into K (ResidualTerm).
        virtual void add_K_T(petsc::DofField u, Mat K) = 0;
        /// Commits the history of the term at the converged u (ResidualTerm).
        virtual void commit(petsc::DofField u) = 0;
        /// Returns the term to its last committed state (ResidualTerm).
        virtual void revert() = 0;
    };

    /// Implementation of Interface for one term type T: holds the term by value and forwards
    /// every call to it.
    ///
    /// \tparam T  term type, a ResidualTerm that is copy-constructible
    template <ResidualTerm T>
    class Holder final : public Interface {
        T term_; ///< the held term

    public:
        /// Takes the term by value.
        explicit Holder(T term) : term_{std::move(term)} {}

        /// A holder of a copy of the term.
        [[nodiscard]] std::unique_ptr<Interface> clone() const override
        {
            return std::make_unique<Holder>(term_);
        }
        /// Forwards to T::index_dofs when T is DofIndexing, and does nothing otherwise.
        void index_dofs([[maybe_unused]] const DofMap& map) override
        {
            if constexpr (DofIndexing<T>) {
                term_.index_dofs(map);
            }
        }
        /// Forwards to T::num_couplings when T is DofCoupling; 0 otherwise.
        [[nodiscard]] std::size_t num_couplings() const override
        {
            if constexpr (DofCoupling<T>) {
                return term_.num_couplings();
            } else {
                return 0;
            }
        }
        /// Forwards to T::dofs when T is DofCoupling; empty otherwise.
        [[nodiscard]] std::vector<PetscInt> dofs([[maybe_unused]] std::size_t i) const override
        {
            if constexpr (DofCoupling<T>) {
                return term_.dofs(i);
            } else {
                return {};
            }
        }
        /// Forwards to T::add_K.
        void save_state(SavedState& out) const override { out.save(term_); }
        void load_state(StateReader& in) override { in.load(term_); }
        void add_K(Mat K) override { term_.add_K(K); }
        /// Forwards to T::add_internal_force.
        void add_internal_force(petsc::DofField u, petsc::DofField f) override
        {
            term_.add_internal_force(u, f);
        }
        /// Forwards to T::add_K_T.
        void add_K_T(petsc::DofField u, Mat K) override { term_.add_K_T(u, K); }
        /// Forwards to T::commit.
        void commit(petsc::DofField u) override { term_.commit(u); }
        /// Forwards to T::revert.
        void revert() override { term_.revert(); }
    };

    std::unique_ptr<Interface> impl_; ///< the held term; never null

public:
    /// Handle of a copy of a term.
    ///
    /// \tparam T    term type, a copy-constructible ResidualTerm other than Term itself
    /// \param term  the term; the handle keeps it by value
    template <ResidualTerm T>
        requires(!std::same_as<std::remove_cvref_t<T>, Term>) && std::copy_constructible<T>
    explicit Term(T term) : impl_{std::make_unique<Holder<T>>(std::move(term))}
    {
    }

    /// A handle of a copy of the term that other holds.
    Term(const Term& other) : impl_{other.impl_->clone()} {}
    /// Replaces the held term with a copy of the one that other holds.
    Term& operator=(const Term& other)
    {
        if (this != &other) {
            impl_ = other.impl_->clone();
        }
        return *this;
    }
    /// Takes the term of other, which must not be used afterwards.
    Term(Term&&) noexcept = default;
    /// Takes the term of other, which must not be used afterwards.
    Term& operator=(Term&&) noexcept = default;
    /// Destroys the held term.
    ~Term() = default;

    /// Reads the indices of the unknowns of the term from the map of the model. It has no effect
    /// on a term that is not DofIndexing.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    void index_dofs(const DofMap& map) { impl_->index_dofs(map); }

    /// Number of couplings that the term lists; 0 for a term that is not DofCoupling.
    [[nodiscard]] std::size_t num_couplings() const { return impl_->num_couplings(); }

    /// Local indices of the DM that one coupling of the term relates to each other.
    ///
    /// \param i  coupling, i < num_couplings() (not checked)
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t i) const { return impl_->dofs(i); }

    /// Appends the accepted state of the term to a saved state; see SavedState.
    void save_state(SavedState& out) const { impl_->save_state(out); }

    /// Gives the term its accepted state from a saved state, and discards its trial.
    ///
    /// \throws fall_n::Error of kind usage when the state is of a term of another type
    void load_state(StateReader& in) { impl_->load_state(in); }

    /// Adds the linear stiffness of the term into K.
    ///
    /// \param K  matrix of the DM of the model; not assembled here
    void add_K(Mat K) { impl_->add_K(K); }

    /// Adds the internal force of the term at u into f.
    ///
    /// \param u  local displacement vector of the DM, prescribed values included
    /// \param f  local force vector of the DM; the term adds into it
    void add_internal_force(petsc::DofField u, petsc::DofField f)
    {
        impl_->add_internal_force(u, f);
    }

    /// Adds the tangent stiffness of the term at u into K.
    ///
    /// \param u  local displacement vector of the DM, prescribed values included
    /// \param K  matrix of the DM of the model; not assembled here
    void add_K_T(petsc::DofField u, Mat K) { impl_->add_K_T(u, K); }

    /// Commits the history of the term at the converged u.
    ///
    /// \param u  local displacement vector of the DM, prescribed values included
    void commit(petsc::DofField u) { impl_->commit(u); }

    /// Returns the term to its last committed state.
    void revert() { impl_->revert(); }
};

} // namespace fall_n::elem
