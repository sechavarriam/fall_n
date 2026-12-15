#ifndef FALL_N_CONSTITUTIVE_STATE_HH
#define FALL_N_CONSTITUTIVE_STATE_HH

/// \file
/// ConstitutiveState, the strain container of mat::Instance. It wraps a MaterialState, exposes
/// the same members and gives access to that adapter. The aliases below fix its storage policy
/// to the last value, a history, a ring or a trial next to a committed value.

#include <cstddef>
#include <utility>

#include "MaterialState.hh"
#include <fall_n/mat/StateStorage.hh>

/// Strain container of one material point, the storage_type of mat::Instance.
///
/// Forwards every member of MaterialState, the optional ones included, so its interface is the
/// interface of the chosen policy. It keeps strains only. The internal variables of a law live
/// in the law or, for a driven law, in the instance.
///
/// \tparam StateStoragePolicy  storage template modeling fall_n::mat::StrainStorage
/// \tparam StateVariableTypes  one or more stored types, as in MaterialState
template <template <typename> class StateStoragePolicy, typename... StateVariableTypes>
requires (sizeof...(StateVariableTypes) >= 1)
class ConstitutiveState {
    /// The adapter, MaterialState<StateStoragePolicy, StateVariableTypes...>.
    using StorageAdapterT = MaterialState<StateStoragePolicy, StateVariableTypes...>;

public:
    /// Stored value type, the StateVariableT of the adapter.
    using StateVariableT = typename StorageAdapterT::StateVariableT;

private:
    /// The adapter that holds the values.
    StorageAdapterT storage_{};

public:
    /// Value the policy reports as current.
    [[nodiscard]] constexpr const StateVariableT& current() const noexcept {
        return storage_.current();
    }

    /// Address of current(). The policy decides whether it can be null.
    [[nodiscard]] constexpr const StateVariableT* current_value_p() const noexcept {
        return storage_.current_value_p();
    }

    /// Stores a copy of s through the policy.
    constexpr void push(const StateVariableT& s) {
        storage_.push(s);
    }

    /// Stores s by move through the policy.
    constexpr void push(StateVariableT&& s) {
        storage_.push(std::move(s));
    }

    /// True when the policy holds no value. Present for history policies.
    [[nodiscard]] constexpr bool empty() const noexcept
        requires requires { storage_.empty(); }
    {
        return storage_.empty();
    }

    /// Number of kept values. Present for history policies.
    [[nodiscard]] constexpr std::size_t size() const noexcept
        requires requires { storage_.size(); }
    {
        return storage_.size();
    }

    /// Kept value i, with 0 the oldest. Present for history policies.
    [[nodiscard]] constexpr const StateVariableT& operator[](std::size_t i) const noexcept
        requires requires { storage_[i]; }
    {
        return storage_[i];
    }

    /// Makes the pending trial the committed value. Present for trial policies.
    constexpr void commit()
        requires requires { storage_.commit(); }
    {
        storage_.commit();
    }

    /// Drops the pending trial. Present for trial policies.
    constexpr void revert()
        requires requires { storage_.revert(); }
    {
        storage_.revert();
    }

    /// True while a trial is pending. Present for trial policies.
    [[nodiscard]] constexpr bool has_trial() const noexcept
        requires requires { storage_.has_trial(); }
    {
        return storage_.has_trial();
    }

    /// Last committed value. Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT& committed() const noexcept
        requires requires { storage_.committed(); }
    {
        return storage_.committed();
    }

    /// Address of committed(). Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT* committed_value_p() const noexcept
        requires requires { storage_.committed_value_p(); }
    {
        return storage_.committed_value_p();
    }

    /// Pending trial, or the committed value when none is pending. Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT& trial() const noexcept
        requires requires { storage_.trial(); }
    {
        return storage_.trial();
    }

    /// Address of the pending trial, null when none is pending. Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT* trial_value_p() const noexcept
        requires requires { storage_.trial_value_p(); }
    {
        return storage_.trial_value_p();
    }

    /// The wrapped adapter.
    [[nodiscard]] constexpr const StorageAdapterT& storage_adapter() const noexcept {
        return storage_;
    }

    /// The wrapped adapter, mutable.
    [[nodiscard]] constexpr StorageAdapterT& storage_adapter() noexcept {
        return storage_;
    }

    /// Default-constructed adapter.
    constexpr ConstitutiveState() = default;
    /// Destroys the adapter.
    constexpr ~ConstitutiveState() = default;

    /// Copies the adapter.
    constexpr ConstitutiveState(const ConstitutiveState&) = default;
    /// Moves the adapter.
    constexpr ConstitutiveState(ConstitutiveState&&) noexcept = default;
    /// Copies the adapter.
    constexpr ConstitutiveState& operator=(const ConstitutiveState&) = default;
    /// Moves the adapter.
    constexpr ConstitutiveState& operator=(ConstitutiveState&&) noexcept = default;

    /// Adapter built from s.
    explicit constexpr ConstitutiveState(const StateVariableT& s)
        : storage_{s}
    {}

    /// Adapter built from s, moved in.
    explicit constexpr ConstitutiveState(StateVariableT&& s)
        : storage_{std::move(s)}
    {}
};

/// ConstitutiveState that keeps the last value (fall_n::mat::LastStrain).
template <typename S>
using CommittedConstitutiveState = ConstitutiveState<fall_n::mat::LastStrain, S>;

/// ConstitutiveState that keeps every value (fall_n::mat::HistoryState).
template <typename S>
using HistoryConstitutiveState = ConstitutiveState<fall_n::mat::HistoryState, S>;

/// ConstitutiveState that keeps the last Capacity values (fall_n::mat::StrainRing).
template <typename S, std::size_t Capacity>
using CircularHistoryConstitutiveState =
    ConstitutiveState<fall_n::mat::StrainRing<Capacity>::template store_type, S>;

/// ConstitutiveState with a trial value next to the committed one (fall_n::mat::TrialStrain).
template <typename S>
using TrialCommittedConstitutiveState = ConstitutiveState<fall_n::mat::TrialStrain, S>;

#endif // FALL_N_CONSTITUTIVE_STATE_HH
