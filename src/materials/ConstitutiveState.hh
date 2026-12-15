#ifndef FALL_N_CONSTITUTIVE_STATE_HH
#define FALL_N_CONSTITUTIVE_STATE_HH

#include <cstddef>
#include <utility>

#include "MaterialState.hh"
#include "MaterialStatePolicy.hh"

// =============================================================================
// ConstitutiveState<StateStoragePolicy, ...>
// =============================================================================
//
// Semantic layer above MaterialState.  MaterialState remains the low-level
// storage adapter parameterised by a storage policy; ConstitutiveState gives
// that adapter the correct constitutive meaning at a material/section site.
//
// It does not yet separate irreversible internal variables from the law.
// That next step will require an explicit ConstitutiveLaw / ConstitutiveState /
// ConstitutiveIntegrator split.  This wrapper is the bridge toward that
// design.
//
// =============================================================================

template <template <typename> class StateStoragePolicy, typename... StateVariableTypes>
requires (sizeof...(StateVariableTypes) >= 1)
class ConstitutiveState {
    using StorageAdapterT = MaterialState<StateStoragePolicy, StateVariableTypes...>;

public:
    using StateVariableT = typename StorageAdapterT::StateVariableT;

private:
    StorageAdapterT storage_{};

public:
    [[nodiscard]] constexpr const StateVariableT& current() const noexcept {
        return storage_.current();
    }

    [[nodiscard]] constexpr const StateVariableT* current_value_p() const noexcept {
        return storage_.current_value_p();
    }

    constexpr void push(const StateVariableT& s) {
        storage_.push(s);
    }

    constexpr void push(StateVariableT&& s) {
        storage_.push(std::move(s));
    }

    [[nodiscard]] constexpr bool empty() const noexcept
        requires requires { storage_.empty(); }
    {
        return storage_.empty();
    }

    [[nodiscard]] constexpr std::size_t size() const noexcept
        requires requires { storage_.size(); }
    {
        return storage_.size();
    }

    [[nodiscard]] constexpr const StateVariableT& operator[](std::size_t i) const noexcept
        requires requires { storage_[i]; }
    {
        return storage_[i];
    }

    constexpr void commit()
        requires requires { storage_.commit(); }
    {
        storage_.commit();
    }

    constexpr void revert()
        requires requires { storage_.revert(); }
    {
        storage_.revert();
    }

    [[nodiscard]] constexpr bool has_trial() const noexcept
        requires requires { storage_.has_trial(); }
    {
        return storage_.has_trial();
    }

    [[nodiscard]] constexpr const StateVariableT& committed() const noexcept
        requires requires { storage_.committed(); }
    {
        return storage_.committed();
    }

    [[nodiscard]] constexpr const StateVariableT* committed_value_p() const noexcept
        requires requires { storage_.committed_value_p(); }
    {
        return storage_.committed_value_p();
    }

    [[nodiscard]] constexpr const StateVariableT& trial() const noexcept
        requires requires { storage_.trial(); }
    {
        return storage_.trial();
    }

    [[nodiscard]] constexpr const StateVariableT* trial_value_p() const noexcept
        requires requires { storage_.trial_value_p(); }
    {
        return storage_.trial_value_p();
    }

    [[nodiscard]] constexpr const StorageAdapterT& storage_adapter() const noexcept {
        return storage_;
    }

    [[nodiscard]] constexpr StorageAdapterT& storage_adapter() noexcept {
        return storage_;
    }

    constexpr ConstitutiveState() = default;
    constexpr ~ConstitutiveState() = default;

    constexpr ConstitutiveState(const ConstitutiveState&) = default;
    constexpr ConstitutiveState(ConstitutiveState&&) noexcept = default;
    constexpr ConstitutiveState& operator=(const ConstitutiveState&) = default;
    constexpr ConstitutiveState& operator=(ConstitutiveState&&) noexcept = default;

    explicit constexpr ConstitutiveState(const StateVariableT& s)
        : storage_{s}
    {}

    explicit constexpr ConstitutiveState(StateVariableT&& s)
        : storage_{std::move(s)}
    {}
};

template <typename S>
using CommittedConstitutiveState = ConstitutiveState<fall_n::mat::LastStrain, S>;

template <typename S>
using HistoryConstitutiveState = ConstitutiveState<fall_n::mat::HistoryState, S>;

template <typename S, std::size_t Capacity>
using CircularHistoryConstitutiveState =
    ConstitutiveState<fall_n::mat::StrainRing<Capacity>::template store_type, S>;

template <typename S>
using TrialCommittedConstitutiveState = ConstitutiveState<fall_n::mat::TrialStrain, S>;

#endif // FALL_N_CONSTITUTIVE_STATE_HH
