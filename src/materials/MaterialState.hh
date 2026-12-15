#ifndef MATERIAL_STATE_HH
#define MATERIAL_STATE_HH

/// \file
/// MaterialState, the adapter that stores one value, or a tuple of values, through a storage
/// policy modeling fall_n::mat::StrainStorage. It forwards the members every policy has and the
/// optional ones a policy offers (history access, commit and revert of a trial).
/// ConstitutiveState wraps it as the strain container of mat::Instance.

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "MaterialStatePolicy.hh"


/// Stores a value of type StateVariableT through StateStoragePolicy and forwards its members.
///
/// current, current_value_p and push are always present. empty, size, operator[], commit,
/// revert, has_trial, committed, trial and their pointer forms exist only when the policy has
/// them.
///
/// \tparam StateStoragePolicy  storage template modeling fall_n::mat::StrainStorage for
///                             StateVariableT (checked by static_assert)
/// \tparam StateVariableTypes  one or more stored types. One type is stored as is, several as a
///                             std::tuple
template <template <typename> class StateStoragePolicy, typename... StateVariableTypes>
requires (sizeof...(StateVariableTypes) >= 1)
class MaterialState {
private:
    /// All stored types as a tuple.
    using TupleT  = std::tuple<StateVariableTypes...>;
    /// First stored type.
    using SingleT = std::tuple_element_t<0, TupleT>;

public:
    /// Stored value type. The single type, or the std::tuple of all of them.
    using StateVariableT =
           std::conditional_t<sizeof...(StateVariableTypes) == 1, SingleT, TupleT>;

    static_assert(fall_n::mat::StrainStorage<StateStoragePolicy, StateVariableT>,
                  "StateStoragePolicy does not satisfy StateStoragePolicyFor<StateVariableT>");

private:
    /// The policy object that holds the value.
    StateStoragePolicy<StateVariableT> value_;

public:
    /// Value the policy reports as current.
    constexpr const StateVariableT& current() const noexcept { return value_.current(); }
    /// Address of current(). The policy decides whether it can be null.
    constexpr const StateVariableT* current_value_p() const noexcept { return value_.current_value_p(); }

    /// Stores a copy of s through the policy.
    constexpr void push(const StateVariableT& s) { value_.push(s); }
    /// Stores s by move through the policy.
    constexpr void push(StateVariableT&& s) { value_.push(std::move(s)); }

    /// True when the policy holds no value. Present for history policies.
    [[nodiscard]] constexpr bool empty() const noexcept
        requires requires { { value_.empty() } -> std::convertible_to<bool>; }
    {
        return value_.empty();
    }

    /// Number of kept values. Present for history policies.
    [[nodiscard]] constexpr std::size_t size() const noexcept
        requires requires { { value_.size() } -> std::convertible_to<std::size_t>; }
    {
        return static_cast<std::size_t>(value_.size());
    }

    /// Kept value i, with 0 the oldest. Present for history policies.
    [[nodiscard]] constexpr const StateVariableT& operator[](std::size_t i) const noexcept
        requires requires { value_[i]; }
    {
        return value_[i];
    }

    /// Makes the pending trial the committed value. Present for trial policies.
    constexpr void commit()
        requires requires { value_.commit(); }
    {
        value_.commit();
    }

    /// Drops the pending trial. Present for trial policies.
    constexpr void revert()
        requires requires { value_.revert(); }
    {
        value_.revert();
    }

    /// True while a trial is pending. Present for trial policies.
    [[nodiscard]] constexpr bool has_trial() const noexcept
        requires requires { { value_.has_trial() } -> std::same_as<bool>; }
    {
        return value_.has_trial();
    }

    /// Last committed value. Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT& committed() const noexcept
        requires requires { value_.committed(); }
    {
        return value_.committed();
    }

    /// Address of committed(). Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT* committed_value_p() const noexcept
        requires requires { value_.committed_value_p(); }
    {
        return value_.committed_value_p();
    }

    /// Pending trial, or the committed value when none is pending. Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT& trial() const noexcept
        requires requires { value_.trial(); }
    {
        return value_.trial();
    }

    /// Address of the pending trial, null when none is pending. Present for trial policies.
    [[nodiscard]] constexpr const StateVariableT* trial_value_p() const noexcept
        requires requires { value_.trial_value_p(); }
    {
        return value_.trial_value_p();
    }

    /// Default-constructed policy.
    constexpr MaterialState() = default;
    /// Destroys the policy.
    constexpr ~MaterialState() = default;

    /// Copies the policy.
    constexpr MaterialState(const MaterialState&) = default;
    /// Moves the policy.
    constexpr MaterialState(MaterialState&&) noexcept = default;
    /// Copies the policy.
    constexpr MaterialState& operator=(const MaterialState&) = default;
    /// Moves the policy.
    constexpr MaterialState& operator=(MaterialState&&) noexcept = default;

    /// Policy built from s.
    explicit constexpr MaterialState(const StateVariableT& s) : value_{s} {}
    /// Policy built from s, moved in.
    explicit constexpr MaterialState(StateVariableT&& s) : value_{std::move(s)} {}
};

#endif // MATERIAL_STATE_HH
