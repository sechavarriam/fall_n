// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// MaterialState, the adapter that stores one value, or a tuple of values, through a storage
/// policy modeling fall_n::mat::StrainStorage. It forwards the members every policy has and the
/// optional ones a policy offers (history access, commit and revert of a trial).
/// ConstitutiveState wraps it as the strain container of mat::Instance.

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <fall_n/mat/StrainStorage.hh>

namespace fall_n::mat::detail {

/// Stores a value of type value_type through StateStoragePolicy and forwards its members.
///
/// current, current_value_p and push are always present. empty, size, operator[], commit,
/// revert, has_trial, committed, trial and their pointer forms exist only when the policy has
/// them.
///
/// \tparam StateStoragePolicy  storage template modeling fall_n::mat::StrainStorage for
///                             value_type (checked by static_assert)
/// \tparam StateVariableTypes  one or more stored types. One type is stored as is, several as a
///                             std::tuple
template <template <typename> class StateStoragePolicy, typename... StateVariableTypes>
    requires(sizeof...(StateVariableTypes) >= 1)
class MaterialState {
private:
    /// All stored types as a tuple.
    using tuple_type = std::tuple<StateVariableTypes...>;
    /// First stored type.
    using first_type = std::tuple_element_t<0, tuple_type>;

public:
    /// Stored value type. The single type, or the std::tuple of all of them.
    using value_type =
        std::conditional_t<sizeof...(StateVariableTypes) == 1, first_type, tuple_type>;

    static_assert(fall_n::mat::StrainStorage<StateStoragePolicy, value_type>,
                  "StateStoragePolicy does not satisfy StrainStorage<value_type>");

private:
    /// The policy object that holds the value.
    StateStoragePolicy<value_type> value_;

public:
    /// Value the policy reports as current.
    constexpr const value_type& current() const noexcept { return value_.current(); }
    /// Address of current(). The policy decides whether it can be null.
    constexpr const value_type* current_value_p() const noexcept
    {
        return value_.current_value_p();
    }

    /// Stores a copy of s through the policy.
    constexpr void push(const value_type& s) { value_.push(s); }
    /// Stores s by move through the policy.
    constexpr void push(value_type&& s) { value_.push(std::move(s)); }

    /// True when the policy holds no value. Present for history policies.
    [[nodiscard]] constexpr bool empty() const noexcept
        requires requires {
            { value_.empty() } -> std::convertible_to<bool>;
        }
    {
        return value_.empty();
    }

    /// Number of kept values. Present for history policies.
    [[nodiscard]] constexpr std::size_t size() const noexcept
        requires requires {
            { value_.size() } -> std::convertible_to<std::size_t>;
        }
    {
        return static_cast<std::size_t>(value_.size());
    }

    /// Kept value i, with 0 the oldest. Present for history policies.
    [[nodiscard]] constexpr const value_type& operator[](std::size_t i) const noexcept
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
        requires requires {
            { value_.has_trial() } -> std::same_as<bool>;
        }
    {
        return value_.has_trial();
    }

    /// Last committed value. Present for trial policies.
    [[nodiscard]] constexpr const value_type& committed() const noexcept
        requires requires { value_.committed(); }
    {
        return value_.committed();
    }

    /// Address of committed(). Present for trial policies.
    [[nodiscard]] constexpr const value_type* committed_value_p() const noexcept
        requires requires { value_.committed_value_p(); }
    {
        return value_.committed_value_p();
    }

    /// Pending trial, or the committed value when none is pending. Present for trial policies.
    [[nodiscard]] constexpr const value_type& trial() const noexcept
        requires requires { value_.trial(); }
    {
        return value_.trial();
    }

    /// Address of the pending trial, null when none is pending. Present for trial policies.
    [[nodiscard]] constexpr const value_type* trial_value_p() const noexcept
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
    explicit constexpr MaterialState(const value_type& s) : value_{s} {}
    /// Policy built from s, moved in.
    explicit constexpr MaterialState(value_type&& s) : value_{std::move(s)} {}
};

} // namespace fall_n::mat::detail
