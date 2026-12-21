// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Storage policies for the strain a material instance keeps. LastStrain keeps the last value,
/// StrainHistory keeps every value in a growing VectorBuffer (HistoryState) or the last n in a
/// RingBuffer (StrainRing<n>), and TrialStrain keeps a trial value next to a committed one.
/// StrainStorage is the concept every policy models; CommittableStorage and RevertibleStorage
/// name the commit and revert of a trial storage. HistoryBuffer constrains the backends of
/// StrainHistory.

#include <cassert>
#include <array>
#include <cstddef>
#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace fall_n::mat {

/// A storage policy `Policy<S>` for values of type S.
///
/// current() returns the value an instance reads and current_value_p() its address, null when
/// the policy holds none. push() stores a value by copy or by move. A policy may add commit()
/// and revert() (CommittableStorage, RevertibleStorage). ConstitutiveState and the stress
/// updates call them when present.
///
/// \tparam Policy  class template of one type parameter
/// \tparam S  stored value type, a strain type
template <template <typename> class Policy, typename S>
concept StrainStorage = requires(Policy<S> p, const Policy<S> cp, const S& lv, S&& rv) {
    { cp.current() } -> std::same_as<const S&>;
    { cp.current_value_p() } -> std::same_as<const S*>;
    p.push(lv);
    p.push(std::move(rv));
};

/// Alias of StrainStorage.
template <template <typename> class Policy, typename S>
concept MemoryPolicyFor = StrainStorage<Policy, S>;

/// Storage that keeps a pushed value as a trial and makes it the committed one through
/// commit().
///
/// mat::Instance and the stress updates call commit() after the push of a converged strain
/// when the storage models it. TrialStrain models it.
///
/// \tparam S  storage type, Policy<strain_type>
template <typename S>
concept CommittableStorage = requires(S& s) { s.commit(); };

/// Storage that drops a pending trial value through revert().
///
/// The stress updates call it from revert when the storage models it. TrialStrain models it.
///
/// \tparam S  storage type, Policy<strain_type>
template <typename S>
concept RevertibleStorage = requires(S& s) { s.revert(); };

} // namespace fall_n::mat

namespace fall_n::mat::detail {

/// Backend of StrainHistory, a sequence of S indexed from the oldest kept value.
///
/// It offers push_back by copy and by move, back() (the most recent value), back_p() (its
/// address, null when empty), size(), empty() and operator[].
///
/// \tparam Storage  backend type
/// \tparam S  stored value type
template <typename Storage, typename S>
concept HistoryBuffer =
    requires(Storage storage, const Storage cstorage, const S& lv, S&& rv, std::size_t i) {
        { cstorage.empty() } -> std::convertible_to<bool>;
        { cstorage.size() } -> std::convertible_to<std::size_t>;
        { cstorage.back() } -> std::same_as<const S&>;
        { cstorage.back_p() } -> std::same_as<const S*>;
        storage.push_back(lv);
        storage.push_back(std::move(rv));
        { cstorage[i] } -> std::same_as<const S&>;
    };

} // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Storage that keeps only the last pushed value. push overwrites it.
///
/// Suits laws without internal variables and inelastic laws whose α lives elsewhere. Before the
/// first push it holds S{}, the zero strain.
///
/// \tparam S  stored value type
///
/// \ingroup storage_policies
template <typename S>
class LastStrain {
    /// The last pushed value. S{} before the first push.
    S value_{};

public:
    /// The last pushed value.
    constexpr const S& current() const noexcept { return value_; }
    /// Address of the value. Never null.
    constexpr const S* current_value_p() const noexcept { return &value_; }

    /// Overwrites the value with s.
    constexpr void push(const S& s) { value_ = s; }
    /// Overwrites the value with s by move.
    constexpr void push(S&& s) { value_ = std::move(s); }

    /// Holds S{}.
    constexpr LastStrain() = default;
    /// Destroys the value.
    constexpr ~LastStrain() = default;

    /// Copies the value.
    constexpr LastStrain(const LastStrain&) = default;
    /// Moves the value.
    constexpr LastStrain(LastStrain&&) noexcept = default;
    /// Copies the value.
    constexpr LastStrain& operator=(const LastStrain&) = default;
    /// Moves the value.
    constexpr LastStrain& operator=(LastStrain&&) noexcept = default;

    /// Holds s. Explicit, so that a strain never converts to a storage implicitly.
    explicit constexpr LastStrain(const S& s) : value_{s} {}
    /// Holds s by move. Explicit for the same reason.
    explicit constexpr LastStrain(S&& s) : value_{std::move(s)} {}
};

/// Alias of LastStrain, the spelling that code outside fall_n::mat still uses. It adds no type.
template <typename S>
using CommittedState = LastStrain<S>;

} // namespace fall_n::mat

namespace fall_n::mat::detail {

/// Unbounded history backend that grows by one entry per push_back.
///
/// \tparam S  stored value type
/// \tparam Container  sequence of S with push_back, emplace_back, back, empty, size and
///                     operator[]. std::vector<S> by default
template <typename S, typename Container = std::vector<S>>
class VectorBuffer {
    /// Every pushed value, oldest first.
    Container values_{};

public:
    /// Appends a copy of s.
    constexpr void push_back(const S& s) { values_.push_back(s); }
    /// Appends s by move.
    constexpr void push_back(S&& s) { values_.emplace_back(std::move(s)); }

    /// Most recent value.
    ///
    /// \pre  the buffer is not empty (checked by an assertion in debug builds only)
    [[nodiscard]] constexpr const S& back() const noexcept
    {
        assert(!values_.empty() && "VectorBuffer::back() called on an empty history");
        return values_.back();
    }

    /// Address of the most recent value. Null when the buffer is empty.
    [[nodiscard]] constexpr const S* back_p() const noexcept
    {
        return values_.empty() ? nullptr : std::addressof(values_.back());
    }

    /// True when no value was pushed.
    [[nodiscard]] constexpr bool empty() const noexcept { return values_.empty(); }
    /// Number of kept values.
    [[nodiscard]] constexpr std::size_t size() const noexcept { return values_.size(); }

    /// Value i, with 0 the oldest.
    ///
    /// \pre  i < size() (checked by an assertion in debug builds only)
    [[nodiscard]] constexpr const S& operator[](std::size_t i) const noexcept
    {
        assert(i < values_.size() && "VectorBuffer index out of bounds");
        return values_[i];
    }

    /// History holding s.
    explicit constexpr VectorBuffer(const S& s) : values_{s} {}
    /// History holding s, moved in.
    explicit constexpr VectorBuffer(S&& s) { values_.emplace_back(std::move(s)); }

    /// Empty history.
    constexpr VectorBuffer() = default;
    /// Destroys the values.
    constexpr ~VectorBuffer() = default;
    /// Copies the values.
    constexpr VectorBuffer(const VectorBuffer&) = default;
    /// Moves the values.
    constexpr VectorBuffer(VectorBuffer&&) noexcept = default;
    /// Copies the values.
    constexpr VectorBuffer& operator=(const VectorBuffer&) = default;
    /// Moves the values.
    constexpr VectorBuffer& operator=(VectorBuffer&&) noexcept = default;
};

/// Bounded history backend that keeps the last Capacity values in a circular array.
///
/// A push into a full buffer overwrites the oldest value.
///
/// \tparam S  stored value type, default-initializable (checked by static_assert)
/// \tparam Capacity  number of kept values, greater than 0 (checked by static_assert)
template <typename S, std::size_t Capacity>
class RingBuffer {
    static_assert(Capacity > 0, "RingBuffer requires Capacity > 0");
    static_assert(std::default_initializable<S>,
                  "RingBuffer currently requires default-initializable state variables");

    /// Circular storage. Slot next_ receives the next push.
    std::array<S, Capacity> values_{};
    /// Number of kept values, at most Capacity.
    std::size_t size_{0};
    /// Slot the next push writes, in [0, Capacity).
    std::size_t next_{0};

    /// Slot of the oldest kept value. 0 until the buffer fills, next_ afterwards.
    [[nodiscard]] constexpr std::size_t start() const noexcept
    {
        return size_ < Capacity ? 0 : next_;
    }

public:
    /// Writes a copy of s at slot next_, advances next_ modulo Capacity and grows size_ up to
    /// Capacity.
    constexpr void push_back(const S& s)
    {
        values_[next_] = s;
        next_ = (next_ + 1) % Capacity;
        if (size_ < Capacity) {
            ++size_;
        }
    }

    /// Writes s by move, as the copying overload does.
    constexpr void push_back(S&& s)
    {
        values_[next_] = std::move(s);
        next_ = (next_ + 1) % Capacity;
        if (size_ < Capacity) {
            ++size_;
        }
    }

    /// Most recent value, in slot (next_ + Capacity − 1) mod Capacity.
    ///
    /// \pre  the buffer is not empty (checked by an assertion in debug builds only)
    [[nodiscard]] constexpr const S& back() const noexcept
    {
        assert(size_ > 0 && "RingBuffer::back() called on an empty history");
        const auto index = (next_ + Capacity - 1) % Capacity;
        return values_[index];
    }

    /// Address of the most recent value. Null when the buffer is empty.
    [[nodiscard]] constexpr const S* back_p() const noexcept
    {
        return size_ == 0 ? nullptr : std::addressof(back());
    }

    /// True when no value was pushed.
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
    /// Number of kept values, at most Capacity.
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    /// Maximum number of kept values, Capacity.
    [[nodiscard]] static consteval std::size_t capacity() noexcept { return Capacity; }
    /// Slot the next push writes.
    [[nodiscard]] constexpr std::size_t next_position() const noexcept { return next_; }

    /// Value i in age order, with 0 the oldest kept value.
    ///
    /// \pre  i < size() (checked by an assertion in debug builds only)
    [[nodiscard]] constexpr const S& operator[](std::size_t i) const noexcept
    {
        assert(i < size_ && "RingBuffer index out of bounds");
        return values_[(start() + i) % Capacity];
    }

    /// Ring holding s.
    explicit constexpr RingBuffer(const S& s) { push_back(s); }
    /// Ring holding s, moved in.
    explicit constexpr RingBuffer(S&& s) { push_back(std::move(s)); }

    /// Empty ring. Every slot holds S{}.
    constexpr RingBuffer() = default;
    /// Destroys the slots.
    constexpr ~RingBuffer() = default;
    /// Copies slots, size and next position.
    constexpr RingBuffer(const RingBuffer&) = default;
    /// Moves slots, size and next position.
    constexpr RingBuffer(RingBuffer&&) noexcept = default;
    /// Copies slots, size and next position.
    constexpr RingBuffer& operator=(const RingBuffer&) = default;
    /// Moves slots, size and next position.
    constexpr RingBuffer& operator=(RingBuffer&&) noexcept = default;
};

} // namespace fall_n::mat::detail

namespace fall_n::mat {

/// Storage that keeps every pushed value in Buffer. current() is the most recent one.
///
/// For callers that read the strain path of a point. The laws keep their internal variables
/// elsewhere and do not read this history.
///
/// \tparam S  stored value type
/// \tparam Buffer  backend modeling detail::HistoryBuffer, detail::VectorBuffer<S> by default
///
/// \ingroup storage_policies
template <typename S, typename Buffer = detail::VectorBuffer<S>>
    requires detail::HistoryBuffer<Buffer, S>
class StrainHistory {
    /// The history backend.
    Buffer value_{};

public:
    /// Most recent value.
    ///
    /// \pre  at least one value was pushed (checked by an assertion in debug builds only)
    constexpr const S& current() const noexcept { return value_.back(); }

    /// Address of the most recent value. Null when nothing was pushed.
    constexpr const S* current_value_p() const noexcept { return value_.back_p(); }

    /// True when nothing was pushed.
    [[nodiscard]] constexpr bool empty() const noexcept { return value_.empty(); }
    /// Number of kept values.
    [[nodiscard]] constexpr std::size_t size() const noexcept { return value_.size(); }

    /// Value i, with 0 the oldest kept value.
    ///
    /// \pre  i < size() (checked by an assertion in debug builds only)
    [[nodiscard]] constexpr const S& operator[](std::size_t i) const noexcept { return value_[i]; }

    /// Appends a copy of s.
    constexpr void push(const S& s) { value_.push_back(s); }
    /// Appends s by move.
    constexpr void push(S&& s) { value_.push_back(std::move(s)); }

    /// Empty history.
    constexpr StrainHistory() = default;
    /// Destroys the history.
    constexpr ~StrainHistory() = default;

    /// Copies the history.
    constexpr StrainHistory(const StrainHistory&) = default;
    /// Moves the history.
    constexpr StrainHistory(StrainHistory&&) noexcept = default;
    /// Copies the history.
    constexpr StrainHistory& operator=(const StrainHistory&) = default;
    /// Moves the history.
    constexpr StrainHistory& operator=(StrainHistory&&) noexcept = default;

    /// History holding s.
    explicit constexpr StrainHistory(const S& s) : value_{s} {}
    /// History holding s, moved in.
    explicit constexpr StrainHistory(S&& s) : value_{std::move(s)} {}
};

/// StrainHistory over a growing std::vector.
template <typename S>
using HistoryState = StrainHistory<S>;

/// StrainHistory over a RingBuffer of Capacity values.
template <typename S, std::size_t Capacity>
using CircularHistoryState = StrainHistory<S, detail::RingBuffer<S, Capacity>>;

/// Turns a capacity into a storage template of one parameter, as Instance and ConstitutiveState
/// expect.
///
/// \tparam Capacity  number of kept values
///
/// \ingroup storage_policies
template <std::size_t Capacity>
struct StrainRing {
    /// CircularHistoryState<S, Capacity>.
    template <typename S>
    using store_type = CircularHistoryState<S, Capacity>;
};

/// Storage that stages a trial value next to a committed one.
///
/// push() writes the trial, commit() copies it to the committed value and revert() drops it.
/// current() and trial() return the trial while one is pending and the committed value
/// otherwise. mat::Instance commits right after each push in set_strain and commit, so a trial
/// stays pending only after a direct push through storage().
///
/// \tparam S  stored value type
///
/// \ingroup storage_policies
template <typename S>
class TrialStrain {
    /// Last committed value. S{} at first.
    S committed_{};
    /// Pending trial value. Meaningful only while has_trial_ is true.
    S trial_{};
    /// True between a push and the next commit or revert.
    bool has_trial_{false};

public:
    /// The pending trial if there is one, the committed value otherwise.
    [[nodiscard]] constexpr const S& current() const noexcept
    {
        return has_trial_ ? trial_ : committed_;
    }

    /// Address of current(). Never null.
    [[nodiscard]] constexpr const S* current_value_p() const noexcept
    {
        return std::addressof(current());
    }

    /// Last committed value.
    [[nodiscard]] constexpr const S& committed() const noexcept { return committed_; }

    /// Address of committed(). Never null.
    [[nodiscard]] constexpr const S* committed_value_p() const noexcept
    {
        return std::addressof(committed_);
    }

    /// Same as current(), the pending trial or the committed value when none is pending.
    [[nodiscard]] constexpr const S& trial() const noexcept
    {
        return has_trial_ ? trial_ : committed_;
    }

    /// Address of the pending trial. Null when none is pending.
    [[nodiscard]] constexpr const S* trial_value_p() const noexcept
    {
        return has_trial_ ? std::addressof(trial_) : nullptr;
    }

    /// True while a trial is pending.
    [[nodiscard]] constexpr bool has_trial() const noexcept { return has_trial_; }

    /// Stages a copy of s as the trial. A pending trial is overwritten.
    constexpr void push(const S& s)
    {
        trial_ = s;
        has_trial_ = true;
    }

    /// Stages s by move as the trial. A pending trial is overwritten.
    constexpr void push(S&& s)
    {
        trial_ = std::move(s);
        has_trial_ = true;
    }

    /// Makes the pending trial the committed value. No effect without a pending trial.
    constexpr void commit()
    {
        if (has_trial_) {
            committed_ = trial_;
            has_trial_ = false;
        }
    }

    /// Drops the pending trial. The committed value stays.
    constexpr void revert() noexcept { has_trial_ = false; }

    /// Committed value S{} and no trial.
    constexpr TrialStrain() = default;
    /// Destroys both values.
    constexpr ~TrialStrain() = default;

    /// Copies both values and the trial flag.
    constexpr TrialStrain(const TrialStrain&) = default;
    /// Moves both values and the trial flag.
    constexpr TrialStrain(TrialStrain&&) noexcept = default;
    /// Copies both values and the trial flag.
    constexpr TrialStrain& operator=(const TrialStrain&) = default;
    /// Moves both values and the trial flag.
    constexpr TrialStrain& operator=(TrialStrain&&) noexcept = default;

    /// Committed value s and no trial.
    explicit constexpr TrialStrain(const S& s) : committed_{s} {}
    /// Committed value s, moved in, and no trial.
    explicit constexpr TrialStrain(S&& s) : committed_{std::move(s)} {}
};

} // namespace fall_n::mat
