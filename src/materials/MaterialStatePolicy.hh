#ifndef MATERIALSTATEPOLICY_HH
#define MATERIALSTATEPOLICY_HH

#include <cassert>
#include <array>
#include <cstddef>
#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

// =============================================================================
// State-storage concepts
// =============================================================================
// Constrains any policy P<S> used by MaterialState:
//   - P<S> must expose current_value() → const S&
//   - P<S> must expose current_value_p() → const S*
//   - P<S> must accept update(const S&) and update(S&&)

namespace fall_n::mat {

template <template <typename> class Policy, typename S>
concept StrainStorage = requires(Policy<S> p, const Policy<S> cp, const S& lv, S&& rv) {
    { cp.current()   } -> std::same_as<const S&>;
    { cp.current_value_p() } -> std::same_as<const S*>;
    p.push(lv);
    p.push(std::move(rv));
};

// Legacy alias kept while the module transitions away from "MemoryPolicy"
// terminology toward the more accurate "state-storage policy".
template <template <typename> class Policy, typename S>
concept MemoryPolicyFor = StrainStorage<Policy, S>;

}  // namespace fall_n::mat

namespace fall_n::mat::detail {

template <typename Storage, typename S>
concept HistoryBuffer = requires(Storage storage, const Storage cstorage,
                                     const S& lv, S&& rv, std::size_t i) {
    { cstorage.empty() } -> std::convertible_to<bool>;
    { cstorage.size() } -> std::convertible_to<std::size_t>;
    { cstorage.back() } -> std::same_as<const S&>;
    { cstorage.back_p() } -> std::same_as<const S*>;
    storage.push_back(lv);
    storage.push_back(std::move(rv));
    { cstorage[i] } -> std::same_as<const S&>;
};

// =============================================================================
// ElasticState / CommittedState — single committed/current value
// =============================================================================
// Stores a single value of type S. Each update() overwrites the previous one.
// Suitable for path-independent materials (linear elasticity).

}  // namespace fall_n::mat::detail

namespace fall_n::mat {

template <typename S>
class LastStrain {
    S value_{};

public:
    constexpr const S& current()   const noexcept { return  value_; }
    constexpr const S* current_value_p() const noexcept { return &value_; }

    constexpr void push(const S& s) { value_ = s; }
    constexpr void push(S&& s)      { value_ = std::move(s); }

    // --- Rule of zero: all special members defaulted --------------------------
    constexpr LastStrain() = default;
    constexpr ~LastStrain() = default;

    constexpr LastStrain(const LastStrain&) = default;
    constexpr LastStrain(LastStrain&&) noexcept = default;
    constexpr LastStrain& operator=(const LastStrain&) = default;
    constexpr LastStrain& operator=(LastStrain&&) noexcept = default;

    // --- Converting constructors (explicit to prevent implicit conversions) ---
    explicit constexpr LastStrain(const S& s) : value_{s} {}
    explicit constexpr LastStrain(S&& s)      : value_{std::move(s)} {}
};

template <typename S>
using CommittedState = LastStrain<S>;

// =============================================================================
// History storage backends
// =============================================================================

}  // namespace fall_n::mat

namespace fall_n::mat::detail {

template <typename S, typename ContainerT = std::vector<S>>
class VectorBuffer {
    ContainerT values_{};

public:
    constexpr void push_back(const S& s) { values_.push_back(s); }
    constexpr void push_back(S&& s) { values_.emplace_back(std::move(s)); }

    [[nodiscard]] constexpr const S& back() const noexcept {
        assert(!values_.empty() && "DynamicHistoryStorage::back() called on empty history");
        return values_.back();
    }

    [[nodiscard]] constexpr const S* back_p() const noexcept {
        return values_.empty() ? nullptr : std::addressof(values_.back());
    }

    [[nodiscard]] constexpr bool empty() const noexcept { return values_.empty(); }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return values_.size(); }

    [[nodiscard]] constexpr const S& operator[](std::size_t i) const noexcept {
        assert(i < values_.size() && "DynamicHistoryStorage index out of bounds");
        return values_[i];
    }

    explicit constexpr VectorBuffer(const S& s) : values_{s} {}
    explicit constexpr VectorBuffer(S&& s) { values_.emplace_back(std::move(s)); }

    constexpr VectorBuffer() = default;
    constexpr ~VectorBuffer() = default;
    constexpr VectorBuffer(const VectorBuffer&) = default;
    constexpr VectorBuffer(VectorBuffer&&) noexcept = default;
    constexpr VectorBuffer& operator=(const VectorBuffer&) = default;
    constexpr VectorBuffer& operator=(VectorBuffer&&) noexcept = default;
};

template <typename S, std::size_t Capacity>
class RingBuffer {
    static_assert(Capacity > 0, "CircularHistoryStorage requires Capacity > 0");
    static_assert(std::default_initializable<S>,
                  "CircularHistoryStorage currently requires default-initializable state variables");

    std::array<S, Capacity> values_{};
    std::size_t size_{0};
    std::size_t next_{0};

    [[nodiscard]] constexpr std::size_t start() const noexcept {
        return size_ < Capacity ? 0 : next_;
    }

public:
    constexpr void push_back(const S& s) {
        values_[next_] = s;
        next_ = (next_ + 1) % Capacity;
        if (size_ < Capacity) {
            ++size_;
        }
    }

    constexpr void push_back(S&& s) {
        values_[next_] = std::move(s);
        next_ = (next_ + 1) % Capacity;
        if (size_ < Capacity) {
            ++size_;
        }
    }

    [[nodiscard]] constexpr const S& back() const noexcept {
        assert(size_ > 0 && "CircularHistoryStorage::back() called on empty history");
        const auto index = (next_ + Capacity - 1) % Capacity;
        return values_[index];
    }

    [[nodiscard]] constexpr const S* back_p() const noexcept {
        return size_ == 0 ? nullptr : std::addressof(back());
    }

    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] static consteval std::size_t capacity() noexcept { return Capacity; }
    [[nodiscard]] constexpr std::size_t next_position() const noexcept { return next_; }

    [[nodiscard]] constexpr const S& operator[](std::size_t i) const noexcept {
        assert(i < size_ && "CircularHistoryStorage index out of bounds");
        return values_[(start() + i) % Capacity];
    }

    explicit constexpr RingBuffer(const S& s) { push_back(s); }
    explicit constexpr RingBuffer(S&& s) { push_back(std::move(s)); }

    constexpr RingBuffer() = default;
    constexpr ~RingBuffer() = default;
    constexpr RingBuffer(const RingBuffer&) = default;
    constexpr RingBuffer(RingBuffer&&) noexcept = default;
    constexpr RingBuffer& operator=(const RingBuffer&) = default;
    constexpr RingBuffer& operator=(RingBuffer&&) noexcept = default;
};

// =============================================================================
// MemoryState / HistoryState — history-tracking policy
// =============================================================================
// Accumulates every state in a storage backend supplied by the caller.
// current_value() returns the most recent entry.
// Suitable for path-dependent materials (plasticity, damage, etc.).

}  // namespace fall_n::mat::detail

namespace fall_n::mat {

template <typename S, typename StorageT = detail::VectorBuffer<S>>
requires detail::HistoryBuffer<StorageT, S>
class StrainHistory {
    StorageT value_{};

public:
    constexpr const S& current() const noexcept {
        return value_.back();
    }

    constexpr const S* current_value_p() const noexcept {
        return value_.back_p();
    }

    [[nodiscard]] constexpr bool empty() const noexcept { return value_.empty(); }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return value_.size(); }

    [[nodiscard]] constexpr const S& operator[](std::size_t i) const noexcept {
        return value_[i];
    }

    constexpr void push(const S& s) { value_.push_back(s); }
    constexpr void push(S&& s)      { value_.push_back(std::move(s)); }

    // --- Rule of zero ---------------------------------------------------------
    constexpr StrainHistory() = default;
    constexpr ~StrainHistory() = default;

    constexpr StrainHistory(const StrainHistory&) = default;
    constexpr StrainHistory(StrainHistory&&) noexcept = default;
    constexpr StrainHistory& operator=(const StrainHistory&) = default;
    constexpr StrainHistory& operator=(StrainHistory&&) noexcept = default;

    // --- Converting constructors ----------------------------------------------
    explicit constexpr StrainHistory(const S& s) : value_{s} {}
    explicit constexpr StrainHistory(S&& s) : value_{std::move(s)} {}
};

template <typename S>
using HistoryState = StrainHistory<S>;

template <typename S, std::size_t Capacity>
using CircularHistoryState = StrainHistory<S, detail::RingBuffer<S, Capacity>>;

template <std::size_t Capacity>
struct StrainRing {
    template <typename S>
    using store_type = CircularHistoryState<S, Capacity>;
};

// =============================================================================
// TrialCommittedState — staged trial + committed storage
// =============================================================================
// Stages trial states explicitly while preserving an independently committed
// value. This policy is not yet the default production path, but it provides
// the right storage semantics for future generic integration algorithms that
// need try/accept/reject workflows without coupling that logic to the law.

template <typename S>
class TrialStrain {
    S committed_{};
    S trial_{};
    bool has_trial_{false};

public:
    [[nodiscard]] constexpr const S& current() const noexcept {
        return has_trial_ ? trial_ : committed_;
    }

    [[nodiscard]] constexpr const S* current_value_p() const noexcept {
        return std::addressof(current());
    }

    [[nodiscard]] constexpr const S& committed() const noexcept {
        return committed_;
    }

    [[nodiscard]] constexpr const S* committed_value_p() const noexcept {
        return std::addressof(committed_);
    }

    [[nodiscard]] constexpr const S& trial() const noexcept {
        return has_trial_ ? trial_ : committed_;
    }

    [[nodiscard]] constexpr const S* trial_value_p() const noexcept {
        return has_trial_ ? std::addressof(trial_) : nullptr;
    }

    [[nodiscard]] constexpr bool has_trial() const noexcept {
        return has_trial_;
    }

    constexpr void push(const S& s) {
        trial_ = s;
        has_trial_ = true;
    }

    constexpr void push(S&& s) {
        trial_ = std::move(s);
        has_trial_ = true;
    }

    constexpr void commit() {
        if (has_trial_) {
            committed_ = trial_;
            has_trial_ = false;
        }
    }

    constexpr void revert() noexcept {
        has_trial_ = false;
    }

    constexpr TrialStrain() = default;
    constexpr ~TrialStrain() = default;

    constexpr TrialStrain(const TrialStrain&) = default;
    constexpr TrialStrain(TrialStrain&&) noexcept = default;
    constexpr TrialStrain& operator=(const TrialStrain&) = default;
    constexpr TrialStrain& operator=(TrialStrain&&) noexcept = default;

    explicit constexpr TrialStrain(const S& s) : committed_{s} {}
    explicit constexpr TrialStrain(S&& s) : committed_{std::move(s)} {}
};

}  // namespace fall_n::mat

#endif // MATERIALSTATEPOLICY_HH
