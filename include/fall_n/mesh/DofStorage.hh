// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Storage of the degree-of-freedom indices of a Node: the concept mesh::DofStorage and its
/// three models, mesh::InlineDofs (fixed capacity inside the object), mesh::DynamicDofs (a
/// std::vector) and mesh::SmallDofs (inside the object up to a capacity, on the heap beyond
/// it), which is the default storage of Node. Each entry is the PETSc index of one degree of
/// freedom of the node.

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <vector>

#include <petscsys.h> // PetscInt

namespace fall_n::mesh {

/// Contiguous, resizable storage of the PETSc indices of the degrees of freedom of one node.
///
/// A type S models DofStorage when it offers size() and empty(), data() as PetscInt* and as
/// const PetscInt*, operator[] returning PetscInt& and const PetscInt&, resize(n), and begin()
/// and end() for range-for. The concept checks this syntax only. Its models also guarantee
/// that data() points to size() contiguous entries and that resize(n) keeps the first
/// min(n, size()) entries and sets the new ones to zero.
///
/// \tparam S  candidate storage type
template <typename S>
concept DofStorage = requires(S s, const S cs, std::size_t i) {
    { cs.size() } -> std::convertible_to<std::size_t>;
    { cs.empty() } -> std::convertible_to<bool>;

    // A contiguous pointer, because PETSc calls such as MatSetValues take an index array.
    { cs.data() } -> std::same_as<const PetscInt*>;
    { s.data() } -> std::same_as<PetscInt*>;

    // Indexing
    { s[i] } -> std::same_as<PetscInt&>;
    { cs[i] } -> std::same_as<const PetscInt&>;

    // Resize at run time, when the elements set the number of degrees of freedom of a node.
    { s.resize(i) };

    // Range-for support
    { s.begin() };
    { s.end() };
    { cs.begin() };
    { cs.end() };
};

/// DOF index storage with a fixed capacity inside the object and no heap allocation.
///
/// The indices live in a std::array<PetscInt, Capacity> and the size in one byte, so the object
/// takes Capacity · sizeof(PetscInt) bytes plus one, rounded up to the alignment of PetscInt.
/// Growing the size sets the new entries to zero. A size above Capacity violates a precondition
/// that an assert catches in debug builds only.
///
/// \tparam Capacity  largest number of degrees of freedom of a node [-]; at most 255, because
///                   the size is a std::uint8_t (constraint)
template <std::size_t Capacity>
    requires(Capacity <= 255)
class InlineDofs {
    std::array<PetscInt, Capacity> buf_{}; ///< index storage; entries at and after size_ are unused
    std::uint8_t size_{0};                 ///< number of degrees of freedom held [-]

public:
    /// Number of indices held, the number of degrees of freedom of the node [-].
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// Tells whether no index is held.
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    /// Largest number of indices, the template argument Capacity [-].
    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return Capacity; }

    /// Pointer to the first of size() contiguous indices.
    [[nodiscard]] const PetscInt* data() const noexcept { return buf_.data(); }
    /// Pointer to the first of size() contiguous indices.
    [[nodiscard]] PetscInt* data() noexcept { return buf_.data(); }

    /// Index of degree of freedom i. \pre i < size() (not checked)
    [[nodiscard]] const PetscInt& operator[](std::size_t i) const noexcept { return buf_[i]; }
    /// Index of degree of freedom i. \pre i < size() (not checked)
    [[nodiscard]] PetscInt& operator[](std::size_t i) noexcept { return buf_[i]; }

    /// Sets the number of indices to n; new entries are zero and the first min(n, size())
    /// keep their values.
    ///
    /// \pre n ≤ Capacity (checked by assert in debug builds only)
    void resize(std::size_t n)
    {
        assert(n <= Capacity && "mesh::InlineDofs: capacity exceeded");
        // New entries start at zero.
        for (std::size_t k = size_; k < n; ++k)
            buf_[k] = PetscInt{};
        size_ = static_cast<std::uint8_t>(n);
    }

    /// Replaces the indices with a copy of [first, last).
    ///
    /// \pre last − first ≤ Capacity (checked by assert in debug builds only)
    void assign(const PetscInt* first, const PetscInt* last)
    {
        auto n = static_cast<std::size_t>(last - first);
        assert(n <= Capacity && "mesh::InlineDofs: capacity exceeded");
        std::copy(first, last, buf_.begin());
        size_ = static_cast<std::uint8_t>(n);
    }

    /// Iterator to the first index.
    [[nodiscard]] auto begin() const noexcept { return buf_.begin(); }
    /// Iterator past the last of size() indices.
    [[nodiscard]] auto end() const noexcept { return buf_.begin() + size_; }
    /// Iterator to the first index.
    [[nodiscard]] auto begin() noexcept { return buf_.begin(); }
    /// Iterator past the last of size() indices.
    [[nodiscard]] auto end() noexcept { return buf_.begin() + size_; }
};

/// DOF index storage backed by a std::vector<PetscInt>, with no capacity limit.
///
/// Every member forwards to the vector. resize value-initializes new entries, so they are zero.
class DynamicDofs {
    std::vector<PetscInt> v_; ///< the indices, one per degree of freedom

public:
    /// Number of indices held, the number of degrees of freedom of the node [-].
    [[nodiscard]] std::size_t size() const noexcept { return v_.size(); }
    /// Tells whether no index is held.
    [[nodiscard]] bool empty() const noexcept { return v_.empty(); }

    /// Pointer to the first of size() contiguous indices.
    [[nodiscard]] const PetscInt* data() const noexcept { return v_.data(); }
    /// Pointer to the first of size() contiguous indices.
    [[nodiscard]] PetscInt* data() noexcept { return v_.data(); }

    /// Index of degree of freedom i. \pre i < size() (not checked)
    [[nodiscard]] const PetscInt& operator[](std::size_t i) const noexcept { return v_[i]; }
    /// Index of degree of freedom i. \pre i < size() (not checked)
    [[nodiscard]] PetscInt& operator[](std::size_t i) noexcept { return v_[i]; }

    /// Sets the number of indices to n; new entries are zero.
    void resize(std::size_t n) { v_.resize(n); }

    /// Replaces the indices with a copy of [first, last).
    void assign(const PetscInt* first, const PetscInt* last) { v_.assign(first, last); }

    /// Iterator to the first index.
    [[nodiscard]] auto begin() const noexcept { return v_.begin(); }
    /// Iterator past the last index.
    [[nodiscard]] auto end() const noexcept { return v_.end(); }
    /// Iterator to the first index.
    [[nodiscard]] auto begin() noexcept { return v_.begin(); }
    /// Iterator past the last index.
    [[nodiscard]] auto end() noexcept { return v_.end(); }
};

/// DOF index storage inside the object up to InlineCapacity entries and on the heap beyond it.
///
/// This is the default storage of Node. While the size has never exceeded InlineCapacity the
/// indices live in a buffer inside the object. A resize or assign to more than capacity()
/// entries allocates a heap array of exactly that many entries, copies the current indices and
/// uses the heap from then on, also after a later shrink. Copies are deep. A move takes the
/// heap array of the source, or copies its inline entries, and leaves the source empty with
/// inline capacity.
///
/// \tparam InlineCapacity  number of indices held without allocation [-]. The default 6 covers
///                         the three translations and three rotations of a frame or shell node
///                         and the three translations of a solid node.
template <std::size_t InlineCapacity = 6>
class SmallDofs {

    /// Inline buffer of InlineCapacity indices, used while heap_ is null.
    alignas(PetscInt) std::byte inline_buf_[InlineCapacity * sizeof(PetscInt)]{};
    PetscInt* heap_{nullptr};              ///< owned heap array of capacity_ entries, or null
    std::size_t size_{0};                  ///< number of indices held [-]
    std::size_t capacity_{InlineCapacity}; ///< entries available without reallocation [-]

    /// Tells whether the indices live in the inline buffer.
    [[nodiscard]] bool is_inline() const noexcept { return heap_ == nullptr; }

    /// The inline buffer viewed as PetscInt entries.
    [[nodiscard]] PetscInt* inline_ptr() noexcept
    {
        return reinterpret_cast<PetscInt*>(inline_buf_);
    }
    /// The inline buffer viewed as PetscInt entries.
    [[nodiscard]] const PetscInt* inline_ptr() const noexcept
    {
        return reinterpret_cast<const PetscInt*>(inline_buf_);
    }

    /// Moves the indices to a new heap array of capacity entries and frees the one it replaces.
    ///
    /// \param capacity  new capacity [-]
    /// \pre capacity ≥ size() (not checked)
    /// \throws std::bad_alloc if the allocation fails
    void reallocate(std::size_t capacity)
    {
        auto* buffer = new PetscInt[capacity];
        if (size_ > 0)
            std::copy_n(data(), size_, buffer);
        if (!is_inline())
            delete[] heap_;
        heap_ = buffer;
        capacity_ = capacity;
    }

public:
    /// Number of indices held, the number of degrees of freedom of the node [-].
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    /// Tells whether no index is held.
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    /// Number of indices that fit without a new allocation [-]: InlineCapacity until the
    /// first growth, then the size of the heap array.
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    /// Pointer to the first of size() contiguous indices, inline or on the heap.
    [[nodiscard]] const PetscInt* data() const noexcept
    {
        return is_inline() ? inline_ptr() : heap_;
    }
    /// Pointer to the first of size() contiguous indices, inline or on the heap.
    [[nodiscard]] PetscInt* data() noexcept { return is_inline() ? inline_ptr() : heap_; }

    /// Index of degree of freedom i. \pre i < size() (not checked)
    [[nodiscard]] const PetscInt& operator[](std::size_t i) const noexcept { return data()[i]; }
    /// Index of degree of freedom i. \pre i < size() (not checked)
    [[nodiscard]] PetscInt& operator[](std::size_t i) noexcept { return data()[i]; }

    /// Sets the number of indices to n; new entries are zero and the first min(n, size())
    /// keep their values. Moves to the heap when n > capacity().
    ///
    /// \throws std::bad_alloc if the heap allocation fails
    void resize(std::size_t n)
    {
        if (n > capacity_)
            reallocate(n);
        // New entries start at zero.
        for (std::size_t k = size_; k < n; ++k)
            data()[k] = PetscInt{};
        size_ = n;
    }

    /// Replaces the indices with a copy of [first, last). Moves to the heap when the range
    /// holds more than capacity() entries.
    ///
    /// \throws std::bad_alloc if the heap allocation fails
    void assign(const PetscInt* first, const PetscInt* last)
    {
        auto n = static_cast<std::size_t>(last - first);
        if (n > capacity_)
            reallocate(n);
        std::copy(first, last, data());
        size_ = n;
    }

    /// Pointer to the first index.
    [[nodiscard]] auto begin() const noexcept { return data(); }
    /// Pointer past the last of size() indices.
    [[nodiscard]] auto end() const noexcept { return data() + size_; }
    /// Pointer to the first index.
    [[nodiscard]] auto begin() noexcept { return data(); }
    /// Pointer past the last of size() indices.
    [[nodiscard]] auto end() noexcept { return data() + size_; }

    /// Empty storage with inline capacity.
    SmallDofs() noexcept = default;

    /// Frees the heap array, if any.
    ~SmallDofs()
    {
        if (!is_inline())
            delete[] heap_;
    }

    /// Deep copy: a heap array of the same capacity, or the inline entries.
    SmallDofs(const SmallDofs& other) : size_{other.size_}, capacity_{other.capacity_}
    {
        if (other.is_inline()) {
            std::copy_n(other.inline_ptr(), size_, inline_ptr());
        } else {
            heap_ = new PetscInt[capacity_];
            std::copy_n(other.heap_, size_, heap_);
        }
    }

    /// Deep copy assignment; frees the heap array of this object first. Self-assignment does
    /// nothing.
    SmallDofs& operator=(const SmallDofs& other)
    {
        if (this == &other)
            return *this;
        if (!is_inline())
            delete[] heap_;
        heap_ = nullptr;
        size_ = other.size_;
        capacity_ = other.capacity_;
        if (other.is_inline()) {
            std::copy_n(other.inline_ptr(), size_, inline_ptr());
        } else {
            heap_ = new PetscInt[capacity_];
            std::copy_n(other.heap_, size_, heap_);
        }
        return *this;
    }

    /// Takes the heap array of other, or copies its inline entries; other is left empty with
    /// inline capacity.
    SmallDofs(SmallDofs&& other) noexcept : size_{other.size_}, capacity_{other.capacity_}
    {
        if (other.is_inline()) {
            std::copy_n(other.inline_ptr(), size_, inline_ptr());
        } else {
            heap_ = other.heap_;
            other.heap_ = nullptr;
        }
        other.size_ = 0;
        other.capacity_ = InlineCapacity;
    }

    /// Frees the heap array of this object, then takes the heap array of other or copies its
    /// inline entries; other is left empty with inline capacity. Self-assignment does nothing.
    SmallDofs& operator=(SmallDofs&& other) noexcept
    {
        if (this == &other)
            return *this;
        if (!is_inline())
            delete[] heap_;
        heap_ = nullptr;
        size_ = other.size_;
        capacity_ = other.capacity_;
        if (other.is_inline()) {
            std::copy_n(other.inline_ptr(), size_, inline_ptr());
        } else {
            heap_ = other.heap_;
            other.heap_ = nullptr;
        }
        other.size_ = 0;
        other.capacity_ = InlineCapacity;
        return *this;
    }
};

// The three storages model DofStorage, checked for capacities 3 and 6.
static_assert(DofStorage<InlineDofs<3>>);
static_assert(DofStorage<InlineDofs<6>>);
static_assert(DofStorage<DynamicDofs>);
static_assert(DofStorage<SmallDofs<3>>);
static_assert(DofStorage<SmallDofs<6>>);

} // namespace fall_n::mesh
