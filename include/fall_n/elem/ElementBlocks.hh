// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::ElementBlocks, the container of a model of several element types: one contiguous block per
/// type in a std::tuple, and one range over all the elements in the order in which they came.

#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <fall_n/elem/ElementRef.hh>

namespace fall_n::elem {

namespace detail {

/// Random access iterator over the elements of an ElementBlocks, whose reference is an
/// ElementRef made at each access.
///
/// \tparam Blocks  the container, const for a read-only iterator
template <typename Blocks>
class BlockIterator {
    Blocks* blocks_{nullptr};    ///< the container, not owned
    std::ptrdiff_t position_{0}; ///< position in the container

public:
    using iterator_concept = std::random_access_iterator_tag; ///< for the algorithms of ranges
    using iterator_category = std::input_iterator_tag;        ///< the reference is not an lvalue
    using difference_type = std::ptrdiff_t;                   ///< distance between two iterators
    /// The ElementRef of the container.
    using value_type = std::remove_cvref_t<decltype(std::declval<Blocks&>()[std::size_t{0}])>;

    BlockIterator() = default;
    /// Iterator at a position of a container.
    BlockIterator(Blocks& blocks, std::size_t position)
        : blocks_(std::addressof(blocks)), position_(static_cast<std::ptrdiff_t>(position))
    {
    }

    /// The element at the position.
    [[nodiscard]] value_type operator*() const
    {
        return (*blocks_)[static_cast<std::size_t>(position_)];
    }
    /// The element n places after the position.
    [[nodiscard]] value_type operator[](difference_type n) const { return *(*this + n); }

    BlockIterator& operator+=(difference_type n)
    {
        position_ += n;
        return *this;
    }
    BlockIterator& operator-=(difference_type n) { return *this += -n; }
    BlockIterator& operator++() { return *this += 1; }
    BlockIterator& operator--() { return *this -= 1; }
    BlockIterator operator++(int)
    {
        const BlockIterator before = *this;
        ++*this;
        return before;
    }
    BlockIterator operator--(int)
    {
        const BlockIterator before = *this;
        --*this;
        return before;
    }

    friend BlockIterator operator+(BlockIterator it, difference_type n) { return it += n; }
    friend BlockIterator operator+(difference_type n, BlockIterator it) { return it += n; }
    friend BlockIterator operator-(BlockIterator it, difference_type n) { return it -= n; }
    friend difference_type operator-(const BlockIterator& a, const BlockIterator& b)
    {
        return a.position_ - b.position_;
    }
    friend bool operator==(const BlockIterator& a, const BlockIterator& b)
    {
        return a.position_ == b.position_;
    }
    friend auto operator<=>(const BlockIterator& a, const BlockIterator& b)
    {
        return a.position_ <=> b.position_;
    }
};

} // namespace detail

/// Order in which a model of several element types adds the contributions of its elements to a
/// global vector or matrix.
///
/// Both orders sum the same contributions, so the results agree to rounding. With one element type
/// they are the same order. Model::set_assembly_order chooses it.
enum class AssemblyOrder {
    /// The order in which the elements came. The sums have the bits of a model of the same
    /// elements behind the handle fall_n::Element.
    arrival,
    /// One type after the other, in the order of the list, and within a type the order in which
    /// its elements came. Each loop runs over elements of one type, without asking the type of
    /// each one, and the sums round in their own way.
    by_type,
};

/// Elements of several types, each type in its own contiguous block.
///
/// A std::tuple holds one std::vector per type, and the container remembers the order in which
/// the elements came. It is read in two ways. As a range it gives one ElementRef per element
/// in that order, which is what the readers of a model use. By block it gives the elements of
/// one type side by side and by their own type, which is what the assembly loops use.
///
/// \code
/// using Beam = elem::Beam<mat::Timoshenko3D, 3>;
/// using Solid = elem::Continuum<mat::Solid3D>;
///
/// elem::ElementBlocks<Beam, Solid> elements;
/// elements.emplace_back<Beam>(&beam_cell, section);
/// elements.push_back(Solid{&wall_cell, concrete});
///
/// Model wall{domain, std::move(elements)};         // Model<Beam, Solid>
/// wall.elements().block<Beam>();                   // std::span<Beam>
/// \endcode
///
/// A copy copies the elements with their material state. Adding an element invalidates the
/// references, the iterators and the spans, as in a std::vector.
///
/// \tparam Es  the element types, distinct and of the same spatial dimension
template <typename... Es>
class ElementBlocks {
    /// Where an element is: its type in the list and its place in the block of that type.
    struct Slot {
        std::size_t type;  ///< position of its type in Es
        std::size_t index; ///< position in the block
    };

    /// Position of the type E in the list.
    template <typename E>
    static constexpr std::size_t type_of = [] {
        constexpr std::array<bool, sizeof...(Es)> matches{std::same_as<E, Es>...};
        std::size_t i = 0;
        while (i < matches.size() && !matches[i]) {
            ++i;
        }
        return i;
    }();

    std::tuple<std::vector<Es>...> blocks_{}; ///< the elements, one block per type
    std::vector<Slot> order_{};               ///< the elements in the order in which they came
    /// Position in order_ of each element of each block.
    std::array<std::vector<std::size_t>, sizeof...(Es)> positions_{};

    /// The element of a slot, looked for in the types from position I on.
    template <typename Reference, std::size_t I = 0, typename Self>
    static Reference refer(Self& self, const Slot& slot)
    {
        if constexpr (I + 1 < sizeof...(Es)) {
            if (slot.type != I) {
                return refer<Reference, I + 1>(self, slot);
            }
        }
        return Reference{std::get<I>(self.blocks_)[slot.index]};
    }

public:
    using reference_type = ElementRef<Es...>;             ///< reference to an element
    using const_reference_type = ElementRef<const Es...>; ///< read-only reference to an element
    using value_type = reference_type;                    ///< the reference: no other type fits all
    using size_type = std::size_t;                        ///< number of elements
    using iterator_type = detail::BlockIterator<ElementBlocks>;             ///< random access
    using const_iterator_type = detail::BlockIterator<const ElementBlocks>; ///< read-only iterator

    /// Dimension of the space of the elements, the one that their types share.
    static constexpr std::size_t dim = reference_type::dim;
    /// Number of element types.
    static constexpr std::size_t num_types = sizeof...(Es);

    /// Builds an element of type E at the end.
    ///
    /// \tparam E    a type of the list
    /// \param args  the arguments of a constructor of E
    /// \return the element, valid until another element is added
    template <typename E, typename... Args>
        requires((std::same_as<E, Es> || ...) && std::constructible_from<E, Args...>)
    E& emplace_back(Args&&... args)
    {
        auto& block = std::get<std::vector<E>>(blocks_);
        E& element = block.emplace_back(std::forward<Args>(args)...);
        order_.push_back({type_of<E>, block.size() - 1});
        positions_[type_of<E>].push_back(order_.size() - 1);
        return element;
    }
    /// Adds an element at the end.
    template <typename E>
        requires(std::same_as<E, Es> || ...)
    void push_back(E element)
    {
        emplace_back<E>(std::move(element));
    }

    /// Number of elements of all types.
    [[nodiscard]] std::size_t size() const noexcept { return order_.size(); }
    /// True when there is no element.
    [[nodiscard]] bool empty() const noexcept { return order_.empty(); }

    /// The element at a position of the order in which they came.
    ///
    /// \pre e < size() (not checked)
    [[nodiscard]] reference_type operator[](std::size_t e)
    {
        return refer<reference_type>(*this, order_[e]);
    }
    /// The element at a position, read only.
    [[nodiscard]] const_reference_type operator[](std::size_t e) const
    {
        return refer<const_reference_type>(*this, order_[e]);
    }

    [[nodiscard]] iterator_type begin() { return {*this, 0}; }                ///< first element
    [[nodiscard]] iterator_type end() { return {*this, size()}; }             ///< past the last one
    [[nodiscard]] const_iterator_type begin() const { return {*this, 0}; }    ///< first element
    [[nodiscard]] const_iterator_type end() const { return {*this, size()}; } ///< past the last one

    /// The elements of type E, side by side, in the order in which they came.
    template <typename E>
        requires(std::same_as<E, Es> || ...)
    [[nodiscard]] std::span<E> block() noexcept
    {
        return std::get<std::vector<E>>(blocks_);
    }
    /// The elements of type E, side by side, read only.
    template <typename E>
        requires(std::same_as<E, Es> || ...)
    [[nodiscard]] std::span<const E> block() const noexcept
    {
        return std::get<std::vector<E>>(blocks_);
    }
    /// Position among all the elements of each element of block<E>().
    template <typename E>
        requires(std::same_as<E, Es> || ...)
    [[nodiscard]] std::span<const std::size_t> positions() const noexcept
    {
        return positions_[type_of<E>];
    }
};

namespace detail {

/// Calls f once per block of elements of one type, with the span of the block and a function
/// that gives the position of its i-th element among all the elements. A std::vector is one block.
template <typename E, typename F>
void for_each_block(std::vector<E>& elements, F&& f)
{
    f(std::span<E>{elements}, [](std::size_t i) { return i; });
}

/// Calls f once per element type of the container, in the order of the list.
template <typename... Es, typename F>
void for_each_block(ElementBlocks<Es...>& elements, F&& f)
{
    (f(elements.template block<Es>(),
       [positions = elements.template positions<Es>()](std::size_t i) { return positions[i]; }),
     ...);
}

} // namespace detail

} // namespace fall_n::elem
