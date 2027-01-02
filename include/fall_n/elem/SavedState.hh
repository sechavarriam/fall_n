// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::SavedState, the accepted state of a sequence of elements and terms as one value, and
/// elem::StateReader, which gives it back to them. An element says what its state is by listing the
/// fields in a member each_variable, the same one that the internal variables of a law may have.
/// Model::checkpoint keeps one, and a restart file holds its bytes.

#include <any>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mat/History.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/type_name.hh>

namespace fall_n::elem {

class SavedState;
class StateReader;

/// Element or term that lists its accepted state in a member each_variable.
///
/// \code
/// template <class Visitor>
/// void each_variable(Visitor&& visit) { visit(points_, slip_); }
/// \endcode
///
/// The list names, in any fixed order, the fields that change along an analysis and that a failed
/// step has to put back. The trial state, the cell, the indices of the unknowns and the data of the
/// element stay out of it. An object without memory lists nothing. A field may be
///
/// - a set of material points that gives its history, such as mat::Block or a PointBlock;
/// - a value with a form as bytes, mat::Archivable;
/// - a std::optional or a std::vector of these, or a type that lists its own fields.
///
/// Whether a std::optional has its value is state when the value has a default constructor. Without
/// one it is data of the object, such as the steel point of a bar, and a state with the other case
/// is refused.
///
/// A field of another kind is kept as a copy, and so is a whole element without the list. That
/// serves to go back in memory and cannot be written to a file.
///
/// \tparam T  type of the element or the term
template <class T>
concept StateListing = mat::detail::ListsVariables<T>;

/// Handle that saves the state of the object that it holds, such as fall_n::Element, Term or
/// ElementRef.
///
/// \tparam T  type of the handle
template <class T>
concept StateSaving = requires(const T& handle, SavedState& out) { handle.save_state(out); };

/// Handle that gives a saved state back to the object that it holds.
///
/// \tparam T  type of the handle
template <class T>
concept StateLoading = requires(T& handle, StateReader& in) { handle.load_state(in); };

namespace detail {

template <class T>
inline constexpr bool is_optional = false;
template <class T>
inline constexpr bool is_optional<std::optional<T>> = true;

template <class T>
inline constexpr bool is_vector = false;
template <class T, class Allocator>
inline constexpr bool is_vector<std::vector<T, Allocator>> = true;

/// Object that lists its fields through a const member too.
template <class T>
concept ListsConst =
    requires(const T& value, const mat::detail::AnyVisitor& visit) { value.each_variable(visit); };

/// Object with a trial state to discard.
template <class T>
concept Reverting = requires(T& object) { object.revert(); };

/// Calls each_variable of an object that the visitor only reads.
template <StateListing T, class Visitor>
void read_fields(const T& object, const Visitor& visit)
{
    if constexpr (ListsConst<T>) {
        object.each_variable(visit);
    } else {
        const_cast<T&>(object).each_variable(visit); // the visitor changes nothing
    }
}

/// Hash of the name of a type.
template <class T>
inline constexpr std::uint64_t type_hash =
    mat::detail::mix(mat::detail::hash_basis, util::type_name<T>());

} // namespace detail

/// The accepted state of a sequence of elements and terms.
///
/// It holds the history of the material points of each object and the other fields that the object
/// lists (StateListing), in the order in which save took them, and nothing of the trial state. A
/// copy is independent of the objects and of other copies.
///
/// \code
/// elem::SavedState accepted;
/// for (const auto& element : elements) {
///     accepted.save(element);
/// }
/// ...
/// elem::StateReader reader{accepted};
/// for (auto& element : elements) {
///     reader.load(element);
/// }
/// \endcode
class SavedState {
public:
    /// Appends the accepted state of an element or a term. A handle forwards to what it holds.
    ///
    /// \param object  the element, the term or a handle of one
    template <class T>
    void save(const T& object)
    {
        if constexpr (StateSaving<T>) {
            object.save_state(*this);
        } else {
            types_.push_back(detail::type_hash<T>);
            if constexpr (StateListing<T>) {
                detail::read_fields(object,
                                    [this](const auto&... fields) { (save_field_(fields), ...); });
            } else {
                keep_copy_(object);
            }
        }
    }

    /// Reserves memory for the histories of a number of objects.
    void reserve(std::size_t num_objects)
    {
        types_.reserve(num_objects);
        histories_.reserve(num_objects);
    }

    /// Number of objects whose state it holds [-].
    [[nodiscard]] std::size_t num_objects() const noexcept { return types_.size(); }

    /// Whether it holds the state of no object.
    [[nodiscard]] bool empty() const noexcept { return types_.empty(); }

    /// Whether part of it is a copy of a whole field or element. The copy of an element brings the
    /// indices of its unknowns with it.
    [[nodiscard]] bool has_copies() const noexcept { return !copies_.empty(); }

    /// Name of a type whose state has no form as bytes, so that write would throw: a law or a
    /// criterion (mat::Archivable), or an element or a field kept as a copy (StateListing). Empty
    /// when there is none. The text is in static storage.
    [[nodiscard]] std::string_view unwritable_type() const
    {
        if (!copied_type_.empty()) {
            return copied_type_;
        }
        for (const mat::History& history : histories_) {
            if (const std::string_view name = history.unwritable_law(); !name.empty()) {
                return name;
            }
        }
        return {};
    }

    /// Appends the bytes of the state.
    ///
    /// \param out  writer that receives them
    /// \throws fall_n::Error of kind usage when unwritable_type() is not empty, with its name
    void write(util::ByteWriter& out) const
    {
        require_writable_();
        out.write(form_());
        out.write(std::uint64_t{types_.size()});
        out.write(std::uint64_t{histories_.size()});
        out.write(std::uint64_t{values_.bytes().size()});
        out.write_all(values_.bytes());
        for (const mat::History& history : histories_) {
            history.write(out);
        }
    }

    /// Replaces the values with those of the bytes that write appended.
    ///
    /// The state has to come from the objects that will take it, just saved: the bytes do not say of
    /// which elements they are, and carry a hash of their types that is compared.
    ///
    /// \param in  reader at the first byte of the state
    /// \throws fall_n::Error of kind io when the bytes are of other objects or end early, and of
    ///         kind usage when unwritable_type() is not empty. The values are then unspecified.
    void read(util::ByteReader& in)
    {
        require_writable_();
        std::uint64_t form = 0;
        std::uint64_t num_objects = 0;
        std::uint64_t num_histories = 0;
        std::uint64_t num_bytes = 0;
        in.read(form);
        in.read(num_objects);
        in.read(num_histories);
        in.read(num_bytes);
        if (form != form_() || num_objects != std::uint64_t{types_.size()} ||
            num_histories != std::uint64_t{histories_.size()} || num_bytes > in.remaining()) {
            throw Error{ErrorKind::io,
                        std::format("fall_n::elem::SavedState: the bytes are not the state of "
                                    "these {} elements or terms",
                                    types_.size())};
        }
        std::vector<std::byte> bytes(static_cast<std::size_t>(num_bytes));
        in.read_all(std::span<std::byte>{bytes});
        values_.clear();
        values_.write_all(std::span<const std::byte>{bytes});
        for (mat::History& history : histories_) {
            history.read(in);
        }
    }

private:
    friend class StateReader;

    template <class T>
    void keep_copy_(const T& value)
    {
        if (copied_type_.empty()) {
            copied_type_ = util::type_name<T>();
        }
        copies_.emplace_back(std::in_place_type<T>, value);
    }

    template <class T>
    void save_field_(const T& field)
    {
        if constexpr (mat::detail::HistoryKeeping<T>) {
            mat::History& history = histories_.emplace_back();
            if constexpr (std::same_as<typename T::history_type, mat::History>) {
                field.history(history);
            } else {
                auto& kept = history.template hold<typename T::history_type>();
                field.history(kept);
                if (!kept) {
                    history = mat::History{};
                }
            }
            if (!history) {
                histories_.pop_back();
                values_.write(false);
                keep_copy_(field);
            } else {
                values_.write(true);
            }
        } else if constexpr (StateListing<T>) {
            detail::read_fields(field,
                                [this](const auto&... fields) { (save_field_(fields), ...); });
        } else if constexpr (detail::is_optional<T>) {
            values_.write(field.has_value());
            if (field) {
                save_field_(*field);
            }
        } else if constexpr (detail::is_vector<T>) {
            values_.write(std::uint64_t{field.size()});
            for (const typename T::value_type& entry : field) {
                save_field_(entry);
            }
        } else if constexpr (mat::Archivable<T>) {
            mat::detail::write_value(values_, field);
        } else {
            keep_copy_(field);
        }
    }

    /// Hash of the types of the objects, in order.
    [[nodiscard]] std::uint64_t form_() const noexcept
    {
        std::uint64_t h = mat::detail::hash_basis;
        for (const std::uint64_t type : types_) {
            h = mat::detail::mix(h, type);
        }
        return h;
    }

    void require_writable_() const
    {
        if (const std::string_view name = unwritable_type(); !name.empty()) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::elem::SavedState: the state of {} has no form as "
                                    "bytes. List its fields in a member each_variable: see "
                                    "fall_n::elem::StateListing and fall_n::mat::Archivable.",
                                    name)};
        }
    }

    std::vector<std::uint64_t> types_{};    ///< hash of the type of each object
    util::ByteWriter values_{};             ///< plain fields, one after the other
    std::vector<mat::History> histories_{}; ///< history of each set of points
    std::vector<std::any> copies_{};        ///< fields and elements without a list
    std::string_view copied_type_{};        ///< type of the first copy; empty without one
};

/// Gives the state of a SavedState back to the objects that it was taken from, in the same order.
class StateReader {
public:
    /// Reads from the first object of a state.
    ///
    /// \param state  state to read, not owned; it must outlive the reader
    explicit StateReader(const SavedState& state) : state_{&state}, values_{state.values_.bytes()}
    {
    }

    /// Replaces the accepted state of an element or a term by the next one, and discards its trial.
    ///
    /// \param object  object of the same type as the one that was saved in this place, or a handle
    ///                of one. It keeps its law, its cell and its data when it lists its state
    ///                (StateListing); one without the list is replaced by the copy.
    /// \throws fall_n::Error of kind usage when no state is left or the next one is of an object of
    ///         another type, which leaves the object as it is, and when it is of one with another
    ///         number of points, which leaves its state unspecified
    template <class T>
    void load(T& object)
    {
        if constexpr (StateLoading<T>) {
            object.load_state(*this);
        } else {
            if (num_loaded_ == state_->types_.size() ||
                state_->types_[num_loaded_] != detail::type_hash<T>) {
                fail_();
            }
            if constexpr (StateListing<T>) {
                object.each_variable([this](auto&... fields) { (load_field_(fields), ...); });
                if constexpr (detail::Reverting<T>) {
                    object.revert();
                }
            } else {
                take_copy_(object);
            }
            ++num_loaded_;
        }
    }

    /// Number of objects that took their state [-].
    [[nodiscard]] std::size_t num_loaded() const noexcept { return num_loaded_; }

private:
    [[noreturn]] static void fail_()
    {
        throw Error{
            ErrorKind::usage,
            "fall_n::elem::StateReader: the state is not that of this element or term: it is "
            "of another type, or with another number of material points, or none is left"};
    }

    template <class T>
    void take_copy_(T& value)
    {
        const T* const kept = next_copy_ < state_->copies_.size()
                                  ? std::any_cast<T>(&state_->copies_[next_copy_])
                                  : nullptr;
        if (kept == nullptr) {
            fail_();
        }
        value = *kept;
        ++next_copy_;
    }

    template <class T>
    void load_field_(T& field)
    {
        if constexpr (mat::detail::HistoryKeeping<T>) {
            bool has_history = false;
            values_.read(has_history);
            if (!has_history) {
                take_copy_(field);
                return;
            }
            if (next_history_ == state_->histories_.size() ||
                !take_history_(field, state_->histories_[next_history_])) {
                fail_();
            }
            ++next_history_;
        } else if constexpr (StateListing<T>) {
            field.each_variable([this](auto&... fields) { (load_field_(fields), ...); });
        } else if constexpr (detail::is_optional<T>) {
            bool has_value = false;
            values_.read(has_value);
            if constexpr (std::default_initializable<typename T::value_type>) {
                if (!has_value) {
                    field.reset();
                } else if (!field) {
                    field.emplace();
                }
            } else if (has_value != field.has_value()) {
                fail_(); // whether the object has the value is data, not state
            }
            if (has_value) {
                load_field_(*field);
            }
        } else if constexpr (detail::is_vector<T>) {
            std::uint64_t size = 0;
            values_.read(size);
            field.resize(static_cast<std::size_t>(size));
            for (auto&& entry : field) {
                typename T::value_type value = entry;
                load_field_(value);
                entry = std::move(value);
            }
        } else if constexpr (mat::Archivable<T>) {
            mat::detail::read_value(values_, field);
        } else {
            take_copy_(field);
        }
    }

    template <class Points>
    [[nodiscard]] static bool take_history_(Points& points, const mat::History& history)
    {
        if constexpr (std::same_as<typename Points::history_type, mat::History>) {
            return points.take_history(history);
        } else {
            const auto* const kept = history.template find<typename Points::history_type>();
            return kept != nullptr && points.take_history(*kept);
        }
    }

    const SavedState* state_;     ///< state that is read; never null
    util::ByteReader values_;     ///< plain fields that are left
    std::size_t next_history_{0}; ///< position of the next history
    std::size_t next_copy_{0};    ///< position of the next copy
    std::size_t num_loaded_{0};   ///< objects that took their state
};

} // namespace fall_n::elem
