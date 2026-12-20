// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Label tables that write enumerators as text. Every enum whose value reaches an output
/// file (CSV cell, JSON value, VTK legend, file name) declares one constexpr table of
/// `Label` rows, found by argument-dependent lookup. The same table feeds `to_string`,
/// `from_string`, the legends of the VTK code arrays and the schema listing checked by
/// tests/test_output_schema.cpp, so each label is written in one place only.

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>

namespace fall_n::util {

/// One row of a label table, the pairing of an enumerator with the text written for it.
///
/// A table is the return value of a function `labels(E)` declared next to the enum, where
/// argument-dependent lookup finds it.
/// \code
/// enum class Branch : std::uint8_t { virgin, envelope };
/// constexpr std::array<util::Label<Branch>, 2> labels(Branch) {
///     return {{{Branch::virgin, "virgin"}, {Branch::envelope, "envelope"}}};
/// }
/// static_assert(util::is_complete(labels(Branch{})));
/// \endcode
///
/// \tparam E Enumeration type that the row labels.
template <class E>
struct Label {
    E value;               ///< Enumerator that the row labels.
    std::string_view text; ///< Text written for `value`, a snake_case word.
};

/// Text that `to_string` returns for a value that has no row in the label table.
inline constexpr std::string_view unknown_label{"unknown"};

/// Tells whether a text is a snake_case word, the only form a label may take.
///
/// A snake_case word matches `[a-z][a-z0-9_]*`, contains no "__" and does not end in "_".
/// The function is consteval, so it runs at compile time only.
///
/// \param s Text to test.
/// \return `true` when `s` is a snake_case word. The empty text is not one.
[[nodiscard]] consteval bool is_snake(std::string_view s)
{
    if (s.empty() || s.front() < 'a' || s.front() > 'z' || s.back() == '_') {
        return false;
    }
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
        if (!ok || (c == '_' && i + 1 < s.size() && s[i + 1] == '_')) {
            return false;
        }
    }
    return true;
}

/// Tells whether a label table obeys the rules that keep texts and codes consistent.
///
/// A complete table has snake_case texts (see `is_snake`) that are pairwise distinct, and
/// its row i labels the enumerator whose underlying value is i. The table therefore lists
/// the enumerators in value order 0, 1, …, n − 1, and the ordinal written to a VTK code
/// array is the row of the table. The function is consteval, so a `static_assert` on its
/// result checks a table at compile time.
///
/// \tparam E Enumeration type of the table.
/// \tparam n Number of rows [-].
/// \param  t Table to check.
/// \return `true` when the table obeys all three rules.
template <class E, std::size_t n>
[[nodiscard]] consteval bool is_complete(const std::array<Label<E>, n>& t)
{
    for (std::size_t i = 0; i < n; ++i) {
        if (static_cast<std::size_t>(t[i].value) != i || !is_snake(t[i].text)) {
            return false;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (t[j].text == t[i].text) {
                return false;
            }
        }
    }
    return true;
}

/// An enumeration with a label table that argument-dependent lookup finds.
///
/// A type models the concept when it is an enum and the call `labels(E{})` is valid. The
/// text conversions of this file accept only such enums, so the text of every enumerator
/// written to a file comes from its one table.
///
/// \tparam E Type to test.
template <class E>
concept Labelled = std::is_enum_v<E> && requires { labels(E{}); };

/// Text written for an enumerator.
///
/// \tparam E Enumeration that models `Labelled`.
/// \param  e Enumerator to write.
/// \return The table text of `e`, or `unknown_label` when no row of the table holds `e`.
template <Labelled E>
[[nodiscard]] constexpr std::string_view to_string(E e) noexcept
{
    for (const auto& l : labels(E{})) {
        if (l.value == e) {
            return l.text;
        }
    }
    return unknown_label;
}

/// Enumerator whose table text equals a given text.
///
/// Only the exact table texts are accepted. There are no aliases and no case folding.
///
/// \tparam E Enumeration that models `Labelled`.
/// \param  s Text to read.
/// \return The enumerator of the row whose text is `s`, or `std::nullopt` when no row has it.
template <Labelled E>
[[nodiscard]] constexpr std::optional<E> from_string(std::string_view s) noexcept
{
    for (const auto& l : labels(E{})) {
        if (l.text == s) {
            return l.value;
        }
    }
    return std::nullopt;
}

/// Number of rows in the label table of `E` [-].
///
/// \tparam E Enumeration that models `Labelled`.
template <Labelled E>
inline constexpr std::size_t label_count = labels(E{}).size();

/// Texts of the label table of `E` in row order, which is the legend of a VTK code array.
///
/// \tparam E Enumeration that models `Labelled`.
/// \return A `std::array` of `label_count<E>` texts. Entry i is the text of row i.
template <Labelled E>
[[nodiscard]] constexpr auto label_texts() noexcept
{
    constexpr auto table = labels(E{});
    std::array<std::string_view, table.size()> out{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        out[i] = table[i].text;
    }
    return out;
}

/// Integer code written to a VTK code array for an enumerator, the row of its label.
///
/// For a table that passes `is_complete` the code equals the underlying value of `e`.
///
/// \tparam E Enumeration that models `Labelled`.
/// \param  e Enumerator to encode.
/// \return The row of `e` in the table, or −1 when no row holds `e`.
template <Labelled E>
[[nodiscard]] constexpr int code_of(E e) noexcept
{
    const auto table = labels(E{});
    for (std::size_t i = 0; i < table.size(); ++i) {
        if (table[i].value == e) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

} // namespace fall_n::util
