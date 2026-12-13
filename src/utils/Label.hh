#ifndef FALL_N_SRC_UTILS_LABEL_HH
#define FALL_N_SRC_UTILS_LABEL_HH

// =============================================================================
//  Label tables for enums written as text
// =============================================================================
//
//  Every enum whose value reaches an output file (CSV cell, JSON value, VTK
//  legend, file name) declares one constexpr table of (enumerator, label)
//  pairs, found by argument-dependent lookup:
//
//      enum class Branch : std::uint8_t { virgin, envelope };
//      constexpr std::array<util::Label<Branch>, 2> labels(Branch) {
//          return {{{Branch::virgin, "virgin"}, {Branch::envelope, "envelope"}}};
//      }
//      static_assert(util::is_complete(labels(Branch{})));
//
//  The same table feeds to_string, from_string, the legends of the VTK code
//  arrays and the schema listing checked by tests/test_output_schema.cpp, so
//  a label is written in one place only.
//
//  Rules checked at compile time by is_complete:
//    - labels are snake_case words: [a-z][a-z0-9_]*, no "__", no trailing "_";
//    - labels are distinct;
//    - the table lists the enumerators in value order 0, 1, ..., n-1, so the
//      ordinal written to a VTK code array is the row of the table.
//
//  A value outside the table prints as the single fallback "unknown".
//  from_string accepts exactly the table labels: no aliases, no exceptions.
//
// =============================================================================

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <type_traits>

namespace fall_n::util {

template <class E>
struct Label {
    E                value;
    std::string_view text;
};

inline constexpr std::string_view unknown_label{"unknown"};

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

// An enum with a label table reachable by argument-dependent lookup.
template <class E>
concept Labelled = std::is_enum_v<E> && requires { labels(E{}); };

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

// Number of labels of E.
template <Labelled E>
inline constexpr std::size_t label_count = labels(E{}).size();

// The labels of E in value order (the legend of a VTK code array).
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

// Ordinal written to an integer code array: the row of the value's label.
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

#endif // FALL_N_SRC_UTILS_LABEL_HH
