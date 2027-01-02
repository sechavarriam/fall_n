// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Name of a type as the compiler writes it, for the text of an error or of a log. The standard
/// does not fix its spelling: GCC and Clang agree on the qualified name of a class, and may differ
/// on the arguments of a template.

#include <source_location>
#include <string_view>

namespace fall_n::util {

namespace detail {

/// Signature of this function for a type, which holds the name of the type.
template <class T>
[[nodiscard]] constexpr const char* signature_of() noexcept
{
    return std::source_location::current().function_name();
}

} // namespace detail

/// Name of a type, such as "fall_n::mat::KentPark".
///
/// \tparam T  the type
/// \return  the name, in static storage; the whole signature when the compiler writes it in another
///          form than GCC and Clang do
template <class T>
[[nodiscard]] constexpr std::string_view type_name() noexcept
{
    const std::string_view signature{detail::signature_of<T>()};
    constexpr std::string_view mark{"T = "};
    const auto first = signature.find(mark);
    const auto last = signature.rfind(']');
    if (first == std::string_view::npos || last == std::string_view::npos ||
        last < first + mark.size()) {
        return signature;
    }
    return signature.substr(first + mark.size(), last - first - mark.size());
}

} // namespace fall_n::util
