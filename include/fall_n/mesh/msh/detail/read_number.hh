// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// msh::detail::read_number, the field reader shared by the section parsers of the MSH 4.1
/// ASCII reader ($PhysicalNames, $Entities, $Nodes and $Elements). It converts one field of
/// a section text with std::from_chars and rejects a malformed field with a fall_n::Error of
/// kind input, so a parser never continues with a partial or garbage value.

#include <charconv>
#include <cstddef>
#include <string>
#include <string_view>
#include <system_error>

#include <fall_n/Error.hh>

namespace fall_n::mesh::msh::detail {

/// Reads the number field that starts at offset `at` of a section text and moves `at` past it.
///
/// The field runs from `at` to the next space or newline, or to the end of `text` when no
/// separator follows. std::from_chars converts the whole field to Number, in the syntax it
/// accepts: decimal digits, a leading '-' only for signed and floating-point types, no
/// leading '+', and for floating-point types also a fraction and an exponent. One '\r' at
/// the end of the field is accepted, so a field that ends a CRLF line reads like one that
/// ends an LF line. On success the value is stored in `number` and `at` moves one character
/// past the separator.
///
/// Known limitation: fields are separated by exactly one space or one newline. A leading
/// space, two separators in a row or a tab leave a field that does not parse, and the read
/// throws.
///
/// \tparam Number   arithmetic type that std::from_chars accepts, such as int, std::size_t or
///                  double
/// \param  text     the section text being parsed
/// \param  at       [in,out] offset in `text` of the first character of the field
/// \param  number   [out] receives the value read
/// \param  section  section keyword, such as "$Nodes"; used only in the error message
/// \return the value read, a copy of `number`
/// \pre    at ≤ text.size(). Assumed, not checked.
/// \post   `at` is one past the separator that ends the field, or text.size() + 1 when the
///         field ends the text.
/// \throws fall_n::Error of kind input when the field is empty, is not a number of type Number, is
///         out of the range of Number, or has characters after the number other than one final
///         '\r'. The message quotes the field and names `section`. Then `at` is unchanged
///         and `number` may hold a partial value.
template <class Number>
Number read_number(std::string_view text, std::size_t& at, Number& number, std::string_view section)
{
    std::size_t end = text.find_first_of(" \n", at);
    if (end == std::string_view::npos) {
        end = text.size();
    }
    const char* first = text.data() + at;
    const char* last = text.data() + end;
    const auto [ptr, ec] = std::from_chars(first, last, number);
    if (ec != std::errc{} || (ptr != last && !(ptr + 1 == last && *ptr == '\r'))) {
        throw Error{ErrorKind::input, "fall_n::mesh::msh::DomainBuilder: malformed number '" +
                                          std::string(first, last) + "' in " +
                                          std::string(section)};
    }
    at = end + 1;
    return number;
}

} // namespace fall_n::mesh::msh::detail
