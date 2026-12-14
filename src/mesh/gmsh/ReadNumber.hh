#ifndef FALL_N_MESH_GMSH_READ_NUMBER_HH
#define FALL_N_MESH_GMSH_READ_NUMBER_HH

// Reads one number of a section of an MSH 4.1 file.

#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace fall_n::mesh::msh::detail {

/// Reads the number that starts at `at` in `text` and ends at the next space or
/// newline, stores it in `number`, moves `at` past the separator and returns the number.
///
/// \throws std::runtime_error naming `section` when the characters there are not a
///         number of the requested type.  A trailing '\r' of a CRLF file is accepted.
template <class Number>
Number read_number(std::string_view text, std::size_t& at, Number& number,
                   std::string_view section)
{
    std::size_t end = text.find_first_of(" \n", at);
    if (end == std::string_view::npos) {
        end = text.size();
    }
    const char* first = text.data() + at;
    const char* last = text.data() + end;
    const auto [ptr, ec] = std::from_chars(first, last, number);
    if (ec != std::errc{} || (ptr != last && !(ptr + 1 == last && *ptr == '\r'))) {
        throw std::runtime_error("MSH reader: malformed number '" +
                                 std::string(first, last) + "' in " + std::string(section));
    }
    at = end + 1;
    return number;
}

}  // namespace fall_n::mesh::msh::detail

#endif  // FALL_N_MESH_GMSH_READ_NUMBER_HH
