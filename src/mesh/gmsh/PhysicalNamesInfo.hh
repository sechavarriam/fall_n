#ifndef GMSH_PHYSICAL_NAMES_INFORMATION
#define GMSH_PHYSICAL_NAMES_INFORMATION

/// \file
/// msh::detail::NameSection, the parser of the optional $PhysicalNames section of an MSH 4.1
/// file. A physical group of Gmsh is a named set of model entities of one dimension; the
/// section gives the dimension, tag and name of each group. msh::GmshDomainBuilder turns the
/// names into the group label of volume cells (mesh::Cell::group) and into face-group names.

#include <string_view>
#include <string>
#include <stdexcept>
#include <iostream>

#include <vector>
#include <tuple>

#include <charconv>
#include <cstdlib>
#include <utility>

#include "ReadNumber.hh"

namespace fall_n::mesh::msh::detail {
    /// Contents of the $PhysicalNames section: the dimension, tag and name of every physical group.
    ///
    /// Layout of the section in the MSH 4.1 format:
    ///
    ///     $PhysicalNames
    ///     numPhysicalNames(ASCII int)
    ///     dimension(ASCII int) physicalTag(ASCII int) "name"(127 characters max)
    ///     ...
    ///     $EndPhysicalNames
    ///
    /// Gmsh identifies a physical group by the pair (dimension, physicalTag): two groups of
    /// different dimensions may share a physicalTag. The physical tags that the $Entities
    /// section lists for each entity refer to these groups.
    struct NameSection
    {
        /// One record of the section: (dimension, physicalTag, name).
        ///
        /// Element 0 is the dimension 0 to 3 of the entities in the group, element 1 the tag
        /// of the group among the groups of that dimension, and element 2 the group name
        /// without its quotes. The record describes a physical group, not a model entity.
        using PhysicalEntity = std::tuple<int, int, std::string>;

        /// Number of records, the numPhysicalNames field.
        int num_names{};
        /// The records in file order; after parsing names.size() == num_names.
        std::vector<PhysicalEntity> names;

        /// Empty section: no records.
        NameSection() = default;
        /// Parses the text of a $PhysicalNames section.
        ///
        /// Reads numPhysicalNames, then for each record reads dimension and physicalTag with
        /// read_number, takes the name between the double quote that follows physicalTag and
        /// the next double quote, and skips to the next line.
        ///
        /// \param keword_info  text of the section, from the line after the $PhysicalNames
        ///                     keyword to the $EndPhysicalNames keyword
        /// \pre the section has numPhysicalNames records, one per line, and a name contains no
        ///      double quote. Assumed, not checked.
        /// \throws std::runtime_error from read_number when numPhysicalNames, a dimension or a
        ///         physicalTag is not an int, and when a record has no name between two double
        ///         quotes on its line.
        NameSection(std::string_view keword_info)
        {
            std::size_t char_pos{0};
            auto get_number = [&](auto &number)
            {
                return read_number(keword_info, char_pos, number, "$PhysicalNames");
            };

            get_number(num_names);

            auto line_limit = keword_info.find_first_of('\n', char_pos);

            for (int i = 0; i < num_names; i++)
            {
                int dimension{}, physicalTag{};

                get_number(dimension);
                get_number(physicalTag);

                const auto open = keword_info.find('"', char_pos);
                const auto close = open == std::string_view::npos
                                       ? std::string_view::npos
                                       : keword_info.find('"', open + 1);
                if (open == std::string_view::npos || close == std::string_view::npos
                    || (line_limit != std::string_view::npos && close > line_limit))
                    throw std::runtime_error("mesh::msh::Reader: a $PhysicalNames record has no "
                                             "quoted name on its line");
                auto name = std::string(keword_info.substr(open + 1, close - open - 1));

                names.emplace_back(
                  std::make_tuple(dimension, physicalTag, std::move(name))
                );

                char_pos = line_limit + 1;
                line_limit = keword_info.find_first_of('\n', char_pos);
            }
        };
    };

}  // namespace fall_n::mesh::msh::detail

#endif // GMSH_PHYSICAL_NAMES_INFORMATION