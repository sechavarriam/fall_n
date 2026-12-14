#ifndef GMSH_PHYSICAL_NAMES_INFORMATION
#define GMSH_PHYSICAL_NAMES_INFORMATION

#include <string_view>
#include <string>
#include <iostream>

#include <vector>
#include <tuple>

#include <charconv>
#include <cstdlib>
#include <utility>

#include "ReadNumber.hh"

namespace fall_n::mesh::msh::detail {
    /*
    $PhysicalNames // same as MSH version 2
      numPhysicalNames(ASCII int)
      dimension(ASCII int) physicalTag(ASCII int) "name"(127 characters max)
      ...
    $EndPhysicalNames
    */
    struct PhysicalNamesInfo
    {
        using PhysicalEntity = std::tuple<int, int, std::string>;

        int numPhysicalNames{};
        std::vector<PhysicalEntity> physical_entities;

        PhysicalNamesInfo() = default;
        PhysicalNamesInfo(std::string_view keword_info)
        {
            auto pos{keword_info.data()};
            std::size_t char_pos{0};
            auto get_number = [&](auto &number)
            {
                return read_number(keword_info, char_pos, number, "$PhysicalNames");
            };
            
            get_number(numPhysicalNames);

            auto line_limit = keword_info.find_first_of('\n', char_pos);
            
            for (int i = 0; i < numPhysicalNames; i++)
            {
                int dimension{}, physicalTag{};
    
                get_number(dimension);
                get_number(physicalTag);
                
                auto name_limit = keword_info.find_first_of("\"", char_pos+1);
                
                auto name = std::string(pos + char_pos +1, name_limit - char_pos-1); // +1, -1 to remove the quotes.
                
                physical_entities.emplace_back(
                  std::make_tuple(dimension, physicalTag, std::move(name))
                );
                
                char_pos = line_limit + 1;
                line_limit = keword_info.find_first_of('\n', char_pos);
            }
        };
    };

}  // namespace fall_n::mesh::msh::detail

#endif // GMSH_PHYSICAL_NAMES_INFORMATION