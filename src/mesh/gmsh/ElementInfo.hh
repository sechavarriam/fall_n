#ifndef READELEMENTINFO_HH
#define READELEMENTINFO_HH

#include <string>
#include <fstream>
#include <iostream>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>

#include "ReadNumber.hh"

namespace fall_n::mesh::msh::detail {
    /*
$Elements
  numEntityBlocks(size_t) numElements(size_t)
    minElementTag(size_t) maxElementTag(size_t)
  entityDim(int) entityTag(int) elementType(int; see below)
    numElementsInBlock(size_t)
    elementTag(size_t) nodeTag(size_t) ...
    ...
  ...
$EndElements
*/

    struct ElementBlock
    {
        std::size_t num_elements{};
        int entity_dim{}, entity_tag{}, elementType{};

        std::map<std::size_t, std::vector<std::size_t>> elements;
    };

    struct ElementSection
    {
        std::size_t num_blocks{};
        std::size_t num_elements{};
        std::size_t min_tag{};
        std::size_t max_tag{};

        std::vector<ElementBlock> blocks;

        //Default constructor
        ElementSection() = default;

        ElementSection(std::string_view keword_info)
        {

            std::size_t char_pos{0};
            auto line_limit = keword_info.find_first_of('\n');

            auto get_number = [&](auto &number)
            {
                return read_number(keword_info, char_pos, number, "$Elements");
            };

            get_number(num_blocks);
            get_number(num_elements);
            get_number(min_tag);
            get_number(max_tag);

            auto parse_entity_block = [&]()
            {
                int entityDim{}, entityTag{}, elementType{};
                std::size_t numElementsInBlock{};
                std::map<std::size_t, std::vector<std::size_t>> elementTags;

                get_number(entityDim);
                get_number(entityTag);
                get_number(elementType);
                get_number(numElementsInBlock);

                std::size_t e_tag{}; //Element tag
                std::size_t n_tag{}; //Node tag
                std::vector<std::size_t> node_tags;

                line_limit = keword_info.find_first_of('\n', char_pos);
                for (std::size_t j = 0; j < numElementsInBlock; ++j)
                {
                    get_number(e_tag); 
                    do
                    {
                        node_tags.push_back(get_number(n_tag));
                    } while (char_pos < line_limit);

                    char_pos = line_limit + 1; //next line
                    line_limit = keword_info.find_first_of('\n', char_pos);
                    elementTags.emplace(std::move(e_tag), std::move(node_tags));
                }
                //entityBlocks.emplace_back(std::move(ElementBlock{numElementsInBlock,entityDim, entityTag, elementType, elementTags}));
                blocks.emplace_back(ElementBlock{numElementsInBlock,entityDim, entityTag, elementType, elementTags});
            };
            for (std::size_t i = 0; i < num_blocks; ++i) parse_entity_block();
        };
    };


}  // namespace fall_n::mesh::msh::detail







#endif // READELEMENTINFO_HH