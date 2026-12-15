#ifndef READELEMENTINFO_HH
#define READELEMENTINFO_HH

/// \file
/// msh::detail::ElementSection, the parser of the $Elements section of an MSH 4.1 file, and
/// its entity blocks msh::detail::ElementBlock. A block lists the elements of one model
/// entity, all of one elementType (a msh::CellType code), each with its tag and node tags.
/// msh::detail::Reader requires the section; msh::GmshDomainBuilder builds cells from it.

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

    /// One entity block of the $Elements section: elements of one type on one model entity.
    ///
    /// Holds the block header entityDim entityTag elementType numElementsInBlock and one
    /// record elementTag nodeTag ... per element.
    struct ElementBlock
    {
        /// Number of elements in the block, the numElementsInBlock field.
        std::size_t num_elements{};
        /// Header fields of the block: entity dimension, entity tag and element-type code.
        ///
        /// entity_dim is the dimension 0 to 3 of the entity of the block (field entityDim),
        /// which is also the dimension of its elements. entity_tag is the tag of that entity
        /// among the entities of dimension entity_dim (field entityTag), as listed in
        /// $Entities. elementType is the MSH element-type code of every element of the block
        /// (field elementType), a msh::CellType value stored as int; its camelCase name is the
        /// field name of the format.
        int entity_dim{}, entity_tag{}, elementType{};

        /// Connectivity of the block: element tag (elementTag) → node tags (nodeTag ...).
        ///
        /// The node tags of an element are the 1-based MSH node tags in the local node order
        /// that Gmsh defines for elementType. The map is ordered by ascending element tag, not
        /// by file order; when an element tag repeats in the block, the first record is kept.
        std::map<std::size_t, std::vector<std::size_t>> elements;
    };

    /// Contents of the $Elements section: every element of the mesh, grouped in entity blocks.
    ///
    /// Layout of the section in the MSH 4.1 format:
    ///
    ///     $Elements
    ///     numEntityBlocks(size_t) numElements(size_t)
    ///       minElementTag(size_t) maxElementTag(size_t)
    ///     entityDim(int) entityTag(int) elementType(int; a msh::CellType code)
    ///       numElementsInBlock(size_t)
    ///       elementTag(size_t) nodeTag(size_t) ...
    ///       ...
    ///     ...
    ///     $EndElements
    struct ElementSection
    {
        /// Number of entity blocks, the numEntityBlocks field; blocks.size() after parsing.
        std::size_t num_blocks{};
        /// Total number of elements over all blocks and dimensions, the numElements field.
        std::size_t num_elements{};
        /// Smallest element tag of the file, the minElementTag field. Read, not checked
        /// against the tags.
        std::size_t min_tag{};
        /// Largest element tag of the file, the maxElementTag field. Read, not checked
        /// against the tags.
        std::size_t max_tag{};

        /// The entity blocks in file order.
        std::vector<ElementBlock> blocks;

        /// Empty section: no blocks and all counts 0.
        ElementSection() = default;

        /// Parses the text of an $Elements section.
        ///
        /// Reads the four header fields, then for each block its four header fields and
        /// numElementsInBlock element records. The node tags of an element are all the fields
        /// that follow its elementTag up to the end of its line, so their count is taken from
        /// the line and not from elementType.
        ///
        /// \param keword_info  text of the section, from the line after the $Elements keyword
        ///                     to the $EndElements keyword
        /// \pre each element record sits on one line and has at least one node tag; the
        ///      section has numEntityBlocks blocks. Assumed, not checked.
        /// \throws std::runtime_error from read_number when a field is not a number of its
        ///         type.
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

            // One entity block; the camelCase locals carry the format field names.
            auto parse_entity_block = [&]()
            {
                int entityDim{}, entityTag{}, elementType{};
                std::size_t numElementsInBlock{};
                std::map<std::size_t, std::vector<std::size_t>> elementTags;

                get_number(entityDim);
                get_number(entityTag);
                get_number(elementType);
                get_number(numElementsInBlock);

                std::size_t e_tag{}; // element tag
                std::size_t n_tag{}; // node tag
                std::vector<std::size_t> node_tags;

                line_limit = keword_info.find_first_of('\n', char_pos);
                for (std::size_t j = 0; j < numElementsInBlock; ++j)
                {
                    get_number(e_tag);
                    do
                    {
                        node_tags.push_back(get_number(n_tag));
                    } while (char_pos < line_limit);

                    char_pos = line_limit + 1; // next line
                    line_limit = keword_info.find_first_of('\n', char_pos);
                    // node_tags is not cleared: the next element relies on the move having
                    // left it empty.
                    elementTags.emplace(std::move(e_tag), std::move(node_tags));
                }
                blocks.emplace_back(ElementBlock{numElementsInBlock,entityDim, entityTag, elementType, elementTags});
            };
            for (std::size_t i = 0; i < num_blocks; ++i) parse_entity_block();
        };
    };


}  // namespace fall_n::mesh::msh::detail







#endif // READELEMENTINFO_HH