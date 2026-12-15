#ifndef GMSH_HSHFILE_NODES_INFO
#define GMSH_HSHFILE_NODES_INFO

/// \file
/// msh::detail::NodeSection, the parser of the $Nodes section of an MSH 4.1 file, and its
/// entity blocks msh::detail::NodeBlock. A block gives the tags and the Cartesian coordinates
/// of the nodes classified on one model entity. msh::detail::Reader requires the section;
/// msh::GmshDomainBuilder adds one domain vertex per node.

#include <string>
#include <fstream>
#include <iostream>
#include <string_view>
#include <cstdlib>
#include <charconv>
#include <array>
#include <map>
#include <vector>
#include <tuple>

#include <stdexcept>

#include "ReadNumber.hh"

namespace fall_n::mesh::msh::detail {
    /// One entity block of the $Nodes section: the nodes classified on one model entity.
    ///
    /// Holds the block header entityDim entityTag parametric numNodesInBlock, the nodeTag list
    /// and the coordinate line x y z of each node.
    struct NodeBlock
    {
        /// Header fields of the block: entity dimension, entity tag and parametric flag.
        ///
        /// entity_dim is the dimension 0 to 3 of the entity that holds the nodes (field
        /// entityDim). entity_tag is the tag of that entity among the entities of dimension
        /// entity_dim (field entityTag), as listed in $Entities. parametric is the parametric
        /// field: 1 when each coordinate line also carries the parametric coordinates of the
        /// node on its entity, 0 otherwise.
        int entity_dim{}, entity_tag{}, parametric{};
        /// Number of nodes in the block, the numNodesInBlock field.
        std::size_t num_nodes{};

        /// MSH node tags of the block in file order, the nodeTag fields; tags.size() ==
        /// num_nodes. Gmsh node tags are strictly positive (1-based) and unique in the file.
        std::vector<int> tags;
        /// Cartesian coordinates (x, y, z) of each node, in the order of tags.
        ///
        /// The values are in the length unit of the file. Each entry is the position of the
        /// node, a point of the affine space of the model; there are three entries also for
        /// plane and line meshes.
        ///
        /// Parametric coordinates are not stored: the parser rejects a block with parametric ≠ 0
        /// (see NodeSection).
        std::vector<std::array<double, 3>> coordinates;
    };

    /// Contents of the $Nodes section: every node of the mesh, grouped in entity blocks.
    ///
    /// Layout of the section in the MSH 4.1 format:
    ///
    ///     $Nodes
    ///     numEntityBlocks(size_t) numNodes(size_t) minNodeTag(size_t) maxNodeTag(size_t)
    ///     entityDim(int) entityTag(int) parametric(int; 0 or 1) numNodesInBlock(size_t)
    ///       nodeTag(size_t)
    ///       ...
    ///       x(double) y(double) z(double)
    ///          < u(double; if parametric and entityDim >= 1) >
    ///          < v(double; if parametric and entityDim >= 2) >
    ///          < w(double; if parametric and entityDim == 3) >
    ///       ...
    ///     ...
    ///     $EndNodes
    struct NodeSection
    {
        /// Number of entity blocks, the numEntityBlocks field; blocks.size() after parsing.
        std::size_t num_blocks{};
        /// Total number of nodes over all blocks, the numNodes field.
        std::size_t num_nodes{};
        /// Smallest node tag of the file, the minNodeTag field. Read, not checked against
        /// the tags.
        std::size_t min_tag{};
        /// Largest node tag of the file, the maxNodeTag field. Read, not checked against
        /// the tags.
        std::size_t max_tag{};

        /// The entity blocks in file order.
        std::vector<NodeBlock> blocks;

        /// Empty section: no blocks and all counts 0.
        NodeSection() = default;

        /// Parses the text of a $Nodes section.
        ///
        /// Reads the four header fields and skips to the end of the first line. Then, for each
        /// block, reads the four block fields, numNodesInBlock node tags and numNodesInBlock
        /// coordinate triples x y z. Every field is read with read_number, so outside the
        /// first line one space and one newline separate fields alike.
        ///
        /// \param keword_info  text of the section, from the line after the $Nodes keyword
        ///                     to the $EndNodes keyword
        /// \pre the section has numEntityBlocks blocks. Assumed, not checked.
        /// \throws std::runtime_error when a block has parametric ≠ 0, because parametric
        ///         coordinates are not read.
        /// \throws std::runtime_error from read_number when a field is not a number of its
        ///         type, for instance a node tag outside the range of int or a coordinate
        ///         that is not a double.
        NodeSection(std::string_view keword_info)
        {

            std::size_t char_pos{0};
            auto line_limit = keword_info.find_first_of('\n');

            auto get_number = [&](auto &number)
            {
                return read_number(keword_info, char_pos, number, "$Nodes");
            };

            get_number(num_blocks);
            get_number(num_nodes);
            get_number(min_tag);
            get_number(max_tag);
            char_pos = line_limit + 1;

            // One entity block; the camelCase locals carry the format field names.
            auto parse_entity_block = [&]()
            {
                int entityDim{}, entityTag{}, parametric{};
                std::size_t numNodesInBlock{};
                std::vector<int> nodeTag;
                std::vector<std::array<double, 3>> coordinates;

                get_number(entityDim);
                get_number(entityTag);
                get_number(parametric);
                get_number(numNodesInBlock);
                if (parametric != 0)
                    throw std::runtime_error("mesh::msh::Reader: $Nodes block of entity "
                                             + std::to_string(entityTag)
                                             + " has parametric coordinates, which are not read");

                int node_tag{};
                double x{}, y{}, z{};

                for (std::size_t j = 0; j < numNodesInBlock; ++j)nodeTag.push_back(get_number(node_tag));
                for (std::size_t j = 0; j < numNodesInBlock; ++j)
                {
                    get_number(x);
                    get_number(y);
                    get_number(z);
                    coordinates.push_back({x, y, z});
                }
                blocks.emplace_back(NodeBlock{entityDim, entityTag, parametric, numNodesInBlock, nodeTag, coordinates});
            };
            for (std::size_t i = 0; i < num_blocks; ++i) parse_entity_block();
        };

    };

}  // namespace fall_n::mesh::msh::detail


#endif // GMSH_HSHFILE_NODES_INFO