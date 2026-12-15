#ifndef GMSH_HSHFILE_NODES_INFO
#define GMSH_HSHFILE_NODES_INFO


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

#include "ReadNumber.hh"

namespace fall_n::mesh::msh::detail {
    /*
$Nodes
  numEntityBlocks(size_t) numNodes(size_t)
    minNodeTag(size_t) maxNodeTag(size_t)
  entityDim(int) entityTag(int) parametric(int; 0 or 1)
    numNodesInBlock(size_t)
    nodeTag(size_t)
    ...
    x(double) y(double) z(double)
       < u(double; if parametric and entityDim >= 1) >
       < v(double; if parametric and entityDim >= 2) >
       < w(double; if parametric and entityDim == 3) >
    ...
  ...
$EndNodes
*/
    struct NodeBlock
    {
        int entity_dim{}, entity_tag{}, parametric{};
        std::size_t num_nodes{};

        std::vector<int> tags;
        std::vector<std::array<double, 3>> coordinates; // This should be another struct or tuple if parametric is allowed
    };

    struct NodeSection
    {
        std::size_t num_blocks{};
        std::size_t num_nodes{};
        std::size_t min_tag{};
        std::size_t max_tag{};

        std::vector<NodeBlock> blocks;

        //default constructor
        NodeSection() = default;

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
                //entityBlocks.emplace_back(std::move(NodeBlock{entityDim, entityTag, parametric, numNodesInBlock, nodeTag, coordinates}));
                blocks.emplace_back(NodeBlock{entityDim, entityTag, parametric, numNodesInBlock, nodeTag, coordinates});
            };
            for (std::size_t i = 0; i < num_blocks; ++i) parse_entity_block();
        };
        
    };

}  // namespace fall_n::mesh::msh::detail


#endif // GMSH_HSHFILE_NODES_INFO