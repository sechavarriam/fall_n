#ifndef FALL_N_READ_GMSH
#define FALL_N_READ_GMSH

// =============================================================================
//  ReadGmsh.hh — Gmsh MSH 4.1 ASCII reader
// =============================================================================
//
//  Reads a Gmsh MSH file (format 4.1, ASCII) into typed section views and
//  builds a Domain. Each MSH section has its own info struct
//  (MeshFormatInfo, PhysicalNamesInfo, EntitiesInfo, NodesInfo, ElementInfo,
//  ...); the reader locates the section keywords and hands each block to its
//  parser. Binary MSH and legacy MSH 2.x are not supported.
//
//  $MeshFormat, $Nodes and $Elements are required: a file without one of
//  them is rejected with std::runtime_error. $PhysicalNames and $Entities
//  are optional and stay empty (std::nullopt) when the file omits them.
//
// =============================================================================

#include <string>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>
#include <optional>

#include "../Mesh.hh"
#include "../../domain/Domain.hh"

#include "GmshElementTypes.hh"
#include "MeshFormatInfo.hh"
#include "PhysicalNamesInfo.hh"
#include "EntitiesInfo.hh"
#include "NodesInfo.hh"
#include "ElementInfo.hh"

// namespace mesh {
namespace fall_n::mesh::msh::detail {
    class Reader
    {
        using MeshFormat          = MeshFormatInfo;
        using PhysicalNames       = std::optional<NameSection>;
        using Entities            = std::optional<EntitySection>;
        using Nodes               = NodeSection;
        using Elements            = ElementSection;

                // https://stackoverflow.com/questions/71882752/c-constexpr-stdarray-of-string-literals
        static constexpr std::array keywords{
            "$MeshFormat",             // 0  //required always
            "$EndMeshFormat",          // 1  //required always
            "$PhysicalNames",          // 2
            "$EndPhysicalNames",       // 3
            "$Entities",               // 4
            "$EndEntities",            // 5
            "$PartitionedEntities",    // 6
            "$EndPartitionedEntities", // 7
            "$Nodes",                  // 8  //required always
            "$EndNodes",               // 9  //required always
            "$Elements",               // 10 //required always
            "$EndElements",            // 11 //required always
            "$Periodic",               // 12
            "$EndPeriodic",            // 13
            "$GhostElements",          // 14
            "$EndGhostElements",       // 15
            "$Parametrizations",       // 16
            "$EndParametrizations",    // 17
            "$NodeData",               // 18
            "$EndNodeData",            // 19
            "$ElementData",            // 20
            "$EndElementData",         // 21
            "$ElementNodeData",        // 22
            "$EndElementNodeData",     // 23
            "$InterpolationScheme",    // 24
            "$EndInterpolationScheme"  // 25
        };

    public:
        MeshFormat          format;
        PhysicalNames       names;
        Entities            entities;
        Nodes               nodes;
        Elements            elements;
    

        // Position of each keyword in the buffer; npos when the file omits it.
        std::array<std::size_t, keywords.size()> keyword_position_{
            []() {
                std::array<std::size_t, keywords.size()> arr{};
                arr.fill(std::string::npos);
                return arr;
            }()};

        std::string path_;
        std::string text_; // Podría ser un char*

    private:
        /// Text between the keyword N and its end keyword N + 1, without the
        /// newline after the keyword; std::nullopt when either is missing.
        template <std::size_t N>
        [[nodiscard]] std::optional<std::string_view> view_keyword_info() const
        {
            const std::size_t begin = keyword_position_[N];
            const std::size_t end = keyword_position_[N + 1];
            if (begin == std::string::npos || end == std::string::npos) return std::nullopt;
            const std::size_t pos = begin + std::string_view{keywords[N]}.size() + 1;
            if (end < pos) return std::nullopt;
            return std::string_view{text_}.substr(pos, end - pos);
        }

        /// A required section, or std::runtime_error naming the file.
        template <std::size_t N>
        [[nodiscard]] std::string_view required_section() const
        {
            if (const auto text = view_keyword_info<N>()) return *text;
            throw std::runtime_error("MSHReader: section " + std::string{keywords[N]}
                                     + " missing in '" + path_ + "'");
        }

    public:
        Reader(std::string_view filename) : path_(filename)
        {
            // https://stackoverflow.com/questions/18398167/how-to-copy-a-txt-file-to-a-char-array-in-c
            std::ifstream in(path_);
            if (!in) {
                throw std::runtime_error(
                    "MSHReader: cannot open file '" + std::string(path_) + "'");
            }

            text_ = std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

            std::size_t i = 0;
            for (auto const &keyword : keywords)
            {                                            // TODO: factor into a set_positions() helper.
                std::size_t pos = text_.find(keyword); // Could exploit the keyword order to be more efficient.
                if (pos != std::string::npos) keyword_position_[i] = pos;
                ++i;
            }

            format = MeshFormat(required_section<0>());
            if (const auto text = view_keyword_info<2>()) names.emplace(*text);
            if (const auto text = view_keyword_info<4>()) entities.emplace(*text);
            nodes = Nodes(required_section<8>());
            elements = Elements(required_section<10>());

        };
    };

};// namespace gmsh

#endif // FALL_N_READ_GMSH
