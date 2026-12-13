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
namespace gmsh
{
    class MSHReader
    {
        using MeshFormat          = MeshFormatInfo;
        using PhysicalNames       = std::optional<PhysicalNamesInfo>;
        using Entities            = std::optional<EntitiesInfo>;
        using Nodes               = NodesInfo;
        using Elements            = ElementInfo;

                // https://stackoverflow.com/questions/71882752/c-constexpr-stdarray-of-string-literals
        static constexpr std::array msh_keywords{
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
        MeshFormat          mesh_format_info_;
        PhysicalNames       physical_names_info_;
        Entities            entities_info_;
        Nodes               nodes_info_;
        Elements            elements_info_;
    

        // Position of each keyword in the buffer; npos when the file omits it.
        std::array<std::size_t, msh_keywords.size()> keyword_position_{
            []() {
                std::array<std::size_t, msh_keywords.size()> arr{};
                arr.fill(std::string::npos);
                return arr;
            }()};

        std::string filename_;
        std::string buffer_; // Podría ser un char*

        std::string_view buffer_view_;
        
    public:
        /// Text between the keyword N and its end keyword N + 1, without the
        /// newline after the keyword; std::nullopt when either is missing.
        template <std::size_t N>
        [[nodiscard]] std::optional<std::string_view> view_keyword_info() const
        {
            const std::size_t begin = keyword_position_[N];
            const std::size_t end = keyword_position_[N + 1];
            if (begin == std::string::npos || end == std::string::npos) return std::nullopt;
            const std::size_t pos = begin + std::string_view{msh_keywords[N]}.size() + 1;
            if (end < pos) return std::nullopt;
            return buffer_view_.substr(pos, end - pos);
        }

        /// A required section, or std::runtime_error naming the file.
        template <std::size_t N>
        [[nodiscard]] std::string_view required_section() const
        {
            if (const auto text = view_keyword_info<N>()) return *text;
            throw std::runtime_error("MSHReader: section " + std::string{msh_keywords[N]}
                                     + " missing in '" + filename_ + "'");
        }

        [[nodiscard]] std::string_view view_MeshFormat() const { return required_section<0>(); }
        [[nodiscard]] auto view_PhysicalNames() const { return view_keyword_info<2>(); }
        [[nodiscard]] auto view_Entities() const { return view_keyword_info<4>(); }
        [[nodiscard]] std::string_view view_Nodes() const { return required_section<8>(); }
        [[nodiscard]] std::string_view view_Elements() const { return required_section<10>(); }

        MSHReader(std::string_view filename) : filename_(filename)
        {
            // https://stackoverflow.com/questions/18398167/how-to-copy-a-txt-file-to-a-char-array-in-c
            std::ifstream in(filename_);
            if (!in) {
                throw std::runtime_error(
                    "MSHReader: cannot open file '" + std::string(filename_) + "'");
            }

            buffer_ = std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

            std::size_t i = 0;
            for (auto const &keyword : msh_keywords)
            {                                            // TODO: factor into a set_positions() helper.
                std::size_t pos = buffer_.find(keyword); // Could exploit the keyword order to be more efficient.
                if (pos != std::string::npos) keyword_position_[i] = pos;
                ++i;
            }
            buffer_view_ = std::string_view(buffer_.data());

            mesh_format_info_ = MeshFormat(view_MeshFormat());
            if (const auto text = view_PhysicalNames()) physical_names_info_.emplace(*text);
            if (const auto text = view_Entities()) entities_info_.emplace(*text);
            nodes_info_ = Nodes(view_Nodes());
            elements_info_ = Elements(view_Elements());

        };
    };

};// namespace gmsh

#endif // FALL_N_READ_GMSH
