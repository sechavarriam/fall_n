#pragma once

/// \file
/// msh::detail::Reader, the reader of a Gmsh MSH 4.1 ASCII file. It loads the file, locates
/// the section keywords and parses $MeshFormat, $PhysicalNames, $Entities, $Nodes and
/// $Elements into msh::detail::MeshFormatInfo, msh::detail::NameSection, msh::detail::EntitySection,
/// msh::detail::NodeSection and msh::detail::ElementSection. It builds no Domain;
/// msh::GmshDomainBuilder does that from its result.

#include <string>
#include <fstream>
#include <iostream>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>
#include <optional>

#include <fall_n/Error.hh>
#include <fall_n/mesh/Plex.hh>
#include <fall_n/Domain.hh>

#include <fall_n/mesh/msh/CellType.hh>
#include <fall_n/mesh/msh/detail/FormatSection.hh>
#include <fall_n/mesh/msh/detail/NameSection.hh>
#include <fall_n/mesh/msh/detail/EntitySection.hh>
#include <fall_n/mesh/msh/detail/NodeSection.hh>
#include <fall_n/mesh/msh/detail/ElementSection.hh>

namespace fall_n::mesh::msh::detail {
    /// Reader of a Gmsh MSH 4.1 ASCII file into one parsed object per section.
    ///
    /// The constructor reads the whole file into text_, records in keyword_position_ where
    /// each section keyword of the format first occurs, and parses five sections:
    /// - $MeshFormat into format (required);
    /// - $PhysicalNames into names (optional, std::nullopt when absent);
    /// - $Entities into entities (optional, std::nullopt when absent);
    /// - $Nodes into nodes (required);
    /// - $Elements into elements (required).
    ///
    /// The text of a section runs from the line after its keyword to its end keyword. The
    /// other sections of the format ($PartitionedEntities, $Periodic, $GhostElements,
    /// $Parametrizations, $NodeData, $ElementData, $ElementNodeData and $InterpolationScheme)
    /// are located but not parsed.
    ///
    /// Only the ASCII form of MSH 4.1 is read: msh::detail::MeshFormatInfo throws fall_n::Error
    /// of kind unsupported for a binary file or another version.
    ///
    /// Known limitation: each keyword is found by a plain text search from the start of the
    /// file, so a keyword string inside a physical name that precedes the section misleads it.
    ///
    /// The reader drops every carriage return of the file, so CRLF and LF line ends read alike
    /// on every platform.
    class Reader
    {
        /// Parsed $MeshFormat section.
        using MeshFormat          = MeshFormatInfo;
        /// Parsed $PhysicalNames section, std::nullopt when the file has none.
        using PhysicalNames       = std::optional<NameSection>;
        /// Parsed $Entities section, std::nullopt when the file has none.
        using Entities            = std::optional<EntitySection>;
        /// Parsed $Nodes section.
        using Nodes               = NodeSection;
        /// Parsed $Elements section.
        using Elements            = ElementSection;

        /// Section keywords of the MSH 4.1 format: each opening keyword at an even index N is
        /// followed by its end keyword at N + 1.
        ///
        /// section_text<N> and required_section<N> take N from this table: 0 is
        /// $MeshFormat, 2 $PhysicalNames, 4 $Entities, 8 $Nodes and 10 $Elements.
        static constexpr std::array keywords{
            "$MeshFormat",             // 0, required
            "$EndMeshFormat",          // 1, required
            "$PhysicalNames",          // 2
            "$EndPhysicalNames",       // 3
            "$Entities",               // 4
            "$EndEntities",            // 5
            "$PartitionedEntities",    // 6
            "$EndPartitionedEntities", // 7
            "$Nodes",                  // 8, required
            "$EndNodes",               // 9, required
            "$Elements",               // 10, required
            "$EndElements",            // 11, required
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
        /// The $MeshFormat section: format version, file type and data size.
        MeshFormat          format;
        /// The $PhysicalNames section: dimension, tag and name of each physical group;
        /// std::nullopt when the file has no such section.
        PhysicalNames       names;
        /// The $Entities section: points, curves, surfaces and volumes with their physical
        /// tags; std::nullopt when the file has no such section.
        Entities            entities;
        /// The $Nodes section: node tags and coordinates, by entity block.
        Nodes               nodes;
        /// The $Elements section: element type, element tags and node tags, by entity block.
        Elements            elements;


        /// Offset in text_ of the first occurrence of each keyword of keywords.
        ///
        /// Entry i belongs to keywords[i]; it is std::string::npos when the file does not
        /// contain that keyword.
        std::array<std::size_t, keywords.size()> keyword_position_{
            []() {
                std::array<std::size_t, keywords.size()> arr{};
                arr.fill(std::string::npos);
                return arr;
            }()};

        /// Path of the file as given to the constructor; the error messages quote it.
        std::string path_;
        /// The whole content of the file, as read by a text-mode std::ifstream. The section
        /// views that the parsers receive point into it.
        std::string text_;

    private:
        /// Text of section N, or std::nullopt when keyword N or N + 1 is missing.
        ///
        /// The text starts one character after keyword N, which skips the newline of an LF
        /// keyword line, and ends where keyword N + 1 starts.
        ///
        /// \tparam N  index of an opening keyword in keywords
        /// \return a view into text_; std::nullopt when keyword N or keyword N + 1 is absent,
        ///         or when keyword N + 1 starts before the text of section N would start
        /// \pre N + 1 < keywords.size(). Assumed, not checked.
        template <std::size_t N>
        [[nodiscard]] std::optional<std::string_view> section_text() const
        {
            const std::size_t begin = keyword_position_[N];
            const std::size_t end = keyword_position_[N + 1];
            if (begin == std::string::npos || end == std::string::npos) return std::nullopt;
            const std::size_t pos = begin + std::string_view{keywords[N]}.size() + 1;
            if (end < pos) return std::nullopt;
            return std::string_view{text_}.substr(pos, end - pos);
        }

        /// Text of the required section N.
        ///
        /// \tparam N  index of an opening keyword in keywords
        /// \return the view that section_text<N> returns
        /// \throws fall_n::Error of kind input when section_text<N> returns std::nullopt, that is
        ///         when the file lacks keyword N or its end keyword N + 1. The message names
        ///         the keyword and the file.
        template <std::size_t N>
        [[nodiscard]] std::string_view required_section() const
        {
            if (const auto text = section_text<N>()) return *text;
            throw Error{ErrorKind::input,
                "fall_n::mesh::msh::GmshDomainBuilder: section " + std::string{keywords[N]}
                + " missing in '" + path_ + "'"};
        }

    public:
        /// Reads and parses the MSH file at `filename`.
        ///
        /// \param filename  path of the MSH file, absolute or relative to the working directory
        /// \post format, nodes and elements hold the parsed sections; names and entities hold
        ///       theirs when the file has them and std::nullopt otherwise.
        /// \throws fall_n::Error of kind io when the file cannot be opened; of kind input when
        ///         $MeshFormat, $Nodes or $Elements, or its end keyword, is missing, when a
        ///         section parser meets a malformed number (read_number), and when
        ///         msh::detail::NameSection meets a record without a quoted name; of kind
        ///         unsupported when msh::detail::MeshFormatInfo meets a version other than 4.x
        ///         with x ≥ 1 or a binary file, and when msh::detail::NodeSection meets a
        ///         parametric block.
        Reader(std::string_view filename) : path_(filename)
        {
            std::ifstream in(path_);
            if (!in) {
                throw Error{ErrorKind::io,
                    "fall_n::mesh::msh::GmshDomainBuilder: cannot open file '"
                    + std::string(path_) + "'"};
            }

            text_ = std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            // Carriage returns are dropped, so a file with CRLF line ends reads like one with
            // LF ends whatever the platform's text mode does.
            std::erase(text_, '\r');

            // First occurrence of each keyword; a keyword the file lacks keeps npos.
            std::size_t i = 0;
            for (auto const &keyword : keywords)
            {
                std::size_t pos = text_.find(keyword);
                if (pos != std::string::npos) keyword_position_[i] = pos;
                ++i;
            }

            format = MeshFormat(required_section<0>());
            if (const auto text = section_text<2>()) names.emplace(*text);
            if (const auto text = section_text<4>()) entities.emplace(*text);
            nodes = Nodes(required_section<8>());
            elements = Elements(required_section<10>());

        };
    };

}  // namespace fall_n::mesh::msh::detail
