#pragma once

/// \file
/// msh::detail::MeshFormatInfo, the parser of the $MeshFormat section of a Gmsh MSH file. The section
/// opens every MSH file and gives the format version, the file type (ASCII or binary) and
/// the data size. msh::detail::Reader requires it and stores it in Reader::format.

#include <string>
#include <fstream>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mesh/msh/detail/read_number.hh>

namespace fall_n::mesh::msh::detail {
    /// Contents of the $MeshFormat section: format version, file type and data size.
    ///
    /// Layout of the section in the MSH 4.1 format:
    ///
    ///     $MeshFormat
    ///     version(ASCII double; 4.1) file-type(ASCII int; 0 for ASCII, 1 for binary)
    ///       data-size(ASCII int; sizeof(size_t))
    ///     < int with value one; only in binary mode, to detect the byte order >
    ///     $EndMeshFormat
    ///
    /// A default-constructed object holds version = 0.0, file_type = −1 and data_size = −1,
    /// values that no file contains and that mark the section as not read.
    struct MeshFormatInfo
    {
        /// Format version, the version field: 4.1 for the files this reader supports.
        double version{0.0};
        /// File type, the file-type field: 0 for ASCII, 1 for binary; −1 when not read.
        int file_type{-1};
        /// The data-size field: sizeof(size_t) of the writer in bytes; −1 when not read.
        /// The ASCII reader does not use it.
        int data_size{-1};

        /// Section not read: version 0.0, file_type −1 and data_size −1.
        MeshFormatInfo() = default;

        /// Parses the text of a $MeshFormat section and checks that the reader can read the file.
        ///
        /// Reads the version, the file type and the data size with read_number, so each field
        /// must be one number followed by one separator.
        ///
        /// \param text  text of the section, from the line after the $MeshFormat keyword
        ///              to the $EndMeshFormat keyword
        /// \throws fall_n::Error of kind input from read_number when a field is not a number;
        ///         of kind unsupported when the version is not 4.x with x ≥ 1 (the reader reads
        ///         MSH 4.1) or when file_type is not 0, because the reader reads only the ASCII
        ///         form of the format.
        MeshFormatInfo(std::string_view text)
        {
            std::size_t char_pos{0};
            detail::read_number(text, char_pos, version, "$MeshFormat");
            detail::read_number(text, char_pos, file_type, "$MeshFormat");
            detail::read_number(text, char_pos, data_size, "$MeshFormat");

            if (!(version >= 4.1 && version < 5.0))
                throw Error{ErrorKind::unsupported,
                    "fall_n::mesh::msh::GmshDomainBuilder: MSH format version "
                    + std::to_string(version) + " is not read; save the mesh in MSH 4.1"};
            if (file_type != 0)
                throw Error{ErrorKind::unsupported,
                    "fall_n::mesh::msh::GmshDomainBuilder: binary MSH files are not read; "
                    "save the mesh in ASCII form"};
        }
    };


}  // namespace fall_n::mesh::msh::detail
