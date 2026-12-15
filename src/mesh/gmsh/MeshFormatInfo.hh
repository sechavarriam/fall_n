#ifndef GMSH_MSH_FILE_FORMAT_INFO_HH
#define GMSH_MSH_FILE_FORMAT_INFO_HH

/// \file
/// msh::MeshFormatInfo, the parser of the $MeshFormat section of a Gmsh MSH file. The section
/// opens every MSH file and gives the format version, the file type (ASCII or binary) and
/// the data size. msh::detail::Reader requires it and stores it in Reader::format.

#include <string>
#include <fstream>
#include <iostream>
#include <string_view>

#include <cstdlib>
#include <charconv>

#include <array>
#include <map>
#include <vector>

namespace fall_n::mesh::msh {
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

        /// Parses the text of a $MeshFormat section.
        ///
        /// Reads the version from at most the first three characters of the text, then the
        /// file type from the one character after the next separator, then the data size from
        /// the one character after the following separator. A field that does not parse keeps
        /// its default value, and the next field is then read from one character after the
        /// start of the failed one.
        ///
        /// The constructor never throws. It writes a message to std::cerr when a field does
        /// not parse and when the version is lower than 4.1 (an unparsed version counts as
        /// 0.0), and then returns normally, so the caller continues with the values it holds.
        ///
        /// Known limitation: file_type is not checked. A binary file, or a file of a version
        /// other than 4.1, is not rejected here; the section parsers that read the rest of the
        /// file then throw std::runtime_error or misread it.
        ///
        /// \param keword_info  text of the section, from the line after the $MeshFormat keyword
        ///                     to the $EndMeshFormat keyword
        /// \pre the version field has three characters, such as "4.1", and the file-type and
        ///      data-size fields have one digit each, each field followed by one separator.
        ///      Assumed, not checked: a longer field is read only in part.
        MeshFormatInfo(std::string_view keword_info)
        {
            auto pos{keword_info.data()};

            auto [ptr, ec] = std::from_chars(pos, pos + 3, version);
            if (ptr == pos)
            {
                std::cerr << "Error parsing MSH file format version.  " << std::endl;
            }

            if (version < 4.1)
            {
                std::cerr << "Error: Gmsh version must be 4.1 or higher.  " << std::endl;
            }

            pos = ptr + 1; // skip the space character
            auto [ptr2, ec2] = std::from_chars(pos, pos + 1, file_type);
            if (ptr2 == pos)
            {
                std::cerr << "Error parsing MSH file format file type.  " << std::endl;
            }

            pos = ptr2 + 1; // skip the space character
            auto [ptr3, ec3] = std::from_chars(pos, pos + 1, data_size);
            if (ptr3 == pos)
            {
                std::cerr << "Error parsing MSH file format data size.  " << std::endl;
            }
        };
    };


}  // namespace fall_n::mesh::msh







#endif // GMSH_MSH_FILE_FORMAT_INFO_HH