// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::vtk::detail::write_data, the one call of the library to a VTK XML writer.

#include <format>
#include <string>
#include <string_view>

#include <vtkDataObject.h>
#include <vtkErrorCode.h>
#include <vtkXMLWriter.h>

#include <fall_n/Error.hh>
#include <fall_n/io/detail/output_file.hh>

namespace fall_n::io::vtk::detail {

/// Writes a data set in ASCII with a VTK XML writer. Creates the folder of the file.
///
/// `vtkXMLWriter::Write` returns 1 also when the file cannot be opened, so the outcome is read
/// from the error code of the writer.
///
/// \param xml       writer of the type of the data set
/// \param data      data set to write (not owned)
/// \param filename  path of the file; an existing file is replaced
/// \param writer    qualified name of the function or class that writes, which starts the message
/// \throws fall_n::Error of kind io when the folder cannot be created or the file cannot be
///         written
inline void write_data(vtkXMLWriter& xml,
                       vtkDataObject* data,
                       const std::string& filename,
                       std::string_view writer)
{
    io::detail::make_folder(filename, writer);
    xml.SetFileName(filename.c_str());
    xml.SetInputData(data);
    xml.SetDataModeToAscii();
    xml.Write();
    if (const unsigned long code = xml.GetErrorCode(); code != vtkErrorCode::NoError) {
        throw Error{ErrorKind::io, std::format("{}: cannot write '{}': {}", writer, filename,
                                               vtkErrorCode::GetStringFromErrorCode(code))};
    }
}

} // namespace fall_n::io::vtk::detail
