// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::vtk::CurveWriter, which writes sampled constitutive curves (io::vtk::Curve, a named
/// series of mat::CurveSample) as VTK tables (.vtt), VTK polylines (.vtp), a multiblock of
/// polylines (.vtm) or CSV, and as a chart bundle of tables with a CSV index and a ParaView
/// script; and curve_csv_schema, the layout id of its CSV files. VTK data model of
/// [vtkBook].

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <vtkCellArray.h>
#include <vtkDoubleArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkTable.h>
#include <vtkXMLPolyDataWriter.h>
#include <vtkXMLTableWriter.h>

#include <fall_n/Error.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/io/vtk/legend.hh>

namespace fall_n::io::vtk {

/// Version id of the layout of the CSV files of CurveWriter: the series table, with the columns
/// x_name, y_name, step and path_parameter, and the index of a bundle, with the columns name,
/// file, abscissa, ordinate and num_samples. The number after the slash grows when a column
/// name or meaning changes. The files do not carry the id; tests/data/schema.txt lists it.
inline constexpr std::string_view curve_csv_schema{"fall_n.csv.curve/1"};

/// A named series of samples of a constitutive curve, with the names of its two axes.
///
/// Every file of a series has the arrays or columns x_name and y_name (the abscissa and
/// ordinate of the samples), step and path_parameter.
struct Curve {
    /// Name of the series; in the file names of a bundle, each character outside
    /// [A-Za-z0-9_-] becomes '_'.
    std::string name;
    std::string x_name{"strain"};          ///< name of the abscissa array and column
    std::string y_name{"stress"};          ///< name of the ordinate array and column
    std::vector<mat::CurveSample> samples; ///< the samples, in path order
};

namespace detail {

/// Empty double array with one component, named name.
inline vtkSmartPointer<vtkDoubleArray> make_curve_array(std::string_view name)
{
    auto arr = vtkSmartPointer<vtkDoubleArray>::New();
    arr->SetName(std::string(name).c_str());
    arr->SetNumberOfComponents(1);
    return arr;
}

/// Copy of name with each character outside [A-Za-z0-9_-] replaced by '_', for file names.
inline std::string sanitize_curve_name(std::string_view name)
{
    std::string out;
    out.reserve(name.size());
    for (const char ch : name) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
            ch == '_' || ch == '-') {
            out.push_back(ch);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

/// Copy of value with the five XML special characters replaced by their entities, for an
/// attribute value.
inline std::string escape_curve_xml(std::string_view value)
{
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
        case '&':
            out += "&amp;";
            break;
        case '"':
            out += "&quot;";
            break;
        case '\'':
            out += "&apos;";
            break;
        case '<':
            out += "&lt;";
            break;
        case '>':
            out += "&gt;";
            break;
        default:
            out.push_back(ch);
            break;
        }
    }
    return out;
}

/// Copy of value escaped for a double-quoted Python string literal: backslash, double quote,
/// newline, carriage return and tab.
inline std::string escape_python(std::string_view value)
{
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            out.push_back(ch);
            break;
        }
    }
    return out;
}

/// Polyline of a series: one point (abscissa, ordinate, 0) per sample, joined by one line
/// cell, with the point arrays x_name, y_name, step and path_parameter, y_name as the active
/// scalars, and the field-data "schema" curve_schema_id. An empty series gives a data set
/// without points or cells.
inline vtkSmartPointer<vtkPolyData> curve_line(const Curve& series)
{
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    auto points = vtkSmartPointer<vtkPoints>::New();
    auto lines = vtkSmartPointer<vtkCellArray>::New();

    auto abscissa = make_curve_array(series.x_name);
    auto ordinate = make_curve_array(series.y_name);
    auto step = make_curve_array("step");
    auto path_parameter = make_curve_array("path_parameter");

    for (const auto& sample : series.samples) {
        points->InsertNextPoint(sample.abscissa, sample.ordinate, 0.0);
        abscissa->InsertNextValue(sample.abscissa);
        ordinate->InsertNextValue(sample.ordinate);
        step->InsertNextValue(static_cast<double>(sample.step));
        path_parameter->InsertNextValue(sample.path_parameter);
    }

    if (!series.samples.empty()) {
        lines->InsertNextCell(static_cast<vtkIdType>(series.samples.size()));
        for (vtkIdType i = 0; i < static_cast<vtkIdType>(series.samples.size()); ++i) {
            lines->InsertCellPoint(i);
        }
    }

    poly->SetPoints(points);
    poly->SetLines(lines);
    poly->GetPointData()->AddArray(abscissa);
    poly->GetPointData()->AddArray(ordinate);
    poly->GetPointData()->AddArray(step);
    poly->GetPointData()->AddArray(path_parameter);
    poly->GetPointData()->SetActiveScalars(series.y_name.c_str());
    add_schema(poly->GetFieldData(), curve_schema_id);
    return poly;
}

/// Table of a series: the columns x_name, y_name, step and path_parameter, one row per
/// sample, and the field-data "schema" curve_schema_id.
inline vtkSmartPointer<vtkTable> curve_table(const Curve& series)
{
    auto table = vtkSmartPointer<vtkTable>::New();
    auto abscissa = make_curve_array(series.x_name);
    auto ordinate = make_curve_array(series.y_name);
    auto step = make_curve_array("step");
    auto path_parameter = make_curve_array("path_parameter");

    for (const auto& sample : series.samples) {
        abscissa->InsertNextValue(sample.abscissa);
        ordinate->InsertNextValue(sample.ordinate);
        step->InsertNextValue(static_cast<double>(sample.step));
        path_parameter->InsertNextValue(sample.path_parameter);
    }

    table->AddColumn(abscissa);
    table->AddColumn(ordinate);
    table->AddColumn(step);
    table->AddColumn(path_parameter);
    add_schema(table->GetFieldData(), curve_schema_id);
    return table;
}

/// Writes each named polyline to the ASCII sidecar `<stem>_<name>.vtp` next to filename, then
/// the multiblock index filename (.vtm) that lists the sidecars in order; stem is the file
/// name of filename without extension, and name is sanitized as in
/// sanitize_curve_name. Creates the directory.
///
/// \param filename  path of the .vtm index
/// \param blocks    (name, polyline) pairs, in block order
/// \throws fall_n::Error of kind io when the index cannot be opened
inline void
write_curve_blocks(const std::string& filename,
                   std::span<const std::pair<std::string, vtkSmartPointer<vtkPolyData>>> blocks)
{
    namespace fs = std::filesystem;

    const fs::path vtm_path{filename};
    if (!vtm_path.parent_path().empty()) {
        fs::create_directories(vtm_path.parent_path());
    }

    const std::string stem = vtm_path.stem().string();

    for (const auto& [name, poly] : blocks) {
        const fs::path sidecar =
            vtm_path.parent_path() / (stem + "_" + sanitize_curve_name(name) + ".vtp");
        vtkNew<vtkXMLPolyDataWriter> writer;
        writer->SetFileName(sidecar.string().c_str());
        writer->SetInputData(poly);
        writer->SetDataModeToAscii();
        writer->Write();
    }

    std::ofstream vtm(filename);
    if (!vtm) {
        throw Error{ErrorKind::io,
                    "fall_n::io::vtk::CurveWriter: failed to open '" + filename + "' for writing."};
    }

    vtm << "<?xml version=\"1.0\"?>\n";
    vtm << "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" "
           "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n";
    vtm << "  <vtkMultiBlockDataSet>\n";
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& [name, _poly] = blocks[i];
        const std::string sidecar = stem + "_" + sanitize_curve_name(name) + ".vtp";
        vtm << "    <DataSet index=\"" << i << "\" name=\"" << escape_curve_xml(name)
            << "\" file=\"" << escape_curve_xml(sidecar) << "\"/>\n";
    }
    vtm << "  </vtkMultiBlockDataSet>\n";
    vtm << "</VTKFile>\n";
}

/// Writes a series as CSV with the header `<x_name>,<y_name>,step,path_parameter` and one row
/// per sample. Creates the directory. Known limitation: the values are written with the
/// default precision of the stream, six significant digits.
///
/// \param series    the series to write
/// \param filename  path of the CSV file
/// \throws fall_n::Error of kind io when the file cannot be opened
inline void write_table(const Curve& series, const std::filesystem::path& filename)
{
    if (!filename.parent_path().empty()) {
        std::filesystem::create_directories(filename.parent_path());
    }

    std::ofstream out(filename);
    if (!out) {
        throw Error{ErrorKind::io, "fall_n::io::vtk::CurveWriter: failed to open '" +
                                       filename.string() + "' for writing."};
    }

    out << series.x_name << "," << series.y_name << ",step,path_parameter\n";
    for (const auto& sample : series.samples) {
        out << sample.abscissa << "," << sample.ordinate << "," << sample.step << ","
            << sample.path_parameter << "\n";
    }
}

/// Writes the index of a bundle: the header `name,file,abscissa,ordinate,num_samples` and one
/// row per series with its name, its table `<stem>_<name>.vtt`, x_name, y_name and the number
/// of samples. Creates the directory.
///
/// \param series    the series of the bundle, in row order
/// \param filename  path of the index
/// \param stem      stem of the bundle file names
/// \throws fall_n::Error of kind io when the file cannot be opened
inline void write_curve_index(std::span<const Curve> series,
                              const std::filesystem::path& filename,
                              std::string_view stem)
{
    if (!filename.parent_path().empty()) {
        std::filesystem::create_directories(filename.parent_path());
    }

    std::ofstream out(filename);
    if (!out) {
        throw Error{ErrorKind::io, "fall_n::io::vtk::CurveWriter: failed to open '" +
                                       filename.string() + "' for writing."};
    }

    out << "name,file,abscissa,ordinate,num_samples\n";
    for (const auto& entry : series) {
        const auto sidecar = std::string(stem) + "_" + sanitize_curve_name(entry.name) + ".vtt";
        out << entry.name << "," << sidecar << "," << entry.x_name << "," << entry.y_name << ","
            << entry.samples.size() << "\n";
    }
}

/// Writes a ParaView Python script that opens the table `<stem>_<name>.vtt` of every series,
/// from the directory of the script, and shows all of them in one XYChartView with x_name on
/// the horizontal axis and y_name as the plotted series. The script runs in the Python shell
/// of ParaView or with pvpython. Creates the directory.
///
/// \param series    the series of the bundle
/// \param filename  path of the script
/// \param stem      stem of the bundle file names
/// \throws fall_n::Error of kind io when the file cannot be opened
inline void write_chart(std::span<const Curve> series,
                        const std::filesystem::path& filename,
                        std::string_view stem)
{
    if (!filename.parent_path().empty()) {
        std::filesystem::create_directories(filename.parent_path());
    }

    std::ofstream out(filename);
    if (!out) {
        throw Error{ErrorKind::io, "fall_n::io::vtk::CurveWriter: failed to open '" +
                                       filename.string() + "' for writing."};
    }

    out << "# Auto-generated ParaView helper for constitutive curves.\n";
    out << "# Run from ParaView with Tools -> Python Shell -> Run Script,\n";
    out << "# or with pvpython " << filename.filename().string() << "\n";
    out << "from pathlib import Path\n";
    out << "from paraview.simple import *\n\n";
    out << "base_dir = Path(__file__).resolve().parent\n";
    out << "curves = [\n";
    for (const auto& entry : series) {
        const auto sidecar = std::string(stem) + "_" + sanitize_curve_name(entry.name) + ".vtt";
        out << "    {\n";
        out << "        \"name\": \"" << escape_python(entry.name) << "\",\n";
        out << "        \"file\": \"" << escape_python(sidecar) << "\",\n";
        out << "        \"x\": \"" << escape_python(entry.x_name) << "\",\n";
        out << "        \"y\": \"" << escape_python(entry.y_name) << "\",\n";
        out << "    },\n";
    }
    out << "]\n\n";
    out << "layout = GetLayout()\n";
    out << "if layout is None:\n";
    out << "    layout = CreateLayout(name='Constitutive Curves')\n\n";
    out << "view = CreateView('XYChartView')\n";
    out << "AssignViewToLayout(view=view, layout=layout, hint=0)\n";
    out << "SetActiveView(view)\n";
    out << "view.ViewSize = [1200, 800]\n\n";
    out << "for curve in curves:\n";
    out << "    reader = OpenDataFile(str(base_dir / curve['file']))\n";
    out << "    RenameSource(curve['name'], reader)\n";
    out << "    display = Show(reader, view, 'XYChartRepresentation')\n";
    out << "    if hasattr(display, 'UseIndexForXAxis'):\n";
    out << "        display.UseIndexForXAxis = 0\n";
    out << "    if hasattr(display, 'XArrayName'):\n";
    out << "        display.XArrayName = curve['x']\n";
    out << "    if hasattr(display, 'SeriesVisibility'):\n";
    out << "        display.SeriesVisibility = [curve['y']]\n";
    out << "    if hasattr(display, 'SeriesLabel'):\n";
    out << "        display.SeriesLabel = [curve['y'], curve['name']]\n\n";
    out << "RenderAllViews()\n";
}

} // namespace detail

/// Writer of constitutive curves to VTK and CSV files. It holds no state.
///
/// Known limitation: the VTK files are written by the XML writers of VTK, whose failures are
/// not reported to the caller.
class CurveWriter {
public:
    /// Writes one series in the format given by the extension of filename: `.vtt` a VTK XML
    /// table (detail::curve_table), `.vtp` a VTK XML polyline (detail::curve_line), both in
    /// ASCII, or `.csv` a CSV table (detail::write_table). Creates the directory.
    ///
    /// \param series    the series to write
    /// \param filename  path of the file, with one of the three extensions
    /// \throws fall_n::Error of kind input for another extension, and of kind io when the CSV
    ///         cannot be opened
    void write(const Curve& series, const std::string& filename) const
    {
        namespace fs = std::filesystem;
        const fs::path path{filename};
        if (!path.parent_path().empty()) {
            fs::create_directories(path.parent_path());
        }
        const auto ext = path.extension().string();

        if (ext == ".vtp") {
            auto poly = detail::curve_line(series);
            vtkNew<vtkXMLPolyDataWriter> writer;
            writer->SetFileName(filename.c_str());
            writer->SetInputData(poly);
            writer->SetDataModeToAscii();
            writer->Write();
            return;
        }

        if (ext == ".vtt") {
            auto table = detail::curve_table(series);
            vtkNew<vtkXMLTableWriter> writer;
            writer->SetFileName(filename.c_str());
            writer->SetInputData(table);
            writer->SetDataModeToAscii();
            writer->Write();
            return;
        }

        if (ext == ".csv") {
            detail::write_table(series, path);
            return;
        }

        throw Error{ErrorKind::input,
                    "fall_n::io::vtk::CurveWriter::write: unsupported curve extension '" + ext +
                        "'. Use .vtt, .vtp or .csv."};
    }

    /// Writes every series as a polyline sidecar `<stem>_<name>.vtp` and the multiblock index
    /// filename (.vtm) that lists them (detail::write_curve_blocks).
    ///
    /// A geometric export, for drawing the curves as polylines in a 3D view; write_all writes
    /// the tables that a 2D chart reads.
    ///
    /// \param series    the series to write
    /// \param filename  path of the .vtm index
    /// \throws fall_n::Error of kind io when the index cannot be opened
    void write_multiblock(const std::vector<Curve>& series, const std::string& filename) const
    {
        std::vector<std::pair<std::string, vtkSmartPointer<vtkPolyData>>> blocks;
        blocks.reserve(series.size());
        for (const auto& entry : series) {
            blocks.emplace_back(entry.name, detail::curve_line(entry));
        }
        detail::write_curve_blocks(filename, blocks);
    }

    /// Writes a chart bundle: one VTK table `<stem>_<name>.vtt` per series, the index
    /// `<stem>_index.csv` (detail::write_curve_index) and the ParaView script
    /// `<stem>_paraview_chart.py` (detail::write_chart), all in the directory of
    /// filename_prefix.
    ///
    /// stem is the file name of filename_prefix without its extension, and name is sanitized
    /// as in detail::sanitize_curve_name. A vtkTable is the data of a 2D chart, and the
    /// script rebuilds the XYChartView inside ParaView.
    ///
    /// \param series           the series to write
    /// \param filename_prefix  directory and stem of the bundle, such as "out/steel_protocol"
    /// \throws fall_n::Error of kind io when the index or the script cannot be opened
    void write_all(const std::vector<Curve>& series, const std::string& filename_prefix) const
    {
        namespace fs = std::filesystem;
        fs::path prefix{filename_prefix};
        const fs::path directory = prefix.parent_path();
        const std::string stem =
            prefix.has_extension() ? prefix.stem().string() : prefix.filename().string();

        if (!directory.empty()) {
            fs::create_directories(directory);
        }

        for (const auto& entry : series) {
            const fs::path sidecar =
                directory / (stem + "_" + detail::sanitize_curve_name(entry.name) + ".vtt");
            write(entry, sidecar.string());
        }

        detail::write_curve_index(series, directory / (stem + "_index.csv"), stem);
        detail::write_chart(series, directory / (stem + "_paraview_chart.py"), stem);
    }
};

} // namespace fall_n::io::vtk
