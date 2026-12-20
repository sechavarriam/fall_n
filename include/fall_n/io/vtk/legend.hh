// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Integer code arrays of the VTK files, their legends and the schema ids: model_schema_id,
/// frame_schema_id, curve_schema_id and local_schema_id; the code tables StationRole,
/// SectionRole, StructuralFamily and CrackState; and the writers make_code_array, push_code,
/// add_legend and add_schema. Codes, legends and the schema id are field and point data of a
/// VTK data set [vtkBook].

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include <vtkFieldData.h>
#include <vtkIntArray.h>
#include <vtkSmartPointer.h>
#include <vtkStringArray.h>

#include <fall_n/util/Label.hh>

namespace fall_n::io::vtk {

// ── Schema ids ───────────────────────────────────────────────────────────────
//
// Every VTK file of the library carries the field-data string array "schema" with the id of
// its array layout (add_schema). A change of an array name or meaning increments the number
// after the slash.

/// Schema id of the files of io::vtk::ModelExporter (mesh and quadrature-point cloud) and of
/// io::vtk::write_point_fields.
inline constexpr std::string_view model_schema_id{"fall_n.vtk.model/1"};
/// Schema id of the beam and shell blocks of io::vtk::FrameExporter.
inline constexpr std::string_view frame_schema_id{"fall_n.vtk.frame/1"};
/// Schema id of the polylines and tables of io::vtk::CurveWriter.
inline constexpr std::string_view curve_schema_id{"fall_n.vtk.curve/1"};
/// Schema id of the crack-plane and reinforcement files of the local-model writer of the
/// two-scale analysis.
inline constexpr std::string_view local_schema_id{"fall_n.vtk.local/1"};

/// The four VTK schema ids, in the order model, frame, curve, local.
inline constexpr std::array<std::string_view, 4> schema_ids{model_schema_id, frame_schema_id,
                                                            curve_schema_id, local_schema_id};

// ── Code tables of the VTK arrays ────────────────────────────────────────────
//
// A VTK array that classifies points or cells stores, as Int32, the row of a label table of
// util/Label.hh (util::code_of). The same table is written next to it as the field-data string
// array "<name>_labels", one label per code, so that a reader maps codes to words without this
// library (add_legend).

/// Role of a point of a beam axis polyline, the code array "station_role" of
/// io::vtk::FrameExporter.
enum class StationRole : std::int32_t {
    end_node,          ///< end node of the element
    integration_point, ///< integration point of the element
    none               ///< point of a shell outline written into the same block, no station
};

/// Label table of StationRole: "end_node", "integration_point" and "none", the legend
/// "station_role_labels".
[[nodiscard]] constexpr std::array<util::Label<StationRole>, 3> labels(StationRole) noexcept
{
    using enum StationRole;
    return {{{end_node, "end_node"}, {integration_point, "integration_point"}, {none, "none"}}};
}
static_assert(util::is_complete(labels(StationRole{})));

/// Station of a beam section ring or of a shell thickness line, the code array "section_role"
/// of io::vtk::FrameExporter. Shell thickness lines sit at integration points.
enum class SectionRole : std::int32_t {
    end_section,      ///< ring at an end of the element
    integration_point ///< ring or thickness line at an integration point of the element
};

/// Label table of SectionRole: "end_section" and "integration_point", the legend
/// "section_role_labels".
[[nodiscard]] constexpr std::array<util::Label<SectionRole>, 2> labels(SectionRole) noexcept
{
    using enum SectionRole;
    return {{{end_section, "end_section"}, {integration_point, "integration_point"}}};
}
static_assert(util::is_complete(labels(SectionRole{})));

/// Element family of a point or cell in a block of io::vtk::FrameExporter that holds beams and
/// shells, the code array "structural_family".
enum class StructuralFamily : std::int32_t {
    beam, ///< belongs to a beam element
    shell ///< belongs to a shell element
};

/// Label table of StructuralFamily: "beam" and "shell", the legend "structural_family_labels".
[[nodiscard]] constexpr std::array<util::Label<StructuralFamily>, 2>
labels(StructuralFamily) noexcept
{
    using enum StructuralFamily;
    return {{{beam, "beam"}, {shell, "shell"}}};
}
static_assert(util::is_complete(labels(StructuralFamily{})));

/// Closure state of a crack plane, the code array "crack_state" of the crack-plane files of
/// the local-model writer.
enum class CrackState : std::int32_t {
    closed, ///< the crack is closed
    open    ///< the crack is open
};

/// Label table of CrackState: "closed" and "open", the legend "crack_state_labels".
[[nodiscard]] constexpr std::array<util::Label<CrackState>, 2> labels(CrackState) noexcept
{
    using enum CrackState;
    return {{{closed, "closed"}, {open, "open"}}};
}
static_assert(util::is_complete(labels(CrackState{})));

// ── Writers ──────────────────────────────────────────────────────────────────

/// Empty integer array with one component, for the codes of a labelled enum.
///
/// \param name  name of the array, such as "station_role"
/// \return the array, owned by the smart pointer; push_code fills it
inline vtkSmartPointer<vtkIntArray> make_code_array(std::string_view name)
{
    auto arr = vtkSmartPointer<vtkIntArray>::New();
    arr->SetName(std::string(name).c_str());
    arr->SetNumberOfComponents(1);
    return arr;
}

/// Appends the code of an enumerator, util::code_of(value), the row of its label.
///
/// \tparam E    enum that models util::Labelled
/// \param arr   array that receives the code; borrowed
/// \param value enumerator to encode
/// \pre arr is not null (not checked)
template <util::Labelled E>
void push_code(vtkIntArray* arr, E value)
{
    arr->InsertNextValue(util::code_of(value));
}

/// Writes the legend of a code array: the field-data string array "<array_name>_labels" with
/// the labels of E in row order, so that entry k names code k.
///
/// An existing array of that name is replaced. Does nothing when field_data is null.
///
/// \tparam E          enum that models util::Labelled
/// \param field_data  field data of the data set; borrowed, may be null
/// \param array_name  name of the code array
template <util::Labelled E>
void add_legend(vtkFieldData* field_data, std::string_view array_name)
{
    if (field_data == nullptr) {
        return;
    }
    const std::string legend_name = std::string(array_name) + "_labels";
    field_data->RemoveArray(legend_name.c_str());
    auto legend = vtkSmartPointer<vtkStringArray>::New();
    legend->SetName(legend_name.c_str());
    for (const auto text : util::label_texts<E>()) {
        legend->InsertNextValue(std::string(text));
    }
    field_data->AddArray(legend);
}

/// Writes the field-data string array "schema" with the single value id.
///
/// An existing "schema" array is replaced. Does nothing when field_data is null.
///
/// \param field_data  field data of the data set; borrowed, may be null
/// \param id          schema id of the file, one of schema_ids
inline void add_schema(vtkFieldData* field_data, std::string_view id)
{
    if (field_data == nullptr) {
        return;
    }
    field_data->RemoveArray("schema");
    auto schema = vtkSmartPointer<vtkStringArray>::New();
    schema->SetName("schema");
    schema->InsertNextValue(std::string(id));
    field_data->AddArray(schema);
}

} // namespace fall_n::io::vtk
