#ifndef FALL_N_SRC_POST_PROCESSING_VTK_VTK_LABEL_ARRAYS_HH
#define FALL_N_SRC_POST_PROCESSING_VTK_VTK_LABEL_ARRAYS_HH

// =============================================================================
//  Integer code arrays, their legends and the schema id of VTK files
// =============================================================================
//
//  A VTK array that classifies points or cells stores the ordinal of a label
//  table (utils/Label.hh) as Int32. The same table is written next to it as
//  the field-data string array "<name>_labels", one label per ordinal, so a
//  reader maps codes to words without this library.
//
//  Every VTK file of the library also carries the field-data string "schema"
//  with the id of its array layout. A change of names or meanings increments
//  the number after the slash.
//
// =============================================================================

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

inline constexpr std::string_view model_schema_id{"fall_n.vtk.model/1"};
inline constexpr std::string_view frame_schema_id{"fall_n.vtk.frame/1"};
inline constexpr std::string_view curve_schema_id{"fall_n.vtk.curve/1"};
inline constexpr std::string_view local_schema_id{"fall_n.vtk.local/1"};

inline constexpr std::array<std::string_view, 4> schema_ids{
    model_schema_id, frame_schema_id, curve_schema_id, local_schema_id};

// ── Code tables of the VTK arrays ────────────────────────────────────────────

// Point of a beam axis polyline: an element end node, an integration point,
// or a shell outline point written into the same block (no station).
enum class StationRole : std::int32_t {
    end_node,
    integration_point,
    none
};

[[nodiscard]] constexpr std::array<util::Label<StationRole>, 3>
labels(StationRole) noexcept
{
    using enum StationRole;
    return {{{end_node, "end_node"},
             {integration_point, "integration_point"},
             {none, "none"}}};
}
static_assert(util::is_complete(labels(StationRole{})));

// Section ring of a beam: at an element end or at an integration point.
// Shell thickness lines sit at integration points.
enum class SectionRole : std::int32_t {
    end_section,
    integration_point
};

[[nodiscard]] constexpr std::array<util::Label<SectionRole>, 2>
labels(SectionRole) noexcept
{
    using enum SectionRole;
    return {{{end_section, "end_section"},
             {integration_point, "integration_point"}}};
}
static_assert(util::is_complete(labels(SectionRole{})));

enum class StructuralFamily : std::int32_t {
    beam,
    shell
};

[[nodiscard]] constexpr std::array<util::Label<StructuralFamily>, 2>
labels(StructuralFamily) noexcept
{
    using enum StructuralFamily;
    return {{{beam, "beam"},
             {shell, "shell"}}};
}
static_assert(util::is_complete(labels(StructuralFamily{})));

enum class CrackState : std::int32_t {
    closed,
    open
};

[[nodiscard]] constexpr std::array<util::Label<CrackState>, 2>
labels(CrackState) noexcept
{
    using enum CrackState;
    return {{{closed, "closed"},
             {open, "open"}}};
}
static_assert(util::is_complete(labels(CrackState{})));

// ── Writers ──────────────────────────────────────────────────────────────────

inline vtkSmartPointer<vtkIntArray> make_code_array(std::string_view name)
{
    auto arr = vtkSmartPointer<vtkIntArray>::New();
    arr->SetName(std::string(name).c_str());
    arr->SetNumberOfComponents(1);
    return arr;
}

template <util::Labelled E>
void push_code(vtkIntArray* arr, E value)
{
    arr->InsertNextValue(util::code_of(value));
}

// Writes "<array_name>_labels": the labels of E in ordinal order.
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

// Writes the field-data string "schema" with one value.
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

}  // namespace fall_n::io::vtk

#endif // FALL_N_SRC_POST_PROCESSING_VTK_VTK_LABEL_ARRAYS_HH
