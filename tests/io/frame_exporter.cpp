// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the multiblock layout that io::vtk::FrameExporter writes for beam and shell
// models: the blocks, their point counts, their field arrays, the legends of the
// code arrays, the schema id and the block names.

#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkCompositeDataSet.h>
#include <vtkDataArray.h>
#include <vtkDataObject.h>
#include <vtkFieldData.h>
#include <vtkMultiBlockDataSet.h>
#include <vtkPointData.h>
#include <vtkPolyData.h>
#include <vtkStringArray.h>
#include <vtkType.h>
#include <vtkXMLMultiBlockDataReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Material.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>

namespace {

using BeamElement = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>;
using ShellElement = fall_n::elem::MITC4<>;

struct BeamFixture {
    fall_n::geom::Vertex<3> n0, n1;
    fall_n::mesh::Lagrange<3, 2> element;
    fall_n::gauss::Legendre<2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::ElasticSection3D relation{{.E = 200.0,
                                            .G = 80.0,
                                            .A = 0.4 * 0.8,
                                            .Iy = 0.4 * 0.8 * 0.8 * 0.8 / 12.0,
                                            .Iz = 0.8 * 0.4 * 0.4 * 0.4 / 12.0,
                                            .J = 0.05,
                                            .ky = 5.0 / 6.0,
                                            .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{relation};

    BeamFixture()
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, 2.0, 0.0, 0.0},
          element{std::array<const fall_n::geom::Vertex<3>*, 2>{&n0, &n1}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    BeamElement make_element() { return BeamElement{&geom, material}; }
};

struct MockBeamModel {
    using element_type = BeamElement;

    std::vector<BeamElement> items{};

    const auto& elements() const noexcept { return items; }
    fall_n::petsc::DofField displacement() const noexcept { return {}; }
};

struct ShellFixture {
    fall_n::geom::Vertex<3> n0, n1, n2, n3;
    fall_n::mesh::Lagrange<3, 2, 2> element;
    fall_n::gauss::Legendre<2, 2> integrator;
    fall_n::mesh::Cell<3> geom;
    fall_n::mat::ElasticShellSection relation{{.E = 100.0, .nu = 0.25, .t = 0.2}};
    fall_n::Material<fall_n::mat::Shell3D> material{relation};

    ShellFixture()
        : n0{0, 0.0, 0.0, 0.0},
          n1{1, 1.0, 0.0, 0.0},
          n2{2, 0.0, 1.0, 0.0},
          n3{3, 1.0, 1.0, 0.0},
          element{std::array<const fall_n::geom::Vertex<3>*, 4>{&n0, &n1, &n2, &n3}},
          geom{element, integrator}
    {
        geom.set_plex_id(0);
    }

    ShellElement make_element() { return ShellElement{&geom, material}; }
};

struct MockShellModel {
    using element_type = ShellElement;

    std::vector<ShellElement> items{};

    const auto& elements() const noexcept { return items; }
    fall_n::petsc::DofField displacement() const noexcept { return {}; }
};

// The values of a field-data string array; empty when the array is absent.
std::vector<std::string> field_strings(vtkDataObject* block, const char* name)
{
    std::vector<std::string> out;
    auto* arr = vtkStringArray::SafeDownCast(block->GetFieldData()->GetAbstractArray(name));
    if (arr == nullptr) {
        return out;
    }
    for (vtkIdType i = 0; i < arr->GetNumberOfValues(); ++i) {
        out.push_back(arr->GetValue(i));
    }
    return out;
}

} // namespace

TEST_CASE("beam structural multiblock writer contract")
{
    BeamFixture fixture;
    MockBeamModel model;
    model.items.push_back(fixture.make_element());

    Eigen::Vector<double, 12> u_loc = Eigen::Vector<double, 12>::Zero();
    u_loc[6] = 0.02;
    u_loc[10] = 0.04;

    const auto output_path = fall_n::test::out_dir("io.frame_exporter") / "beam.vtm";

    fall_n::io::vtk::FrameExporter exporter(model, fall_n::io::vtk::RectangleOutline<1>{0.4, 0.8});
    exporter.write(output_path.string(), [&](const auto&) { return u_loc; });

    vtkNew<vtkXMLMultiBlockDataReader> reader;
    reader->SetFileName(output_path.string().c_str());
    reader->Update();

    auto* multiblock = vtkMultiBlockDataSet::SafeDownCast(reader->GetOutputDataObject(0));
    REQUIRE(multiblock != nullptr);
    REQUIRE(multiblock->GetNumberOfBlocks() >= 4);

    auto* axis = vtkPolyData::SafeDownCast(multiblock->GetBlock(0));
    auto* surface = vtkPolyData::SafeDownCast(multiblock->GetBlock(1));
    auto* sections = vtkPolyData::SafeDownCast(multiblock->GetBlock(2));
    auto* material_sites = vtkPolyData::SafeDownCast(multiblock->GetBlock(3));
    auto* fibers = multiblock->GetNumberOfBlocks() > 4
                       ? vtkPolyData::SafeDownCast(multiblock->GetBlock(4))
                       : nullptr;

    REQUIRE(axis != nullptr);
    REQUIRE(surface != nullptr);
    REQUIRE(sections != nullptr);
    REQUIRE(material_sites != nullptr);
    CHECK(axis->GetNumberOfPoints() > 0);
    CHECK(surface->GetNumberOfPoints() > 0);
    CHECK(sections->GetNumberOfPoints() > 0);
    CHECK(material_sites->GetNumberOfPoints() > 0);
    if (fibers != nullptr) {
        // the fiber block, when written, is empty for this section
        CHECK(fibers->GetNumberOfPoints() == 0);
    }

    CHECK(axis->GetPointData()->GetArray("displacement") != nullptr);
    CHECK(surface->GetPointData()->GetArray("elastic_stress_xx") != nullptr);
    CHECK(surface->GetPointData()->GetArray("gamma_xy") != nullptr);
    CHECK(surface->GetPointData()->GetArray("gamma_xz") != nullptr);
    CHECK(surface->GetPointData()->GetArray("stress_xx") == nullptr);
    CHECK(material_sites->GetPointData()->GetArray("axial_force") != nullptr);

    // Role arrays store Int32 ordinals; the legend in the field data names them.
    auto* station_role = axis->GetPointData()->GetArray("station_role");
    REQUIRE(station_role != nullptr);
    CHECK(station_role->GetDataType() == VTK_INT);
    CHECK(field_strings(axis, "station_role_labels") ==
          std::vector<std::string>{"end_node", "integration_point", "none"});
    auto* section_role = sections->GetPointData()->GetArray("section_role");
    REQUIRE(section_role != nullptr);
    CHECK(section_role->GetDataType() == VTK_INT);
    CHECK(field_strings(sections, "section_role_labels") ==
          std::vector<std::string>{"end_section", "integration_point"});

    const std::vector<std::string> frame_schema{"fall_n.vtk.frame/1"};
    CHECK(field_strings(axis, "schema") == frame_schema);
    CHECK(field_strings(surface, "schema") == frame_schema);
    CHECK(field_strings(sections, "schema") == frame_schema);
    CHECK(field_strings(material_sites, "schema") == frame_schema);

    const char* block_name =
        multiblock->GetMetaData(static_cast<unsigned int>(0))->Get(vtkCompositeDataSet::NAME());
    REQUIRE(block_name != nullptr);
    CHECK(std::string(block_name) == "axis");
}

TEST_CASE("shell structural multiblock writer contract")
{
    ShellFixture fixture;
    MockShellModel model;
    model.items.push_back(fixture.make_element());

    Eigen::Vector<double, 24> u_loc = Eigen::Vector<double, 24>::Zero();
    u_loc[6] = 0.01;
    u_loc[18] = 0.01;
    u_loc[10] = 0.1;
    u_loc[22] = 0.1;

    const auto output_path = fall_n::test::out_dir("io.frame_exporter") / "shell.vtm";

    fall_n::io::vtk::FrameExporter exporter(model);
    exporter.write(output_path.string(), [&](const auto&) { return u_loc; });

    vtkNew<vtkXMLMultiBlockDataReader> reader;
    reader->SetFileName(output_path.string().c_str());
    reader->Update();

    auto* multiblock = vtkMultiBlockDataSet::SafeDownCast(reader->GetOutputDataObject(0));
    REQUIRE(multiblock != nullptr);
    REQUIRE(multiblock->GetNumberOfBlocks() >= 4);

    auto* axis = vtkPolyData::SafeDownCast(multiblock->GetBlock(0));
    auto* surface = vtkPolyData::SafeDownCast(multiblock->GetBlock(1));
    auto* sections = vtkPolyData::SafeDownCast(multiblock->GetBlock(2));
    auto* material_sites = vtkPolyData::SafeDownCast(multiblock->GetBlock(3));

    REQUIRE(axis != nullptr);
    REQUIRE(surface != nullptr);
    REQUIRE(sections != nullptr);
    REQUIRE(material_sites != nullptr);
    CHECK(axis->GetNumberOfPoints() == 4);
    CHECK(surface->GetNumberOfPoints() == 8);
    CHECK(sections->GetNumberOfPoints() > 0);
    CHECK(material_sites->GetNumberOfPoints() > 0);

    CHECK(surface->GetPointData()->GetArray("displacement") != nullptr);
    CHECK(surface->GetPointData()->GetArray("strain_xx") != nullptr);
    CHECK(surface->GetPointData()->GetArray("gamma_xy") != nullptr);
    CHECK(surface->GetPointData()->GetArray("elastic_stress_xx") != nullptr);
    CHECK(surface->GetPointData()->GetArray("strain_xy") == nullptr);
    CHECK(material_sites->GetPointData()->GetArray("membrane_11") != nullptr);
    CHECK(field_strings(surface, "schema") == std::vector<std::string>{"fall_n.vtk.frame/1"});
}
