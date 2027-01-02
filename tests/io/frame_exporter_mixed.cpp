// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the multiblock VTM export of a mixed beam and shell model, in the handle that holds an
// element of any type and in the container of a model that lists its types.

#include <array>
#include <concepts>
#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>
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

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/ElementBlocks.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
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
        geom.set_plex_id(1);
    }

    ShellElement make_element() { return ShellElement{&geom, material}; }
};

using Handles = std::vector<fall_n::Element<3>>;
using Blocks = fall_n::elem::ElementBlocks<BeamElement, ShellElement>;

template <class Container>
struct MockMixedModel {
    using element_type = typename Container::value_type;

    Container items{};

    template <class E>
    void add(E element)
    {
        if constexpr (std::same_as<Container, Handles>) {
            items.emplace_back(std::move(element));
        } else {
            items.push_back(std::move(element));
        }
    }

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

TEST_CASE_TEMPLATE("the exporter writes the axis, surface, section and material-site blocks",
                   Container,
                   Handles,
                   Blocks)
{
    BeamFixture beam_fixture;
    ShellFixture shell_fixture;

    MockMixedModel<Container> model;
    model.add(beam_fixture.make_element());
    model.add(shell_fixture.make_element());

    Eigen::Vector<double, 12> beam_u = Eigen::Vector<double, 12>::Zero();
    beam_u[6] = 0.02;
    beam_u[10] = 0.04;

    Eigen::Vector<double, 24> shell_u = Eigen::Vector<double, 24>::Zero();
    shell_u[6] = 0.01;
    shell_u[18] = 0.01;
    shell_u[10] = 0.1;
    shell_u[22] = 0.1;

    const auto output_path = fall_n::test::out_dir("io.frame_exporter_mixed") / "mixed.vtm";

    fall_n::io::vtk::FrameExporter exporter(model, fall_n::io::vtk::RectangleOutline<2>{0.4, 0.8},
                                            fall_n::io::vtk::ThicknessSamples<5>{});

    exporter.write(output_path.string(), [&](const auto& element) {
        using ElementType = std::remove_cvref_t<decltype(element)>;
        if constexpr (std::same_as<ElementType, BeamElement>) {
            return beam_u;
        } else if constexpr (std::same_as<ElementType, fall_n::elem::TimoshenkoBeam<2>>) {
            return Eigen::Vector<double, 12>::Zero();
        } else if constexpr (std::same_as<ElementType, fall_n::elem::TimoshenkoBeam<3>>) {
            return Eigen::Vector<double, 18>::Zero();
        } else if constexpr (std::same_as<ElementType, fall_n::elem::TimoshenkoBeam<4>>) {
            return Eigen::Vector<double, 24>::Zero();
        } else if constexpr (fall_n::io::vtk::detail::is_beam<ElementType>::value) {
            return Eigen::Vector<double, 12>::Zero();
        } else {
            // Generic shell branch: use correct DOF count for each element type
            constexpr int N = ElementType::num_dofs;
            Eigen::Vector<double, N> u = Eigen::Vector<double, N>::Zero();
            if constexpr (N == 24) {
                u[6] = 0.01;
                u[18] = 0.01;
                u[10] = 0.1;
                u[22] = 0.1;
            }
            return u;
        }
    });

    // Read the file back and inspect its blocks.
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
    // A fiber block, when present, holds no points for these elastic elements.
    if (fibers != nullptr) {
        CHECK(fibers->GetNumberOfPoints() == 0);
    }

    CHECK(axis->GetNumberOfPoints() > 0);
    CHECK(surface->GetNumberOfPoints() > 0);
    CHECK(sections->GetNumberOfPoints() > 0);
    CHECK(material_sites->GetNumberOfPoints() > 0);

    CHECK(axis->GetPointData()->GetArray("axial_strain") != nullptr);
    CHECK(axis->GetPointData()->GetArray("structural_family") != nullptr);
    CHECK(surface->GetPointData()->GetArray("elastic_stress_xx") != nullptr);
    // One engineering shear strain array for beams and shells.
    CHECK(surface->GetPointData()->GetArray("gamma_xy") != nullptr);
    CHECK(surface->GetPointData()->GetArray("gamma_xz") != nullptr);
    CHECK(surface->GetPointData()->GetArray("shear_xy") == nullptr);
    CHECK(surface->GetPointData()->GetArray("strain_xy") == nullptr);
    CHECK(surface->GetPointData()->GetArray("thickness_offset") != nullptr);
    CHECK(material_sites->GetPointData()->GetArray("axial_force") != nullptr);
    CHECK(material_sites->GetPointData()->GetArray("membrane_11") != nullptr);

    const char* axis_name =
        multiblock->GetMetaData(static_cast<unsigned int>(0))->Get(vtkCompositeDataSet::NAME());
    REQUIRE(axis_name != nullptr);
    CHECK(std::string(axis_name) == "axis");

    // The structural family field spans beams (0) and shells (1).
    auto* family = axis->GetPointData()->GetArray("structural_family");
    REQUIRE(family != nullptr);
    CHECK(family->GetDataType() == VTK_INT);
    double range[2]{};
    family->GetRange(range);
    CHECK(range[0] == 0.0);
    CHECK(range[1] == 1.0);

    // The legends name the codes; shell points on the axis block have no
    // beam station.
    CHECK(field_strings(axis, "structural_family_labels") ==
          std::vector<std::string>{"beam", "shell"});
    CHECK(field_strings(axis, "station_role_labels") ==
          std::vector<std::string>{"end_node", "integration_point", "none"});
    CHECK(field_strings(sections, "section_role_labels") ==
          std::vector<std::string>{"end_section", "integration_point"});
    auto* station_role = axis->GetPointData()->GetArray("station_role");
    REQUIRE(station_role != nullptr);
    double role_range[2]{};
    station_role->GetRange(role_range);
    CHECK(role_range[0] == 0.0);
    CHECK(role_range[1] == 2.0);

    const std::vector<std::string> frame_schema{"fall_n.vtk.frame/1"};
    CHECK(field_strings(axis, "schema") == frame_schema);
    CHECK(field_strings(surface, "schema") == frame_schema);
    CHECK(field_strings(sections, "schema") == frame_schema);
    CHECK(field_strings(material_sites, "schema") == frame_schema);
}
