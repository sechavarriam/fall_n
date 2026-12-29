// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// io::vtk::ModelExporter keeps every value on its node and on its point: in a mesh whose node ids
// have gaps, and in a model where only some of the materials have a field. A plane model with a law
// that keeps the six components of the solid gets those of its plane.

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkCell.h>
#include <vtkDataArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/HostedPoint.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

namespace bc = fall_n::bc;
namespace mat = fall_n::mat;
namespace vtk = fall_n::io::vtk;
using Solid = fall_n::elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;

/// Id of node n of the column: 110, 103, 96, … so the ids have gaps and fall along the mesh.
PetscInt id_of(PetscInt n)
{
    return 110 - 7 * n;
}

/// A column of three unit cubes along z.
void describe(fall_n::Domain<3>& domain)
{
    for (PetscInt n = 0; n < 16; ++n) {
        domain.add_node(static_cast<std::size_t>(id_of(n)), 1.0 * (n % 2), 1.0 * (n / 2 % 2),
                        1.0 * (n / 4));
    }
    for (PetscInt e = 0; e < 3; ++e) {
        std::array<PetscInt, 8> nodes{};
        for (PetscInt a = 0; a < 8; ++a) {
            nodes[static_cast<std::size_t>(a)] = id_of(4 * e + a);
        }
        domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(
            fall_n::gauss::Legendre<2, 2, 2>{}, static_cast<std::size_t>(e), nodes.data());
    }
    domain.build();
}

/// The solids of the column: an elastic one, a plastic one and another elastic one.
template <typename ElementType>
std::vector<ElementType> solids(fall_n::Domain<3>& domain)
{
    std::vector<ElementType> elements;
    for (auto& cell : domain.cells()) {
        if (elements.size() == 1) {
            elements.emplace_back(
                Solid{&cell, fall_n::Material<mat::Solid3D>{mat::J2Plasticity<mat::Solid3D>{
                                 {.E = 200.0, .nu = 0.3, .sigma_y = 0.2, .H = 2.0}}}});
        } else {
            elements.emplace_back(
                Solid{&cell, fall_n::Material<mat::Solid3D>{mat::LinearElastic3D{200.0, 0.3}}});
        }
    }
    return elements;
}

vtkUnstructuredGrid* read(vtkXMLUnstructuredGridReader* reader, const std::filesystem::path& path)
{
    reader->SetFileName(path.string().c_str());
    reader->Update();
    return reader->GetOutput();
}

/// Stretches the column along z past the yield stress of its middle cube and checks the files.
template <typename ElementType>
void check_files(const std::string& name)
{
    fall_n::Domain<3> domain;
    describe(domain);
    fall_n::Model<ElementType> model{domain, solids<ElementType>(domain)};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    for (PetscInt n = 12; n < 16; ++n) {
        model.prescribe(static_cast<std::size_t>(id_of(n)), 2, 0.03);
    }
    fall_n::NonlinearAnalysis analysis{model};
    REQUIRE(analysis.solve_incremental({.count = 5}));

    const auto dir = fall_n::test::out_dir("io.model_exporter");
    vtk::ModelExporter exporter{model};
    exporter.set_displacement();
    exporter.compute_material_fields();
    exporter.write_mesh((dir / (name + "_mesh.vtu")).string());
    exporter.write_gauss_points((dir / (name + "_points.vtu")).string());

    vtkNew<vtkXMLUnstructuredGridReader> mesh_reader;
    auto* mesh = read(mesh_reader, dir / (name + "_mesh.vtu"));
    REQUIRE(mesh->GetNumberOfPoints() == 16);
    REQUIRE(mesh->GetNumberOfCells() == 3);
    auto* displacement = mesh->GetPointData()->GetArray("displacement");
    REQUIRE(displacement != nullptr);
    std::size_t num_found = 0;
    for (vtkIdType p = 0; p < 16; ++p) {
        const Eigen::Vector3d x{mesh->GetPoint(p)};
        const auto n = static_cast<PetscInt>(x[0] + 2.0 * x[1] + 4.0 * x[2] + 0.5);
        const auto u = fall_n::io::translation(model, static_cast<std::size_t>(id_of(n)));
        const Eigen::Vector3d written{displacement->GetTuple3(p)};
        num_found += (written - u).norm() < 1.0e-14 ? 1 : 0;
    }
    CHECK(num_found == 16);
    for (vtkIdType e = 0; e < 3; ++e) {
        double bounds[6]{};
        mesh->GetCell(e)->GetBounds(bounds);
        CHECK(bounds[4] == 1.0 * static_cast<double>(e));
        CHECK(bounds[5] == 1.0 * static_cast<double>(e + 1));
    }

    // Only the middle cube has a plastic strain, on its own eight points.
    vtkNew<vtkXMLUnstructuredGridReader> cloud_reader;
    auto* cloud = read(cloud_reader, dir / (name + "_points.vtu"));
    REQUIRE(cloud->GetNumberOfPoints() == 24);
    auto* eps_bar_p = cloud->GetPointData()->GetArray("qp_equivalent_plastic_strain");
    REQUIRE(eps_bar_p != nullptr);
    REQUIRE(eps_bar_p->GetNumberOfTuples() == 24);
    for (vtkIdType p = 0; p < 24; ++p) {
        const double z = cloud->GetPoint(p)[2];
        CHECK((eps_bar_p->GetTuple1(p) > 1.0e-4) == (z > 1.0 && z < 2.0));
    }
    // At the ends of the column no element with plastic strain meets the node.
    auto* nodal = mesh->GetPointData()->GetArray("nodal_equivalent_plastic_strain");
    REQUIRE(nodal != nullptr);
    for (vtkIdType p = 0; p < 16; ++p) {
        const double z = mesh->GetPoint(p)[2];
        CHECK((nodal->GetTuple1(p) > 1.0e-5) == (z > 0.5 && z < 2.5));
    }
}

} // namespace

TEST_CASE("the exporter keeps each value on its node and its point")
{
    SUBCASE("in a model of one element type")
    {
        check_files<Solid>("solids");
    }
    SUBCASE("in a model of handles")
    {
        check_files<fall_n::Element<3>>("handles");
    }
}

TEST_CASE("a plane model gets the plastic strain of its plane from a law of the solid")
{
    using Plane = fall_n::elem::Continuum<mat::Plane2D, fall_n::kin::SmallStrain>;

    // A square of concrete, crushed along y and sheared.
    fall_n::Domain<2> domain;
    for (PetscInt n = 0; n < 4; ++n) {
        domain.add_node(static_cast<std::size_t>(n), 100.0 * (n % 2), 100.0 * (n / 2));
    }
    std::array<PetscInt, 4> nodes{0, 1, 2, 3};
    domain.add_cell<fall_n::mesh::Lagrange<2, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, 0,
                                                     nodes.data());
    domain.build();
    fall_n::Model<Plane> model{domain, fall_n::Material{mat::KoBathePlaneStress{30.0}}};
    model.fix(bc::OnPlane{.axis = 1, .at = 0.0});
    model.prescribe(bc::OnPlane{.axis = 1, .at = 100.0}, 0, 0.03);
    model.prescribe(bc::OnPlane{.axis = 1, .at = 100.0}, 1, -0.10);
    fall_n::NonlinearAnalysis analysis{model};
    REQUIRE(analysis.solve_incremental({.count = 10}));

    const auto dir = fall_n::test::out_dir("io.model_exporter");
    fall_n::io::vtk::ModelExporter exporter{model};
    exporter.compute_material_fields();
    exporter.write_gauss_points((dir / "plane_points.vtu").string());
    vtkNew<vtkXMLUnstructuredGridReader> reader;
    auto* cloud = read(reader, dir / "plane_points.vtu");
    REQUIRE(cloud->GetNumberOfPoints() == 4);
    auto* written = cloud->GetPointData()->GetArray("qp_plastic_strain_voigt");
    REQUIRE(written != nullptr);
    REQUIRE(written->GetNumberOfTuples() == 4);
    REQUIRE(written->GetNumberOfComponents() == 3);

    vtkIdType p = 0;
    for (const auto& point :
         fall_n::elem::hosted_points(model.elements()[0], model.displacement())) {
        const auto strain = point.snapshot().plastic_strain;
        REQUIRE(strain.has_value());
        REQUIRE(strain->size() == 6);
        CHECK(std::abs((*strain)[5]) > 1.0e-7);
        CHECK(written->GetComponent(p, 0) == (*strain)[0]);
        CHECK(written->GetComponent(p, 1) == (*strain)[1]);
        CHECK(written->GetComponent(p, 2) == (*strain)[5]);
        ++p;
    }
    CHECK(p == 4);
}
