// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// io::vtk::write_point_fields on a small model: the file reads back through the XML reader of
// the VTK library with one vertex per integration point, the positions, stresses, strains,
// principal values and element ids of the point snapshots, and the schema id in its field data.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>
#include <vtkDataArray.h>
#include <vtkFieldData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkStringArray.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/io/vtk/point_fields.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mesh/box.hh>

namespace {

using SolidElement = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using ErasedModel = fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, 3>;

// Displacement gradient G of the homogeneous field u = G x.
Eigen::Matrix3d gradient()
{
    Eigen::Matrix3d G;
    G << 1.0e-3, 2.0e-4, 0.0, 0.0, -5.0e-4, 3.0e-4, 1.0e-4, 0.0, 2.0e-3;
    return G;
}

// Voigt strain (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) of G, with engineering shear.
Eigen::Matrix<double, 6, 1> voigt_strain(const Eigen::Matrix3d& G)
{
    Eigen::Matrix<double, 6, 1> e;
    e << G(0, 0), G(1, 1), G(2, 2), G(1, 2) + G(2, 1), G(0, 2) + G(2, 0), G(0, 1) + G(1, 0);
    return e;
}

bool close(double a, double b)
{
    return std::abs(a - b) <= 1.0e-8 * std::max({1.0, std::abs(a), std::abs(b)});
}

} // namespace

TEST_CASE("write_point_fields writes the point snapshots of a model and its schema")
{
    auto [domain, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                       .height = 1.0,
                                                                       .length = 2.0,
                                                                       .num_cells_x = 1,
                                                                       .num_cells_y = 1,
                                                                       .num_cells_z = 2});
    const fall_n::Material<fall_n::mat::Solid3D> concrete{fall_n::mat::LinearElastic3D{30.0, 0.2}};

    ErasedModel::container_type elements;
    for (auto& cell : domain.cells()) {
        elements.emplace_back(SolidElement{&cell, concrete});
    }
    ErasedModel model{domain, std::move(elements)};
    model.setup();

    // u = G x at every node, written straight into the local displacement vector; commit stores
    // the strain of that field at every integration point.
    const Eigen::Matrix3d G = gradient();
    PetscScalar* u = nullptr;
    REQUIRE(VecGetArray(model.displacement(), &u) == 0);
    for (const auto& node : domain.nodes()) {
        const Eigen::Vector3d x{node.coord(0), node.coord(1), node.coord(2)};
        const Eigen::Vector3d value = G * x;
        const auto dofs = node.dofs();
        REQUIRE(dofs.size() == 3);
        for (std::size_t c = 0; c < 3; ++c) {
            u[dofs[c]] = value[static_cast<Eigen::Index>(c)];
        }
    }
    REQUIRE(VecRestoreArray(model.displacement(), &u) == 0);
    model.commit(model.displacement());

    std::vector<fall_n::elem::PointSnapshot> snapshots;
    std::vector<int> owners;
    int owner = 0;
    for (const auto& element : model.elements()) {
        for (const auto& snapshot : element.point_snapshots(model.displacement())) {
            snapshots.push_back(snapshot);
            owners.push_back(owner);
        }
        ++owner;
    }
    REQUIRE(snapshots.size() == 16);

    const auto path = fall_n::test::out_dir("io.point_fields") / "points.vtu";
    REQUIRE(fall_n::io::vtk::write_point_fields(path.string(), model));

    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(path.string().c_str());
    reader->Update();
    vtkUnstructuredGrid* grid_out = reader->GetOutput();
    REQUIRE(grid_out != nullptr);
    REQUIRE(grid_out->GetNumberOfPoints() == 16);
    CHECK(grid_out->GetNumberOfCells() == 16);

    auto* schema =
        vtkStringArray::SafeDownCast(grid_out->GetFieldData()->GetAbstractArray("schema"));
    REQUIRE(schema != nullptr);
    CHECK(schema->GetValue(0) == std::string{fall_n::io::vtk::point_schema_id});

    vtkPointData* data = grid_out->GetPointData();
    // A linear elastic law reports no damage, so the file has no damage array.
    CHECK(data->GetArray("qp_damage") == nullptr);
    vtkDataArray* stress = data->GetArray("qp_stress_voigt");
    vtkDataArray* strain = data->GetArray("qp_strain_voigt");
    vtkDataArray* stress_max = data->GetArray("qp_stress_principal_max");
    vtkDataArray* strain_min = data->GetArray("qp_strain_principal_min");
    vtkDataArray* element_id = data->GetArray("element_id");
    vtkDataArray* num_cracks = data->GetArray("qp_num_cracks");
    REQUIRE(stress != nullptr);
    REQUIRE(strain != nullptr);
    REQUIRE(stress_max != nullptr);
    REQUIRE(strain_min != nullptr);
    REQUIRE(element_id != nullptr);
    REQUIRE(num_cracks != nullptr);
    CHECK(stress->GetNumberOfComponents() == 6);
    CHECK(strain->GetNumberOfComponents() == 6);

    const Eigen::Matrix<double, 6, 1> applied = voigt_strain(G);
    const Eigen::Matrix3d eps = 0.5 * (G + G.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> strain_eigen{eps, Eigen::EigenvaluesOnly};

    for (vtkIdType i = 0; i < 16; ++i) {
        const auto& snapshot = snapshots[static_cast<std::size_t>(i)];
        INFO("point " << i);
        std::array<double, 3> x{};
        grid_out->GetPoint(i, x.data());
        for (int c = 0; c < 3; ++c) {
            CHECK(close(x[static_cast<std::size_t>(c)], snapshot.position[c]));
        }
        for (int c = 0; c < 6; ++c) {
            CHECK(close(stress->GetComponent(i, c), snapshot.stress[c]));
            CHECK(close(strain->GetComponent(i, c), snapshot.strain[c]));
            // The stored strain is the one of the homogeneous field.
            CHECK(close(strain->GetComponent(i, c), applied[c]));
        }

        Eigen::Matrix3d sigma;
        sigma << snapshot.stress[0], snapshot.stress[5], snapshot.stress[4], snapshot.stress[5],
            snapshot.stress[1], snapshot.stress[3], snapshot.stress[4], snapshot.stress[3],
            snapshot.stress[2];
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> stress_eigen{sigma,
                                                                          Eigen::EigenvaluesOnly};
        CHECK(close(stress_max->GetComponent(i, 0), stress_eigen.eigenvalues()(2)));
        CHECK(close(strain_min->GetComponent(i, 0), strain_eigen.eigenvalues()(0)));
        CHECK(element_id->GetComponent(i, 0) == owners[static_cast<std::size_t>(i)]);
        CHECK(num_cracks->GetComponent(i, 0) == 0.0);
    }
}
