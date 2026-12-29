// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The mesh file of cells that VTK has no type for. io::vtk::split_cell cuts a cell of high degree
// into the linear cells between its nodes, and the exporter repeats the cell data on each of them.

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>
#include <vtkCellData.h>
#include <vtkCellType.h>
#include <vtkDataArray.h>
#include <vtkIdList.h>
#include <vtkNew.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/cells.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Spectral.hh>
#include <fall_n/mesh/box.hh>

namespace {

namespace mesh = fall_n::mesh;
namespace vtk = fall_n::io::vtk;

/// The connectivities that split_cell writes for a cell of type C with node ids 0, 1, …
template <class C>
std::vector<std::vector<vtkIdType>> split()
{
    std::vector<PetscInt> ids(C::num_nodes);
    for (std::size_t a = 0; a < ids.size(); ++a)
        ids[a] = static_cast<PetscInt>(a);
    const mesh::Cell<3> cell{C{0, ids}, typename C::rule_type{}};
    std::vector<std::vector<vtkIdType>> parts;
    const std::size_t count =
        vtk::split_cell(cell, [&](unsigned int, std::span<const vtkIdType> part) {
            parts.emplace_back(part.begin(), part.end());
        });
    CHECK(count == parts.size());
    return parts;
}

} // namespace

TEST_CASE("a cell with a VTK type is not split")
{
    CHECK(split<mesh::Lagrange<3, 2, 2, 2>>().empty());
    CHECK(split<mesh::Lagrange<3, 3, 3, 3>>().empty());
    CHECK(split<mesh::Spectral<3, 3, 3>>().empty());
    CHECK(split<mesh::Serendipity<3, 3, 2>>().empty());
}

TEST_CASE("the linear cells of a line and of a surface join neighboring nodes")
{
    using Parts = std::vector<std::vector<vtkIdType>>;
    CHECK(split<mesh::Lagrange<3, 4>>() == Parts{{0, 1}, {1, 2}, {2, 3}});
    // Two by three nodes, which the count alone takes for a quadratic triangle.
    CHECK(split<mesh::Lagrange<3, 2, 3>>() == Parts{{0, 1, 3, 2}, {2, 3, 5, 4}});
}

TEST_CASE("the mesh file of a spectral model")
{
    using Cell = mesh::Spectral<3, 4, 4, 4>;
    auto box = mesh::make_box<Cell>({.width = 1.0,
                                     .height = 2.0,
                                     .length = 3.0,
                                     .num_cells_x = 1,
                                     .num_cells_y = 1,
                                     .num_cells_z = 2});
    using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D>;
    fall_n::Model<Solid> model{box.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
    model.setup();

    vtk::ModelExporter exporter{model};
    exporter.set_local_axes({1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0});
    const auto path = fall_n::test::out_dir("io.split_cell") / "spectral.vtu";
    exporter.write_mesh(path.string());

    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(path.string().c_str());
    reader->Update();
    vtkUnstructuredGrid* grid = reader->GetOutput();
    REQUIRE(grid->GetNumberOfPoints() == 4 * 4 * 7);
    REQUIRE(grid->GetNumberOfCells() == 2 * 27);

    // Every part is a hexahedron with positive orientation, and together they fill the box.
    double volume = 0.0;
    vtkNew<vtkIdList> ids;
    for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c) {
        REQUIRE(grid->GetCellType(c) == VTK_HEXAHEDRON);
        grid->GetCellPoints(c, ids);
        std::array<Eigen::Vector3d, 4> corner;
        const std::array<vtkIdType, 4> at{0, 1, 3, 4};
        for (std::size_t k = 0; k < at.size(); ++k)
            grid->GetPoint(ids->GetId(at[k]), corner[k].data());
        const Eigen::Vector3d edge = corner[1] - corner[0];
        const double part = edge.cross(corner[2] - corner[0]).dot(corner[3] - corner[0]);
        CHECK(part > 0.0);
        volume += part;
    }
    CHECK(volume == doctest::Approx(6.0).epsilon(1.0e-12));

    vtkDataArray* axis = grid->GetCellData()->GetArray("local_z");
    REQUIRE(axis != nullptr);
    CHECK(axis->GetNumberOfTuples() == grid->GetNumberOfCells());
    CHECK(axis->GetComponent(53, 2) == 1.0);
}
