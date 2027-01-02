// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the serendipity element family (Hex20, Tet10): bases, geometry, VTK traits and output.
//
// The VTK output test writes four .vtu files to test_output/mesh.serendipity/ under the working
// directory, the build directory under CTest.

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <petsc.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/geom/Vertex.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/gauss/SimplexRule.hh>
#include <fall_n/geom/LagrangeCell.hh>
#include <fall_n/geom/SerendipityCell.hh>
#include <fall_n/geom/SimplexCell.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/cells.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/util/Timer.hh>

namespace {

constexpr bool approx(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) <= tol;
}

template <std::size_t NumNodes>
std::array<PetscInt, NumNodes> consecutive_ids()
{
    std::array<PetscInt, NumNodes> ids{};
    for (std::size_t i = 0; i < NumNodes; ++i) {
        ids[i] = static_cast<PetscInt>(i);
    }
    return ids;
}

struct Hex20Fixture {
    static constexpr std::size_t dim = 3;
    using element_type = fall_n::mesh::Serendipity<3, 3, 2>;
    using integrator_type = fall_n::gauss::Legendre<3, 3, 3>;

    std::array<fall_n::geom::Vertex<dim>, element_type::num_nodes> nodes;
    std::array<PetscInt, element_type::num_nodes> ids;
    element_type element;
    integrator_type integrator;
    fall_n::mesh::Cell<dim> geom;

    static auto make_nodes()
    {
        constexpr auto ref_nodes = fall_n::geom::SerendipityCell<3, 2>::reference_nodes;
        std::array<fall_n::geom::Vertex<dim>, element_type::num_nodes> result{
            {fall_n::geom::Vertex<dim>{0, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{1, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{2, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{3, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{4, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{5, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{6, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{7, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{8, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{9, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{10, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{11, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{12, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{13, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{14, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{15, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{16, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{17, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{18, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{19, 0.0, 0.0, 0.0}}};

        for (std::size_t i = 0; i < result.size(); ++i) {
            const auto xi = ref_nodes[i].coord();
            result[i] = fall_n::geom::Vertex<dim>{i, 0.5 * (xi[0] + 1.0), 0.5 * (xi[1] + 1.0),
                                                  0.5 * (xi[2] + 1.0)};
        }
        return result;
    }

    Hex20Fixture()
        : nodes(make_nodes()),
          ids(consecutive_ids<element_type::num_nodes>()),
          element(std::size_t{0}, std::span<PetscInt>(ids)),
          geom(element, integrator)
    {
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            geom.bind_point(i, &nodes[i]);
        }
        geom.setup_integration_points(0);
    }
};

struct Tet10Fixture {
    static constexpr std::size_t dim = 3;
    using element_type = fall_n::mesh::Simplex<3, 3, 2>;
    using integrator_type = fall_n::gauss::SimplexRule<3, 2>;

    std::array<fall_n::geom::Vertex<dim>, 10> nodes;
    std::array<PetscInt, 10> ids;
    element_type element;
    integrator_type integrator;
    fall_n::mesh::Cell<dim> geom;

    static auto make_nodes()
    {
        constexpr auto ref_nodes = fall_n::geom::SimplexCell<3, 2>::reference_nodes;
        std::array<fall_n::geom::Vertex<dim>, 10> result{
            {fall_n::geom::Vertex<dim>{0, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{1, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{2, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{3, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{4, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{5, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{6, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{7, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{8, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{9, 0.0, 0.0, 0.0}}};

        for (std::size_t i = 0; i < result.size(); ++i) {
            const auto xi = ref_nodes[i].coord();
            result[i] = fall_n::geom::Vertex<dim>{i, xi[0], xi[1], xi[2]};
        }
        return result;
    }

    Tet10Fixture()
        : nodes(make_nodes()),
          ids(consecutive_ids<10>()),
          element(std::size_t{0}, std::span<PetscInt>(ids)),
          geom(element, integrator)
    {
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            geom.bind_point(i, &nodes[i]);
        }
        geom.setup_integration_points(0);
    }
};

struct Hex27Fixture {
    static constexpr std::size_t dim = 3;
    using element_type = fall_n::mesh::Lagrange<3, 3, 3, 3>;
    using integrator_type = fall_n::gauss::Legendre<3, 3, 3>;

    std::array<fall_n::geom::Vertex<dim>, element_type::num_nodes> nodes;
    std::array<PetscInt, element_type::num_nodes> ids;
    element_type element;
    integrator_type integrator;
    fall_n::mesh::Cell<dim> geom;

    static auto make_nodes()
    {
        constexpr auto ref_nodes = fall_n::geom::LagrangeCell<3, 3, 3>::reference_nodes;
        std::array<fall_n::geom::Vertex<dim>, element_type::num_nodes> result{
            {fall_n::geom::Vertex<dim>{0, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{1, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{2, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{3, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{4, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{5, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{6, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{7, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{8, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{9, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{10, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{11, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{12, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{13, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{14, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{15, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{16, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{17, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{18, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{19, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{20, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{21, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{22, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{23, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{24, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{25, 0.0, 0.0, 0.0},
             fall_n::geom::Vertex<dim>{26, 0.0, 0.0, 0.0}}};

        for (std::size_t i = 0; i < result.size(); ++i) {
            const auto xi = ref_nodes[i].coord();
            result[i] = fall_n::geom::Vertex<dim>{i, 0.5 * (xi[0] + 1.0), 0.5 * (xi[1] + 1.0),
                                                  0.5 * (xi[2] + 1.0)};
        }
        return result;
    }

    Hex27Fixture()
        : nodes(make_nodes()),
          ids(consecutive_ids<element_type::num_nodes>()),
          element(std::size_t{0}, std::span<PetscInt>(ids)),
          geom(element, integrator)
    {
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            geom.bind_point(i, &nodes[i]);
        }
    }
};

void attach_scalar_field(vtkUnstructuredGrid* grid,
                         const std::string& name,
                         const std::vector<double>& values)
{
    auto array = vtkSmartPointer<vtkDoubleArray>::New();
    array->SetNumberOfComponents(1);
    array->SetNumberOfTuples(static_cast<vtkIdType>(values.size()));
    array->SetName(name.c_str());
    for (vtkIdType i = 0; i < array->GetNumberOfTuples(); ++i) {
        array->SetTuple1(i, values[static_cast<std::size_t>(i)]);
    }
    grid->GetPointData()->AddArray(array);
}

std::filesystem::path output_dir()
{
    return fall_n::test::out_dir("mesh.serendipity");
}

template <typename NodesArray>
void write_element(const fall_n::mesh::Cell<3>& geom,
                   const NodesArray& nodes,
                   const std::string& prefix)
{
    const auto out_base = output_dir();

    vtkNew<vtkPoints> points;
    points->SetNumberOfPoints(static_cast<vtkIdType>(nodes.size()));

    std::vector<double> nodal_scalar(nodes.size(), 0.0);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        points->SetPoint(static_cast<vtkIdType>(nodes[i].id()), nodes[i].coord(0),
                         nodes[i].coord(1), nodes[i].coord(2));
        nodal_scalar[i] = nodes[i].coord(0) + nodes[i].coord(1) + nodes[i].coord(2);
    }

    vtkNew<vtkUnstructuredGrid> mesh;
    mesh->SetPoints(points);

    vtkIdType ids[64];
    const auto nn = fall_n::io::vtk::ordered_node_ids(geom, ids);
    const auto ct = fall_n::io::vtk::cell_type(geom.tdim(), geom.num_nodes());
    mesh->InsertNextCell(ct, static_cast<vtkIdType>(nn), ids);
    attach_scalar_field(mesh, "nodal_sum_coords", nodal_scalar);
    fall_n::io::vtk::write_grid(mesh, (out_base / (prefix + "_mesh.vtu")).string());

    vtkNew<vtkPoints> gauss_points;
    gauss_points->SetNumberOfPoints(static_cast<vtkIdType>(geom.integration_points().size()));
    std::vector<double> gauss_scalar(geom.integration_points().size(), 0.0);

    for (const auto& gp : geom.integration_points()) {
        gauss_points->SetPoint(gp.id(), gp.coord(0), gp.coord(1), gp.coord(2));
        gauss_scalar[static_cast<std::size_t>(gp.id())] = gp.coord(0) + gp.coord(1) + gp.coord(2);
    }

    vtkNew<vtkUnstructuredGrid> gauss_grid;
    gauss_grid->SetPoints(gauss_points);
    for (const auto& gp : geom.integration_points()) {
        const vtkIdType point_id = gp.id();
        gauss_grid->InsertNextCell(VTK_VERTEX, 1, &point_id);
    }
    attach_scalar_field(gauss_grid, "gauss_sum_coords", gauss_scalar);
    fall_n::io::vtk::write_grid(gauss_grid, (out_base / (prefix + "_gauss.vtu")).string());
}

} // namespace

TEST_CASE("serendipity and simplex node counts")
{
    CHECK(fall_n::geom::detail::num_serendipity_nodes(1, 1) == 2);
    CHECK(fall_n::geom::detail::num_serendipity_nodes(1, 2) == 3);
    CHECK(fall_n::geom::detail::num_serendipity_nodes(2, 1) == 4);
    CHECK(fall_n::geom::detail::num_serendipity_nodes(2, 2) == 8);
    CHECK(fall_n::geom::detail::num_serendipity_nodes(3, 1) == 8);
    CHECK(fall_n::geom::detail::num_serendipity_nodes(3, 2) == 20);
    CHECK(fall_n::geom::detail::num_simplex_nodes(3, 2) == 10);
}

TEST_CASE("Hex20 reference nodes")
{
    using Cell = fall_n::geom::SerendipityCell<3, 2>;
    constexpr auto nodes = Cell::reference_nodes;

    CHECK(nodes.size() == 20);
    CHECK(approx(nodes[0].coord(0), -1.0));
    CHECK(approx(nodes[0].coord(1), -1.0));
    CHECK(approx(nodes[0].coord(2), -1.0));
    CHECK(approx(nodes[8].coord(0), 0.0));
    CHECK(approx(nodes[8].coord(1), -1.0));
    CHECK(approx(nodes[8].coord(2), -1.0));
    CHECK(approx(nodes[18].coord(0), 1.0));
    CHECK(approx(nodes[18].coord(1), 1.0));
    CHECK(approx(nodes[18].coord(2), 0.0));
}

TEST_CASE("Hex20 basis is a partition of unity")
{
    using Basis = fall_n::geom::SerendipityBasis<3, 2>;
    constexpr Basis basis{};

    const std::array<std::array<double, 3>, 4> pts{
        {{0.0, 0.0, 0.0}, {0.3, -0.4, 0.2}, {-0.7, 0.1, -0.2}, {0.5, 0.5, -0.5}}};

    for (const auto& pt : pts) {
        double sum = 0.0;
        for (std::size_t i = 0; i < Basis::num_nodes; ++i) {
            sum += basis.shape_function(i, pt);
        }
        INFO("point (" << pt[0] << ", " << pt[1] << ", " << pt[2] << ")");
        CHECK(approx(sum, 1.0, 1e-12));
    }
}

TEST_CASE("Hex20 basis has the Kronecker delta property")
{
    using Cell = fall_n::geom::SerendipityCell<3, 2>;
    constexpr auto nodes = Cell::reference_nodes;
    constexpr auto basis = Cell::basis;

    for (std::size_t a = 0; a < nodes.size(); ++a) {
        const auto xa = nodes[a].coord();
        for (std::size_t b = 0; b < nodes.size(); ++b) {
            const double expected = (a == b) ? 1.0 : 0.0;
            INFO("N_" << b << " at node " << a);
            CHECK(approx(basis.shape_function(b, xa), expected, 1e-12));
        }
    }
}

TEST_CASE("Hex20 basis reproduces a quadratic field")
{
    using Cell = fall_n::geom::SerendipityCell<3, 2>;
    constexpr auto nodes = Cell::reference_nodes;
    constexpr auto basis = Cell::basis;

    std::array<double, Cell::num_nodes> nodal_values{};
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto x = nodes[i].coord();
        nodal_values[i] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[0] * x[1] - 0.5 * x[1] * x[2];
    }

    constexpr std::array<double, 3> xi{0.2, -0.3, 0.4};
    const double interpolated = basis.interpolate(nodal_values, xi);
    const double exact =
        xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2] + xi[0] * xi[1] - 0.5 * xi[1] * xi[2];

    CHECK(approx(interpolated, exact, 1e-12));
}

TEST_CASE("Hex20 geometry integrates the unit cube")
{
    Hex20Fixture fx;

    CHECK(fx.geom.tdim() == 3);
    CHECK(fx.geom.num_nodes() == 20);
    CHECK(fx.geom.num_points() == 27);
    CHECK(approx(fx.geom.integrate([](std::span<const double>) { return 1.0; }), 1.0, 1e-12));

    // ∫ x y over the unit cube = 1/4
    const double mixed = fx.geom.integrate([&](std::span<const double> xi) {
        const auto X = fx.geom.position(xi);
        return X[0] * X[1];
    });
    CHECK(approx(mixed, 0.25, 1e-12));
}

TEST_CASE("Hex20 face geometry is an 8-node unit square")
{
    Hex20Fixture fx;
    auto face_indices = fx.geom.face_nodes(0);
    std::vector<PetscInt> face_ids;
    face_ids.reserve(face_indices.size());
    for (auto idx : face_indices) {
        face_ids.push_back(fx.geom.node_id(idx));
    }

    auto face = fx.geom.make_face(0, 100, std::span<PetscInt>(face_ids));
    for (std::size_t i = 0; i < face_indices.size(); ++i) {
        face.bind_point(i, &fx.nodes[face_indices[i]]);
    }

    CHECK(face.tdim() == 2);
    CHECK(face.num_nodes() == 8);
    CHECK(approx(face.integrate([](std::span<const double>) { return 1.0; }), 1.0, 1e-12));
}

TEST_CASE("quadratic simplex basis is a partition of unity")
{
    using Basis = fall_n::geom::SimplexBasis<3, 2>;
    constexpr Basis basis{};

    const std::array<std::array<double, 3>, 4> pts{
        {{0.25, 0.25, 0.25}, {0.10, 0.20, 0.30}, {0.60, 0.10, 0.10}, {0.00, 0.30, 0.20}}};

    for (const auto& pt : pts) {
        double sum = 0.0;
        for (std::size_t i = 0; i < 10; ++i) {
            sum += basis.shape_function(i, pt);
        }
        INFO("point (" << pt[0] << ", " << pt[1] << ", " << pt[2] << ")");
        CHECK(approx(sum, 1.0, 1e-12));
    }
}

TEST_CASE("Tet10 geometry integrates the unit tetrahedron")
{
    Tet10Fixture fx;

    CHECK(fx.geom.tdim() == 3);
    CHECK(fx.geom.num_nodes() == 10);
    CHECK(approx(fx.geom.integrate([](std::span<const double>) { return 1.0; }), 1.0 / 6.0, 1e-12));
}

TEST_CASE("VTK cell types of the serendipity elements")
{
    using namespace fall_n::io::vtk;
    CHECK(cell_type(2, 8) == VTK_QUADRATIC_QUAD);
    CHECK(cell_type(3, 20) == VTK_QUADRATIC_HEXAHEDRON);
    CHECK(cell_type(3, 10) == VTK_QUADRATIC_TETRA);
}

TEST_CASE("Hex20 and Tet10 VTK output files are written")
{
    Hex20Fixture hex;
    Tet10Fixture tet;

    write_element(hex.geom, hex.nodes, "serendipity_hex20_sample");
    write_element(tet.geom, tet.nodes, "serendipity_tet10_sample");

    namespace fs = std::filesystem;
    const auto out_base = output_dir();
    CHECK(fs::exists(out_base / "serendipity_hex20_sample_mesh.vtu"));
    CHECK(fs::exists(out_base / "serendipity_hex20_sample_gauss.vtu"));
    CHECK(fs::exists(out_base / "serendipity_tet10_sample_mesh.vtu"));
    CHECK(fs::exists(out_base / "serendipity_tet10_sample_gauss.vtu"));
}

TEST_CASE("repeated integration over the serendipity family accumulates exact volumes")
{
    Hex20Fixture hex20;
    Hex27Fixture hex27;
    Tet10Fixture tet_ser;

    std::array<fall_n::geom::Vertex<3>, 10> tet_nodes = tet_ser.nodes;
    auto tet_ids = consecutive_ids<10>();
    fall_n::mesh::Simplex<3, 3, 2> tet_lagrange(std::size_t{0}, std::span<PetscInt>(tet_ids));
    fall_n::gauss::SimplexRule<3, 2> tet_integrator;
    fall_n::mesh::Cell<3> tet_geom(tet_lagrange, tet_integrator);
    for (std::size_t i = 0; i < tet_nodes.size(); ++i) {
        tet_geom.bind_point(i, &tet_nodes[i]);
    }

    constexpr int repeats = 4000;
    fall_n::util::Stopwatch sw_hex20;
    fall_n::util::Stopwatch sw_hex27;
    fall_n::util::Stopwatch sw_tet_ser;
    fall_n::util::Stopwatch sw_tet_lag;

    sw_hex20.start();
    double vol20 = 0.0;
    for (int i = 0; i < repeats; ++i) {
        vol20 += hex20.geom.integrate([](std::span<const double>) { return 1.0; });
    }
    sw_hex20.stop();

    sw_hex27.start();
    double vol27 = 0.0;
    for (int i = 0; i < repeats; ++i) {
        vol27 += hex27.geom.integrate([](std::span<const double>) { return 1.0; });
    }
    sw_hex27.stop();

    sw_tet_ser.start();
    double vol_tet_ser = 0.0;
    for (int i = 0; i < repeats; ++i) {
        vol_tet_ser += tet_ser.geom.integrate([](std::span<const double>) { return 1.0; });
    }
    sw_tet_ser.stop();

    sw_tet_lag.start();
    double vol_tet_lag = 0.0;
    for (int i = 0; i < repeats; ++i) {
        vol_tet_lag += tet_geom.integrate([](std::span<const double>) { return 1.0; });
    }
    sw_tet_lag.stop();

    // Timings in seconds, shown with the checks below if they fail.
    INFO("HEX20 " << sw_hex20.elapsed() << " s, HEX27 " << sw_hex27.elapsed()
                  << " s, TET10 serendipity " << sw_tet_ser.elapsed() << " s, TET10 simplex "
                  << sw_tet_lag.elapsed() << " s");
    CHECK(approx(vol20, static_cast<double>(repeats), 1e-8));
    CHECK(approx(vol27, static_cast<double>(repeats), 1e-8));
    CHECK(approx(vol_tet_ser, repeats / 6.0, 1e-8));
    CHECK(approx(vol_tet_lag, repeats / 6.0, 1e-8));
}
