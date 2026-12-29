// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The readings of a model on several ranks. Every rank solves one problem twice: whole, on a
// domain of its own, and with the mesh spread over all of them. A query, a recorder and a director
// give every rank the value of the whole model, one rank writes the tables, and the VTK files of
// the ranks add up to the model, with the nodal stress of the whole one on their borders. A rank
// without elements reads the same values, and a criterion that throws on one rank throws on all.
//
// CTest runs the program on one rank and, when mpiexec is available, on two and on three.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkDataArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/io/DamageTracker.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/io/PeakTracker.hh>
#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/vtk/point_fields.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/Trigger.hh>

namespace {

namespace bc = fall_n::bc;
namespace io = fall_n::io;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
namespace solve = fall_n::solve;
using fall_n::petsc::Scope;
using Solid = fall_n::elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

int world_rank()
{
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    return rank;
}

int world_size()
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return size;
}

/// Directory of the files, emptied once by rank 0; each number of ranks has its own.
std::filesystem::path output()
{
    static const std::filesystem::path dir = [] {
        const std::string name = std::format("io.ranks_np{}", world_size());
        std::filesystem::path out = std::filesystem::path{"test_output"} / name;
        if (world_rank() == 0) {
            out = fall_n::test::out_dir(name);
        }
        MPI_Barrier(PETSC_COMM_WORLD);
        return out;
    }();
    return dir;
}

std::string text_of(const std::filesystem::path& path)
{
    std::ifstream in{path};
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

/// How close two readings of the two models are, with the tolerance of the solvers.
bool close(double a, double b)
{
    return std::abs(a - b) <= 1.0e-8 * std::max({1.0e-3, std::abs(a), std::abs(b)});
}

mat::J2Plasticity<mat::Solid3D> plastic()
{
    return mat::J2Plasticity<mat::Solid3D>{{.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}};
}

/// A cantilever of 2 × 2 × 6 plastic cubes under a tip load, whole or spread over the ranks.
struct Cantilever {
    std::pair<fall_n::Domain<3>, mesh::BoxGrid> mesh;
    SolidModel model;

    static constexpr std::size_t tip = 62; // the last node, at (1, 1, 6)

    explicit Cantilever(MPI_Comm comm)
        : mesh{mesh::make_box({.width = 2.0,
                               .height = 2.0,
                               .length = 6.0,
                               .num_cells_x = 2,
                               .num_cells_y = 2,
                               .num_cells_z = 6},
                              comm)},
          model{mesh.first, plastic()}
    {
        model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
        model.domain().add_plane_faces("top", 2, 6.0);
        model.apply_surface_traction("top", 0.02, 0.005, 0.1);
    }

    Cantilever(const Cantilever&) = delete;
    Cantilever& operator=(const Cantilever&) = delete;
};

/// Largest z of the centroid of an element, its demand here: the criterion reads no state.
struct Height {
    [[nodiscard]] solve::ElementDemand
    evaluate(const Solid& element, std::size_t index, fall_n::petsc::DofField) const
    {
        const auto x = element.cell()->position(std::array{0.0, 0.0, 0.0});
        return {.element = index, .ratio = x[2] + 0.1 * x[0], .trigger = "height"};
    }
    [[nodiscard]] std::string name() const { return "height"; }
};

/// No demand on any element.
struct Calm {
    [[nodiscard]] solve::ElementDemand
    evaluate(const Solid&, std::size_t index, fall_n::petsc::DofField) const
    {
        return {.element = index};
    }
    [[nodiscard]] std::string name() const { return "calm"; }
};

/// A criterion that refuses every element.
struct Refusal {
    [[nodiscard]] solve::ElementDemand
    evaluate(const Solid&, std::size_t, fall_n::petsc::DofField) const
    {
        throw fall_n::Error{fall_n::ErrorKind::unsupported, "this element has no demand"};
    }
    [[nodiscard]] std::string name() const { return "refusal"; }
};

/// Reads the files of the ranks for one snapshot, or the only one.
std::vector<vtkSmartPointer<vtkUnstructuredGrid>> read_parts(const std::filesystem::path& path)
{
    MPI_Barrier(PETSC_COMM_WORLD); // every rank has written its file
    std::vector<vtkSmartPointer<vtkUnstructuredGrid>> parts;
    for (int rank = 0; rank < world_size(); ++rank) {
        const std::string name =
            world_size() == 1 ? path.string() : io::vtk::part_filename(path.string(), rank);
        vtkNew<vtkXMLUnstructuredGridReader> reader;
        reader->SetFileName(name.c_str());
        reader->Update();
        parts.emplace_back(reader->GetOutput());
    }
    return parts;
}

} // namespace

TEST_CASE("a query gives every rank the value of the whole model")
{
    Cantilever whole{PETSC_COMM_SELF};
    REQUIRE(fall_n::NonlinearAnalysis{whole.model}.solve_incremental({.count = 3}));
    Cantilever part{PETSC_COMM_WORLD};
    REQUIRE(fall_n::NonlinearAnalysis{part.model}.solve_incremental({.count = 3}));

    for (const std::size_t id : {std::size_t{0}, std::size_t{31}, Cantilever::tip}) {
        const Eigen::Vector3d u = io::translation(part.model, id);
        const Eigen::Vector3d expected = io::translation(whole.model, id);
        for (int d = 0; d < 3; ++d) {
            CHECK(close(u[d], expected[d]));
        }
        CHECK(io::nodal_dof_value(part.model, part.model.displacement(), id, 2) == u[2]);
    }
    CHECK(close(io::max_translation(part.model), io::max_translation(whole.model)));
    CHECK(close(io::max_component(part.model, 1), io::max_component(whole.model, 1)));

    // The reactions of the nine nodes of the base hold the traction on the top.
    Eigen::Vector3d total = Eigen::Vector3d::Zero();
    for (std::size_t id = 0; id < 9; ++id) {
        const Eigen::VectorXd r = io::reaction(part.model, id);
        const Eigen::VectorXd expected = io::reaction(whole.model, id);
        REQUIRE(r.size() == 3);
        for (int d = 0; d < 3; ++d) {
            CHECK(close(r[d], expected[d]));
        }
        total += r;
    }
    CHECK(close(std::abs(total[0]), 4.0 * 0.02));
    CHECK(close(std::abs(total[2]), 4.0 * 0.1));

    // A node that the mesh does not have is an error on every rank.
    CHECK_THROWS_AS(static_cast<void>(io::translation(part.model, 9999)), fall_n::Error);

    // A rank that reads its own part has the nodes of that part.
    for (std::size_t id = 0; id <= Cantilever::tip; ++id) {
        if (part.model.has_node(id)) {
            CHECK(io::translation(part.model, id, Scope::this_rank) ==
                  io::translation(part.model, id, Scope::this_rank));
        } else {
            CHECK_THROWS_AS(static_cast<void>(io::translation(part.model, id, Scope::this_rank)),
                            fall_n::Error);
        }
    }
    CHECK(io::max_translation(part.model, Scope::this_rank) <= io::max_translation(part.model));
}

TEST_CASE("the recorders hold the whole model on every rank, and one rank writes")
{
    using Recorder = io::NodeRecorder<SolidModel>;
    /// What the recorders of one run hold.
    struct Record {
        std::vector<std::vector<double>> samples;
        io::PeakTracker<SolidModel>::Peaks peaks;
        std::vector<solve::ElementDemand> demands;
    };
    const std::vector<Recorder::Channel> channels{{Cantilever::tip, 0}, {31, 2}, {0, 1}};
    const auto run = [&](Cantilever& cantilever, const std::string& name) {
        auto observers = solve::make_composite_observer<SolidModel>(
            Recorder{channels}, io::PeakTracker<SolidModel>{},
            io::DamageTracker<SolidModel>{Height{}, 1, 5});
        fall_n::NonlinearAnalysis analysis{cantilever.model};
        analysis.set_observer(observers);
        REQUIRE(analysis.solve_incremental({.count = 4}));

        const Recorder& nodes = observers.template get<0>();
        nodes.write_csv((output() / name).string());
        Record record;
        for (std::size_t c = 0; c < channels.size(); ++c) {
            record.samples.emplace_back(nodes.history(c).begin(), nodes.history(c).end());
        }
        record.peaks = observers.template get<1>().peaks();
        const auto ranking = observers.template get<2>().ranking();
        record.demands.assign(ranking.begin(), ranking.end());
        return record;
    };
    Cantilever whole{PETSC_COMM_SELF};
    const Record expected = run(whole, std::format("whole_{}.csv", world_rank()));
    Cantilever part{PETSC_COMM_WORLD};
    const Record record = run(part, "part.csv");

    for (std::size_t c = 0; c < channels.size(); ++c) {
        REQUIRE(expected.samples[c].size() == 4);
        REQUIRE(record.samples[c].size() == 4);
        for (std::size_t s = 0; s < 4; ++s) {
            CHECK(close(record.samples[c][s], expected.samples[c][s]));
        }
    }
    CHECK(close(record.peaks.norm, expected.peaks.norm));
    CHECK(close(record.peaks.ux, expected.peaks.ux));

    // The elements of the ranking have the numbers of the whole model.
    REQUIRE(record.demands.size() == expected.demands.size());
    for (std::size_t i = 0; i < expected.demands.size(); ++i) {
        CHECK(record.demands[i].element == expected.demands[i].element);
        CHECK(record.demands[i].trigger == "height");
    }

    MPI_Barrier(PETSC_COMM_WORLD);
    const std::string table = text_of(output() / "part.csv");
    CHECK(std::ranges::count(table, '\n') ==
          std::ranges::count(text_of(output() / "whole_0.csv"), '\n'));
}

TEST_CASE("a director stops every rank at the same step")
{
    const auto run = [](Cantilever& cantilever, auto make_director) {
        auto [director, trigger] = make_director();
        fall_n::NonlinearAnalysis analysis{cantilever.model};
        analysis.begin_incremental({.count = 8});
        REQUIRE(analysis.step_until(1.0, director) == solve::StepVerdict::pause);
        return *trigger;
    };
    Cantilever whole{PETSC_COMM_SELF};
    Cantilever part{PETSC_COMM_WORLD};
    SUBCASE("by a displacement")
    {
        const auto make = [] { return solve::pause_on_displacement<SolidModel>(0.01); };
        const auto expected = run(whole, make);
        const auto trigger = run(part, make);
        CHECK(trigger.fired);
        CHECK(trigger.step == expected.step);
        CHECK(close(trigger.value, expected.value));
    }
    SUBCASE("by a demand, on the element that has it")
    {
        const auto make = [] { return solve::pause_on_damage<SolidModel>(Height{}, 5.0); };
        const auto expected = run(whole, make);
        const auto trigger = run(part, make);
        CHECK(trigger.step == expected.step);
        CHECK(trigger.element == expected.element);
        CHECK(trigger.value == expected.value);
    }
}

TEST_CASE("a director reads a mesh with fewer cells than ranks")
{
    auto [domain, grid] = mesh::make_box({.width = 1.0,
                                          .height = 1.0,
                                          .length = 1.0,
                                          .num_cells_x = 1,
                                          .num_cells_y = 1,
                                          .num_cells_z = 1},
                                         PETSC_COMM_WORLD);
    SolidModel model{domain, plastic()};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.add_load(static_cast<std::size_t>(grid.node_id(1, 1, 1)), 0.0, 0.0, 0.01);
    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 2});

    SUBCASE("the demand of the only cell")
    {
        auto [director, trigger] = solve::pause_on_damage<SolidModel>(Height{}, 0.1);
        CHECK(analysis.step_until(1.0, director) == solve::StepVerdict::pause);
        CHECK(trigger->element == 0);
        CHECK(close(trigger->value, 0.5)); // the box is centered on the z axis
    }
    SUBCASE("no demand at all")
    {
        auto [director, trigger] = solve::pause_on_damage<SolidModel>(Calm{}, 0.1);
        CHECK(analysis.step_until(1.0, director) == solve::StepVerdict::proceed);
        CHECK_FALSE(trigger->fired);
    }
    SUBCASE("a criterion that throws on the rank of the cell")
    {
        auto [director, trigger] = solve::pause_on_damage<SolidModel>(Refusal{}, 0.1);
        CHECK_THROWS_AS(static_cast<void>(analysis.step_until(1.0, director)), fall_n::Error);
        CHECK_FALSE(trigger->fired);
    }
}

TEST_CASE("the VTK files of the ranks add up to the model")
{
    Cantilever whole{PETSC_COMM_SELF};
    REQUIRE(fall_n::NonlinearAnalysis{whole.model}.solve_incremental({.count = 4}));
    Cantilever part{PETSC_COMM_WORLD};
    REQUIRE(fall_n::NonlinearAnalysis{part.model}.solve_incremental({.count = 4}));

    for (const auto projection :
         {io::vtk::Projection::lumped_l2, io::vtk::Projection::volume_average,
          io::vtk::Projection::patch_recovery}) {
        CAPTURE(static_cast<int>(projection));
        const auto write = [&](Cantilever& cantilever, const std::string& name) {
            io::vtk::ModelExporter exporter{cantilever.model};
            exporter.set_displacement();
            exporter.compute_material_fields(projection);
            exporter.write_mesh((output() / (name + ".vtu")).string());
            exporter.write_gauss_points((output() / (name + "_points.vtu")).string());
        };
        const std::string own = std::format("whole_{}", world_rank());
        write(whole, own);
        write(part, "part");

        vtkNew<vtkXMLUnstructuredGridReader> reader;
        reader->SetFileName((output() / (own + ".vtu")).string().c_str());
        reader->Update();
        auto* expected = reader->GetOutput();
        const auto parts = read_parts(output() / "part.vtu");

        vtkIdType num_cells = 0;
        for (const auto& grid : parts) {
            num_cells += grid->GetNumberOfCells();
            // The node of a point follows from its position in the box, whose axis is z.
            for (vtkIdType p = 0; p < grid->GetNumberOfPoints(); ++p) {
                const double* x = grid->GetPoint(p);
                const auto id = static_cast<vtkIdType>(
                    std::lround((x[0] + 1.0) + 3.0 * (x[1] + 1.0) + 9.0 * x[2]));
                for (const char* name :
                     {"displacement", "nodal_stress_voigt", "nodal_equivalent_plastic_strain"}) {
                    auto* values = grid->GetPointData()->GetArray(name);
                    auto* reference = expected->GetPointData()->GetArray(name);
                    REQUIRE(values != nullptr);
                    REQUIRE(reference != nullptr);
                    double apart = 0.0;
                    for (int c = 0; c < values->GetNumberOfComponents(); ++c) {
                        apart = std::max(apart, std::abs(values->GetComponent(p, c) -
                                                         reference->GetComponent(id, c)));
                    }
                    CHECK(apart < 1.0e-8);
                }
            }
        }
        CHECK(num_cells == 24);

        vtkIdType num_points = 0;
        std::vector<double> ids;
        for (const auto& cloud : read_parts(output() / "part_points.vtu")) {
            num_points += cloud->GetNumberOfPoints();
            auto* gauss_id = cloud->GetPointData()->GetArray("gauss_id");
            REQUIRE(gauss_id != nullptr);
            for (vtkIdType p = 0; p < cloud->GetNumberOfPoints(); ++p) {
                ids.push_back(gauss_id->GetTuple1(p));
            }
        }
        CHECK(num_points == 24 * 8);
        std::ranges::sort(ids);
        CHECK(std::ranges::adjacent_find(ids) == ids.end());
        CHECK(ids.back() == 24.0 * 8.0 - 1.0);
    }

    if (world_size() > 1) {
        const std::string index = text_of(output() / "part.pvd");
        for (int rank = 0; rank < world_size(); ++rank) {
            CHECK(index.find(std::format("part=\"{}\" file=\"part_r{}.vtu\"", rank, rank)) !=
                  std::string::npos);
        }
    }

    REQUIRE(io::vtk::write_point_fields((output() / "points.vtu").string(), part.model));
    vtkIdType num_points = 0;
    double last = 0.0;
    for (const auto& cloud : read_parts(output() / "points.vtu")) {
        num_points += cloud->GetNumberOfPoints();
        std::array<double, 2> range{};
        cloud->GetPointData()->GetArray("element_id")->GetRange(range.data());
        last = std::max(last, range[1]);
    }
    CHECK(num_points == 24 * 8);
    CHECK(last == 23.0);
}
