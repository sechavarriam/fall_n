// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// An output file that cannot be written. A writer that a program calls creates the folder of its
// file and throws an Error of kind io that names the file. io::vtk::Recorder, which writes along a
// run, logs a warning and lets the run go on.

#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkUnstructuredGrid.h>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/io/vtk/CurveWriter.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/vtk/Recorder.hh>
#include <fall_n/io/vtk/point_fields.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/util/log.hh>

namespace {

namespace fs = std::filesystem;
namespace io = fall_n::io;

// Runs a write that must fail and checks that the error is of kind io and names the file.
template <typename Write>
void check_refused(const std::string& name, Write&& write)
{
    CAPTURE(name);
    std::string message;
    try {
        std::forward<Write>(write)();
    } catch (const fall_n::Error& error) {
        CHECK(error.kind() == fall_n::ErrorKind::io);
        message = error.what();
    }
    CHECK(message.find(name) != std::string::npos);
}

vtkNew<vtkUnstructuredGrid> one_point()
{
    vtkNew<vtkPoints> points;
    points->InsertNextPoint(0.0, 0.0, 0.0);
    vtkNew<vtkUnstructuredGrid> grid;
    grid->SetPoints(points);
    return grid;
}

io::vtk::Curve two_samples()
{
    io::vtk::Curve curve;
    curve.name = "loop";
    curve.x_name = "strain";
    curve.y_name = "stress";
    curve.samples = {{}, {.abscissa = 1.0, .ordinate = 2.0, .path_parameter = 1.0, .step = 1}};
    return curve;
}

// Exporter of one point: what a Recorder needs, without the fields of the model.
struct PointExporter {
    void write(const std::string& filename) const
    {
        io::vtk::write_grid(one_point().Get(), filename);
    }
};

} // namespace

TEST_CASE("a writer creates the folder of its file")
{
    const fs::path root = fall_n::test::out_dir("io.unwritable") / "new" / "folder";
    io::vtk::write_grid(one_point().Get(), (root / "grid" / "a.vtu").string());
    CHECK(fs::is_regular_file(root / "grid" / "a.vtu"));

    const io::vtk::CurveWriter curves;
    for (const std::string name : {"loop.vtp", "loop.vtt", "loop.csv"}) {
        CAPTURE(name);
        curves.write(two_samples(), (root / name / name).string());
        CHECK(fs::is_regular_file(root / name / name));
    }

    io::vtk::PvdWriter series{(root / "series" / "run").string()};
    series.add(0.0, (root / "grid" / "a.vtu").string());
    series.write();
    CHECK(fs::is_regular_file(root / "series" / "run.pvd"));
}

TEST_CASE("a file that cannot be written is an error that names it")
{
    const fs::path root = fall_n::test::out_dir("io.refused");
    // A folder with the name of each file, and a file with the name of a folder.
    for (const char* name : {"a.vtu", "a.vtp", "a.vtt", "a.csv", "a.vtm", "a.pvd"}) {
        fs::create_directories(root / name);
    }
    std::ofstream{root / "taken"} << "a file, not a folder";
    const auto path = [&root](const std::string& name) { return (root / name).string(); };

    check_refused("a.vtu", [&] { io::vtk::write_grid(one_point().Get(), path("a.vtu")); });
    check_refused("taken", [&] { io::vtk::write_grid(one_point().Get(), path("taken/b.vtu")); });
    const io::vtk::CurveWriter curves;
    for (const std::string name : {"a.vtp", "a.vtt", "a.csv"}) {
        check_refused(name, [&] { curves.write(two_samples(), path(name)); });
    }
    check_refused("a.vtm", [&] { curves.write_multiblock({two_samples()}, path("a.vtm")); });
    check_refused("a.pvd", [&] { io::vtk::PvdWriter{path("a")}.write(); });
}

TEST_CASE("the writers of a model and the recorder of a run")
{
    auto [domain, grid] = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                       .height = 1.0,
                                                                       .length = 1.0,
                                                                       .num_cells_x = 1,
                                                                       .num_cells_y = 1,
                                                                       .num_cells_z = 1});
    fall_n::Material material{fall_n::mat::LinearElastic3D{200.0, 0.3}};
    fall_n::Model model{domain, material};
    using ModelType = decltype(model);
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();

    const fs::path root = fall_n::test::out_dir("io.recorded");
    fs::create_directories(root / "a.csv");
    fs::create_directories(root / "a.vtu");
    const io::NodeRecorder<ModelType> nodes{{{.node = 0, .dof = 0}}};

    SUBCASE("the CSV of a recorder and the points of a model")
    {
        nodes.write_csv((root / "new" / "nodes.csv").string());
        CHECK(fs::is_regular_file(root / "new" / "nodes.csv"));
        check_refused("a.csv", [&] { nodes.write_csv((root / "a.csv").string()); });

        io::vtk::write_point_fields((root / "points" / "p.vtu").string(), model);
        CHECK(fs::is_regular_file(root / "points" / "p.vtu"));
        check_refused("a.vtu",
                      [&] { io::vtk::write_point_fields((root / "a.vtu").string(), model); });
    }
    SUBCASE("a snapshot that cannot be written does not stop the run")
    {
        fs::create_directories(root / "run" / "wall_000002.vtm");
        std::vector<std::string> warnings;
        fall_n::util::set_sink([&warnings](const fall_n::util::Message& message) {
            if (message.level == fall_n::util::Level::warning) {
                warnings.emplace_back(message.text);
            }
        });
        const auto make_exporter = [](const ModelType&) { return PointExporter{}; };
        io::vtk::Recorder<ModelType, decltype(make_exporter)> recorder{(root / "run").string(),
                                                                       "wall", 1, make_exporter};
        recorder.on_start(model);
        for (PetscInt step = 1; step <= 3; ++step) {
            recorder.on_step({.step = step, .time = 0.1 * step, .displacement = {}, .velocity = {}},
                             model);
        }
        recorder.on_end(model);
        fall_n::util::set_sink({});

        REQUIRE(warnings.size() == 1);
        CHECK(warnings.front().find("wall_000002.vtm") != std::string::npos);
        CHECK(recorder.pvd().num_steps() == 2);
        CHECK(fs::is_regular_file(root / "run" / "wall.pvd"));
    }
    SUBCASE("a folder that cannot exist stops the run before its first step")
    {
        std::ofstream{root / "taken"} << "a file, not a folder";
        const auto make_exporter = [](const ModelType&) { return PointExporter{}; };
        io::vtk::Recorder<ModelType, decltype(make_exporter)> recorder{(root / "taken").string(),
                                                                       "wall", 1, make_exporter};
        check_refused("taken", [&] { recorder.on_start(model); });
    }
}
