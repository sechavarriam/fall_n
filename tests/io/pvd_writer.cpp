// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests io::vtk::PvdWriter: the snapshot file names, the registered steps and the .pvd file it
// writes.

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "doctest.h"
#include "paths.hh"

#include <fall_n/io/vtk/PvdWriter.hh>

// =============================================================================
//  io::vtk::PvdWriter
// =============================================================================

TEST_CASE("PVD writer")
{
    const auto tmp = fall_n::test::out_dir("io.pvd_writer");
    auto base = (tmp / "simulation").string();

    fall_n::io::vtk::PvdWriter pvd(base);

    auto snap0 = (tmp / "simulation_000000.vtu").string();
    auto snap42 = (tmp / "simulation_000042.vtu").string();
    auto snap1 = (tmp / "simulation_000001.vtu").string();
    auto snap2 = (tmp / "simulation_000002.vtu").string();

    CHECK(pvd.snapshot_filename(0) == snap0);
    CHECK(pvd.snapshot_filename(42) == snap42);

    pvd.add(0.0, snap0);
    pvd.add(0.001, snap1);
    pvd.add(0.002, snap2);

    CHECK(pvd.num_steps() == 3);

    pvd.write();

    // Check that the .pvd file was created
    bool pvd_exists = std::filesystem::exists(tmp / "simulation.pvd");
    CHECK(pvd_exists);
}

TEST_CASE("the files of one snapshot are its parts")
{
    const auto tmp = fall_n::test::out_dir("io.pvd_parts");
    fall_n::io::vtk::PvdWriter pvd((tmp / "cracks").string());

    pvd.add(0.0, (tmp / "all_0.vtu").string());
    pvd.add_parts(0.5, {(tmp / "all_1.vtu").string(), (tmp / "visible_1.vtu").string()});
    pvd.add_parts(0.75, {(tmp / "all_2.vtu").string()});
    pvd.add_parts(1.0, {});
    CHECK(pvd.num_steps() == 3);
    pvd.write();

    std::ifstream file(tmp / "cracks.pvd");
    std::stringstream content;
    content << file.rdbuf();
    const std::string text = content.str();
    // A snapshot of one file has no part.
    CHECK(text.find("<DataSet timestep=\"0.00000000\" file=\"all_0.vtu\"/>") != std::string::npos);
    CHECK(text.find("<DataSet timestep=\"0.50000000\" part=\"0\" file=\"all_1.vtu\"/>") !=
          std::string::npos);
    CHECK(text.find("<DataSet timestep=\"0.50000000\" part=\"1\" file=\"visible_1.vtu\"/>") !=
          std::string::npos);
    CHECK(text.find("<DataSet timestep=\"0.75000000\" file=\"all_2.vtu\"/>") != std::string::npos);
    CHECK(text.find("1.00000000") == std::string::npos);
}
