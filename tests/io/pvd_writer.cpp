// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests io::vtk::PvdWriter: the snapshot file names, the registered steps and the .pvd file it
// writes.

#include <filesystem>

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
