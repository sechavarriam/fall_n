// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests bc::Accelerogram, the damage criteria, section_snapshots() and the ground-motion
// boundary condition.
//
// The record cases write a synthetic two-column pulse (tests/support/records.hh) in the output
// directory of the test.

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/bc/Accelerogram.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/shell/Corotational.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include "paths.hh"
#include "records.hh"

namespace {

std::filesystem::path pulse_file()
{
    return fall_n::test::out_dir("bc.accelerogram") / "two_column.dat";
}

// Beam fixture without a Domain.
struct BeamFixture3D {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 0.0, 0.0, 3.0};

    fall_n::mesh::Lagrange<3, 2> element{std::array<fall_n::Node<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    BeamFixture3D() { geom.set_plex_id(0); }
};

struct ShellFixture3D {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::Node<3> n2{2, 1.0, 1.0, 0.0};
    fall_n::Node<3> n3{3, 0.0, 1.0, 0.0};

    fall_n::mesh::Lagrange<3, 2, 2> element{std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}};
    fall_n::gauss::Legendre<2, 2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    ShellFixture3D() { geom.set_plex_id(0); }
};

} // namespace

TEST_CASE("Accelerogram parses a two-column file")
{
    const auto synthetic = fall_n::test::two_column_record(pulse_file());
    auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 1.0);

    INFO("PGA = " << record.pga() << " g at t = " << record.pga_time() << " s ("
                  << record.num_samples() << " points)");
    CHECK(record.num_samples() == synthetic.a.size());
    CHECK(std::abs(record.dt() - synthetic.dt) < 1e-12);
    CHECK(std::abs(record.duration() - 10.0) < 1e-12);
    CHECK(std::abs(record.pga() - synthetic.pga) < 1e-12);
    CHECK(std::abs(record.pga_time() - synthetic.pga_time) < 1e-12);
}

TEST_CASE("Accelerogram time function is piecewise linear")
{
    auto record =
        fall_n::bc::Accelerogram::from_vectors({0.0, 1.0, 2.0}, {0.0, 5.0, -3.0}, "test_record");

    auto tf = record.as_time_function();

    CHECK(std::abs(tf(0.0)) < 1e-10);
    CHECK(std::abs(tf(1.0) - 5.0) < 1e-10);
    CHECK(std::abs(tf(2.0) + 3.0) < 1e-10);
    CHECK(std::abs(tf(0.5) - 2.5) < 1e-10);
    // Zero past the end of the record.
    CHECK(std::abs(tf(3.0)) < 1e-10);
}

TEST_CASE("Accelerogram scale factor converts g to m/s^2")
{
    const auto synthetic = fall_n::test::two_column_record(pulse_file());
    auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 9.81);
    INFO("PGA (scaled) = " << record.pga() << " m/s^2");
    CHECK(std::abs(record.pga() - 9.81 * synthetic.pga) < 1e-12);
}

TEST_CASE("section_snapshots of a fiber beam carry fibers")
{
    BeamFixture3D fix;

    auto col_section = fall_n::rc::make_section(fall_n::rc::ColumnSpec{
        .b = 0.30,
        .h = 0.30,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = 25.0,
        .nu = 0.2,
        .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
        .tie_fy = 420.0,
    });

    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> beam{
        &fix.geom, col_section};
    fall_n::elem::StructuralElement se{beam};

    auto snapshots = se.section_snapshots();
    CHECK(!snapshots.empty());
    auto ngp = fix.geom.num_points();
    // One snapshot per Gauss point.
    CHECK(snapshots.size() == ngp);

    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_fibers());
        if (snapshots[0].has_fibers()) {
            CHECK(snapshots[0].fibers.size() > 0);
        }
    }
}

TEST_CASE("section_snapshots of an elastic beam carry beam data and no fibers")
{
    BeamFixture3D fix;

    fall_n::mat::TimoshenkoMaterial3D mat_inst{{.E = 200000.0,
                                                .G = 80000.0,
                                                .A = 0.01,
                                                .Iy = 8.33e-6,
                                                .Iz = 8.33e-6,
                                                .J = 1.41e-5,
                                                .ky = 5.0 / 6.0,
                                                .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation> beam{
        &fix.geom, material};
    fall_n::elem::StructuralElement se{beam};

    auto snapshots = se.section_snapshots();
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_beam());
        CHECK(!snapshots[0].has_fibers());
    }
}

TEST_CASE("MaxStrainDamageCriterion reports no damage at zero displacement")
{
    BeamFixture3D fix;

    auto col_section = fall_n::rc::make_section(fall_n::rc::ColumnSpec{
        .b = 0.30,
        .h = 0.30,
        .cover = 0.03,
        .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = 25.0,
        .nu = 0.2,
        .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
        .tie_fy = 420.0,
    });

    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> beam{
        &fix.geom, col_section};
    fall_n::elem::StructuralElement se{beam};

    const double eps_y = 420.0 / 200000.0;
    fall_n::solve::MaxStrain criterion(eps_y);

    CHECK(criterion.name() == "max_strain_ratio");

    auto info = criterion.evaluate(se, 0, nullptr);
    CHECK(info.ratio < 1e-10);

    auto fibers = criterion.evaluate_fibers(se, 0, nullptr);
    CHECK(!fibers.empty());
}

TEST_CASE("CallableDamageCriterion injects a user criterion")
{
    auto custom = fall_n::solve::make_damage_criterion(
        "AlwaysHalf",
        [](const fall_n::elem::StructuralElement& /*elem*/, std::size_t idx, Vec /*u*/) {
            return fall_n::solve::ElementDemand{.element = idx, .ratio = 0.5};
        });

    CHECK(custom.name() == "AlwaysHalf");

    BeamFixture3D fix;
    fall_n::mat::TimoshenkoMaterial3D mat_inst{{.E = 200000.0,
                                                .G = 80000.0,
                                                .A = 0.01,
                                                .Iy = 8.33e-6,
                                                .Iz = 8.33e-6,
                                                .J = 1.41e-5,
                                                .ky = 5.0 / 6.0,
                                                .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_inst, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation> beam{
        &fix.geom, material};
    fall_n::elem::StructuralElement se{beam};

    auto info = custom.evaluate(se, 42, nullptr);
    CHECK(std::abs(info.ratio - 0.5) < 1e-10);
    CHECK(info.element == 42);

    // A clone evaluates the same criterion.
    auto cloned = custom.clone();
    auto info2 = cloned->evaluate(se, 7, nullptr);
    CHECK(std::abs(info2.ratio - 0.5) < 1e-10);
}

TEST_CASE("ground motion from file enters a bc::Pattern")
{
    const auto synthetic = fall_n::test::two_column_record(pulse_file());
    const auto record = fall_n::bc::Accelerogram::from_file(synthetic.path, 9.81);
    fall_n::bc::UniformExcitation gm{0, record.as_time_function()};

    CHECK(gm.axis == 0);
    CHECK(gm.acceleration != nullptr);

    // At the time of the peak the excitation returns the scaled peak.
    double a_peak = gm.acceleration(synthetic.pga_time);
    INFO("a(" << synthetic.pga_time << ") = " << a_peak << " m/s^2");
    CHECK(std::abs(std::abs(a_peak) - 9.81 * synthetic.pga) < 1e-9);

    fall_n::bc::Pattern<3> bcs;
    bcs.add_excitation(std::move(gm));
    CHECK(bcs.has_excitation());
    CHECK(bcs.excitations().size() == 1);
}

TEST_CASE("section_snapshots of an elastic shell carry shell data and no fibers")
{
    ShellFixture3D fix;

    fall_n::mat::MindlinShellMaterial slab{{.E = 25000.0, .nu = 0.2, .t = 0.15}};
    auto slab_material = fall_n::Material<fall_n::mat::Shell3D>{slab, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::MITC4<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational> shell{
        &fix.geom, slab_material};

    fall_n::elem::StructuralElement se{shell};

    auto snapshots = se.section_snapshots();
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_shell());
        CHECK(!snapshots[0].has_fibers());
    }
}
