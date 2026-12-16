// Tests GroundMotionRecord, the damage criteria, section_snapshots() and the ground-motion boundary condition.
//
// Reads data/input/earthquakes/el_centro_1940_ns.dat from the source tree.

#include <cmath>
#include <filesystem>
#include <vector>

#include "doctest.h"

#include "header_files.hh"

namespace {

// Beam fixture without a Domain.
struct BeamFixture3D {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 0.0, 0.0, 3.0};

    fall_n::mesh::Lagrange<3, 2> element{
        std::array<fall_n::Node<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    BeamFixture3D() { geom.set_plex_id(0); }
};

struct ShellFixture3D {
    fall_n::Node<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::Node<3> n1{1, 1.0, 0.0, 0.0};
    fall_n::Node<3> n2{2, 1.0, 1.0, 0.0};
    fall_n::Node<3> n3{3, 0.0, 1.0, 0.0};

    fall_n::mesh::Lagrange<3, 2, 2> element{
        std::array<fall_n::Node<3>*, 4>{&n0, &n1, &n2, &n3}};
    fall_n::gauss::Legendre<2, 2> integrator{};
    fall_n::mesh::Cell<3> geom{element, integrator};

    ShellFixture3D() { geom.set_plex_id(0); }
};

std::filesystem::path el_centro_path() {
#ifdef FALL_N_SOURCE_DIR
    return std::filesystem::path(FALL_N_SOURCE_DIR) / "data/input/earthquakes/el_centro_1940_ns.dat";
#else
    return "data/input/earthquakes/el_centro_1940_ns.dat";
#endif
}

} // namespace


TEST_CASE("GroundMotionRecord parses the El Centro two-column file") {
    auto record = fall_n::bc::Accelerogram::from_file(el_centro_path(), 1.0);

    INFO("PGA = " << record.pga() << " g at t = " << record.pga_time()
         << " s (" << record.num_samples() << " points)");
    CHECK(record.num_samples() >= 400);
    CHECK(std::abs(record.dt() - 0.02) < 0.001);
    CHECK(std::abs(record.duration() - 10.0) < 0.1);
    CHECK(std::abs(record.pga() - 0.3194) < 0.02);
    CHECK(std::abs(record.pga_time() - 4.80) < 0.1);
}


TEST_CASE("GroundMotionRecord time function is piecewise linear") {
    auto record = fall_n::bc::Accelerogram::from_vectors(
        {0.0, 1.0, 2.0},
        {0.0, 5.0, -3.0},
        "test_record");

    auto tf = record.as_time_function();

    CHECK(std::abs(tf(0.0))       < 1e-10);
    CHECK(std::abs(tf(1.0) - 5.0) < 1e-10);
    CHECK(std::abs(tf(2.0) + 3.0) < 1e-10);
    CHECK(std::abs(tf(0.5) - 2.5) < 1e-10);
    // Zero past the end of the record.
    CHECK(std::abs(tf(3.0))       < 1e-10);
}


TEST_CASE("GroundMotionRecord scale factor converts g to m/s^2") {
    auto record = fall_n::bc::Accelerogram::from_file(el_centro_path(), 9.81);
    INFO("PGA (scaled) = " << record.pga() << " m/s^2");
    CHECK(std::abs(record.pga() - 0.3194 * 9.81) < 0.2);
}


TEST_CASE("section_snapshots of a fiber beam carry fibers") {
    BeamFixture3D fix;

    auto col_section = fall_n::rc::make_section(fall_n::rc::ColumnSpec{
        .b = 0.30, .h = 0.30, .cover = 0.03, .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = 25.0, .nu = 0.2,
        .steel_E = 200000.0, .steel_fy = 420.0, .steel_b = 0.01,
        .tie_fy = 420.0,
    });

    fall_n::elem::BeamElement<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> beam{&fix.geom, col_section};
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


TEST_CASE("section_snapshots of an elastic beam carry beam data and no fibers") {
    BeamFixture3D fix;

    fall_n::mat::TimoshenkoBeamMaterial3D mat_inst{200000.0, 80000.0, 0.01, 8.33e-6, 8.33e-6, 1.41e-5, 5.0/6.0, 5.0/6.0};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_inst, fall_n::mat::ElasticUpdate{}};

    fall_n::elem::BeamElement<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation> beam{&fix.geom, material};
    fall_n::elem::StructuralElement se{beam};

    auto snapshots = se.section_snapshots();
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_beam());
        CHECK(!snapshots[0].has_fibers());
    }
}


TEST_CASE("MaxStrainDamageCriterion reports no damage at zero displacement") {
    BeamFixture3D fix;

    auto col_section = fall_n::rc::make_section(fall_n::rc::ColumnSpec{
        .b = 0.30, .h = 0.30, .cover = 0.03, .bar_diameter = 0.016,
        .tie_spacing = 0.10,
        .fpc = 25.0, .nu = 0.2,
        .steel_E = 200000.0, .steel_fy = 420.0, .steel_b = 0.01,
        .tie_fy = 420.0,
    });

    fall_n::elem::BeamElement<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational> beam{&fix.geom, col_section};
    fall_n::elem::StructuralElement se{beam};

    const double eps_y = 420.0 / 200000.0;
    fall_n::MaxStrainDamageCriterion criterion(eps_y);

    CHECK(criterion.name() == "max_strain_ratio");

    auto info = criterion.evaluate_element(se, 0, nullptr);
    CHECK(info.damage_index < 1e-10);

    auto fibers = criterion.evaluate_fibers(se, 0, nullptr);
    CHECK(!fibers.empty());
}


TEST_CASE("CallableDamageCriterion injects a user criterion") {
    auto custom = fall_n::make_damage_criterion(
        "AlwaysHalf",
        [](const fall_n::elem::StructuralElement& /*elem*/, std::size_t idx, Vec /*u*/) {
            return fall_n::ElementDamageInfo{
                .element_index = idx,
                .damage_index  = 0.5
            };
        });

    CHECK(custom.name() == "AlwaysHalf");

    BeamFixture3D fix;
    fall_n::mat::TimoshenkoBeamMaterial3D mat_inst{200000.0, 80000.0, 0.01, 8.33e-6, 8.33e-6, 1.41e-5, 5.0/6.0, 5.0/6.0};
    fall_n::Material<fall_n::mat::Timoshenko3D> material{mat_inst, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::BeamElement<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation> beam{&fix.geom, material};
    fall_n::elem::StructuralElement se{beam};

    auto info = custom.evaluate_element(se, 42, nullptr);
    CHECK(std::abs(info.damage_index - 0.5) < 1e-10);
    CHECK(info.element_index == 42);

    // A clone evaluates the same criterion.
    auto cloned = custom.clone();
    auto info2 = cloned->evaluate_element(se, 7, nullptr);
    CHECK(std::abs(info2.damage_index - 0.5) < 1e-10);
}


TEST_CASE("ground motion from file enters a BoundaryConditionSet") {
    const auto record = fall_n::bc::Accelerogram::from_file(el_centro_path(), 9.81);
    fall_n::bc::UniformExcitation gm{0, record.as_time_function()};

    CHECK(gm.axis == 0);
    CHECK(gm.acceleration != nullptr);

    double a_peak = gm.acceleration(4.80);
    INFO("a(4.80) = " << a_peak << " m/s^2");
    // Near the PGA time the scaled acceleration is large.
    CHECK(std::abs(a_peak) > 2.0);

    fall_n::bc::Pattern<3> bcs;
    bcs.add_excitation(std::move(gm));
    CHECK(bcs.has_excitation());
    CHECK(bcs.excitations().size() == 1);
}


TEST_CASE("section_snapshots of an elastic shell carry shell data and no fibers") {
    ShellFixture3D fix;

    fall_n::mat::MindlinShellMaterial slab{25000.0, 0.2, 0.15};
    auto slab_material = fall_n::Material<fall_n::mat::Shell3D>{slab, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::MITC4Shell<fall_n::mat::Shell3D, fall_n::kin::shell::detail::Corotational> shell{&fix.geom, slab_material};

    fall_n::elem::StructuralElement se{shell};

    auto snapshots = se.section_snapshots();
    CHECK(!snapshots.empty());
    if (!snapshots.empty()) {
        CHECK(snapshots[0].has_shell());
        CHECK(!snapshots[0].has_fibers());
    }
}
