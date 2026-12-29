// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests solve::PointDemand on a reinforced-concrete beam: the demand of an element is the one
// that the criteria of the materials of its fibers gave at the last accepted step. A strain limit
// per material gives the strain ratio of each fiber by its role, the envelope keeps the largest
// ratio of the history, and a copy of the element carries the envelope along. In a model, a
// checkpoint of the analysis keeps the envelope of its step and restore brings it back.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dofs.hh"
#include "doctest.h"

#include <petsc.h>

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/StrainLimit.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/OnsetStrains.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/PointDemand.hh>

namespace {

namespace mat = fall_n::mat;
namespace rc = fall_n::rc;
namespace solve = fall_n::solve;
using fall_n::Material;

using Beam = fall_n::elem::Beam<mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>;

const rc::ColumnSpec column{
    .b = 0.30,
    .h = 0.30,
    .cover = 0.03,
    .bar_diameter = 0.016,
    .tie_spacing = 0.10,
    .fpc = 25.0,
    .nu = 0.2,
    .steel = {.E = 200000.0, .fy = 420.0, .b = 0.01},
    .tie_fy = 420.0,
};

const rc::OnsetStrains onset{.cracking = 1.2e-4, .yield = 2.0e-3, .compression = 1.8e-3};

/// A column of 3 m along z between two nodes, and a displacement vector for the six degrees of
/// freedom of each.
struct Column {
    fall_n::geom::Vertex<3> n0{0, 0.0, 0.0, 0.0};
    fall_n::geom::Vertex<3> n1{1, 0.0, 0.0, 3.0};
    fall_n::mesh::Lagrange<3, 2> line{std::array<const fall_n::geom::Vertex<3>*, 2>{&n0, &n1}};
    fall_n::gauss::Legendre<2> rule{};
    fall_n::mesh::Cell<3> cell{line, rule};
    fall_n::petsc::OwnedDofField u{};

    Column()
    {
        cell.set_plex_id(0);
        Vec vector = nullptr;
        REQUIRE(VecCreateSeq(PETSC_COMM_SELF, 12, &vector) == PETSC_SUCCESS);
        REQUIRE(VecSet(vector, 0.0) == PETSC_SUCCESS);
        u = fall_n::petsc::OwnedDofField{vector};
    }

    /// The displacement of the top node scaled by a factor: sway, shortening and rotations.
    fall_n::petsc::DofField top(double factor)
    {
        constexpr std::array<double, 6> shape{6.0e-3, -3.0e-3, -4.0e-4, 1.5e-3, 2.5e-3, 0.0};
        for (PetscInt i = 0; i < 6; ++i) {
            REQUIRE(VecSetValue(u.get(), 6 + i, factor * shape[static_cast<std::size_t>(i)],
                                INSERT_VALUES) == PETSC_SUCCESS);
        }
        REQUIRE(VecAssemblyBegin(u.get()) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyEnd(u.get()) == PETSC_SUCCESS);
        return u;
    }
};

/// Factors of the steps: loading, partial unloading, reversal and reloading.
constexpr std::array<double, 8> history{0.2, 0.6, 1.0, 0.4, -0.5, -1.1, 0.3, 0.9};

/// The strain limits of each role for the onset strains, without memory and with a name.
mat::StrainLimit limit_of(mat::FiberRole role)
{
    if (role == mat::FiberRole::steel) {
        return {.tension = onset.yield, .compression = onset.yield, .name = "steel"};
    }
    return {.tension = onset.cracking,
            .compression = onset.compression,
            .name = role == mat::FiberRole::confined ? "core" : "cover"};
}

/// The strain ratio of a fiber by its role and the sign of its strain.
double strain_ratio(const mat::FiberSample& fiber)
{
    const mat::StrainLimit limit = limit_of(fiber.role);
    return fiber.strain_xx >= 0.0 ? fiber.strain_xx / limit.tension
                                  : -fiber.strain_xx / limit.compression;
}

/// The column section whose materials carry their strain limit, without an envelope.
Material<mat::Timoshenko3D> limited_section()
{
    const Material<mat::Uniaxial> cover = Material<mat::Uniaxial>{
        mat::KentPark{{.fc = column.fpc}}}.with(limit_of(mat::FiberRole::unconfined));
    const Material<mat::Uniaxial> core = Material<mat::Uniaxial>{
        mat::KentPark{{.fc = column.fpc}}}.with(limit_of(mat::FiberRole::confined));
    const Material<mat::Uniaxial> steel = Material<mat::Uniaxial>{
        mat::MenegottoPinto{column.steel}}.with(limit_of(mat::FiberRole::steel));
    return rc::detail::make_axial_section(
        {.G = 10000.0, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 1.0e-3},
        rc::make_fibers(column, cover, core, steel));
}

} // namespace

TEST_CASE("the demand of an element is the strain ratio of its fibers, each against its material")
{
    Column model;
    Beam beam{&model.cell, limited_section()};
    fall_n::elem::StructuralElement element{beam};
    fall_n::test::number_dofs(fall_n::DofMap{2}, element);
    const solve::PointDemand criterion;
    CHECK(criterion.name() == "point_demand");

    // Before any step no fiber has a demand.
    CHECK(criterion.evaluate(element, 0, model.top(0.0)).ratio == 0.0);
    CHECK(criterion.evaluate(element, 0, model.top(0.0)).trigger == "unknown");

    bool concrete_led = false;
    for (const double factor : history) {
        CAPTURE(factor);
        const fall_n::petsc::DofField u = model.top(factor);
        element.commit(u);

        // Fiber by fiber: the ratio of the strain of the fiber to the limit of its role and sign.
        const auto fibers = criterion.evaluate_fibers(element, 7, u);
        const auto snapshots = element.section_snapshots(u);
        REQUIRE(!fibers.empty());
        std::size_t next = 0;
        solve::ElementDemand expected{.element = 7};
        for (std::size_t gp = 0; gp < snapshots.size(); ++gp) {
            for (std::size_t fi = 0; fi < snapshots[gp].fibers.size(); ++fi, ++next) {
                const auto& sample = snapshots[gp].fibers[fi];
                const double ratio = strain_ratio(sample);
                REQUIRE(fibers[next].point_id == gp);
                REQUIRE(fibers[next].fiber == fi);
                CHECK(fibers[next].ratio == ratio);
                CHECK(fibers[next].strain_xx == sample.strain_xx);
                CHECK(fibers[next].trigger == std::string{limit_of(sample.role).name});
                if (ratio > expected.ratio) {
                    expected.ratio = ratio;
                    expected.point_id = gp;
                    expected.fiber = fi;
                    expected.trigger = std::string{limit_of(sample.role).name};
                }
            }
        }
        CHECK(next == fibers.size());

        // The element: the largest of them, where it occurs and the name of its criterion.
        const auto demand = criterion.evaluate(element, 7, u);
        CHECK(demand.element == 7);
        CHECK(demand.ratio == expected.ratio);
        CHECK(demand.point_id == expected.point_id);
        CHECK(demand.fiber == expected.fiber);
        CHECK(demand.trigger == expected.trigger);
        CHECK(demand.ratio > 0.0);
        concrete_led = concrete_led || demand.trigger != "steel";
    }
    CHECK(concrete_led);
}

TEST_CASE("the envelope keeps the largest demand of each fiber and travels with the element")
{
    Column model;
    Beam beam{&model.cell, rc::make_section(column, onset)};
    fall_n::elem::StructuralElement element{beam};
    fall_n::test::number_dofs(fall_n::DofMap{2}, element);
    const solve::PointDemand criterion;

    std::vector<double> peak;
    double largest = 0.0;
    std::optional<fall_n::elem::StructuralElement> kept;
    double kept_demand = 0.0;
    for (std::size_t step = 0; step < history.size(); ++step) {
        CAPTURE(step);
        const fall_n::petsc::DofField u = model.top(history[step]);
        element.commit(u);

        // The envelope of a fiber is the running maximum of its strain ratio.
        const auto fibers = criterion.evaluate_fibers(element, 0, u);
        const auto snapshots = element.section_snapshots(u);
        peak.resize(fibers.size(), 0.0);
        std::size_t next = 0;
        for (const auto& section : snapshots) {
            for (const auto& sample : section.fibers) {
                REQUIRE(next < fibers.size());
                peak[next] = std::max(peak[next], strain_ratio(sample));
                CHECK(fibers[next].ratio == peak[next]);
                ++next;
            }
        }
        REQUIRE(next == fibers.size());

        // It never decreases, also when the column unloads.
        const auto demand = criterion.evaluate(element, 0, u);
        CHECK(demand.ratio >= largest);
        CHECK(demand.ratio == *std::max_element(peak.begin(), peak.end()));
        largest = demand.ratio;
        CHECK((demand.trigger == "reinforcing_steel_yield" ||
               demand.trigger == "unconfined_concrete_onset" ||
               demand.trigger == "confined_concrete_onset"));

        if (step == 1) {
            // A copy of the element, as a checkpoint of the model takes it.
            kept.emplace(element);
            kept_demand = demand.ratio;
        }
    }

    // The copy kept the envelope of its own history, not the one of the steps after it.
    const fall_n::petsc::DofField u = model.top(history[1]);
    REQUIRE(kept.has_value());
    CHECK(criterion.evaluate(*kept, 0, u).ratio == kept_demand);
    CHECK(kept_demand < largest);

    // The section responds as the one without criteria.
    Column plain_model;
    Beam plain_beam{&plain_model.cell, rc::make_section(column)};
    fall_n::elem::StructuralElement plain{plain_beam};
    fall_n::test::number_dofs(fall_n::DofMap{2}, plain);
    Column limited_model;
    Beam limited_beam{&limited_model.cell, rc::make_section(column, onset)};
    fall_n::elem::StructuralElement limited{limited_beam};
    fall_n::test::number_dofs(fall_n::DofMap{2}, limited);
    for (const double factor : history) {
        const fall_n::petsc::DofField a = plain_model.top(factor);
        const fall_n::petsc::DofField b = limited_model.top(factor);
        plain.commit(a);
        limited.commit(b);
        const auto plain_fibers = plain.section_snapshots(a);
        const auto limited_fibers = limited.section_snapshots(b);
        REQUIRE(plain_fibers.size() == limited_fibers.size());
        for (std::size_t gp = 0; gp < plain_fibers.size(); ++gp) {
            for (std::size_t fi = 0; fi < plain_fibers[gp].fibers.size(); ++fi) {
                REQUIRE(plain_fibers[gp].fibers[fi].stress_xx ==
                        limited_fibers[gp].fibers[fi].stress_xx);
                REQUIRE(plain_fibers[gp].fibers[fi].demand == 0.0);
            }
        }
    }
    CHECK(solve::PointDemand{}.evaluate(plain, 0, plain_model.top(0.9)).ratio == 0.0);
}

TEST_CASE("restore brings back the envelope that a checkpoint of the analysis kept")
{
    // A cantilever column of 3 m with the section whose fibers carry the envelope, under an
    // axial load of 0.2 MN and a lateral force of 0.012 MN at the top, applied in 8 steps.
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 0.0, 0.0, 3.0);
    std::array<PetscInt, 2> nodes{0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, nodes.data());
    domain.build();

    fall_n::FrameModel::container_type elements;
    elements.emplace_back(Beam{&domain.cell(0), rc::make_section(column, onset)});
    fall_n::FrameModel model{domain, std::move(elements)};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    model.add_load(1, 0.012, 0.0, -0.2, 0.0, 0.0, 0.0);

    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 8, .max_bisections = 4});

    const solve::PointDemand criterion;
    // The demand of every fiber of the column at the state of the model.
    const auto ratios = [&] {
        std::vector<double> values;
        for (const auto& fiber :
             criterion.evaluate_fibers(model.elements()[0], 0, model.displacement())) {
            values.push_back(fiber.ratio);
        }
        return values;
    };
    const auto largest = [&] {
        return criterion.evaluate(model.elements()[0], 0, model.displacement()).ratio;
    };
    const auto advance = [&](int steps) {
        for (int i = 0; i < steps; ++i) {
            REQUIRE(analysis.step());
        }
    };

    advance(3);
    const std::vector<double> at_three = ratios();
    const double largest_three = largest();
    REQUIRE(!at_three.empty());
    REQUIRE(largest_three > 0.0);
    const auto kept = analysis.checkpoint();

    advance(5);
    const std::vector<double> at_eight = ratios();
    const double largest_eight = largest();
    REQUIRE(at_eight.size() == at_three.size());
    CHECK(largest_eight > largest_three);
    std::size_t grown = 0;
    for (std::size_t i = 0; i < at_three.size(); ++i) {
        CHECK(at_eight[i] >= at_three[i]);
        grown += at_eight[i] > at_three[i] ? 1 : 0;
    }
    CHECK(grown > 0);

    // After restore every fiber has the envelope of step 3, not the one of the steps undone.
    analysis.restore(kept);
    CHECK(largest() == largest_three);
    CHECK(ratios() == at_three);

    // The same steps from the checkpoint give the same envelope again.
    advance(5);
    CHECK(largest() == largest_eight);
    CHECK(ratios() == at_eight);

    // The checkpoint was not touched by the steps taken after restore.
    analysis.restore(kept);
    CHECK(ratios() == at_three);
}
