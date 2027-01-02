// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the demand of the elements of a model, gathered by solve::PointDemand from the criteria
// that the materials carry. On a model of continuum elements, pause_on_damage pauses at the first
// step whose demand exceeds the limit and io::DamageTracker ranks the elements. A type-erased
// fall_n::Element forwards the demand of the element it holds, a criterion of the user is written
// for the element type of the model, and a model of fiber columns keeps its fibers in the result.
// The tracker gives a criterion the displacement of the model, with the prescribed values in it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/DamageTracker.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/OnsetStrains.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/PointDemand.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Trigger.hh>

namespace {

namespace elem = fall_n::elem;
namespace io = fall_n::io;
namespace mat = fall_n::mat;
namespace rc = fall_n::rc;
namespace solve = fall_n::solve;

using Solid = elem::Continuum<mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

constexpr double strain_limit = 1.0e-3;

/// Demand of a point of the solid: its axial strain along x against a limit.
struct AxialLimit {
    using space_type = mat::Solid3D;

    double limit{1.0};
    std::string_view name{};

    void advance(const mat::CriterionInput<AxialLimit>& in,
                 mat::CriterionOutput<AxialLimit>& out) const
    {
        out.demand = std::abs(in.strain.components()[0]) / limit;
    }
};

/// The elastic solid whose points keep the envelope of their axial strain ratio.
fall_n::Material<mat::Solid3D> limited_solid()
{
    return fall_n::Material<mat::Solid3D>{mat::LinearElastic3D{200.0, 0.3}}.with(
        mat::Envelope{AxialLimit{.limit = strain_limit, .name = "axial_strain"}});
}

/// Two unit cubes in a row along x: 12 nodes numbered along x, then y, then z, and two hex8 cells.
void build_bar(fall_n::Domain<3>& domain)
{
    domain.reserve_nodes(12);
    PetscInt id = 0;
    for (int k = 0; k < 2; ++k) {
        for (int j = 0; j < 2; ++j) {
            for (int i = 0; i < 3; ++i) {
                domain.add_node(id++, static_cast<double>(i), static_cast<double>(j),
                                static_cast<double>(k));
            }
        }
    }
    std::array<PetscInt, 8> first{0, 1, 3, 4, 6, 7, 9, 10};
    std::array<PetscInt, 8> second{1, 2, 4, 5, 7, 8, 10, 11};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        first.data());
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 1,
                                                        second.data());
    domain.build();
}

/// Clamps the face x = 0 and pulls the face x = 2 with a total force of 0.4 along x, which gives
/// an axial strain of about twice the limit at the end of the load.
template <class ModelType>
void pull_bar(ModelType& model)
{
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    for (const std::size_t node : {2UL, 5UL, 8UL, 11UL}) {
        model.add_load(node, 0.1, 0.0, 0.0);
    }
}

/// The largest demand over the points of the elements of a model, read from the points.
template <class ModelType>
solve::ElementDemand largest_demand(const ModelType& model)
{
    solve::ElementDemand largest{};
    for (std::size_t e = 0; e < model.elements().size(); ++e) {
        const auto& element = model.elements()[e];
        for (std::size_t i = 0; i < element.num_points(); ++i) {
            if (element.points().demand(i) > largest.ratio) {
                largest.ratio = element.points().demand(i);
                largest.element = e;
                largest.point_id = i;
            }
        }
    }
    return largest;
}

/// A criterion of the user for the continuum element: the share of its points over a demand.
struct ShareOver {
    double demand{1.0};

    [[nodiscard]] std::string name() const { return "share_over"; }

    [[nodiscard]] solve::ElementDemand
    evaluate(const Solid& element, std::size_t index, fall_n::petsc::DofField /*u_local*/) const
    {
        std::size_t over = 0;
        for (std::size_t i = 0; i < element.num_points(); ++i) {
            over += element.points().demand(i) > demand ? 1 : 0;
        }
        return {.element = index,
                .ratio = static_cast<double>(over) / static_cast<double>(element.num_points()),
                .trigger = "share"};
    }
};
static_assert(solve::ElementCriterion<ShareOver, Solid>);
static_assert(!solve::ElementCriterion<ShareOver, fall_n::Element<3>>);

using Column = elem::Beam<mat::Timoshenko3D, 3, fall_n::kin::beam::SmallRotation>;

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

/// A cantilever column of 3 m in a frame model, with the section whose fibers carry the envelope,
/// under an axial load of 0.2 MN and a lateral force of 0.03 MN at the top.
struct Cantilever {
    fall_n::Domain<3> domain;
    std::optional<fall_n::FrameModel<3>> model;

    Cantilever()
    {
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 0.0, 0.0, 3.0);
        std::array<PetscInt, 2> nodes{0, 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0,
                                                      nodes.data());
        domain.build();

        fall_n::FrameModel<3>::container_type elements;
        elements.emplace_back(Column{&domain.cell(0), rc::make_section(column, onset)});
        model.emplace(domain, std::move(elements));
        model->fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model->setup();
        model->add_load(1, 0.03, 0.0, -0.2, 0.0, 0.0, 0.0);
    }
};

} // namespace

TEST_CASE("pause_on_damage pauses a continuum model at the first step over the limit")
{
    fall_n::Domain<3> domain;
    build_bar(domain);
    SolidModel model{domain, limited_solid()};
    pull_bar(model);

    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 8, .max_bisections = 4});

    auto [director, trigger] = solve::pause_on_damage<SolidModel>(solve::PointDemand{}, 1.0);
    CHECK(trigger->criterion == "point_demand");
    CHECK(trigger->threshold == 1.0);
    CHECK(!trigger->fired);

    int steps = 0;
    auto verdict = solve::StepVerdict::proceed;
    while (steps < 8 && verdict == solve::StepVerdict::proceed) {
        // Every step taken so far left the demand at or under the limit.
        CHECK(largest_demand(model).ratio <= 1.0);
        verdict = analysis.step_n(1, director);
        ++steps;
    }
    REQUIRE(verdict == solve::StepVerdict::pause);
    CHECK(steps > 1);
    CHECK(steps < 8);

    // The trigger names the element and the point with the largest demand, and no fiber.
    const solve::ElementDemand worst = largest_demand(model);
    CHECK(trigger->fired);
    CHECK(worst.ratio > 1.0);
    CHECK(trigger->value == worst.ratio);
    CHECK(trigger->element == worst.element);
    CHECK(trigger->point_id == worst.point_id);
    CHECK(trigger->fiber == 0);

    // The demand is the one of the step just accepted: under a growing load the envelope of a
    // point is the ratio of its strain at the displacement of the model.
    const fall_n::Element<3> held{model.elements()[worst.element]};
    const auto points = held.point_snapshots(model.displacement());
    REQUIRE(points.size() == model.elements()[worst.element].num_points());
    CHECK(
        worst.ratio ==
        doctest::Approx(std::abs(points[worst.point_id].strain[0]) / strain_limit).epsilon(1e-12));

    // After it fires the director lets the run go on.
    CHECK(analysis.step_n(1, director) == solve::StepVerdict::proceed);
}

TEST_CASE("PointDemand gives the demand of a continuum element and of the Element that holds it")
{
    fall_n::Domain<3> domain;
    build_bar(domain);
    SolidModel model{domain, limited_solid()};
    pull_bar(model);

    const solve::PointDemand criterion;
    fall_n::petsc::DofField u = model.displacement();

    // Before any step no point has a demand.
    const auto virgin = criterion.evaluate(model.elements()[0], 0, u);
    CHECK(virgin.ratio == 0.0);
    CHECK(virgin.trigger == "unknown");

    fall_n::NonlinearAnalysis analysis{model};
    REQUIRE(analysis.solve_incremental({.count = 4, .max_bisections = 4}));
    u = model.displacement();

    for (std::size_t e = 0; e < model.elements().size(); ++e) {
        CAPTURE(e);
        const Solid& element = model.elements()[e];

        // The element: the largest demand of its points, its point and the name of its criterion.
        double largest = 0.0;
        std::size_t at = 0;
        for (std::size_t i = 0; i < element.num_points(); ++i) {
            if (element.points().demand(i) > largest) {
                largest = element.points().demand(i);
                at = i;
            }
        }
        const auto demand = criterion.evaluate(element, e + 10, u);
        CHECK(demand.element == e + 10);
        CHECK(demand.ratio == largest);
        CHECK(demand.ratio > 1.0);
        CHECK(demand.point_id == at);
        CHECK(demand.fiber == 0);
        CHECK(demand.trigger == "axial_strain");

        // A type-erased copy of the element forwards the demand of each point and gives the same.
        const fall_n::Element<3> held{element};
        REQUIRE(held.num_points() == element.num_points());
        for (std::size_t i = 0; i < element.num_points(); ++i) {
            CHECK(held.demand(i) == element.points().demand(i));
            CHECK(held.demand_name(i) == "axial_strain");
        }
        const auto through = criterion.evaluate(held, e + 10, u);
        CHECK(through.ratio == demand.ratio);
        CHECK(through.point_id == demand.point_id);
        CHECK(through.trigger == demand.trigger);
    }

    // An element whose points are typed by a law without a criterion gives no demand, and the
    // Element that holds it reports none.
    fall_n::Domain<3> plain_domain;
    build_bar(plain_domain);
    fall_n::Model plain_model{plain_domain, mat::LinearElastic3D{200.0, 0.3}};
    using Plain = decltype(plain_model)::element_type;
    static_assert(!elem::DemandReporting<const Plain>);
    static_assert(!solve::ElementCriterion<solve::PointDemand, Plain>);
    const fall_n::Element<3> plain{plain_model.elements()[0]};
    CHECK(plain.demand(0) == 0.0);
    CHECK(plain.demand_name(0).empty());
    CHECK(criterion.evaluate(plain, 0, u).ratio == 0.0);
}

TEST_CASE("DamageTracker ranks the elements of a continuum model by the demand of their points")
{
    fall_n::Domain<3> domain;
    build_bar(domain);
    SolidModel model{domain, limited_solid()};
    pull_bar(model);

    fall_n::NonlinearAnalysis analysis{model};
    io::DamageTracker<SolidModel> tracker{solve::PointDemand{}};
    analysis.set_observer(tracker);
    REQUIRE(analysis.solve_incremental({.count = 4, .max_bisections = 4}));

    const auto ranking = tracker.ranking();
    REQUIRE(ranking.size() == 2);
    CHECK(ranking[0].ratio >= ranking[1].ratio);
    CHECK(ranking[0].element != ranking[1].element);
    const solve::PointDemand criterion;
    for (const auto& entry : ranking) {
        const auto demand = criterion.evaluate(model.elements()[entry.element], entry.element,
                                               model.displacement());
        CHECK(entry.ratio == demand.ratio);
        CHECK(entry.point_id == demand.point_id);
        CHECK(entry.trigger == "axial_strain");
    }
    const auto top = tracker.top_elements();
    REQUIRE(top.size() == 2);
    CHECK(top[0] == ranking[0].element);
    CHECK(top[1] == ranking[1].element);
}

TEST_CASE("a criterion of the user is written for the element type of the model")
{
    fall_n::Domain<3> domain;
    build_bar(domain);
    SolidModel model{domain, limited_solid()};
    pull_bar(model);

    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 8, .max_bisections = 4});

    // Pause when more than half of the points of an element are over their strain limit.
    const ShareOver criterion{.demand = 1.0};
    auto [director, trigger] = solve::pause_on_damage<SolidModel>(criterion, 0.5);
    CHECK(trigger->criterion == "share_over");
    io::DamageTracker<SolidModel> tracker{criterion};
    analysis.set_observer(tracker);

    const auto verdict = analysis.step_n(8, director);
    REQUIRE(verdict == solve::StepVerdict::pause);
    REQUIRE(trigger->fired);
    CHECK(trigger->value > 0.5);
    CHECK(trigger->value ==
          criterion.evaluate(model.elements()[trigger->element], trigger->element, {}).ratio);

    // The tracker ranked the elements with the same criterion at that step.
    const auto ranking = tracker.ranking();
    REQUIRE(!ranking.empty());
    CHECK(ranking[0].ratio == trigger->value);
    CHECK(ranking[0].trigger == "share");
}

TEST_CASE("pause_on_damage and DamageTracker read the fibers of a model of fiber columns")
{
    const solve::PointDemand criterion;

    // The demand that the whole load leaves in the column.
    double full = 0.0;
    {
        Cantilever frame;
        fall_n::NonlinearAnalysis analysis{*frame.model};
        REQUIRE(analysis.solve_incremental({.count = 8, .max_bisections = 4}));
        full = criterion.evaluate(frame.model->elements()[0], 0, frame.model->displacement()).ratio;
    }
    REQUIRE(full > 0.0);

    // The same run with a director that pauses at half of that demand.
    const double limit = 0.5 * full;
    Cantilever frame;
    fall_n::FrameModel<3>& model = *frame.model;
    fall_n::NonlinearAnalysis analysis{model};
    analysis.begin_incremental({.count = 8, .max_bisections = 4});

    auto [director, trigger] = solve::pause_on_damage<fall_n::FrameModel<3>>(criterion, limit);
    io::DamageTracker<fall_n::FrameModel<3>> tracker{criterion};
    analysis.set_observer(tracker);

    int steps = 0;
    auto verdict = solve::StepVerdict::proceed;
    while (steps < 8 && verdict == solve::StepVerdict::proceed) {
        CHECK(criterion.evaluate(model.elements()[0], 0, model.displacement()).ratio <= limit);
        verdict = analysis.step_n(1, director);
        ++steps;
    }
    REQUIRE(verdict == solve::StepVerdict::pause);
    CHECK(steps > 1);
    CHECK(steps < 8);

    // The trigger names the station and the fiber that govern, the ones of the criterion.
    const auto demand = criterion.evaluate(model.elements()[0], 0, model.displacement());
    CHECK(demand.ratio > limit);
    CHECK(trigger->value == demand.ratio);
    CHECK(trigger->element == 0);
    CHECK(trigger->point_id == demand.point_id);
    CHECK(trigger->fiber == demand.fiber);

    // That fiber is the one with the largest demand of the column. The points of the element give
    // the demand of the same fibers, so they never take its place.
    const auto fibers = criterion.evaluate_fibers(model.elements()[0], 0, model.displacement());
    const auto governing = std::ranges::max_element(fibers, {}, &solve::FiberDemand::ratio);
    REQUIRE(governing != fibers.end());
    CHECK(demand.ratio == governing->ratio);
    CHECK(demand.point_id == governing->point_id);
    CHECK(demand.fiber == governing->fiber);
    CHECK(demand.trigger == governing->trigger);

    // The beam held by its own type names the same fiber.
    const auto* held = model.elements()[0].as<Column>();
    REQUIRE(held != nullptr);
    CHECK(criterion.evaluate(*held, 0, model.displacement()).fiber == governing->fiber);

    // The tracker ranked the column at that step with the same demand and the name of its limit.
    const auto ranking = tracker.ranking();
    REQUIRE(ranking.size() == 1);
    CHECK(ranking[0].ratio == demand.ratio);
    CHECK(ranking[0].fiber == demand.fiber);
    CHECK(ranking[0].trigger == demand.trigger);
    CHECK(ranking[0].trigger != "unknown");
}

TEST_CASE("DamageTracker gives a criterion the displacement of the model")
{
    // A measure that reads the displacements of the element, each with its own weight: a vector
    // in another layout does not give the same number.
    const auto criterion = solve::make_damage_criterion(
        "weighted_displacement",
        [](const fall_n::Element<3>& element, std::size_t index, fall_n::petsc::DofField u) {
            const Eigen::VectorXd u_e = element.gather(u);
            double sum = 0.0;
            for (Eigen::Index k = 0; k < u_e.size(); ++k) {
                sum += static_cast<double>(k + 1) * u_e[k];
            }
            return solve::ElementDemand{.element = index, .ratio = std::abs(sum)};
        });

    // The base of the column is fixed: the vector of unknowns of the analysis has six entries
    // and the displacement of the model twelve.
    Cantilever frame;
    fall_n::FrameModel<3>& model = *frame.model;
    fall_n::NonlinearAnalysis analysis{model};
    io::DamageTracker<fall_n::FrameModel<3>> tracker{criterion};
    analysis.set_observer(tracker);
    REQUIRE(analysis.solve_incremental({.count = 4, .max_bisections = 4}));

    const double expected = criterion.evaluate(model.elements()[0], 0, model.displacement()).ratio;
    REQUIRE(expected > 0.0);

    // The last ranking is the one of the last accepted step, the state the model is left in.
    const auto ranking = tracker.ranking();
    REQUIRE(ranking.size() == 1);
    CHECK(ranking[0].ratio == expected);
}
