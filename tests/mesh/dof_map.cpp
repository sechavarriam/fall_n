// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests of fall_n::DofMap, the unknowns of a model on the nodes of its mesh. A node carries the
// union of the fields that its elements declare, whatever their order: a bar on the tip of a
// cantilever leaves the rotations of the beam in place, and the pair deflects as two springs in
// parallel. Two models share one domain. Fields repeat under tags, a program adds its own, a
// constraint may name a field, and a map may stand on nodes without a mesh.

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>

#include "check.hh"
#include "doctest.h"

#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/xfem/EnrichedDisplacement.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
using fall_n::DofMap;
using fall_n::ErrorKind;
using Displacement = elem::Displacement<3>;
using Rotation = elem::Rotation<3>;
using Enriched = fall_n::xfem::EnrichedDisplacement<3>;
using Beam = elem::Beam<mat::Timoshenko3D, 3>;
using Bar = elem::Truss<3>;

constexpr double E = 200.0e3; // MPa
constexpr double load = 0.01; // MN
constexpr double bar_area = 1.0e-5;
constexpr double bar_length = 2.0;

/// True when prescribe<F> of a model takes `count` values for a node and for a predicate.
template <class ModelType, class F, std::size_t count>
concept FieldPrescribing = requires(ModelType& model, const double (&values)[count]) {
    model.template prescribe<F>(std::size_t{0}, values);
    model.template prescribe<F>(fall_n::bc::OnPlane{.axis = 0, .at = 0.0}, values);
};
static_assert(FieldPrescribing<fall_n::FrameModel<3>, Rotation, 3>);
static_assert(!FieldPrescribing<fall_n::FrameModel<3>, Rotation, 2>);
static_assert(!FieldPrescribing<fall_n::FrameModel<3>, Rotation, 4>);

// A field of a program, without a place of its own.
struct Temperature {
    static constexpr std::string_view name = "temperature";
    static constexpr std::size_t num_components = 1;
};
// Another field with the name of the first and other components.
struct TwoTemperatures {
    static constexpr std::string_view name = "temperature";
    static constexpr std::size_t num_components = 2;
};

// A cantilever from node 0 to node 1 along x, and a bar from its tip up to node 2.
void build_hanger(fall_n::Domain<3>& domain)
{
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.5, 0.0, 0.0);
    domain.add_node(2, 1.5, 0.0, bar_length);
    std::array<PetscInt, 2> beam{0, 1};
    std::array<PetscInt, 2> bar{1, 2};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, beam.data());
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 1, bar.data());
    domain.build();
}

Beam make_beam(fall_n::Domain<3>& domain)
{
    const mat::ElasticSection3D section{{.E = E,
                                         .G = 80.0e3,
                                         .A = 0.01,
                                         .Iy = 8.0e-6,
                                         .Iz = 8.0e-6,
                                         .J = 1.4e-5,
                                         .ky = 5.0 / 6.0,
                                         .kz = 5.0 / 6.0}};
    return Beam{&domain.cell(0), fall_n::Material<mat::Timoshenko3D>{section}};
}

Bar make_bar(fall_n::Domain<3>& domain)
{
    return Bar{&domain.cell(1), fall_n::Material<mat::Uniaxial>{mat::LinearElastic1D{E}}, bar_area};
}

// Value of component c of a node in the accepted displacement of a model.
template <class ModelType>
double displacement(const ModelType& model, std::size_t node, std::size_t c)
{
    const PetscInt dof = model.dof_map().dofs(node)[static_cast<PetscInt>(c)];
    PetscScalar value = 0.0;
    REQUIRE(VecGetValues(model.displacement(), 1, &dof, &value) == PETSC_SUCCESS);
    return static_cast<double>(value);
}

std::vector<PetscInt> list(fall_n::mesh::DofRange range)
{
    return {range.begin(), range.end()};
}

} // namespace

TEST_CASE("a node shared by a beam and a bar keeps the rotations in either order")
{
    // The tip of the cantilever alone, without the bar.
    double alone = 0.0;
    {
        fall_n::Domain<3> domain;
        build_hanger(domain);
        std::vector<fall_n::Element<3>> elements;
        elements.emplace_back(make_beam(domain));
        fall_n::FrameModel<3> model{domain, std::move(elements)};
        model.fix(0);
        model.add_load(1, 0.0, 0.0, load, 0.0, 0.0, 0.0);
        fall_n::LinearAnalysis analysis{model};
        REQUIRE(analysis.solve());
        alone = displacement(model, 1, 2);
        CHECK(model.dof_map().num_dofs(2) == 0);
    }
    REQUIRE(alone > 0.0);
    const double expected = load / (load / alone + E * bar_area / bar_length);

    for (const bool beam_first : {true, false}) {
        CAPTURE(beam_first);
        fall_n::Domain<3> domain;
        build_hanger(domain);
        std::vector<fall_n::Element<3>> elements;
        if (beam_first) {
            elements.emplace_back(make_beam(domain));
            elements.emplace_back(make_bar(domain));
        } else {
            elements.emplace_back(make_bar(domain));
            elements.emplace_back(make_beam(domain));
        }
        fall_n::FrameModel<3> model{domain, std::move(elements)};
        model.fix(0);
        model.fix<Displacement>(2);
        model.add_load(1, 0.0, 0.0, load, 0.0, 0.0, 0.0);
        fall_n::LinearAnalysis analysis{model};
        REQUIRE(analysis.solve());

        const DofMap& map = model.dof_map();
        CHECK(map.num_dofs(0) == 6);
        CHECK(map.num_dofs(1) == 6);
        CHECK(map.num_dofs(2) == 3);
        CHECK(map.num_dofs() == 15);
        CHECK(list(map.dofs(1)) == std::vector<PetscInt>{6, 7, 8, 9, 10, 11});
        CHECK(list(map.dofs<Rotation>(1)) == std::vector<PetscInt>{9, 10, 11});
        CHECK(map.dofs<Rotation>(2).empty());

        // Two springs in parallel under the load.
        CHECK_NEAR(displacement(model, 1, 2), expected, 1.0e-10);
        CHECK(displacement(model, 1, 4) != 0.0);
    }
}

TEST_CASE("two models share one domain, each with its own unknowns")
{
    fall_n::Domain<3> domain;
    build_hanger(domain);
    const auto beams = [&] {
        std::vector<fall_n::Element<3>> elements;
        elements.emplace_back(make_beam(domain));
        elements.emplace_back(make_bar(domain));
        return elements;
    };
    const auto bars = [&] {
        std::vector<Bar> elements;
        elements.push_back(make_bar(domain));
        return elements;
    };
    fall_n::FrameModel<3> frame{domain, beams()};
    fall_n::Model truss{domain, bars()};
    frame.fix(0);
    frame.fix(2);
    truss.fix(2);
    truss.prescribe(1, 0);
    truss.prescribe(1, 1);
    frame.add_load(1, 0.0, 0.0, load, 0.0, 0.0, 0.0);
    truss.add_load(1, 0.0, 0.0, load);
    frame.setup();
    truss.setup();
    CHECK(frame.dm() != truss.dm());
    CHECK(frame.dof_map().num_dofs() == 15);
    CHECK(truss.dof_map().num_dofs() == 6);

    // Solved in turn, after both were numbered.
    fall_n::LinearAnalysis frame_analysis{frame};
    fall_n::LinearAnalysis truss_analysis{truss};
    REQUIRE(frame_analysis.solve());
    REQUIRE(truss_analysis.solve());
    CHECK_NEAR(displacement(truss, 1, 2), load * bar_length / (E * bar_area), 1.0e-10);

    fall_n::Domain<3> other;
    build_hanger(other);
    std::vector<fall_n::Element<3>> elements;
    elements.emplace_back(make_beam(other));
    elements.emplace_back(make_bar(other));
    fall_n::FrameModel<3> alone{other, std::move(elements)};
    alone.fix(0);
    alone.fix(2);
    alone.add_load(1, 0.0, 0.0, load, 0.0, 0.0, 0.0);
    fall_n::LinearAnalysis alone_analysis{alone};
    REQUIRE(alone_analysis.solve());
    CHECK(displacement(frame, 1, 2) == displacement(alone, 1, 2));
}

TEST_CASE("a constraint may name a field")
{
    fall_n::Domain<3> domain;
    build_hanger(domain);
    std::vector<fall_n::Element<3>> elements;
    elements.emplace_back(make_beam(domain));
    elements.emplace_back(make_bar(domain));
    fall_n::FrameModel<3> model{domain, std::move(elements)};

    model.fix<Displacement>(0);
    CHECK(model.num_constraints() == 3);
    CHECK(model.is_constrained(0, 2));
    CHECK(!model.is_constrained(0, 3));

    // The rotations of the nodes that have them: node 2 belongs to the bar alone.
    model.fix<Rotation>([](const auto&) { return true; });
    CHECK(model.num_constraints() == 9);
    CHECK(!model.is_constrained(2));

    model.prescribe<Rotation>(1, 1, 0.01);
    CHECK(model.prescribed_value(1, 4) == 0.01);
    CHECK_THROWS_KIND(model.prescribe<Rotation>(1, 3, 0.01), ErrorKind::usage);
    CHECK_THROWS_KIND(model.fix<Rotation>(2), ErrorKind::usage);
    CHECK_THROWS_KIND(model.fix(9), ErrorKind::usage);
}

TEST_CASE("several values of a node are prescribed by position or by field")
{
    fall_n::Domain<3> domain;
    build_hanger(domain);
    std::vector<fall_n::Element<3>> elements;
    elements.emplace_back(make_beam(domain));
    elements.emplace_back(make_bar(domain));
    fall_n::Model model{domain, std::move(elements)};

    // By position: one value per degree of freedom, from the first, and the others stay free.
    model.prescribe(1, {0.1, 0.2, 0.3});
    CHECK(model.num_constraints() == 3);
    CHECK(model.prescribed_value(1, 2) == 0.3);
    CHECK(!model.is_constrained(1, 3));

    // By field: the rotations of the same node, with the translations as they were.
    model.prescribe<Rotation>(1, {0.4, 0.5, 0.6});
    CHECK(model.num_constraints() == 6);
    CHECK(model.prescribed_value(1, 0) == 0.1);
    CHECK(model.prescribed_value(1, 5) == 0.6);
    model.prescribe<Displacement>(1, std::array{0.7, 0.8, 0.9});
    CHECK(model.num_constraints() == 6);
    CHECK(model.prescribed_value(1, 1) == 0.8);
    CHECK(model.prescribed_value(1, 4) == 0.5);

    // All the unknowns of a frame node at once; a list of a program goes in as a span.
    const std::vector<double> clamp(6, 0.0);
    model.prescribe(0, clamp);
    CHECK(model.num_constraints() == 12);

    // Node 2 belongs to the bar alone. The error names the node and both counts.
    CHECK_THROWS_WITH_KIND(model.prescribe(2, clamp),
                           "fall_n::Model::prescribe: node 2 has 3 unknowns and the call gives 6 "
                           "values; give from 1 to 3",
                           ErrorKind::usage);
    CHECK_THROWS_KIND(model.prescribe(2, std::vector<double>{}), ErrorKind::usage);
    CHECK_THROWS_KIND(model.prescribe<Rotation>(2, {0.0, 0.0, 0.0}), ErrorKind::usage);
    CHECK(!model.is_constrained(2));

    // On a predicate, a field goes to the nodes that carry it.
    const auto every = [](const auto&) { return true; };
    model.prescribe<Rotation>(every, {0.0, 0.0, 0.0});
    CHECK(model.num_constraints() == 12);
    CHECK(model.prescribed_value(1, 5) == 0.0);
    model.prescribe(every, {0.0, 0.0});
    CHECK(model.num_constraints() == 14);
    CHECK(model.is_constrained(2, 1));
    CHECK(!model.is_constrained(2, 2));
}

TEST_CASE("the fields of a node follow their order, then their first declaration")
{
    DofMap map{3};
    map.declare<Enriched>(1, 9);
    map.declare<Temperature>(1);
    map.declare<Enriched>(1, 7);
    map.declare<Rotation>(1);
    map.declare<Displacement>(1);
    map.declare<Displacement>(1);
    map.declare<Displacement>(2);
    CHECK(map.num_dofs(0) == 0);
    CHECK(map.num_dofs(1) == 13);
    CHECK(map.position<Displacement>(1) == 0);
    CHECK(map.position<Rotation>(1) == 3);
    CHECK(map.position<Enriched>(1, 9) == 6);
    CHECK(map.position<Temperature>(1) == 9);
    CHECK(map.position<Enriched>(1, 7) == 10);
    CHECK(map.has<Enriched>(1, 7));
    CHECK(!map.has<Enriched>(1, 8));
    CHECK(!map.has<Temperature>(2));

    CHECK(!map.is_set_up());
    CHECK_THROWS_KIND(map.dofs(1), ErrorKind::usage);
    map.set_up();
    CHECK(map.is_set_up());
    CHECK(map.dm() == nullptr);
    CHECK(map.num_dofs() == 16);
    CHECK(map.dofs(0).empty());
    CHECK(list(map.dofs<Temperature>(1)) == std::vector<PetscInt>{9});
    CHECK(list(map.dofs<Enriched>(1, 7)) == std::vector<PetscInt>{10, 11, 12});
    CHECK(list(map.dofs(2)) == std::vector<PetscInt>{13, 14, 15});

    // PETSc sees the same fields under their names.
    PetscInt count = 0;
    REQUIRE(PetscSectionGetNumFields(map.section(), &count) == PETSC_SUCCESS);
    REQUIRE(count == 5);
    const std::array<std::string_view, 5> names{"displacement", "rotation",
                                                "enriched_displacement_9", "temperature",
                                                "enriched_displacement_7"};
    for (PetscInt f = 0; f < count; ++f) {
        const char* name = nullptr;
        REQUIRE(PetscSectionGetFieldName(map.section(), f, &name) == PETSC_SUCCESS);
        CHECK(std::string{name} == names[static_cast<std::size_t>(f)]);
    }
}

TEST_CASE("the section of a map leaves the constrained components out of the global vectors")
{
    fall_n::Domain<3> domain;
    build_hanger(domain);
    DofMap map{domain};
    for (std::size_t node = 0; node < 3; ++node) {
        map.declare<Rotation>(node);
        map.declare<Displacement>(node);
    }
    // The last position has no unknown, and set_up() skips it.
    map.constrain(0, std::array<PetscInt, 3>{1, 3, 8});
    map.set_up();

    Vec global = nullptr;
    REQUIRE(DMCreateGlobalVector(map.dm(), &global) == PETSC_SUCCESS);
    PetscInt size = 0;
    REQUIRE(VecGetSize(global, &size) == PETSC_SUCCESS);
    CHECK(size == 16);
    REQUIRE(VecDestroy(&global) == PETSC_SUCCESS);

    // One constrained component in each field of the node.
    for (PetscInt field = 0; field < 2; ++field) {
        PetscInt held = 0;
        REQUIRE(PetscSectionGetFieldConstraintDof(map.section(), map.plex_id(0), field, &held) ==
                PETSC_SUCCESS);
        CHECK(held == 1);
    }

    // The mesh keeps no unknown: a second map on the domain starts empty.
    const DofMap empty{domain};
    CHECK(empty.num_dofs() == 0);
}

TEST_CASE("a wrong use of the map is an error that names it")
{
    DofMap map{2};
    map.declare<Temperature>(0);
    CHECK_THROWS_KIND(map.declare<Temperature>(2), ErrorKind::usage);
    CHECK_THROWS_KIND(map.declare<TwoTemperatures>(1), ErrorKind::usage);
    CHECK_THROWS_KIND(map.declare<TwoTemperatures>(1, 4), ErrorKind::usage);
    CHECK_THROWS_KIND(map.position<Displacement>(0), ErrorKind::usage);
    CHECK_THROWS_KIND(map.num_dofs(5), ErrorKind::usage);
    map.set_up();
    CHECK_THROWS_KIND(map.declare<Displacement>(1), ErrorKind::usage);
    CHECK_THROWS_KIND(map.constrain(0, std::array<PetscInt, 1>{0}), ErrorKind::usage);
}
