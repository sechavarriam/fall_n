// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the open sink of exported fields: a law outside the library publishes a field by writing
// it, the laws of the library keep the names of the output files, and every kind of point gives
// its fields, with and without the type of its law.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "doctest.h"

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>

namespace {

using namespace fall_n;

/// Variables of a law that the library does not know, with a field that no record names.
struct WetVariables {
    double damage{0.0};
    double moisture{0.0};
    Eigen::Vector3d fiber_axis = Eigen::Vector3d::UnitX();
};

void fields(const WetVariables& a, mat::FieldSink& out)
{
    out.scalar("damage", a.damage);
    out.scalar("moisture", a.moisture);
    if (a.damage > 0.0) {
        out.vector("fiber_axis", a.fiber_axis);
    }
}

/// Elastic law whose variables follow the largest strain.
struct WetLaw {
    using space_type = mat::Uniaxial;
    using variables_type = WetVariables;

    mat::LawStatus respond(const mat::LawInput<WetLaw>& in, mat::LawOutput<WetLaw>& out) const
    {
        out.stress.set_components(10.0 * in.strain[0]);
        out.variables = in.variables;
        out.variables.damage = std::max(in.variables.damage, in.strain[0]);
        out.variables.moisture = 0.25;
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = 10.0;
        }
        return mat::LawStatus::solved;
    }
};

/// Criterion whose variables export a field of their own.
struct Count {
    int num_commits{0};
};
void fields(const Count& c, mat::FieldSink& out)
{
    out.scalar("num_commits", static_cast<double>(c.num_commits));
}
struct Counter {
    using space_type = mat::Uniaxial;
    using variables_type = Count;

    void advance(const mat::CriterionInput<Counter>& in, mat::CriterionOutput<Counter>& out) const
    {
        out.variables.num_commits = in.variables.num_commits + 1;
        out.demand = 0.0;
    }
};

static_assert(mat::FieldWriter<WetVariables> && mat::FieldWriter<Count>);
static_assert(mat::FieldWriter<mat::FieldSnapshot>);
static_assert(!mat::FieldWriter<double> && !mat::FieldWriter<mat::Absent>);
static_assert(mat::FieldSource<mat::KentParkState> && !mat::FieldWriter<mat::KentParkState>);
static_assert(!mat::FieldSource<WetVariables>);

mat::Strain<1> strain(double eps)
{
    mat::Strain<1> k;
    k.set_components(eps);
    return k;
}

std::vector<std::string> names(const mat::FieldSink& sink)
{
    std::vector<std::string> out;
    for (std::size_t i = 0; i < sink.num_fields(); ++i) {
        out.emplace_back(sink.field(i).name);
    }
    return out;
}

} // namespace

TEST_CASE("a sink keeps the fields of one point in the order of writing")
{
    mat::FieldSink sink;
    const std::vector<double> axis{0.0, 1.0, 0.0};
    sink.scalar("damage", 0.5);
    sink.vector("axis", axis);
    sink.vector("pair", Eigen::Vector2d{3.0, 4.0});
    CHECK(sink.num_fields() == 3);
    CHECK(names(sink) == std::vector<std::string>{"damage", "axis", "pair"});
    CHECK(sink.field(1).values.size() == 3);
    CHECK(sink.field(1).values[1] == 1.0);
    CHECK((*sink.find("pair"))[1] == 4.0);
    CHECK((*sink.find("damage"))[0] == 0.5);
    CHECK(!sink.find("moisture"));
    CHECK_THROWS_AS(sink.scalar("damage", 1.0), Error);

    // The next point starts from nothing and may write other fields.
    sink.clear();
    CHECK(sink.num_fields() == 0);
    CHECK(!sink.find("damage"));
    sink.scalar("moisture", 0.1);
    CHECK(names(sink) == std::vector<std::string>{"moisture"});
}

TEST_CASE("a law outside the library exports a field by writing it")
{
    const mat::LawMaterial wet{WetLaw{}};
    auto typed = wet.points(2);
    auto erased = mat::Prototype{wet}.points(2);
    auto point = mat::Prototype{wet}.point();
    (void)typed.commit(1, strain(0.3));
    (void)erased.commit(1, strain(0.3));
    (void)point.commit(strain(0.3));

    mat::FieldSink sink;
    typed.fields(1, sink);
    CHECK(names(sink) == std::vector<std::string>{"damage", "moisture", "fiber_axis"});
    CHECK((*sink.find("damage"))[0] == 0.3);
    CHECK(sink.find("fiber_axis")->size() == 3);

    // A point leaves out what it does not have.
    sink.clear();
    typed.fields(0, sink);
    CHECK(names(sink) == std::vector<std::string>{"damage", "moisture"});

    // The same fields without the type of the law.
    for (const bool single : {false, true}) {
        sink.clear();
        if (single) {
            point.fields(sink);
        } else {
            erased.fields(1, sink);
        }
        CHECK(names(sink) == std::vector<std::string>{"damage", "moisture", "fiber_axis"});
        CHECK((*sink.find("moisture"))[0] == 0.25);
    }

    // The variables of a criterion follow those of the law.
    auto counted = wet.with(Counter{}).points(1);
    (void)counted.commit(0, strain(0.1));
    (void)counted.commit(0, strain(0.2));
    sink.clear();
    counted.fields(0, sink);
    CHECK(names(sink) ==
          std::vector<std::string>{"damage", "moisture", "fiber_axis", "num_commits"});
    CHECK((*sink.find("num_commits"))[0] == 2.0);
}

TEST_CASE("the laws of the library export under the names of the output files")
{
    mat::FieldSink sink;

    auto steel = mat::Prototype{mat::J2Plasticity<mat::Solid3D>{
                                    {.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 2000.0}}}
                     .point();
    mat::Strain<6> pull;
    pull.set_components(Eigen::Vector<double, 6>{0.01, 0.0, 0.0, 0.0, 0.0, 0.0});
    (void)steel.commit(pull);
    steel.fields(sink);
    CHECK(names(sink) ==
          std::vector<std::string>{"plastic_strain_voigt", "equivalent_plastic_strain"});
    CHECK(sink.find("plastic_strain_voigt")->size() == 6);
    CHECK((*sink.find("equivalent_plastic_strain"))[0] > 0.0);

    auto concrete =
        mat::Prototype{
            mat::FixedCrackBand3D{{.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06}}}
            .point();
    pull.set_components(Eigen::Vector<double, 6>{0.001, 0.0, 0.0, 0.0, 0.0, 0.0});
    (void)concrete.commit(pull);
    sink.clear();
    concrete.fields(sink);
    REQUIRE(sink.find("num_cracks"));
    CHECK((*sink.find("num_cracks"))[0] == 1.0);
    CHECK(sink.find("crack_normal_1")->size() == 3);
    CHECK(std::abs((*sink.find("crack_normal_1"))[0]) == doctest::Approx(1.0));
    CHECK((*sink.find("damage"))[0] > 0.0);
    CHECK((*sink.find("crack_closed_1"))[0] == 0.0);
    CHECK(sink.find("max_principal_peak"));
    CHECK(!sink.find("sigma_o_peak"));
    CHECK(!sink.find("crack_normal_2"));

    // A law without variables exports nothing.
    sink.clear();
    mat::Prototype{mat::LinearElastic1D{200000.0}}.point().fields(sink);
    CHECK(sink.num_fields() == 0);
}

TEST_CASE("a section gives the fields of each of its fibers")
{
    const mat::Prototype cover{mat::KentPark{{.fc = 30.0}}};
    const mat::Prototype wet{WetLaw{}};
    const std::vector<mat::SectionFiber<mat::AxialFibers>> fibers{
        {.place = {.y = -0.1, .area = 0.01}, .material = cover},
        {.place = {.y = 0.1, .area = 0.01}, .material = wet},
    };
    const mat::SectionLayout<mat::EulerBernoulli2D, mat::ShearTorsion, mat::AxialFibers> layout{
        mat::ShearTorsion{}, fibers};
    auto sections = layout.points(2, mat::AnyRef{});
    mat::BeamStrain<2, 2> bend;
    bend.set_components(Eigen::Vector2d{0.0, 0.01});
    (void)sections.commit(1, bend);

    mat::FieldSink sink;
    sections.fields(1, sink);
    CHECK(sink.num_fields() == 0);
    sections.fiber_fields(1, 0, sink);
    REQUIRE(sink.find("min_strain"));
    CHECK((*sink.find("min_strain"))[0] == doctest::Approx(-0.001));
    CHECK(sink.find("kent_park_branch"));
    sink.clear();
    sections.fiber_fields(1, 1, sink);
    CHECK((*sink.find("damage"))[0] == doctest::Approx(0.001));
    sink.clear();
    sections.fiber_fields(0, 1, sink);
    CHECK((*sink.find("damage"))[0] == 0.0);
}
