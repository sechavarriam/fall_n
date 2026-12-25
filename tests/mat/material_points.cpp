// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the points that a Material hands to a host. A law on the state-based core gives one
// block that shares the law, and a material outside it gives one copy of itself per point. Both
// have the bits of copies of the Material, and both start from its internal variables.

#include <concepts>
#include <cstddef>
#include <vector>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/StressUpdate.hh>

namespace {

using namespace fall_n;
using Uniaxial = mat::Uniaxial;

static_assert(mat::TypedMaterial<Material<Uniaxial>>);
static_assert(std::same_as<mat::PointsOf<Material<Uniaxial>>, mat::Block<Uniaxial>>);
static_assert(std::same_as<mat::StateRef, mat::AnyRef>);

mat::Strain<1> strain(double eps)
{
    mat::Strain<1> k;
    k.set_components(eps);
    return k;
}

const std::vector<double> path{0.0005, -0.001, -0.0025, -0.0012, 0.0002, -0.004, -0.0035, 0.0};

/// Drives the points of a material and copies of it along a path, point 1 one step behind.
template <class StateType>
void compare_copies(const Material<Uniaxial>& material)
{
    auto points = material.points(2);
    std::vector<Material<Uniaxial>> copies(2, material);
    CHECK(points.num_points() == 2);
    CHECK(points.initial_tangent() == material.tangent());
    for (std::size_t step = 0; step < path.size(); ++step) {
        for (std::size_t i = 0; i < 2; ++i) {
            if (step < i) {
                continue;
            }
            const auto k = strain(path[step - i]);
            mat::Stress<1> stress;
            mat::SpaceTangent<Uniaxial> tangent;
            mat::SpaceTangent<Uniaxial> linearized;
            (void)points.respond(i, strain(0.01 * path[step]), stress);
            (void)points.respond(i, k, stress, &tangent);
            (void)points.linearize(i, k, linearized);
            CHECK(stress[0] == copies[i].stress(k)[0]);
            CHECK(tangent == copies[i].tangent(k));
            CHECK(linearized == copies[i].tangent(k));
            (void)points.commit(i, k);
            copies[i].commit(k);
            CHECK(points.variables_ref(i).template as<StateType>() ==
                  copies[i].state().template as<StateType>());
            CHECK(points.stress(i, k)[0] == copies[i].stress(k)[0]);
        }
    }
}

} // namespace

TEST_CASE("the points of a law on the state-based core have the bits of copies of the Material")
{
    compare_copies<mat::KentParkState>(Material{mat::KentPark{{.fc = 30.0}}});
    compare_copies<mat::MenegottoPintoState>(
        Material{mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}});
}

TEST_CASE("the points of a material outside the core are copies of it")
{
    const Material<Uniaxial> concrete{mat::Instance<mat::KentPark>{mat::KentPark{{.fc = 30.0}}},
                                      mat::InelasticUpdate{}};
    compare_copies<mat::KentParkState>(concrete);

    // Their variables are read and replaced through the points, and their fields are exported.
    auto points = concrete.points(2);
    (void)points.commit(0, strain(-0.003));
    const auto& crushed = points.variables_ref(0).as<mat::KentParkState>();
    CHECK(crushed.eps_min == -0.003);
    points.set_variables(1, points.variables_ref(0));
    CHECK(points.variables_ref(1).as<mat::KentParkState>() == crushed);
    const double other = 0.0;
    CHECK_THROWS_AS(points.set_variables(1, mat::AnyRef::from(other)), Error);
    mat::FieldSink sink;
    points.fields(0, sink);
    REQUIRE(sink.find("min_strain"));
    CHECK((*sink.find("min_strain"))[0] == -0.003);
}

TEST_CASE("the points start from the internal variables that the Material has")
{
    for (const bool core : {true, false}) {
        Material<Uniaxial> concrete =
            core ? Material{mat::KentPark{{.fc = 30.0}}}
                 : Material<Uniaxial>{mat::Instance<mat::KentPark>{mat::KentPark{{.fc = 30.0}}},
                                      mat::InelasticUpdate{}};
        concrete.commit(strain(-0.003));
        const auto points = concrete.points(3);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(points.variables_ref(i).as<mat::KentParkState>().eps_min == -0.003);
            CHECK(points.stress(i, strain(-0.001))[0] == concrete.stress(strain(-0.001))[0]);
        }
    }
}

TEST_CASE("a law without memory gives points that keep nothing")
{
    const Material steel{mat::LinearElastic3D{200000.0, 0.3}};
    auto points = steel.points(27);
    mat::Strain<6> k;
    k.set_components(Eigen::Vector<double, 6>{1.0e-4, 0.0, 0.0, 2.0e-4, 0.0, 0.0});
    mat::Stress<6> stress;
    (void)points.respond(26, k, stress);
    (void)points.commit(26, k);
    CHECK(stress[0] == steel.stress(k)[0]);
    CHECK(stress[3] == steel.stress(k)[3]);
    CHECK(!points.variables_ref(26));
    CHECK(points.initial_tangent() == steel.tangent());
}

TEST_CASE("the points say what the readers of an element ask of each one")
{
    for (const bool core : {true, false}) {
        const Material<Uniaxial> concrete =
            core ? Material{mat::KentPark{{.fc = 30.0}}}
                 : Material<Uniaxial>{mat::Instance<mat::KentPark>{mat::KentPark{{.fc = 30.0}}},
                                      mat::InelasticUpdate{}};
        auto points = concrete.points(2);
        (void)points.commit(1, strain(-0.003));
        CHECK(points.takes_variables(0));
        CHECK(points.initial_tangent(1) == concrete.tangent());
        const auto named = points.named_fields(1);
        REQUIRE(named.uniaxial.min_strain);
        CHECK(*named.uniaxial.min_strain == -0.003);
        CHECK(*points.named_fields(0).uniaxial.min_strain == 0.0);
    }
    const auto elastic = Material{mat::LinearElastic1D{200000.0}}.points(1);
    CHECK(!elastic.takes_variables(0));
    CHECK(!elastic.named_fields(0).has_uniaxial());
}

TEST_CASE("the points of a host can be of different materials")
{
    const Material<Uniaxial> steel{mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}};
    const Material<Uniaxial> spring{mat::LinearElastic1D{1000.0}};
    auto points = mixed_points<Uniaxial>({steel, spring, steel});
    CHECK(points.num_points() == 3);
    CHECK(points.initial_tangent(0)(0, 0) == 200000.0);
    CHECK(points.initial_tangent(1)(0, 0) == 1000.0);
    CHECK(points.takes_variables(0));
    CHECK(!points.takes_variables(1));
    (void)points.commit(2, strain(0.01));
    CHECK(points.stress(1, strain(0.01))[0] == 10.0);
    CHECK(points.stress(0, strain(0.001))[0] == steel.stress(strain(0.001))[0]);
    CHECK(points.stress(2, strain(0.001))[0] != steel.stress(strain(0.001))[0]);
    CHECK_THROWS_AS((void)mixed_points<Uniaxial>({}), Error);
}
