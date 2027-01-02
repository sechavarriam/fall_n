// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the points that a Material hands to a host: one block that shares the law, with the
// bits of loose points of the same material, each point with its own history. The loose point of
// a typed material is the same class over a typed set, with the same bits.

#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/PointBlock.hh>

namespace {

using namespace fall_n;
using Uniaxial = mat::Uniaxial;

static_assert(mat::TypedMaterial<Material<Uniaxial>>);
static_assert(std::same_as<mat::PointsOf<Material<Uniaxial>>, mat::Block<Uniaxial>>);

// One class for the point on its own: the erased set by default, the typed one from a typed
// material. The variables come as a typed reference only from the typed set.
using ErasedPoint = mat::MaterialPoint<Uniaxial>;
using KentParkPoint = mat::MaterialPoint<Uniaxial, mat::PointBlock<mat::KentPark>>;
static_assert(std::same_as<ErasedPoint, mat::MaterialPoint<Uniaxial, mat::Block<Uniaxial>>>);
static_assert(std::same_as<decltype(Material{mat::KentPark{{.fc = 30.0}}}.point()), ErasedPoint>);
static_assert(
    std::same_as<decltype(mat::LawMaterial{mat::KentPark{{.fc = 30.0}}}.point()), KentParkPoint>);
static_assert(std::same_as<decltype(std::declval<const ErasedPoint&>().variables()), mat::AnyRef>);
static_assert(std::same_as<decltype(std::declval<const KentParkPoint&>().variables()),
                           const mat::KentParkVariables&>);
template <class Point>
concept ShowsLaw = requires(const Point& point) { point.law(); };
static_assert(ShowsLaw<KentParkPoint>);
static_assert(!ShowsLaw<ErasedPoint>);

mat::Strain<1> strain(double eps)
{
    mat::Strain<1> k;
    k.set_components(eps);
    return k;
}

const std::vector<double> path{0.0005, -0.001, -0.0025, -0.0012, 0.0002, -0.004, -0.0035, 0.0};

/// Drives a block of two points of a material and two loose points of it along a path, point 1
/// one step behind.
template <class VariablesType>
void compare_points(const Material<Uniaxial>& material)
{
    auto points = material.points(2);
    std::vector<mat::MaterialPoint<Uniaxial>> loose(2, material.point());
    CHECK(points.num_points() == 2);
    CHECK(points.initial_tangent() == material.initial_tangent());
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
            CHECK(stress[0] == loose[i].stress(k)[0]);
            CHECK(tangent == loose[i].tangent(k));
            CHECK(linearized == loose[i].tangent(k));
            (void)points.commit(i, k);
            (void)loose[i].commit(k);
            CHECK(points.variables_ref(i).template as<VariablesType>() ==
                  loose[i].variables().template as<VariablesType>());
            CHECK(points.stress(i, k)[0] == loose[i].stress(k)[0]);
        }
    }
}

} // namespace

TEST_CASE("the points of a block have the bits of loose points of the same material")
{
    compare_points<mat::KentParkVariables>(Material{mat::KentPark{{.fc = 30.0}}});
    compare_points<mat::MenegottoPintoVariables>(
        Material{mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}});
}

TEST_CASE("a point with the type of its law visible has the bits of the erased one")
{
    const mat::KentPark law{{.fc = 30.0}};
    auto typed = mat::LawMaterial{law}.point();
    auto erased = Material{law}.point();
    CHECK(typed.initial_tangent() == erased.initial_tangent());
    CHECK(typed.takes_variables());
    for (const double eps : path) {
        const auto k = strain(eps);
        mat::Stress<1> stress;
        mat::SpaceTangent<Uniaxial> tangent;
        (void)typed.respond(k, stress, &tangent);
        CHECK(stress[0] == erased.stress(k)[0]);
        CHECK(tangent == erased.tangent(k));
        (void)typed.commit(k);
        (void)erased.commit(k);
        CHECK(typed.strain()[0] == eps);
        CHECK(typed.variables() == erased.variables().as<mat::KentParkVariables>());
        CHECK(typed.variables_ref().as<mat::KentParkVariables>() == typed.variables());
    }

    // A copy is a point with a history of its own, and a typed point takes variables by their
    // type or through a reference.
    auto copy = typed;
    (void)copy.commit(strain(-0.006));
    CHECK(copy.variables().eps_min == -0.006);
    CHECK(typed.variables().eps_min == -0.004);
    typed.set_variables(copy.variables());
    CHECK(typed.variables() == copy.variables());
    typed.set_variables(mat::AnyRef::from(erased.variables().as<mat::KentParkVariables>()));
    CHECK(typed.variables().eps_min == -0.004);
    const double other = 0.0;
    CHECK_THROWS_AS(typed.set_variables(mat::AnyRef::from(other)), Error);
}

TEST_CASE("the variables of a point are read and replaced through its block")
{
    const Material concrete{mat::KentPark{{.fc = 30.0}}};
    auto points = concrete.points(2);
    (void)points.commit(0, strain(-0.003));
    const auto& crushed = points.variables_ref(0).as<mat::KentParkVariables>();
    CHECK(crushed.eps_min == -0.003);
    points.set_variables(1, points.variables_ref(0));
    CHECK(points.variables_ref(1).as<mat::KentParkVariables>() == crushed);
    const double other = 0.0;
    CHECK_THROWS_AS(points.set_variables(1, mat::AnyRef::from(other)), Error);
    mat::FieldSink sink;
    points.fields(0, sink);
    REQUIRE(sink.find("min_strain"));
    CHECK((*sink.find("min_strain"))[0] == -0.003);

    // A block made afterwards starts virgin: the material keeps no history.
    const auto later = concrete.points(1);
    CHECK(later.variables_ref(0).as<mat::KentParkVariables>() == mat::KentParkVariables{});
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
    const auto loose = steel.point().stress(k);
    CHECK(stress[0] == loose[0]);
    CHECK(stress[3] == loose[3]);
    CHECK(!points.variables_ref(26));
    CHECK(points.initial_tangent() == steel.initial_tangent());
}

TEST_CASE("the points say what the readers of an element ask of each one")
{
    const Material concrete{mat::KentPark{{.fc = 30.0}}};
    auto points = concrete.points(2);
    (void)points.commit(1, strain(-0.003));
    CHECK(points.takes_variables(0));
    CHECK(points.initial_tangent(1) == concrete.initial_tangent());
    const auto named = points.named_fields(1);
    REQUIRE(named.uniaxial.min_strain);
    CHECK(*named.uniaxial.min_strain == -0.003);
    CHECK(*points.named_fields(0).uniaxial.min_strain == 0.0);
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
    const double virgin = steel.point().stress(strain(0.001))[0];
    CHECK(points.stress(0, strain(0.001))[0] == virgin);
    CHECK(points.stress(2, strain(0.001))[0] != virgin);
    CHECK_THROWS_AS((void)mixed_points<Uniaxial>({}), Error);
}
