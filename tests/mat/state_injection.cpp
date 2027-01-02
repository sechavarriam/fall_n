// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that the internal variables read from a point and injected into a fresh point of the same
// material reproduce the original response.

#include <fall_n/Error.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/spaces.hh>

#include <cmath>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

namespace {

namespace mat = fall_n::mat;

// ── Helper: double comparison with tolerance ─────────────────────────────────

bool approx_eq(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) < tol * (1.0 + std::abs(a) + std::abs(b));
}

mat::Strain<1> strain(double eps)
{
    mat::Strain<1> s;
    s.set_components(eps);
    return s;
}

constexpr double ey = 420.0 / 200000.0; // yield strain of the steel

} // namespace

// Cycle a steel through several reversals, read its variables, inject them into a fresh point of
// the same material and compare both responses.
TEST_CASE("Menegotto-Pinto steel state round trip")
{
    const fall_n::Material steel{mat::MenegottoPinto{
        {.E = 200000.0, .fy = 420.0, .b = 0.01, .R0 = 20.0, .cR1 = 18.5, .cR2 = 0.15}}};
    auto cycled = steel.point();

    const std::vector<double> strain_history = {
        0.0,       0.5 * ey, 1.0 * ey,  2.0 * ey,  5.0 * ey, // tension loading
        3.0 * ey,  0.0,      -2.0 * ey, -5.0 * ey,           // reversal into compression
        -3.0 * ey, 0.0,      3.0 * ey,  8.0 * ey             // reversal back to tension
    };
    for (const double eps : strain_history) {
        REQUIRE(cycled.commit(strain(eps)) == mat::LawStatus::solved);
    }

    // The state has left the virgin branch.
    const auto& state = cycled.variables().as<mat::MenegottoPintoVariables>();
    CHECK(state.yielded);
    CHECK(state.eps_p_max > 0.0);

    auto fresh = steel.point();
    fresh.set_variables(cycled.variables());

    // Stress and tangent agree at several test strains.
    for (const double eps : {0.0, 2.0 * ey, -3.0 * ey, 10.0 * ey, -8.0 * ey}) {
        INFO("strain = " << eps);
        CHECK(approx_eq(cycled.stress(strain(eps)).components(),
                        fresh.stress(strain(eps)).components()));
        CHECK(approx_eq(cycled.tangent(strain(eps))(0, 0), fresh.tangent(strain(eps))(0, 0)));
    }
}

TEST_CASE("Ko-Bathe 3D concrete state round trip")
{
    const fall_n::Material concrete{mat::KoBathe3D{30.0}}; // f'c = 30 MPa
    auto loaded = concrete.point();

    // Progressive uniaxial compression builds up internal state.
    Eigen::Matrix<double, 6, 1> v = Eigen::Matrix<double, 6, 1>::Zero();
    for (int i = 1; i <= 5; ++i) {
        v[0] = -0.0005 * i;
        mat::Strain<6> s;
        s.set_components(v);
        REQUIRE(loaded.commit(s) == mat::LawStatus::solved);
    }

    // The path left plastic strain and damage behind.
    const auto& state = loaded.variables().as<mat::KoBathe3D::variables_type>();
    CHECK(state.eps_bar_p() > 0.0);
    CHECK(state.tau_o_peak > 0.0);

    auto fresh = concrete.point();
    fresh.set_variables(loaded.variables());

    // Both produce the same stress at a further strain.
    v[0] = -0.003;
    mat::Strain<6> test_strain;
    test_strain.set_components(v);

    const auto sig1 = loaded.stress(test_strain);
    const auto sig2 = fresh.stress(test_strain);
    for (int i = 0; i < 6; ++i) {
        INFO("component " << i);
        CHECK(approx_eq(sig1[i], sig2[i]));
    }
}

// The variables travel as a reference that carries their type, so a value kept outside any point
// is injected the same way.
TEST_CASE("a copy of the variables of a point is injected into another point")
{
    const fall_n::Material steel{mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}};
    auto cycled = steel.point();
    for (const double eps : {0.0, 3.0 * ey, -2.0 * ey, 5.0 * ey}) {
        REQUIRE(cycled.commit(strain(eps)) == mat::LawStatus::solved);
    }
    const mat::MenegottoPintoVariables kept = cycled.variables().as<mat::MenegottoPintoVariables>();

    auto fresh = steel.point();
    fresh.set_variables(mat::AnyRef::from(kept));
    CHECK(approx_eq(cycled.stress(strain(5.0 * ey)).components(),
                    fresh.stress(strain(5.0 * ey)).components()));

    // The injection replaces the variables and discards a trial that the point had.
    mat::Stress<1> trial;
    REQUIRE(fresh.respond(strain(-6.0 * ey), trial) == mat::LawStatus::solved);
    fresh.set_variables(mat::AnyRef::from(kept));
    CHECK(approx_eq(cycled.stress(strain(4.0 * ey)).components(),
                    fresh.stress(strain(4.0 * ey)).components()));
}

TEST_CASE("a point refuses variables that are not those of its law")
{
    auto steel =
        fall_n::Material{mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}}.point();
    auto concrete = fall_n::Material{mat::KoBathe3D{30.0}}.point();
    const mat::KoBathe3D::variables_type other =
        concrete.variables().as<mat::KoBathe3D::variables_type>();
    CHECK_THROWS_AS(steel.set_variables(mat::AnyRef::from(other)), fall_n::Error);
    CHECK_THROWS_AS(steel.set_variables(mat::AnyRef{}), fall_n::Error);

    // A law without internal variables gives an empty reference and takes none.
    auto elastic = fall_n::Material{mat::LinearElastic1D{200000.0}}.point();
    CHECK_FALSE(elastic.variables());
    CHECK_THROWS_AS(elastic.set_variables(steel.variables()), fall_n::Error);
}
