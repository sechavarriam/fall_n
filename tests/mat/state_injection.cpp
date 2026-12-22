// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that extracted material states injected into fresh materials reproduce the original response.

#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/Instance.hh>

#include <cmath>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

// ── Helper: double comparison with tolerance ─────────────────────────

static bool approx_eq(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) < tol * (1.0 + std::abs(a) + std::abs(b));
}

// Cycle a steel through several reversals, extract its state, inject it into a
// fresh steel with the same parameters and compare both responses.
TEST_CASE("Menegotto-Pinto steel state round trip")
{
    fall_n::mat::MenegottoPinto steel{
        {.E = 200000.0, .fy = 420.0, .b = 0.01, .R0 = 20.0, .cR1 = 18.5, .cR2 = 0.15}};

    // Cycle through several reversals
    const double ey = 420.0 / 200000.0; // yield strain
    std::vector<double> strain_history = {
        0.0,       0.5 * ey, 1.0 * ey,  2.0 * ey,  5.0 * ey, // tension loading
        3.0 * ey,  0.0,      -2.0 * ey, -5.0 * ey,           // reversal into compression
        -3.0 * ey, 0.0,      3.0 * ey,  8.0 * ey             // reversal back to tension
    };

    for (double eps : strain_history) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        steel.commit(s);
    }

    const auto state = steel.state();

    // The state has left the virgin branch.
    CHECK(state.yielded);
    CHECK(state.eps_p_max > 0.0);

    fall_n::mat::MenegottoPinto steel2{
        {.E = 200000.0, .fy = 420.0, .b = 0.01, .R0 = 20.0, .cR1 = 18.5, .cR2 = 0.15}};
    steel2.set_state(state);

    // Stress and tangent agree at several test strains.
    std::vector<double> test_strains = {0.0, 2.0 * ey, -3.0 * ey, 10.0 * ey, -8.0 * ey};
    for (double eps : test_strains) {
        INFO("strain = " << eps);
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        auto sig1 = steel.stress(s);
        auto sig2 = steel2.stress(s);
        auto C1 = steel.tangent(s);
        auto C2 = steel2.tangent(s);

        CHECK(approx_eq(sig1.components(), sig2.components()));
        CHECK(approx_eq(C1(0, 0), C2(0, 0)));
    }
}

TEST_CASE("Ko-Bathe 3D concrete state round trip")
{
    fall_n::mat::KoBathe3D concrete(30.0); // f'c = 30 MPa

    // Progressive uniaxial compression builds up internal state.
    Eigen::Matrix<double, 6, 1> v = Eigen::Matrix<double, 6, 1>::Zero();
    for (int i = 1; i <= 5; ++i) {
        v[0] = -0.0005 * i;
        fall_n::mat::Strain<6> s;
        s.set_components(v);
        concrete.commit(s);
    }

    const auto state = concrete.state();

    // The path left plastic strain and damage behind.
    CHECK(state.eps_bar_p() > 0.0);
    CHECK(state.tau_o_peak > 0.0);

    fall_n::mat::KoBathe3D concrete2(30.0);
    concrete2.set_state(state);

    // Both produce the same stress at a further strain.
    v[0] = -0.003;
    fall_n::mat::Strain<6> test_strain;
    test_strain.set_components(v);

    auto sig1 = concrete.stress(test_strain);
    auto sig2 = concrete2.stress(test_strain);

    for (int i = 0; i < 6; ++i) {
        INFO("component " << i);
        CHECK(approx_eq(sig1[i], sig2[i]));
    }
}

TEST_CASE("type-erased state injection through Material")
{
    // Cycle a raw steel to build state.
    fall_n::mat::MenegottoPinto raw_steel{{.E = 200000.0, .fy = 420.0, .b = 0.01}};

    const double ey = 420.0 / 200000.0;
    std::vector<double> strains = {0.0, 3.0 * ey, -2.0 * ey, 5.0 * ey};
    for (double eps : strains) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        raw_steel.commit(s);
    }
    const auto state = raw_steel.state();

    // A type-erased Material<mat::Uniaxial> built from a fresh steel.
    fall_n::Material<fall_n::mat::Uniaxial> mat{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPinto>{
            {.E = 200000.0, .fy = 420.0, .b = 0.01}},
        fall_n::mat::InelasticUpdate{}};

    CHECK(mat.can_set_state());

    // Inject via StateRef through the type-erased interface (zero-copy)
    mat.set_state(fall_n::mat::StateRef::from(state));

    // The response matches at a test strain.
    fall_n::mat::Strain<1> test_s;
    test_s.set_components(5.0 * ey);
    auto sig_orig = raw_steel.stress(test_s);
    auto sig_mat = mat.stress(test_s);

    CHECK(approx_eq(sig_orig.components(), sig_mat.components()));
}

// mat::Instance offers commit, revert, state and set_state. Its law is read-only, so set_state is
// the one way to replace the internal variables: a driven law, such as Menegotto-Pinto, keeps
// them in the instance and accepts an injected state without a set_state of its own.
TEST_CASE("an instance replaces its state through set_state and reverts a trial strain")
{
    using Steel = fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::TrialStrain>;
    using LawRef = decltype(std::declval<Steel&>().law());
    static_assert(std::is_const_v<std::remove_reference_t<LawRef>>, "Instance::law() is read-only");

    const fall_n::mat::MenegottoPintoParameters steel{.E = 200000.0, .fy = 420.0, .b = 0.01};
    const double ey = 420.0 / 200000.0;
    const auto strain = [](double eps) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        return s;
    };

    Steel cycled{steel};
    for (const double eps : {3.0 * ey, -2.0 * ey, 5.0 * ey}) {
        cycled.commit(strain(eps));
    }

    Steel injected{steel};
    injected.set_state(cycled.state());
    CHECK(approx_eq(injected.stress(strain(4.0 * ey)).components(),
                    cycled.stress(strain(4.0 * ey)).components()));

    // A trial strain pushed into the storage is pending until revert drops it.
    injected.set_strain(strain(ey));
    injected.storage().push(strain(2.0 * ey));
    CHECK(approx_eq(injected.strain().components(), 2.0 * ey));
    injected.revert();
    CHECK(approx_eq(injected.strain().components(), ey));
    CHECK(approx_eq(injected.stress(strain(4.0 * ey)).components(),
                    cycled.stress(strain(4.0 * ey)).components()));
}

// Material::state() reads the committed internal variables as the reference that set_state
// takes, so a state moves between two erased materials without naming its type.
TEST_CASE("an erased material hands its state to another one")
{
    const fall_n::mat::MenegottoPintoParameters steel{.E = 200000.0, .fy = 420.0, .b = 0.01};
    const auto make = [&] {
        return fall_n::Material<fall_n::mat::Uniaxial>{
            fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPinto>{steel},
            fall_n::mat::InelasticUpdate{}};
    };
    const double ey = 420.0 / 200000.0;
    const auto strain = [](double eps) {
        fall_n::mat::Strain<1> s;
        s.set_components(eps);
        return s;
    };

    auto cycled = make();
    for (const double eps : {3.0 * ey, -2.0 * ey, 5.0 * ey}) {
        cycled.commit(strain(eps));
    }
    REQUIRE(cycled.state());

    auto fresh = make();
    fresh.set_state(cycled.state());
    CHECK(approx_eq(fresh.stress(strain(4.0 * ey)).components(),
                    cycled.stress(strain(4.0 * ey)).components()));

    // A law without internal variables gives an empty reference.
    const fall_n::Material<fall_n::mat::Uniaxial> elastic{fall_n::mat::ElasticMaterial1D{200000.0},
                                                          fall_n::mat::ElasticUpdate{}};
    CHECK_FALSE(elastic.state());
}

TEST_CASE("materials satisfy InjectableLaw")
{
    static_assert(fall_n::mat::InjectableLaw<fall_n::mat::MenegottoPinto>,
                  "MenegottoPinto must satisfy InjectableLaw");
    static_assert(fall_n::mat::InjectableLaw<fall_n::mat::KoBathe3D>,
                  "KoBathe3D must satisfy InjectableLaw");
}
