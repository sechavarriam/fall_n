// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks the default of every field of the step, time and damping structures of the analyses,
// value by value, and that the modal Rayleigh coefficients follow the closed forms.

#include <optional>

#include "doctest.h"

#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/rc/OnsetStrains.hh>
#include <fall_n/solve/Steps.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/TimeSpan.hh>

TEST_CASE("Steps defaults are one step with four bisection levels")
{
    CHECK(fall_n::solve::Steps{} == fall_n::solve::Steps{.count = 1, .max_bisections = 4});
    CHECK(fall_n::solve::Steps{.count = 20}.max_bisections == 4);
}

TEST_CASE("StepSizing defaults are the automatic bounds and the cut and growth rules")
{
    // empty bounds select Δp₀ · 2^−(max_bisections+3) and Δp₀; tests/mat/state.cpp checks
    // that they give the run of the bounds written out
    CHECK(fall_n::solve::StepSizing{} == fall_n::solve::StepSizing{.min_dt = std::nullopt,
                                                                   .max_dt = std::nullopt,
                                                                   .cut_factor = 0.5,
                                                                   .grow_factor = 1.25,
                                                                   .max_cuts = 8,
                                                                   .easy_iter = 6,
                                                                   .hard_iter = 12,
                                                                   .easy_steps = 2});
}

TEST_CASE("TimeSpan defaults start from the current time")
{
    CHECK(fall_n::solve::TimeSpan{} ==
          fall_n::solve::TimeSpan{.end = 0.0, .dt = 0.0, .start = std::nullopt});
}

TEST_CASE("a displacement target defaults to node 0, dof 0 and no load combination")
{
    const fall_n::solve::DisplacementControl::Target target{};
    CHECK(target.node == 0);
    CHECK(target.dof == 0);
    CHECK(target.value == 0.0);

    const fall_n::solve::DisplacementControl one{{.node = 42, .dof = 1, .value = 0.01}};
    REQUIRE(one.targets.size() == 1);
    CHECK(one.targets[0].node == 42);
    CHECK(one.targets[0].dof == 1);
    CHECK(one.targets[0].value == 0.01);
    CHECK(one.combination.empty());

    const fall_n::solve::DisplacementControl two{
        {{.node = 10, .dof = 0, .value = 0.01}, {.node = 11, .dof = 0, .value = 0.02}},
        fall_n::bc::LoadCombination{{"live", 0.5}}};
    CHECK(two.targets.size() == 2);
    REQUIRE(two.combination.factors.size() == 1);
    CHECK(two.combination.factors[0].first == "live");
    CHECK(two.combination.factors[0].second == 0.5);
}

TEST_CASE("Rayleigh coefficients default to no damping and follow the modal closed forms")
{
    CHECK(fall_n::solve::Rayleigh{} == fall_n::solve::Rayleigh{.alpha_M = 0.0, .beta_K = 0.0});
    CHECK(fall_n::solve::RayleighTarget{} ==
          fall_n::solve::RayleighTarget{
              .omega1 = 0.0, .omega2 = 0.0, .ratio = 0.0, .ratio2 = std::nullopt});

    const double omega1 = 10.0;
    const double omega2 = 50.0;
    const double xi = 0.05;

    // one ratio: a0 = 2 xi w1 w2 / (w1 + w2), a1 = 2 xi / (w1 + w2)
    const auto single =
        fall_n::solve::Rayleigh::modal({.omega1 = omega1, .omega2 = omega2, .ratio = xi});
    CHECK(single.alpha_M == 2.0 * xi * omega1 * omega2 / (omega1 + omega2));
    CHECK(single.beta_K == 2.0 * xi / (omega1 + omega2));

    // two ratios: the solution of the 2x2 system
    const double xi2 = 0.02;
    const auto pair = fall_n::solve::Rayleigh::modal(
        {.omega1 = omega1, .omega2 = omega2, .ratio = xi, .ratio2 = xi2});
    CHECK(pair.alpha_M == 2.0 * omega1 * omega2 * (xi * omega2 - xi2 * omega1) /
                              (omega2 * omega2 - omega1 * omega1));
    CHECK(pair.beta_K == 2.0 * (xi2 * omega2 - xi * omega1) / (omega2 * omega2 - omega1 * omega1));
    // the ratio at each target frequency is the one asked for
    CHECK(pair.alpha_M / (2.0 * omega1) + pair.beta_K * omega1 / 2.0 == doctest::Approx(xi));
    CHECK(pair.alpha_M / (2.0 * omega2) + pair.beta_K * omega2 / 2.0 == doctest::Approx(xi2));
}

TEST_CASE("the switches of the analysis engines default to their first enumerator")
{
    CHECK(fall_n::solve::CommitRule{} == fall_n::solve::CommitRule::automatic);
    CHECK(fall_n::solve::Notification{} == fall_n::solve::Notification::on);
    CHECK(fall_n::solve::Trace{} == fall_n::solve::Trace::on);
}

TEST_CASE("OnsetStrains defaults are the reference strains of the first nonlinearity")
{
    CHECK(fall_n::rc::OnsetStrains{} ==
          fall_n::rc::OnsetStrains{.cracking = 1.0e-4, .yield = 2.1e-3, .compression = 2.0e-3});

    // A field left out keeps its default.
    const fall_n::rc::OnsetStrains given{.cracking = 1.5e-4, .yield = 2.0e-3};
    CHECK(given.cracking == 1.5e-4);
    CHECK(given.yield == 2.0e-3);
    CHECK(given.compression == 2.0e-3);
}
