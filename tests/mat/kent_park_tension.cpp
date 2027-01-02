// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tension side of the Kent-Park concrete law under cyclic strain.
//
// Damage in tension is irreversible: once a fiber has cracked, reloading below the largest
// committed tensile strain cannot carry more stress than the envelope left there, and a closed
// strain cycle cannot return more work than it took.

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <string>
#include <vector>

#include "doctest.h"
#include "law_point.hh"

#include <fall_n/mat/KentPark.hh>

namespace {

using fall_n::mat::KentPark;
using fall_n::mat::KentParkParameters;

double stress_at(const fall_n::test::LawPoint<KentPark>& law, double eps)
{
    KentPark::strain_type e;
    e.set_components(eps);
    return law.stress(e).components();
}

double tangent_at(const fall_n::test::LawPoint<KentPark>& law, double eps)
{
    KentPark::strain_type e;
    e.set_components(eps);
    return law.tangent(e)(0, 0);
}

void commit(fall_n::test::LawPoint<KentPark>& law, double eps)
{
    KentPark::strain_type e;
    e.set_components(eps);
    law.commit(e);
}

/// Work per unit volume done on the material along straight strain segments, with every strain
/// committed (trapezoidal rule on n steps per segment).
double work(fall_n::test::LawPoint<KentPark>& law,
            double from,
            std::initializer_list<double> targets,
            int n = 4000)
{
    double w = 0.0, eps = from, sig = stress_at(law, from);
    for (double target : targets) {
        const double start = eps;
        for (int i = 1; i <= n; ++i) {
            const double next = start + (target - start) * i / n;
            const double s = stress_at(law, next);
            commit(law, next);
            w += 0.5 * (sig + s) * (next - eps);
            eps = next;
            sig = s;
        }
    }
    return w;
}

constexpr double fpc = 30.0;

std::vector<KentParkParameters> tension_branches()
{
    return {
        {.fc = fpc, .ft = 3.0},                                       // cut-off
        {.fc = fpc, .ft = 3.0, .softening = 0.5},                     // steep softening
        {.fc = fpc, .ft = 3.0, .softening = 0.5, .transition = 0.5},  // rounded peak
        {.fc = fpc, .ft = 3.0, .softening = 10.0, .transition = 0.5}, // long softening branch
    };
}

} // namespace

TEST_CASE("cracked concrete does not regain tensile strength under a cut-off")
{
    fall_n::test::LawPoint law{KentPark{{.fc = fpc, .ft = 3.0}}};
    const double eps_cr = law.law().cracking_strain();

    commit(law, 5.0 * eps_cr); // through the crack, with no strength left
    REQUIRE(law.variables().cracked);

    for (double f : {0.25, 0.5, 0.99, 1.0, 2.0, 4.9}) {
        INFO("eps/eps_cr = " << f);
        CHECK(stress_at(law, f * eps_cr) == doctest::Approx(0.0).epsilon(1e-12));
    }
}

TEST_CASE("reloading never exceeds the stress left at the largest tensile strain")
{
    for (const auto& branch : tension_branches()) {
        INFO("softening " << branch.softening << ", transition " << branch.transition);
        fall_n::test::LawPoint law{KentPark{branch}};
        const double eps_cr = law.law().cracking_strain();
        const double eps_0 = std::max(law.law().zero_stress_strain(), 1.5 * eps_cr);

        for (double f : {0.2, 0.5, 0.8, 1.2}) {
            const double eps_max = eps_cr + f * (eps_0 - eps_cr);
            fall_n::test::LawPoint fiber{KentPark{branch}};
            commit(fiber, eps_max);
            const double left = fiber.variables().sigma_t_max;
            for (int i = 0; i < 200; ++i) {
                const double sig = stress_at(fiber, eps_max * i / 200.0);
                CHECK(sig <= left + 1e-12);
                CHECK(sig >= 0.0);
            }
        }
    }
}

TEST_CASE("compression history adds no stress to the open gap")
{
    for (const auto& branch : tension_branches()) {
        INFO("softening " << branch.softening << ", transition " << branch.transition);
        // A small tensile excursion below cracking, and one past it.
        for (double tensile : {0.2, 3.0}) {
            fall_n::test::LawPoint law{KentPark{branch}};
            commit(law, -0.003);
            const double eps_pl = law.variables().eps_pl;
            REQUIRE(eps_pl < -5.0e-4);
            commit(law, tensile * law.law().cracking_strain());

            for (int i = 1; i < 100; ++i) {
                const double eps = eps_pl * i / 100.0;
                INFO("eps/eps_pl = " << i / 100.0);
                CHECK(stress_at(law, eps) == doctest::Approx(0.0).epsilon(1e-12));
            }
        }
    }
}

TEST_CASE("the rounded peak reaches the tensile strength and does not exceed it")
{
    for (double softening : {0.5, 2.0, 10.0, 40.0}) {
        for (double transition : {0.1, 0.5, 1.0}) {
            INFO("softening " << softening << ", transition " << transition);
            const fall_n::test::LawPoint law{
                KentPark{{.fc = fpc, .ft = 3.0, .softening = softening, .transition = transition}}};
            const double eps_0 = law.law().zero_stress_strain();
            double peak = 0.0;
            for (int i = 1; i <= 20000; ++i)
                peak = std::max(peak, stress_at(law, eps_0 * i / 20000.0));
            // The rounding keeps both inputs: the strength and the end of the softening branch.
            CHECK(peak == doctest::Approx(3.0).epsilon(1e-5));
            CHECK(peak <= 3.0 * (1.0 + 1e-12));
            CHECK(stress_at(law, eps_0) == doctest::Approx(0.0).epsilon(1e-12));
        }
    }
}

TEST_CASE("a rounded peak keeps the tension tangent continuous")
{
    const fall_n::test::LawPoint law{
        KentPark{{.fc = fpc, .ft = 3.0, .softening = 2.0, .transition = 0.5}}};
    const double eps_0 = law.law().zero_stress_strain();
    const double h = 1.0e-9;
    double previous = tangent_at(law, 1.0e-3 * eps_0);
    const double E_c = law.law().initial_modulus();
    for (int i = 1; i < 4000; ++i) {
        const double eps = eps_0 * (1.0e-3 + 0.998 * i / 4000.0);
        const double D = tangent_at(law, eps);
        const double fd = (stress_at(law, eps + h) - stress_at(law, eps - h)) / (2.0 * h);
        CHECK(std::abs(D - fd) <= 1.0e-4 * E_c);
        CHECK(std::abs(D - previous) <= 0.02 * E_c);
        previous = D;
    }
}

TEST_CASE("a closed strain cycle never returns more work than it took")
{
    for (const auto& branch : tension_branches()) {
        INFO("softening " << branch.softening << ", transition " << branch.transition);
        for (double compression : {0.0, -0.001, -0.003}) {
            for (double tensile : {0.3, 0.9, 1.2, 1.4, 4.0}) {
                fall_n::test::LawPoint law{KentPark{branch}};
                const double e_t = tensile * law.law().cracking_strain();
                INFO("compression " << compression << ", tension " << tensile << " eps_cr");
                if (compression < 0.0)
                    work(law, 0.0, {compression, 0.0});
                // Two cycles to the same tensile strain and into the open gap. The path stops
                // at the origin, where the law has a corner, so the trapezoidal rule is exact
                // on every straight branch.
                const double first = work(law, 0.0, {e_t, 0.0, 0.5 * compression, 0.0});
                const double second = work(law, 0.0, {e_t, 0.0, 0.5 * compression, 0.0});
                const double scale = 3.0 * law.law().cracking_strain(); // f_t eps_cr
                CHECK(first >= -1.0e-6 * scale);
                CHECK(second >= -1.0e-6 * scale);
            }
        }
    }
}

TEST_CASE("f_t = 0 carries no tension on any branch")
{
    const fall_n::test::LawPoint reference{KentPark{{.fc = fpc}}};
    const double residual_tangent = 1.0e-6 * 2.0 * fpc / 0.002; // 10⁻⁶ E_c [MPa]
    for (const double softening : {0.0, 10.0}) {
        for (const double transition : {0.0, 0.5}) {
            INFO("softening " << softening << ", transition " << transition);
            fall_n::test::LawPoint law{
                KentPark{{.fc = fpc, .ft = 0.0, .softening = softening, .transition = transition}}};
            CHECK(law.law().tensile_strength() == 0.0);
            CHECK(law.law().cracking_strain() == 0.0);
            for (const double eps : {1.0e-13, 1.0e-9, 1.0e-6, 1.0e-4, 1.0e-2}) {
                INFO("eps = " << eps);
                CHECK(stress_at(law, eps) == 0.0);
                CHECK(tangent_at(law, eps) == doctest::Approx(residual_tangent));
            }
            // The compression side is that of the default tensile strength.
            for (const double eps : {-5.0e-4, -2.0e-3, -4.0e-3}) {
                CHECK(stress_at(law, eps) == stress_at(reference, eps));
            }
            // After crushing and a tensile excursion the tension stays zero.
            commit(law, -3.0e-3);
            commit(law, 1.0e-3);
            CHECK(law.variables().cracked);
            for (const double eps : {1.0e-4, 5.0e-4, 1.0e-3, 2.0e-3}) {
                CHECK(stress_at(law, eps) == 0.0);
            }
        }
    }
}
