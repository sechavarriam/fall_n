// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks the Menegotto-Pinto steel law against reference stresses and against the
// scaling that a dimensionless excursion parameter implies.
//
// The reference stresses come from tests/data/menegotto_reference.py, which evaluates the
// law of Filippou, Popov and Bertero (1983) from its equations, without isotropic
// hardening. OpenSees Steel02 implements the same law.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <vector>

#include "doctest.h"
#include "law_point.hh"
#include "record.hh"

#include <fall_n/mat/MenegottoPinto.hh>

namespace {

constexpr double Es = 200000.0;
constexpr double fy = 420.0;
constexpr double b = 0.01;

// Branch targets in multiples of h = εy / 4, as in the reference script.
constexpr int targets[] = {20, -20, 40, 16, 48, -12, 8};

// Every strain step of the path, as an integer multiple of h.
[[nodiscard]] std::vector<int> strain_steps()
{
    std::vector<int> steps;
    int n = 0;
    for (const int target : targets) {
        const int step = (target > n) ? 1 : -1;
        while (n != target) {
            n += step;
            steps.push_back(n);
        }
    }
    return steps;
}

// Drives the law along the path with a commit at each step and returns σ.
[[nodiscard]] std::vector<double> stresses(double E, double f_y)
{
    const fall_n::test::LawPoint steel{fall_n::mat::MenegottoPinto{{.E = E, .fy = f_y, .b = b}}};
    fall_n::mat::MenegottoPintoVariables state{};
    const double h = (f_y / E) / 4.0;

    std::vector<double> sigma;
    for (const int n : strain_steps()) {
        fall_n::mat::Strain<1> eps;
        eps.set_components(n * h);
        sigma.push_back(steel.stress(eps, state).components());
        steel.commit(state, eps);
    }
    return sigma;
}

struct Reference {
    std::size_t step;
    double sigma;
};

// Each reversal point, the first and third steps after it, and the last step.
constexpr Reference reference[] = {
    {19, 436.79999999999984},   {20, 332.3231764660968},    {22, 137.57822990481304},
    {59, -425.3622827134427},   {60, -321.60594536574877},  {62, -135.72679041987845},
    {119, 447.3120368328106},   {120, 344.0432791563665},   {122, 162.5864901585188},
    {143, -334.80543187131104}, {144, -230.46474354378495}, {146, -38.88092645771894},
    {175, 451.26669787483763},  {176, 348.1449621626203},   {178, 167.99786798265814},
    {235, -412.9422574146122},  {236, -309.6920280137718},  {238, -128.4998860901864},
    {255, 340.95623907921345},
};

} // namespace

TEST_CASE("Menegotto-Pinto steel matches the reference law along a cyclic path")
{
    const auto sigma = stresses(Es, fy);
    REQUIRE(sigma.size() == 256);

    for (const auto& [step, expected] : reference) {
        INFO("step " << step);
        CHECK(sigma[step] == doctest::Approx(expected).epsilon(1e-10));
        fall_n::test::record({"mat.menegotto_pinto", std::format("stress at step {} [MPa]", step),
                              sigma[step], expected, 1e-10 * (1.0 + std::abs(expected)),
                              "tests/data/menegotto_reference.py"});
    }
}

TEST_CASE("Menegotto-Pinto stress scales with the yield stress at a fixed path in yield strains")
{
    // ξ is a strain ratio, so halving fy at the same E0 halves every stress
    // when the path is given in multiples of εy.  An excursion measured in
    // strain units would change R and break this.
    const auto full = stresses(Es, fy);
    const auto half = stresses(Es, 0.5 * fy);
    REQUIRE(full.size() == half.size());

    double largest = 0.0;
    for (std::size_t k = 0; k < full.size(); ++k) {
        INFO("step " << k);
        CHECK(half[k] == doctest::Approx(0.5 * full[k]).epsilon(1e-12));
        // The gap that doctest::Approx bounds: relative to 1 + |sigma| in MPa.
        const double scale = 1.0 + std::max(std::abs(half[k]), std::abs(0.5 * full[k]));
        largest = std::max(largest, std::abs(half[k] - 0.5 * full[k]) / scale);
    }
    fall_n::test::record(
        {"mat.menegotto_pinto",
         "stress with f_y halved against half the stress, largest gap over 1 + |sigma|", largest,
         0.0, 1e-12, "exact (the excursion is a strain ratio)"});
}
