// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mat::sample_curve along strain protocols of three uniaxial materials: the cyclic
// Menegotto-Pinto steel, the cyclic Kent-Park concrete and the backbone of a hardening J2 law.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "doctest.h"

#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/StrainStorage.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/mat/spaces.hh>

namespace {

template <typename StrainType>
void append_linear_segment(std::vector<StrainType>& out, double start, double end, int subdivisions)
{
    CHECK(subdivisions > 0);
    for (int i = 0; i <= subdivisions; ++i) {
        if (!out.empty() && i == 0) {
            continue;
        }

        const double t = static_cast<double>(i) / static_cast<double>(subdivisions);
        StrainType strain;
        strain.set_components(start + (end - start) * t);
        out.push_back(strain);
    }
}

std::vector<fall_n::mat::Strain<1>> make_uniaxial_protocol(const std::vector<double>& anchors,
                                                           int subdivisions_per_segment)
{
    CHECK(anchors.size() >= 2);
    std::vector<fall_n::mat::Strain<1>> protocol;
    for (std::size_t i = 1; i < anchors.size(); ++i) {
        append_linear_segment(protocol, anchors[i - 1], anchors[i], subdivisions_per_segment);
    }
    return protocol;
}

double strain_scalar(const fall_n::mat::Strain<1>& strain)
{
    return strain.components();
}

double stress_scalar(const fall_n::mat::Stress<1>& stress)
{
    return stress.components();
}

std::vector<fall_n::mat::CurveSample> sample_menegotto_curve()
{
    fall_n::mat::Instance<fall_n::mat::MenegottoPinto, fall_n::mat::LastStrain> steel{
        {.E = 200000.0, .fy = 420.0, .b = 0.01}};

    const auto protocol = make_uniaxial_protocol({0.0, 0.012, -0.010, 0.018, -0.006, 0.0}, 20);

    return fall_n::mat::sample_curve(steel, protocol, strain_scalar, stress_scalar);
}

std::vector<fall_n::mat::CurveSample> kent_park_curve()
{
    fall_n::mat::Instance<fall_n::mat::KentPark, fall_n::mat::LastStrain> concrete{
        {.fc = 30.0, .ft = 3.0}};

    const auto protocol = make_uniaxial_protocol({0.0, -0.0045, -0.0010, 0.0003, -0.0060, 0.0}, 20);

    return fall_n::mat::sample_curve(concrete, protocol, strain_scalar, stress_scalar);
}

std::vector<fall_n::mat::CurveSample> sample_j2_curve()
{
    fall_n::mat::Instance<fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial>, fall_n::mat::LastStrain>
        j2{{.E = 200000.0, .nu = 0.0, .sigma_y = 420.0, .H = 5000.0}};

    const auto protocol = make_uniaxial_protocol({0.0, 0.0008, 0.0018, 0.0035, 0.0050}, 20);

    return fall_n::mat::sample_curve(j2, protocol, strain_scalar, stress_scalar);
}

} // namespace

TEST_CASE("material protocol sampling")
{
    const auto steel_curve = sample_menegotto_curve();
    const auto concrete_curve = kent_park_curve();
    const auto j2_curve = sample_j2_curve();

    REQUIRE(!steel_curve.empty());
    REQUIRE(!concrete_curve.empty());
    REQUIRE(!j2_curve.empty());

    // the cyclic steel curve reaches both signs of stress
    double steel_min = steel_curve.front().ordinate;
    double steel_max = steel_curve.front().ordinate;
    for (const auto& sample : steel_curve) {
        steel_min = std::min(steel_min, sample.ordinate);
        steel_max = std::max(steel_max, sample.ordinate);
    }
    CHECK(steel_min < 0.0);
    CHECK(steel_max > 0.0);

    // the concrete curve reaches compression and its maximum is not below zero
    double concrete_min = concrete_curve.front().ordinate;
    double concrete_max = concrete_curve.front().ordinate;
    for (const auto& sample : concrete_curve) {
        concrete_min = std::min(concrete_min, sample.ordinate);
        concrete_max = std::max(concrete_max, sample.ordinate);
    }
    CHECK(concrete_min < 0.0);
    CHECK(concrete_max >= -1.0e-6);

    // the hardening J2 backbone ends above where it starts
    CHECK(j2_curve.back().ordinate > j2_curve.front().ordinate);
}
