// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mat::uniaxial_stress, which loads a 3D point in uniaxial stress: the closed form of an
// elastic point, the uniaxial J2 law along a cyclic path, Ko–Bathe concrete compressed past its
// strength with its lateral stresses at zero, and the error when no strain zeroes them.

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/uniaxial_stress.hh>

namespace {

using fall_n::mat::Strain;
using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

// Largest of the five stresses other than σ_xx of a point at a strain.
template <typename MaterialType>
double lateral_stress(const MaterialType& point, const Strain<6>& strain)
{
    const auto sigma = point.stress(strain);
    double largest = 0.0;
    for (std::size_t i = 1; i < 6; ++i)
        largest = std::max(largest, std::abs(sigma[i]));
    return largest;
}

// Strain path from zero through the corners in steps of at most step.
std::vector<double> strain_path(const std::vector<double>& corners, double step)
{
    std::vector<double> path{0.0};
    for (const double corner : corners) {
        const double from = path.back();
        const int n = std::max(1, static_cast<int>(std::ceil(std::abs(corner - from) / step)));
        for (int i = 1; i <= n; ++i)
            path.push_back(from + (corner - from) * i / n);
    }
    return path;
}

// A point whose stress does not depend on the strain, so no lateral strain zeroes it.
struct Stuck {
    [[nodiscard]] fall_n::mat::Stress<6> stress(const Strain<6>&) const
    {
        fall_n::mat::Stress<6> sigma;
        sigma.set_components(Vector6::Ones());
        return sigma;
    }
    [[nodiscard]] Matrix6 tangent(const Strain<6>&) const { return Matrix6::Identity(); }
};

} // namespace

TEST_CASE("an elastic point in uniaxial stress contracts by nu and has the modulus E")
{
    constexpr double E = 30000.0;
    constexpr double nu = 0.2;
    const fall_n::mat::LinearElastic3D law{E, nu};
    for (const double eps_xx : {1.0e-3, -2.5e-4}) {
        const auto report = fall_n::mat::uniaxial_stress(law, eps_xx);
        INFO("eps_xx = " << eps_xx);
        CHECK(report.strain[0] == eps_xx);
        CHECK(std::abs(report.strain[1] + nu * eps_xx) <= 1.0e-12 * std::abs(eps_xx));
        CHECK(std::abs(report.strain[2] + nu * eps_xx) <= 1.0e-12 * std::abs(eps_xx));
        for (std::size_t i = 3; i < 6; ++i)
            CHECK(std::abs(report.strain[i]) <= 1.0e-12 * std::abs(eps_xx));
        CHECK(report.stress == doctest::Approx(E * eps_xx).epsilon(1e-12));
        CHECK(report.tangent == doctest::Approx(E).epsilon(1e-12));
        CHECK(report.num_iter <= 1);
    }
    // Zero strain is in uniaxial stress already.
    CHECK(fall_n::mat::uniaxial_stress(law, 0.0).num_iter == 0);
}

TEST_CASE("J2 plasticity in uniaxial stress follows the uniaxial J2 law")
{
    // The uniaxial J2 law solves the same return in uniaxial stress, with D = E H/(E + H) on a
    // plastic step.
    const fall_n::mat::PlasticityParameters constants{
        .E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0};
    fall_n::Material<fall_n::mat::Solid3D> solid{fall_n::mat::J2Material3D{constants},
                                                 fall_n::mat::InelasticUpdate{}};
    fall_n::Material<fall_n::mat::Uniaxial> bar{fall_n::mat::J2Material1D{constants},
                                                fall_n::mat::InelasticUpdate{}};
    const double eps_y = constants.sigma_y / constants.E;

    Strain<6> strain{};
    int plastic_steps = 0;
    for (const double eps_xx : strain_path({4 * eps_y, -3 * eps_y, 5 * eps_y}, eps_y / 4)) {
        const auto report = fall_n::mat::uniaxial_stress(solid, eps_xx, strain);
        const Strain<1> axial{eps_xx};
        const double sigma = bar.stress(axial).components();
        const double D = bar.tangent(axial)(0, 0);
        INFO("eps_xx / eps_y = " << eps_xx / eps_y);
        CHECK(std::abs(report.stress - sigma) <= 1.0e-9 * constants.sigma_y);
        CHECK(std::abs(report.tangent - D) <= 1.0e-9 * constants.E);
        CHECK(lateral_stress(solid, report.strain) <= 1.0e-12 * constants.E * eps_y * 10);
        plastic_steps += D < 0.5 * constants.E ? 1 : 0;
        solid.commit(report.strain);
        bar.commit(axial);
        strain = report.strain;
    }
    CHECK(plastic_steps > 10);
}

TEST_CASE("Ko-Bathe concrete compressed past its strength keeps its lateral faces free")
{
    constexpr double fc = 30.0;
    fall_n::mat::KoBathe3D law{fc};
    law.set_tangent_mode(fall_n::mat::Tangent::consistent);

    Strain<6> strain{};
    double strength = 0.0;
    double worst = 0.0;
    for (const double eps_xx : strain_path({-6.0e-3}, 2.0e-5)) {
        const auto report = fall_n::mat::uniaxial_stress(law, eps_xx, strain);
        const double scale = std::max(std::abs(report.stress), 1.0);
        worst = std::max(worst, lateral_stress(law, report.strain) / scale);
        CHECK(std::abs(report.strain[1] - report.strain[2]) <=
              1.0e-9 * std::abs(report.strain[1]) + 1.0e-15);
        strength = std::max(strength, -report.stress);
        law.commit(report.strain);
        strain = report.strain;
    }
    CHECK(worst <= 1.0e-11);
    CHECK(strength >= 0.92 * fc);
    CHECK(strength <= 1.08 * fc);
}

TEST_CASE("a point whose lateral stresses do not respond is a domain error")
{
    CHECK_THROWS_AS(static_cast<void>(fall_n::mat::uniaxial_stress(Stuck{}, 1.0e-3)),
                    fall_n::DomainError);
}
