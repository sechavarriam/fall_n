// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the equivalent-strain damage drivers and the compression and strut shields of the
// cyclic crack-band concrete: default parity, de Vree identities at nu = 0, the sticky
// compression shield, the strut shear shield and retention of the kappa ratchet.

#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>

#include <Eigen/Dense>

#include "doctest.h"
#include "law_point.hh"

#include <cmath>

namespace {

fall_n::mat::Strain<6> make_strain(
    double exx, double eyy, double ezz, double gyz = 0.0, double gxz = 0.0, double gxy = 0.0)
{
    Eigen::Matrix<double, 6, 1> v;
    v << exx, eyy, ezz, gyz, gxz, gxy;
    fall_n::mat::Strain<6> strain;
    strain.set_components(v);
    return strain;
}

// Reference concrete, with the given options and shear retention.
fall_n::mat::CyclicCrackBand3D make_a3(fall_n::mat::CrackBandOptions options = {},
                                       fall_n::mat::ShearRetention shear = {})
{
    return fall_n::mat::CyclicCrackBand3D{{.fc = 35.1,
                                           .E = 27845.1,
                                           .nu = 0.20,
                                           .ft = 3.51,
                                           .Gf = 0.06,
                                           .band_width = 100.0,
                                           .shear = shear},
                                          options};
}

bool rel_close(double a, double b, double tol)
{
    return std::abs(a - b) <= tol * std::max({std::abs(a), std::abs(b), 1.0e-30});
}

} // namespace

TEST_CASE("explicit Mazars driver is bit-identical to the default")
{
    const auto battery = {make_strain(0.0, 0.0, 1.0e-3), make_strain(2.0e-4, 2.0e-4, -1.0e-3),
                          make_strain(0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0),
                          make_strain(-2.0e-4, 3.0e-4, 5.0e-4, 2.0e-4, 0.0, 0.0)};

    auto a = make_a3();
    auto b = make_a3({.driver = fall_n::mat::EquivalentStrain::mazars});
    auto alpha_a = fall_n::mat::CyclicCrackBandVariables{};
    auto alpha_b = fall_n::mat::CyclicCrackBandVariables{};
    bool identical = true;
    for (const auto& strain : battery) {
        const auto sa = fall_n::test::stress(a, strain, alpha_a);
        const auto sb = fall_n::test::stress(b, strain, alpha_b);
        identical = identical && (sa.components() == sb.components());
        fall_n::test::commit(a, alpha_a, strain);
        fall_n::test::commit(b, alpha_b, strain);
        identical =
            identical && (alpha_a.kappa == alpha_b.kappa) && (alpha_a.damage == alpha_b.damage);
    }
    CHECK(identical);
}

TEST_CASE("de Vree driver gives kappa equal to the strain in uniaxial-strain tension")
{
    auto m = make_a3({.driver = fall_n::mat::EquivalentStrain::de_vree});
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha, make_strain(0.0, 0.0, 1.0e-3));
    CHECK(rel_close(alpha.kappa, 1.0e-3, 1.0e-10));
}

TEST_CASE("de Vree driver gives kappa equal to strain over k in uniaxial compression")
{
    auto m = make_a3({.driver = fall_n::mat::EquivalentStrain::de_vree});
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha, make_strain(0.0, 0.0, -1.0e-3));
    // k = 10.
    CHECK(rel_close(alpha.kappa, 1.0e-4, 1.0e-10));
    // Below onset: no damage and no crack.
    CHECK((alpha.damage == 0.0 && alpha.num_cracks == 0));
}

TEST_CASE("de Vree driver discounts a splitting state relative to Mazars")
{
    auto m = make_a3({.driver = fall_n::mat::EquivalentStrain::de_vree});
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha, make_strain(2.0e-4, 2.0e-4, -1.0e-3));
    // Closed form kappa ~= 1.957e-4.
    CHECK(rel_close(alpha.kappa, 1.9572e-4, 1.0e-3));
    auto mz = make_a3();
    auto alpha_mz = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(mz, alpha_mz, make_strain(2.0e-4, 2.0e-4, -1.0e-3));
    CHECK(alpha.kappa < 0.8 * alpha_mz.kappa);
}

TEST_CASE("compression shield scales the Mazars norm by its engagement")
{
    auto m = make_a3(
        {.driver = fall_n::mat::EquivalentStrain::mazars_shielded, .shield_strain = 1.0e-3});
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha, make_strain(2.0e-4, 2.0e-4, -1.0e-3));
    // Deep splitting: kappa exactly 0.
    CHECK((alpha.kappa == 0.0 && alpha.damage == 0.0));
    auto alpha2 = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha2, make_strain(2.0e-4, 2.0e-4, -0.5e-3));
    // Half engagement: kappa is half the Mazars norm.
    CHECK(rel_close(alpha2.kappa, 0.5 * 2.8284e-4 * 1.0, 2.0e-3));
    auto alpha3 = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha3, make_strain(0.0, 0.0, 1.0e-3));
    // Pure tension is untouched (gamma = 1).
    CHECK(rel_close(alpha3.kappa, 1.0e-3, 1.0e-12));
}

TEST_CASE("shielded state keeps the kappa ratchet reached in tension")
{
    auto m = make_a3(
        {.driver = fall_n::mat::EquivalentStrain::mazars_shielded, .shield_strain = 1.0e-3});
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha, make_strain(0.0, 0.0, 1.0e-3));
    const double kappa_tension = alpha.kappa;
    fall_n::test::commit(m, alpha, make_strain(2.0e-4, 2.0e-4, -1.2e-3));
    CHECK(alpha.kappa == kappa_tension);
}

TEST_CASE("compression shield stays closed after prior deep compression")
{
    // The minimum compression strain is remembered, so the same splitting
    // state does not generate kappa again.
    auto m = make_a3(
        {.driver = fall_n::mat::EquivalentStrain::mazars_shielded, .shield_strain = 1.0e-3});
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(m, alpha, make_strain(0.0, 0.0, -1.5e-3));
    fall_n::test::commit(m, alpha, make_strain(2.0e-4, 2.0e-4, -0.3e-3));
    CHECK(alpha.kappa == 0.0);
}

TEST_CASE("strut shield recovers the shear stiffness of a damaged strut")
{
    // High tensile damage first, then a strut state with shear.
    const double g_mpa = 27845.1 / (2.0 * (1.0 + 0.20));
    auto unshielded = make_a3();
    auto shielded = make_a3({}, {.shield_strain = 1.0e-3});
    auto alpha_a = fall_n::mat::CyclicCrackBandVariables{};
    auto alpha_b = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(unshielded, alpha_a, make_strain(0.0, 0.0, 2.0e-3));
    fall_n::test::commit(shielded, alpha_b, make_strain(0.0, 0.0, 2.0e-3));
    const auto strut = make_strain(2.0e-4, 1.0e-4, -1.2e-3, 0.0, 5.0e-4, 0.0);
    const auto Ca = fall_n::test::tangent(unshielded, strut, alpha_a);
    const auto Cb = fall_n::test::tangent(shielded, strut, alpha_b);
    // Without the shield the shear collapses to the floor.
    CHECK(Ca(4, 4) < 0.3 * g_mpa);
    // With the shield the shear recovers toward G.
    CHECK(Cb(4, 4) > 0.95 * g_mpa);
    const auto tension = make_strain(0.0, 0.0, 5.0e-4);
    const auto Ta = fall_n::test::tangent(unshielded, tension, alpha_a);
    const auto Tb = fall_n::test::tangent(shielded, tension, alpha_b);
    // Tension states are bit-identical with and without the shield.
    CHECK(Ta(4, 4) == Tb(4, 4));
}

TEST_CASE("de Vree and shielded drivers give finite consistent tangents")
{
    for (const int mode : {0, 1}) {
        auto m = make_a3({.driver = mode == 0 ? fall_n::mat::EquivalentStrain::de_vree
                                              : fall_n::mat::EquivalentStrain::mazars_shielded,
                          .tangent = fall_n::mat::CrackBandTangent::central_fallback});
        auto alpha = fall_n::mat::CyclicCrackBandVariables{};
        fall_n::test::commit(m, alpha, make_strain(1.0e-4, 5.0e-5, -8.0e-4, 1.0e-4, 0.0, 0.0));
        const auto C =
            fall_n::test::tangent(m, make_strain(2.0e-4, 1.0e-4, -1.0e-3, 2.0e-4, 0.0, 0.0), alpha);
        INFO((mode == 0 ? "de Vree driver" : "compression-shielded driver"));
        CHECK(C.allFinite());
    }
}
