// Unit tests for the strut shield of CrackShearTransferLaw.

#include <cmath>

#include "doctest.h"

#include "src/fracture/CrackShearTransferLaw.hh"

using namespace fall_n::mat;
using namespace fall_n::mat::detail;

namespace {

const CrackShearTransferInput base_input{
    .opening_strain = 2.0e-3,
    .normal_strain = 2.0e-3,
    .damage = 0.95,
    .crack_onset_strain = 1.2e-4};

} // namespace

TEST_CASE("unarmed shield leaves every law kind unchanged") {
    // With a zero reference strain, any strut compression strain is inert.
    for (const auto kind : {CrackShearTransferLawKind::constant_residual,
                            CrackShearTransferLawKind::opening_exponential,
                            CrackShearTransferLawKind::
                                compression_gated_opening,
                            CrackShearTransferLawKind::stirrup_informed}) {
        CrackShearTransferLawParameters p{.kind = kind};
        CrackShearTransferInput with_strut = base_input;
        with_strut.strut_compression_strain = -1.0e-3;
        CHECK(retained_crack_shear_ratio(p, base_input) ==
              retained_crack_shear_ratio(p, with_strut));
    }
}

TEST_CASE("armed shield matches the unarmed law in tension") {
    CrackShearTransferLawParameters armed{
        .kind = CrackShearTransferLawKind::constant_residual,
        .strut_shield_reference_strain = 1.0e-3};
    CrackShearTransferInput tension = base_input;
    tension.strut_compression_strain = 2.0e-4;
    CrackShearTransferLawParameters unarmed{
        .kind = CrackShearTransferLawKind::constant_residual};
    CHECK(retained_crack_shear_ratio(armed, tension) ==
          retained_crack_shear_ratio(unarmed, base_input));
}

TEST_CASE("shield engagement follows the closed-form smoothstep") {
    // Residual 0.20 gives a base ratio of 0.20.
    CrackShearTransferLawParameters armed{
        .kind = CrackShearTransferLawKind::constant_residual,
        .residual_ratio = 0.20,
        .strut_shield_reference_strain = 1.0e-3};
    CrackShearTransferInput full = base_input;
    full.strut_compression_strain = -1.0e-3;
    CHECK(std::abs(retained_crack_shear_ratio(armed, full) - 1.0) <
          1.0e-14);
    CrackShearTransferInput half = base_input;
    half.strut_compression_strain = -0.5e-3;
    // smoothstep01(0.5) = 0.5 -> 0.2 + 0.8*0.5 = 0.6
    CHECK(std::abs(retained_crack_shear_ratio(armed, half) - 0.6) <
          1.0e-14);
}

TEST_CASE("shield saturates at the maximum ratio and never drops below the base") {
    CrackShearTransferLawParameters capped{
        .kind = CrackShearTransferLawKind::constant_residual,
        .residual_ratio = 0.20,
        .strut_shield_reference_strain = 1.0e-3,
        .strut_shield_max_ratio = 0.6};
    CrackShearTransferInput full = base_input;
    full.strut_compression_strain = -2.0e-3;
    CHECK(std::abs(retained_crack_shear_ratio(capped, full) - 0.6) <
          1.0e-14);
    CrackShearTransferInput lightly_damaged = full;
    lightly_damaged.damage = 0.10;   // base = 1 - d = 0.90 > max_ratio
    const double r = retained_crack_shear_ratio(capped, lightly_damaged);
    CHECK(r >= 0.90 - 1.0e-14);
}

TEST_CASE("retained ratio grows monotonically with strut compression") {
    CrackShearTransferLawParameters armed{
        .kind = CrackShearTransferLawKind::constant_residual,
        .residual_ratio = 0.20,
        .strut_shield_reference_strain = 1.0e-3};
    double prev = 0.0;
    for (const double s : {0.0, -2.0e-4, -4.0e-4, -6.0e-4, -8.0e-4,
                           -1.0e-3, -2.0e-3}) {
        CrackShearTransferInput in = base_input;
        in.strut_compression_strain = s;
        const double r = retained_crack_shear_ratio(armed, in);
        CHECK(r >= prev - 1.0e-14);
        prev = r;
    }
}
