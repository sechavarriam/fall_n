// Tests the stirrup_informed crack shear transfer law against the other law variants.

#include <cmath>

#include "doctest.h"

#include "src/fracture/CrackShearTransferLaw.hh"

using namespace fall_n::fracture;

namespace {

const CrackShearTransferInput open_input{
    .opening_strain = 2.0e-3,
    .normal_strain = 2.0e-3,
    .damage = 0.95,
    .crack_onset_strain = 1.2e-4};
const CrackShearTransferInput closed_input{
    .opening_strain = 0.0,
    .normal_strain = -1.0e-3,
    .damage = 0.95,
    .crack_onset_strain = 1.2e-4};

} // namespace

// The kind carries a stable label for logs and manifests.
static_assert(to_string(CrackShearTransferLawKind::stirrup_informed) ==
              "stirrup_informed");

TEST_CASE("other law variants ignore the stirrup floor ratio") {
    for (const auto kind : {CrackShearTransferLawKind::constant_residual,
                            CrackShearTransferLawKind::opening_exponential,
                            CrackShearTransferLawKind::
                                compression_gated_opening}) {
        for (const auto* input : {&open_input, &closed_input}) {
            CrackShearTransferLawParameters base{.kind = kind};
            CrackShearTransferLawParameters with_stirrup = base;
            with_stirrup.stirrup_floor_ratio = 0.44;
            CHECK(retained_crack_shear_ratio(base, *input) ==
                  retained_crack_shear_ratio(with_stirrup, *input));
        }
    }
}

TEST_CASE("stirrup informed law with zero contribution equals the opening exponential law") {
    CrackShearTransferLawParameters opening{
        .kind = CrackShearTransferLawKind::opening_exponential};
    CrackShearTransferLawParameters stirrup{
        .kind = CrackShearTransferLawKind::stirrup_informed,
        .stirrup_floor_ratio = 0.0};
    CHECK(retained_crack_shear_ratio(opening, open_input) ==
          retained_crack_shear_ratio(stirrup, open_input));
}

TEST_CASE("stirrup contribution raises the floor exactly and independently of the opening") {
    // rho_v * fy_v / tau_ref = 0.001 * 325 / 3.51, small enough that no clamp is active.
    const double contribution = 0.093;
    CrackShearTransferLawParameters opening{
        .kind = CrackShearTransferLawKind::opening_exponential};
    CrackShearTransferLawParameters stirrup{
        .kind = CrackShearTransferLawKind::stirrup_informed,
        .stirrup_floor_ratio = contribution};
    for (const double opening_strain : {1.0e-4, 2.0e-3, 5.0e-2}) {
        CrackShearTransferInput in = open_input;
        in.opening_strain = opening_strain;
        const double without_stirrup = retained_crack_shear_ratio(opening, in);
        const double with_stirrup = retained_crack_shear_ratio(stirrup, in);
        CHECK(std::abs(with_stirrup - (without_stirrup + contribution)) <
              1.0e-14);
    }
}

TEST_CASE("a large stirrup contribution saturates at one") {
    // The parameter clamp also keeps ratios inside [0, 1].
    CrackShearTransferLawParameters stirrup{
        .kind = CrackShearTransferLawKind::stirrup_informed,
        .stirrup_floor_ratio = 7.5};
    const double r = retained_crack_shear_ratio(stirrup, open_input);
    CHECK(r <= 1.0 + 1.0e-15);
    CHECK(r >= 1.0 - 1.0e-12);
}
