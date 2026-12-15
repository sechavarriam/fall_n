// Tests the stirrup_informed crack shear transfer law against the other law variants.

#include <cmath>

#include "doctest.h"

#include "src/fracture/CrackShearTransferLaw.hh"

using namespace fall_n::mat;

namespace {

const CrackShearTransferInput open_input{
    .opening_strain = 2.0e-3,
    .normal_strain = 2.0e-3,
    .damage = 0.95,
    .cracking_strain = 1.2e-4};
const CrackShearTransferInput closed_input{
    .opening_strain = 0.0,
    .normal_strain = -1.0e-3,
    .damage = 0.95,
    .cracking_strain = 1.2e-4};

} // namespace

// The kind carries a stable label for logs and manifests.
static_assert(to_string(CrackShearTransferLawKind::stirrup_floor) ==
              "stirrup_informed");

TEST_CASE("other law variants ignore the stirrup floor ratio") {
    for (const auto kind : {CrackShearTransferLawKind::constant,
                            CrackShearTransferLawKind::exponential,
                            CrackShearTransferLawKind::
                                closure_gated}) {
        for (const auto* input : {&open_input, &closed_input}) {
            ShearRetention base{.kind = kind};
            ShearRetention with_stirrup = base;
            with_stirrup.stirrup_floor_ratio = 0.44;
            CHECK(retention(base, *input) ==
                  retention(with_stirrup, *input));
        }
    }
}

TEST_CASE("stirrup informed law with zero contribution equals the opening exponential law") {
    ShearRetention opening{
        .kind = CrackShearTransferLawKind::exponential};
    ShearRetention stirrup{
        .kind = CrackShearTransferLawKind::stirrup_floor,
        .stirrup_floor_ratio = 0.0};
    CHECK(retention(opening, open_input) ==
          retention(stirrup, open_input));
}

TEST_CASE("stirrup contribution raises the floor exactly and independently of the opening") {
    // rho_v * fy_v / tau_ref = 0.001 * 325 / 3.51, small enough that no clamp is active.
    const double contribution = 0.093;
    ShearRetention opening{
        .kind = CrackShearTransferLawKind::exponential};
    ShearRetention stirrup{
        .kind = CrackShearTransferLawKind::stirrup_floor,
        .stirrup_floor_ratio = contribution};
    for (const double opening_strain : {1.0e-4, 2.0e-3, 5.0e-2}) {
        CrackShearTransferInput in = open_input;
        in.opening_strain = opening_strain;
        const double without_stirrup = retention(opening, in);
        const double with_stirrup = retention(stirrup, in);
        CHECK(std::abs(with_stirrup - (without_stirrup + contribution)) <
              1.0e-14);
    }
}

TEST_CASE("a large stirrup contribution saturates at one") {
    // The parameter clamp also keeps ratios inside [0, 1].
    ShearRetention stirrup{
        .kind = CrackShearTransferLawKind::stirrup_floor,
        .stirrup_floor_ratio = 7.5};
    const double r = retention(stirrup, open_input);
    CHECK(r <= 1.0 + 1.0e-15);
    CHECK(r >= 1.0 - 1.0e-12);
}
