// Tests for the retained crack shear transfer laws: opening decay and compression gating.

#include "../src/fracture/CrackShearTransferLaw.hh"

#include "doctest.h"

#include <cmath>

namespace {

using fall_n::mat::CrackShearTransferInput;
using fall_n::mat::CrackShearTransferLawKind;
using fall_n::mat::CrackShearTransferLawParameters;
using fall_n::mat::retained_crack_shear_floor;
using fall_n::mat::retained_crack_shear_ratio;

const fall_n::mat::CrackShearTransferLawParameters exponential{
    .kind = fall_n::mat::CrackShearTransferLawKind::opening_exponential,
    .residual_ratio = 0.20,
    .large_opening_ratio = 0.05,
    .opening_decay_strain = 0.010,
    .closure_shear_gain = 1.0,
    .max_closed_ratio = 1.0,
    .closure_reference_strain_multiplier = 1.0};

const fall_n::mat::CrackShearTransferLawParameters compression_gated{
    .kind = fall_n::mat::CrackShearTransferLawKind::compression_gated_opening,
    .residual_ratio = 0.20,
    .large_opening_ratio = 0.05,
    .opening_decay_strain = 0.010,
    .closure_shear_gain = 1.0,
    .max_closed_ratio = 1.0,
    .closure_reference_strain_multiplier = 1.0};

const auto wide_open = fall_n::mat::CrackShearTransferInput{
    .opening_strain = 0.10,
    .normal_strain = 0.10,
    .damage = 1.0,
    .crack_onset_strain = 1.0e-4};

} // namespace

TEST_CASE("opening-exponential law starts at the residual ratio") {
    const auto closed_onset = fall_n::mat::CrackShearTransferInput{
        .opening_strain = 0.0,
        .normal_strain = 0.0,
        .damage = 0.0,
        .crack_onset_strain = 1.0e-4};
    CHECK(std::abs(fall_n::mat::retained_crack_shear_floor(exponential, closed_onset) -
                   0.20) < 1.0e-14);
}

TEST_CASE("opening-exponential law tends to the large-opening floor") {
    CHECK(fall_n::mat::retained_crack_shear_floor(exponential, wide_open) < 0.051);
}

TEST_CASE("compression-gated law restores shear transfer as the crack closes") {
    const auto open_response =
        fall_n::mat::retained_crack_shear_floor(compression_gated, wide_open);
    const auto closing_response =
        fall_n::mat::retained_crack_shear_floor(
            compression_gated,
            {.opening_strain = 0.10,
             .normal_strain = -0.10,
             .damage = 1.0,
             .crack_onset_strain = 1.0e-4});
    CHECK(closing_response > open_response);
    // A closing crack reaches the bounded closed-crack target.
    CHECK(std::abs(closing_response - 1.0) < 1.0e-12);
}

TEST_CASE("retained shear ratio never drops below the intact damage fraction") {
    const auto damaged_open = fall_n::mat::CrackShearTransferInput{
        .opening_strain = 0.10,
        .normal_strain = 0.10,
        .damage = 0.30,
        .crack_onset_strain = 1.0e-4};
    CHECK(std::abs(fall_n::mat::retained_crack_shear_ratio(exponential, damaged_open) -
                   0.70) < 1.0e-12);
}
