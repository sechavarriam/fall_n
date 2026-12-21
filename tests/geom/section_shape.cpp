// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the section shapes of geom (geom::SectionShape): rectangle, circle and a section given
// by its properties.

#include <cmath>
#include <numbers>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/geom/SectionShape.hh>

// Passes when |a - b| <= tol, the rule the original assertions used.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

// ============================================================================
//  Section shape tests
// ============================================================================

TEST_CASE("rectangular section area")
{
    fall_n::geom::Rectangle rect(0.3, 0.5); // 30cm × 50cm
    CHECK_WITHIN(rect.area(), 0.15, 1e-12);
}

TEST_CASE("rectangular section second moments")
{
    fall_n::geom::Rectangle rect(0.3, 0.5);
    // I_y = bh³/12 = 0.3·0.5³/12 = 0.3·0.125/12 = 0.003125
    CHECK_WITHIN(rect.inertia_y(), 0.3 * 0.125 / 12.0, 1e-12);
    // I_z = hb³/12 = 0.5·0.3³/12 = 0.5·0.027/12 = 0.001125
    CHECK_WITHIN(rect.inertia_z(), 0.5 * 0.027 / 12.0, 1e-12);
}

TEST_CASE("rectangular section shear factors")
{
    fall_n::geom::Rectangle rect(0.3, 0.5);
    CHECK_WITHIN(rect.shear_factor_y(), 5.0 / 6.0, 1e-12);
    CHECK_WITHIN(rect.shear_factor_z(), 5.0 / 6.0, 1e-12);
}

TEST_CASE("circular section area")
{
    fall_n::geom::Circle circ(0.1); // r = 10cm
    CHECK_WITHIN(circ.area(), std::numbers::pi * 0.01, 1e-12);
}

TEST_CASE("circular section second moments are equal")
{
    fall_n::geom::Circle circ(0.15);
    // I_y == I_z for a circle
    CHECK_WITHIN(circ.inertia_y(), circ.inertia_z(), 1e-15);
    // I = π·r⁴/4
    double expected = std::numbers::pi * std::pow(0.15, 4) / 4.0;
    CHECK_WITHIN(circ.inertia_y(), expected, 1e-12);
}

TEST_CASE("circular section torsion constant")
{
    fall_n::geom::Circle circ(0.1);
    // J = π·r⁴/2 = 2·I
    CHECK_WITHIN(circ.torsion_constant(), 2.0 * circ.inertia_y(), 1e-15);
}

TEST_CASE("generic section stores its properties")
{
    fall_n::geom::GenericSection gen(0.05, 1e-4, 2e-4, 3e-4, 0.8, 0.7);
    CHECK_WITHIN(gen.area(), 0.05, 1e-15);
    CHECK_WITHIN(gen.inertia_y(), 1e-4, 1e-15);
    CHECK_WITHIN(gen.inertia_z(), 2e-4, 1e-15);
    CHECK_WITHIN(gen.torsion_constant(), 3e-4, 1e-15);
    CHECK_WITHIN(gen.shear_factor_y(), 0.8, 1e-15);
    CHECK_WITHIN(gen.shear_factor_z(), 0.7, 1e-15);
}

TEST_CASE("section shapes satisfy the concept")
{
    CHECK((fall_n::geom::SectionShape<fall_n::geom::Rectangle>));
    CHECK((fall_n::geom::SectionShape<fall_n::geom::Circle>));
    CHECK((fall_n::geom::SectionShape<fall_n::geom::GenericSection>));
}
