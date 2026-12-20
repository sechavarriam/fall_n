// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the section shapes of geom (geom::SectionShape) and elem::MaterialSection.

#include <cmath>
#include <numbers>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/geom/SectionShape.hh>
#include <fall_n/elem/MaterialSection.hh>
#include <fall_n/rc/SectionProperties.hh>

// For the MaterialSection tests we need a concrete material
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>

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

TEST_CASE("rectangular torsion constant follows St-Venant")
{
    // Exact St-Venant coefficients in J = beta a b^3, a >= b: 0.1406 for a
    // square and 0.2287 for a/b = 2 (Timoshenko and Goodier, sec. 109).
    CHECK_WITHIN(fall_n::rc::torsion_constant(1.0, 1.0), 0.1406, 5e-4);
    CHECK_WITHIN(fall_n::rc::torsion_constant(1.0, 2.0) / 2.0, 0.2287, 5e-4);

    // The free function and the section class use one formula.
    fall_n::geom::Rectangle rect(0.3, 0.5);
    CHECK(fall_n::rc::torsion_constant(0.3, 0.5) == rect.torsion_constant());
    CHECK(fall_n::rc::torsion_constant(0.5, 0.3) == rect.torsion_constant());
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

// ============================================================================
//  MaterialSection tests (require PETSc init for Material)
// ============================================================================

TEST_CASE("material section stiffness")
{
    // Build a Timoshenko beam section constitutive site through the alias
    // mat::TimoshenkoMaterial3D.
    fall_n::mat::TimoshenkoMaterial3D mat_instance{
        {.E = 200.0e9, .G = 80.0e9, .A = 0.01, .Iy = 8.33e-6, .Iz = 8.33e-6, .J = 1.41e-5}};

    fall_n::ConstitutiveHandle<fall_n::mat::Timoshenko3D> mat{mat_instance,
                                                              fall_n::mat::ElasticUpdate{}};

    fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D> ms(std::move(mat));

    // The section stiffness matrix should be 6×6
    auto C = ms.tangent();
    CHECK(C.rows() == 6);
    CHECK(C.cols() == 6);

    // Diagonal should be non-zero
    CHECK(C(0, 0) > 0); // EA
    CHECK(C(1, 1) > 0); // EI_y
}

TEST_CASE("material section binds an integration point")
{
    fall_n::mat::TimoshenkoMaterial3D mat_instance{
        {.E = 200e9, .G = 80e9, .A = 0.01, .Iy = 8.33e-6, .Iz = 8.33e-6, .J = 1.41e-5}};

    fall_n::ConstitutiveHandle<fall_n::mat::Timoshenko3D> mat{mat_instance,
                                                              fall_n::mat::ElasticUpdate{}};

    fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D> ms(std::move(mat));

    fall_n::geom::IntegrationPoint<3> gp;
    std::array<double, 3> coord{0.5, 0.0, 0.0};
    gp.set_coord(coord);

    ms.bind(gp);

    auto c = ms.coord();
    CHECK_WITHIN(c[0], 0.5, 1e-15);
    CHECK(ms.data() == gp.data());
    CHECK_WITHIN(ms.weight(), 0.0, 1e-15);
}
