// Tests for section::SectionGeometry, section::NodeSection and MaterialSection.

#include <cmath>
#include <numbers>

#include <Eigen/Dense>

#include "doctest.h"

#include "src/elements/section/SectionGeometry.hh"
#include "src/elements/section/NodeSection.hh"
#include "src/elements/section/MaterialSection.hh"
#include "src/utils/SectionProperties.hh"

// For the MaterialSection tests we need a concrete material
#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/update_strategy/IntegrationStrategy.hh"

// Passes when |a - b| <= tol, the rule the original assertions used.
#define CHECK_WITHIN(a, b, tol)                                                   \
    do {                                                                          \
        const double within_a_ = (a);                                             \
        const double within_b_ = (b);                                             \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol)); \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                          \
    } while (false)

// ============================================================================
//  SectionGeometry tests
// ============================================================================

TEST_CASE("rectangular section area") {
    section::RectangularSection rect(0.3, 0.5); // 30cm × 50cm
    CHECK_WITHIN(rect.area(), 0.15, 1e-12);
}

TEST_CASE("rectangular section second moments") {
    section::RectangularSection rect(0.3, 0.5);
    // I_y = bh³/12 = 0.3·0.5³/12 = 0.3·0.125/12 = 0.003125
    CHECK_WITHIN(rect.moment_y(), 0.3 * 0.125 / 12.0, 1e-12);
    // I_z = hb³/12 = 0.5·0.3³/12 = 0.5·0.027/12 = 0.001125
    CHECK_WITHIN(rect.moment_z(), 0.5 * 0.027 / 12.0, 1e-12);
}

TEST_CASE("rectangular section shear factors") {
    section::RectangularSection rect(0.3, 0.5);
    CHECK_WITHIN(rect.shear_factor_y(), 5.0 / 6.0, 1e-12);
    CHECK_WITHIN(rect.shear_factor_z(), 5.0 / 6.0, 1e-12);
}

TEST_CASE("rectangular torsion constant follows St-Venant") {
    // Exact St-Venant coefficients in J = beta a b^3, a >= b: 0.1406 for a
    // square and 0.2287 for a/b = 2 (Timoshenko and Goodier, sec. 109).
    CHECK_WITHIN(fall_n::rectangular_torsion_constant(1.0, 1.0), 0.1406, 5e-4);
    CHECK_WITHIN(fall_n::rectangular_torsion_constant(1.0, 2.0) / 2.0, 0.2287, 5e-4);

    // The free function and the section class use one formula.
    section::RectangularSection rect(0.3, 0.5);
    CHECK(fall_n::rectangular_torsion_constant(0.3, 0.5) == rect.torsion_J());
    CHECK(fall_n::rectangular_torsion_constant(0.5, 0.3) == rect.torsion_J());
}

TEST_CASE("circular section area") {
    section::CircularSection circ(0.1); // r = 10cm
    CHECK_WITHIN(circ.area(), std::numbers::pi * 0.01, 1e-12);
}

TEST_CASE("circular section second moments are equal") {
    section::CircularSection circ(0.15);
    // I_y == I_z for a circle
    CHECK_WITHIN(circ.moment_y(), circ.moment_z(), 1e-15);
    // I = π·r⁴/4
    double expected = std::numbers::pi * std::pow(0.15, 4) / 4.0;
    CHECK_WITHIN(circ.moment_y(), expected, 1e-12);
}

TEST_CASE("circular section torsion constant") {
    section::CircularSection circ(0.1);
    // J = π·r⁴/2 = 2·I
    CHECK_WITHIN(circ.torsion_J(), 2.0 * circ.moment_y(), 1e-15);
}

TEST_CASE("generic section stores its properties") {
    section::GenericSection gen(0.05, 1e-4, 2e-4, 3e-4, 0.8, 0.7);
    CHECK_WITHIN(gen.area(), 0.05, 1e-15);
    CHECK_WITHIN(gen.moment_y(), 1e-4, 1e-15);
    CHECK_WITHIN(gen.moment_z(), 2e-4, 1e-15);
    CHECK_WITHIN(gen.torsion_J(), 3e-4, 1e-15);
    CHECK_WITHIN(gen.shear_factor_y(), 0.8, 1e-15);
    CHECK_WITHIN(gen.shear_factor_z(), 0.7, 1e-15);
}

TEST_CASE("section shapes satisfy the concept") {
    CHECK((section::SectionGeometryLike<section::RectangularSection>));
    CHECK((section::SectionGeometryLike<section::CircularSection>));
    CHECK((section::SectionGeometryLike<section::GenericSection>));
}

// ============================================================================
//  SectionFrame tests
// ============================================================================

TEST_CASE("identity section frame") {
    section::SectionFrame<3> frame;
    Eigen::Vector3d v{1.0, 2.0, 3.0};
    auto v_local = frame.to_local(v);
    CHECK_WITHIN((v_local - v).norm(), 0.0, 1e-15);
}

TEST_CASE("section frame rotation") {
    // 90° rotation about z: x→y, y→−x
    Eigen::Matrix3d R;
    R << 0, 1, 0,
        -1, 0, 0,
         0, 0, 1;

    section::SectionFrame<3> frame(R);

    Eigen::Vector3d v{1.0, 0.0, 0.0};
    auto v_local = frame.to_local(v);
    CHECK_WITHIN(v_local(0), 0.0, 1e-15);
    CHECK_WITHIN(v_local(1), -1.0, 1e-15);
    CHECK_WITHIN(v_local(2), 0.0, 1e-15);
}

TEST_CASE("section frame round trip") {
    // Arbitrary rotation
    Eigen::Matrix3d R;
    R << 0.6, 0.8, 0.0,
        -0.8, 0.6, 0.0,
         0.0, 0.0, 1.0;

    section::SectionFrame<3> frame(R);

    Eigen::Vector3d v{1.5, -2.3, 0.7};
    auto v_round = frame.to_global(frame.to_local(v));
    CHECK_WITHIN((v_round - v).norm(), 0.0, 1e-12);
}

// ============================================================================
//  NodeSection tests
// ============================================================================

TEST_CASE("node section binds its node") {
    Node<3> node(0, 1.0, 2.0, 3.0);
    node.set_num_dof(6);

    section::RectangularSection geom(0.3, 0.5);
    section::NodeSection<3, section::RectangularSection> ns(node, geom);

    CHECK(ns.node_id() == 0);
    CHECK(ns.num_dof() == 6);
    CHECK_WITHIN(ns.area(), 0.15, 1e-12);
}

TEST_CASE("node section with a frame") {
    Node<3> node(1, 0.0, 0.0, 0.0);
    node.set_num_dof(6);

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    section::SectionFrame<3> frame(R);
    section::GenericSection geom(0.1, 1e-3, 2e-3, 5e-4);

    section::NodeSection<3, section::GenericSection> ns(node, frame, geom);

    CHECK(&ns.node() == &node);
    CHECK_WITHIN(ns.moment_y(), 1e-3, 1e-15);
}

TEST_CASE("node section delegates its dofs") {
    Node<3> node(5, 1.0, 2.0, 3.0);
    node.set_num_dof(6);
    node.set_dof_index(0, 10);
    node.set_dof_index(1, 11);

    section::NodeSection<3> ns(node);

    auto dofs = ns.dof_index();
    CHECK(dofs.size() == 6);
    CHECK(dofs[0] == 10);
    CHECK(dofs[1] == 11);
    CHECK(ns.dof_data() == node.dof_data());
}

TEST_CASE("node section modifies through the node") {
    Node<3> node(0, 0.0, 0.0, 0.0);
    node.set_num_dof(3);

    section::NodeSection<3> ns(node);

    // Modify DOFs through node reference
    ns.node().set_dof_index(0, 42);
    CHECK(node.dof_index()[0] == 42);
}

TEST_CASE("two-dimensional node section") {
    Node<2> node(0, 1.0, 2.0);
    node.set_num_dof(3);

    section::RectangularSection geom(0.2, 0.4);
    section::NodeSection<2, section::RectangularSection> ns(node, geom);

    CHECK(ns.dim == 2);
    CHECK_WITHIN(ns.area(), 0.08, 1e-12);
    CHECK(ns.data() == node.data());
}

// ============================================================================
//  MaterialSection tests (require PETSc init for Material)
// ============================================================================

TEST_CASE("material section stiffness") {
    // Build a Timoshenko beam section constitutive site using the legacy alias.
    TimoshenkoBeamMaterial3D mat_instance{200.0e9, 80.0e9, 0.01, 8.33e-6, 8.33e-6, 1.41e-5};

    ConstitutiveHandle<TimoshenkoBeamConstitutiveSpace3D> mat{mat_instance, ElasticUpdate{}};

    SectionConstitutiveSite<TimoshenkoBeamConstitutiveSpace3D> ms(std::move(mat));

    // The section stiffness matrix should be 6×6
    auto C = ms.C();
    CHECK(C.rows() == 6);
    CHECK(C.cols() == 6);

    // Diagonal should be non-zero
    CHECK(C(0, 0) > 0);  // EA
    CHECK(C(1, 1) > 0);  // EI_y
}

TEST_CASE("material section binds an integration point") {
    TimoshenkoBeamMaterial3D mat_instance{200e9, 80e9, 0.01, 8.33e-6, 8.33e-6, 1.41e-5};

    ConstitutiveHandle<TimoshenkoBeamConstitutiveSpace3D> mat{mat_instance, ElasticUpdate{}};

    SectionConstitutiveSite<TimoshenkoBeamConstitutiveSpace3D> ms(std::move(mat));

    IntegrationPoint<3> gp;
    std::array<double, 3> coord{0.5, 0.0, 0.0};
    gp.set_coord(coord);

    ms.bind_integration_point(gp);

    auto c = ms.coord();
    CHECK_WITHIN(c[0], 0.5, 1e-15);
    CHECK(ms.data() == gp.data());
    CHECK_WITHIN(ms.weight(), 0.0, 1e-15);
}
