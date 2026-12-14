// Tests that integration points, material points and sections expose a consistent point view.

#include <cmath>

#include "doctest.h"

#include "src/geometry/Point.hh"
#include "src/geometry/IntegrationPoint.hh"
#include "src/model/MaterialPoint.hh"
#include "src/elements/section/MaterialSection.hh"
#include "src/elements/section/NodeSection.hh"
#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/update_strategy/IntegrationStrategy.hh"

namespace {

bool approx(double a, double b, double tol = 1.0e-12) {
    return std::abs(a - b) < tol;
}

} // namespace

TEST_CASE("integration point satisfies the point view") {
    static_assert(geometry::PointViewT<IntegrationPoint<1>>);
    static_assert(geometry::PointViewT<IntegrationPoint<2>>);
    static_assert(geometry::PointViewT<IntegrationPoint<3>>);

    IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{1.0, 2.0, 3.0});
    gp.set_weight(0.5);

    CHECK(gp.coord_ref()[0] == 1.0);
    CHECK(gp.data() == gp.coord_ref().data());
    CHECK(approx(gp.weight(), 0.5));
}

TEST_CASE("material point forwards the coordinate view") {
    using Policy = ThreeDimensionalConstitutiveSpace;

    ConstitutiveHandle<Policy> material{ContinuumIsotropicElasticMaterial{200.0e9, 0.3}, ElasticUpdate{}};
    ContinuumConstitutiveSite<Policy> mp(material);

    IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.25, 0.5, 0.75});
    gp.set_weight(2.0);
    mp.bind_integration_point(gp);

    static_assert(geometry::PointViewT<MaterialPoint<Policy>>);
    CHECK(mp.integration_point() == &gp);
    CHECK(mp.data() == gp.data());
    CHECK(approx(mp.coord(1), 0.5));
    CHECK(approx(mp.weight(), 2.0));
    CHECK(approx(mp.constitutive_cref().C()(0, 0), material.C()(0, 0)));
}

TEST_CASE("node section forwards geometry and dofs") {
    Node<3> node(5, 1.0, 2.0, 3.0);
    node.set_num_dof(6);
    node.set_dof_index(0, 10);

    section::NodeSection<3> ns(node);

    static_assert(geometry::PointViewT<section::NodeSection<3>>);
    CHECK(ns.data() == node.data());
    CHECK(ns.dof_data() == node.dof_data());
    CHECK(approx(ns.coord(2), 3.0));
}

TEST_CASE("material section forwards the integration point view") {
    TimoshenkoBeamMaterial3D mat_instance{200e9, 80e9, 0.01, 8.33e-6, 8.33e-6, 1.41e-5};
    ConstitutiveHandle<TimoshenkoBeamConstitutiveSpace3D> material{mat_instance, ElasticUpdate{}};
    SectionConstitutiveSite<TimoshenkoBeamConstitutiveSpace3D> ms(std::move(material));

    IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.75, 0.0, 0.0});
    gp.set_weight(1.5);
    ms.bind_integration_point(gp);

    static_assert(geometry::PointViewT<MaterialSection<TimoshenkoBeam3D>>);
    CHECK(ms.integration_point() == &gp);
    CHECK(ms.data() == gp.data());
    CHECK(approx(ms.coord(0), 0.75));
    CHECK(approx(ms.weight(), 1.5));
    CHECK(ms.constitutive_cref().section_snapshot().beam.has_value());
}
