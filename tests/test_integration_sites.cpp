// Tests that integration points, material points and sections expose a consistent point view.

#include <cmath>

#include "doctest.h"

#include <fall_n/geom/Point.hh>
#include <fall_n/geom/IntegrationPoint.hh>
#include "src/model/MaterialPoint.hh"
#include "src/elements/section/MaterialSection.hh"
#include <fall_n/mat/Instance.hh>
#include "src/materials/update_strategy/IntegrationStrategy.hh"

namespace {

bool approx(double a, double b, double tol = 1.0e-12) {
    return std::abs(a - b) < tol;
}

} // namespace

TEST_CASE("integration point satisfies the point view") {
    static_assert(fall_n::geom::AffinePoint<fall_n::geom::IntegrationPoint<1>>);
    static_assert(fall_n::geom::AffinePoint<fall_n::geom::IntegrationPoint<2>>);
    static_assert(fall_n::geom::AffinePoint<fall_n::geom::IntegrationPoint<3>>);

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{1.0, 2.0, 3.0});
    gp.set_reference_weight(0.5);

    CHECK(gp.coord()[0] == 1.0);
    CHECK(gp.data() == gp.coord().data());
    CHECK(approx(gp.reference_weight(), 0.5));
}

TEST_CASE("material point forwards the coordinate view") {
    using Policy = fall_n::mat::ThreeDimensionalConstitutiveSpace;

    fall_n::ConstitutiveHandle<Policy> material{fall_n::mat::ContinuumIsotropicElasticMaterial{200.0e9, 0.3}, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::ContinuumConstitutiveSite<Policy> mp(material);

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.25, 0.5, 0.75});
    gp.set_reference_weight(2.0);
    mp.bind_integration_point(gp);

    static_assert(fall_n::geom::AffinePoint<fall_n::elem::MaterialPoint<Policy>>);
    CHECK(mp.integration_point() == &gp);
    CHECK(mp.data() == gp.data());
    CHECK(approx(mp.coord(1), 0.5));
    CHECK(approx(mp.weight(), 2.0));
    CHECK(approx(mp.constitutive_cref().tangent()(0, 0), material.tangent()(0, 0)));
}

TEST_CASE("material section forwards the integration point view") {
    fall_n::mat::TimoshenkoBeamMaterial3D mat_instance{200e9, 80e9, 0.01, 8.33e-6, 8.33e-6, 1.41e-5};
    fall_n::ConstitutiveHandle<fall_n::mat::TimoshenkoBeamConstitutiveSpace3D> material{mat_instance, fall_n::mat::ElasticUpdate{}};
    fall_n::elem::SectionConstitutiveSite<fall_n::mat::TimoshenkoBeamConstitutiveSpace3D> ms(std::move(material));

    fall_n::geom::IntegrationPoint<3> gp;
    gp.set_coord(std::array<double, 3>{0.75, 0.0, 0.0});
    gp.set_reference_weight(1.5);
    ms.bind_integration_point(gp);

    static_assert(fall_n::geom::AffinePoint<fall_n::elem::MaterialSection<fall_n::mat::Timoshenko3D>>);
    CHECK(ms.integration_point() == &gp);
    CHECK(ms.data() == gp.data());
    CHECK(approx(ms.coord(0), 0.75));
    CHECK(approx(ms.weight(), 1.5));
    CHECK(ms.constitutive_cref().section_snapshot().beam.has_value());
}
