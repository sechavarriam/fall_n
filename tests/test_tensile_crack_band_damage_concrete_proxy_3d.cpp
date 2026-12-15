// Tests for the 3D tensile crack-band damage concrete proxy: compression, cracking, unloading and closure.

#include "../src/materials/ConstitutiveRelation.hh"
#include "../src/materials/constitutive_models/non_lineal/TensileCrackBandDamageConcreteProxy3D.hh"

#include <Eigen/Dense>

#include "doctest.h"

#include <cmath>

namespace {

fall_n::mat::Strain<6> make_strain(double exx,
                      double eyy,
                      double ezz,
                      double gyz = 0.0,
                      double gxz = 0.0,
                      double gxy = 0.0)
{
    Eigen::Matrix<double, 6, 1> v;
    v << exx, eyy, ezz, gyz, gxz, gxy;
    fall_n::mat::Strain<6> strain;
    strain.set_components(v);
    return strain;
}

TensileCrackBandDamageConcreteProxy3D make_concrete()
{
    return TensileCrackBandDamageConcreteProxy3D{
        30000.0, 0.10, 0.20, 2.0, 0.06, 100.0};
}

} // namespace

static_assert(
    fall_n::mat::ConstitutiveRelation<TensileCrackBandDamageConcreteProxy3D>);
static_assert(
    fall_n::mat::InelasticConstitutiveRelation<TensileCrackBandDamageConcreteProxy3D>);
static_assert(
    fall_n::mat::ExternallyStateDrivenConstitutiveRelation<
        TensileCrackBandDamageConcreteProxy3D>);

TEST_CASE("pure compression keeps the compression modulus and creates no damage") {
    auto concrete = make_concrete();
    auto alpha = TensileCrackBandDamageConcreteProxy3DState{};

    const auto compression = make_strain(0.0, 0.0, -1.0e-3);
    const auto stress = concrete.compute_response(compression, alpha);
    concrete.commit(alpha, compression);

    CHECK((stress[2] < -29.0 && stress[2] > -31.0));
    CHECK(alpha.damage == 0.0);
    // No diagnostic cracks either.
    CHECK(alpha.num_cracks == 0);
}

TEST_CASE("tensile cracking, unloading and crack closure") {
    auto concrete = make_concrete();
    auto alpha = TensileCrackBandDamageConcreteProxy3DState{};

    // Subcritical tension stays undamaged and uses the tensile proxy modulus.
    const auto below_onset = make_strain(2.0e-4, 0.0, 0.0);
    const auto stress_below = concrete.compute_response(below_onset, alpha);
    concrete.commit(alpha, below_onset);

    CHECK(alpha.damage == 0.0);
    CHECK((stress_below[0] > 0.55 && stress_below[0] < 0.65));

    // Post-peak tension: strong scalar damage, one crack with positive opening,
    // and softened stress below the tensile strength scale.
    const auto cracked = make_strain(3.0e-3, 0.0, 0.0);
    const auto stress = concrete.compute_response(cracked, alpha);
    concrete.commit(alpha, cracked);

    CHECK(alpha.damage > 0.90);
    CHECK(alpha.num_cracks == 1);
    CHECK(alpha.crack_strain[0] > 0.0);
    CHECK(stress[0] < 1.0);

    // Unloading: damage is irreversible and the tensile stiffness stays degraded.
    const double committed_damage = alpha.damage;
    const auto unload = make_strain(2.0e-4, 0.0, 0.0);
    const auto unload_stress = concrete.compute_response(unload, alpha);
    concrete.commit(alpha, unload);

    CHECK(alpha.damage >= committed_damage);
    CHECK(unload_stress[0] < 0.1);

    // Compression closes the crack and recovers the normal compression stiffness.
    const auto closed = make_strain(-1.0e-3, 0.0, 0.0);
    const auto closed_stress = concrete.compute_response(closed, alpha);
    concrete.commit(alpha, closed);

    CHECK((closed_stress[0] < -29.0 && closed_stress[0] > -31.0));
    CHECK((alpha.num_cracks == 1 && alpha.crack_closed[0]));
}

TEST_CASE("longer crack band damages faster at fixed strain") {
    TensileCrackBandDamageConcreteProxy3D short_band{
        30000.0, 0.10, 0.20, 2.0, 0.06, 50.0};
    TensileCrackBandDamageConcreteProxy3D long_band{
        30000.0, 0.10, 0.20, 2.0, 0.06, 200.0};
    auto short_state = TensileCrackBandDamageConcreteProxy3DState{};
    auto long_state = TensileCrackBandDamageConcreteProxy3DState{};
    const auto strain = make_strain(1.5e-3, 0.0, 0.0);
    short_band.commit(short_state, strain);
    long_band.commit(long_state, strain);

    CHECK(long_state.damage > short_state.damage);
}
