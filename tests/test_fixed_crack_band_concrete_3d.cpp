// Tests for FixedCrackBandConcrete3D: compression envelope, crack onset, fixed crack
// normals, shear degradation, crack closure and rotation back to global axes.

#include "../src/materials/ConstitutiveRelation.hh"
#include "../src/materials/constitutive_models/non_lineal/FixedCrackBandConcrete3D.hh"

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

fall_n::mat::FixedCrackBandConcrete3D make_concrete()
{
    return fall_n::mat::FixedCrackBandConcrete3D{30.0, 30000.0, 0.20, 2.0, 0.06, 100.0};
}

} // namespace

static_assert(fall_n::mat::ConstitutiveRelation<fall_n::mat::FixedCrackBandConcrete3D>);
static_assert(fall_n::mat::InelasticConstitutiveRelation<fall_n::mat::FixedCrackBandConcrete3D>);
static_assert(
    fall_n::mat::ExternallyStateDrivenConstitutiveRelation<fall_n::mat::FixedCrackBandConcrete3D>);

TEST_CASE("pure compression reaches the peak without cracking") {
    const auto concrete = make_concrete();
    auto alpha = FixedCrackBandConcrete3DState{};

    const auto peak_compression = make_strain(0.0, 0.0, -2.0e-3);
    const auto stress = concrete.compute_response(peak_compression, alpha);
    concrete.commit(alpha, peak_compression);

    // fpc is reached at eps0
    CHECK((stress[2] < -29.5 && stress[2] > -30.5));
    // no tensile damage and no fixed crack directions
    CHECK(alpha.d() == 0.0);
    CHECK(alpha.num_cracks == 0);
}

TEST_CASE("tension cracks, degrades shear, closes and stores a second normal") {
    // The steps share the committed state, so they run in sequence.
    const auto concrete = make_concrete();
    auto alpha = FixedCrackBandConcrete3DState{};
    const double eps_crack = concrete.tensile_cracking_strain();
    const double intact_shear_modulus = 30000.0 / (2.0 * (1.0 + 0.20));

    {
        const auto below_onset = make_strain(0.5 * eps_crack, 0.0, 0.0);
        const auto stress = concrete.compute_response(below_onset, alpha);
        concrete.commit(alpha, below_onset);

        // subcritical tension stays undamaged with the full initial stiffness
        CHECK(alpha.d() == 0.0);
        CHECK((stress[0] > 0.95 && stress[0] < 1.05));
    }

    {
        const auto cracked = make_strain(1.0e-3, 0.0, 0.0);
        const auto stress = concrete.compute_response(cracked, alpha);
        concrete.commit(alpha, cracked);

        // uniaxial tension stores one fixed crack normal along the tensile direction
        CHECK(alpha.num_cracks == 1);
        // post-peak tension creates strong crack-band damage
        CHECK(alpha.d() > 0.95);
        CHECK(std::abs(std::abs(alpha.crack_normals[0].x()) - 1.0) < 1.0e-12);
        // regularized tensile stress drops below the tensile strength
        CHECK((stress[0] > 0.0 && stress[0] < 0.25));

        // an open fixed crack degrades local shear transfer
        const auto sheared = make_strain(1.0e-3, 0.0, 0.0, 0.0, 0.0, 1.0e-4);
        const auto tangent = concrete.tangent(sheared, alpha);
        CHECK(tangent(5, 5) < 0.25 * intact_shear_modulus);

        // a closed fixed crack recovers the compression envelope
        const auto closed = make_strain(-2.0e-3, 0.0, 0.0);
        const auto closed_stress = concrete.compute_response(closed, alpha);
        concrete.commit(alpha, closed);
        CHECK((closed_stress[0] < -29.5 && closed_stress[0] > -30.5));
        CHECK(alpha.crack_closed[0]);
    }

    {
        // orthogonal tensile reversal may store a second crack normal
        const auto transverse_crack = make_strain(0.0, 1.0e-3, 0.0);
        concrete.commit(alpha, transverse_crack);
        CHECK(alpha.num_cracks >= 2);
    }
}

TEST_CASE("rotated tension follows the principal direction") {
    const auto concrete = make_concrete();
    auto rotated_state = FixedCrackBandConcrete3DState{};
    const double e = 1.0e-3;
    const auto rotated = make_strain(0.5 * e, 0.5 * e, 0.0, 0.0, 0.0, e);
    const auto stress = concrete.compute_response(rotated, rotated_state);
    concrete.commit(rotated_state, rotated);
    const Eigen::Vector3d n =
        Eigen::Vector3d{1.0, 1.0, 0.0}.normalized();

    CHECK(rotated_state.num_cracks == 1);
    // the fixed crack normal follows the principal tensile strain direction
    CHECK(std::abs(rotated_state.crack_normals[0].normalized().dot(n)) >
          0.95);
    // the response is transformed back to global shear
    CHECK(std::abs(stress[5]) > 1.0e-2);
}
