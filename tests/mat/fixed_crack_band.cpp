// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for mat::FixedCrackBand3D: compression envelope, crack onset, fixed crack
// normals, shear degradation, crack closure and rotation back to global axes.

#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>

#include <Eigen/Dense>

#include "doctest.h"
#include "law_point.hh"

#include <cmath>

namespace {

fall_n::mat::Strain<6> make_strain(
    double exx, double eyy, double ezz, double gyz = 0.0, double gxz = 0.0, double gxy = 0.0)
{
    Eigen::Matrix<double, 6, 1> v;
    v << exx, eyy, ezz, gyz, gxz, gxy;
    fall_n::mat::Strain<6> strain;
    strain.set_components(v);
    return strain;
}

fall_n::mat::FixedCrackBand3D make_concrete()
{
    return fall_n::mat::FixedCrackBand3D{
        {.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 100.0}};
}

} // namespace

static_assert(fall_n::mat::LinearizableLaw<fall_n::mat::FixedCrackBand3D>);

TEST_CASE("pure compression reaches the peak without cracking")
{
    const auto concrete = make_concrete();
    auto alpha = fall_n::mat::FixedCrackBandVariables{};

    const auto peak_compression = make_strain(0.0, 0.0, -2.0e-3);
    const auto stress = fall_n::test::stress(concrete, peak_compression, alpha);
    fall_n::test::commit(concrete, alpha, peak_compression);

    // fpc is reached at eps0
    CHECK((stress[2] < -29.5 && stress[2] > -30.5));
    // no tensile damage and no fixed crack directions
    CHECK(alpha.d() == 0.0);
    CHECK(alpha.num_cracks == 0);
}

TEST_CASE("tension cracks, degrades shear, closes and stores a second normal")
{
    // The steps share the committed state, so they run in sequence.
    const auto concrete = make_concrete();
    auto alpha = fall_n::mat::FixedCrackBandVariables{};
    const double eps_crack = concrete.cracking_strain();
    const double G_intact = 30000.0 / (2.0 * (1.0 + 0.20));

    {
        const auto below_onset = make_strain(0.5 * eps_crack, 0.0, 0.0);
        const auto stress = fall_n::test::stress(concrete, below_onset, alpha);
        fall_n::test::commit(concrete, alpha, below_onset);

        // subcritical tension stays undamaged with the full initial stiffness
        CHECK(alpha.d() == 0.0);
        CHECK((stress[0] > 0.95 && stress[0] < 1.05));
    }

    {
        const auto cracked = make_strain(1.0e-3, 0.0, 0.0);
        const auto stress = fall_n::test::stress(concrete, cracked, alpha);
        fall_n::test::commit(concrete, alpha, cracked);

        // uniaxial tension stores one fixed crack normal along the tensile direction
        CHECK(alpha.num_cracks == 1);
        // post-peak tension creates strong crack-band damage
        CHECK(alpha.d() > 0.95);
        CHECK(std::abs(std::abs(alpha.crack_normals[0].x()) - 1.0) < 1.0e-12);
        // regularized tensile stress drops below the tensile strength
        CHECK((stress[0] > 0.0 && stress[0] < 0.25));

        // an open fixed crack degrades local shear transfer
        const auto sheared = make_strain(1.0e-3, 0.0, 0.0, 0.0, 0.0, 1.0e-4);
        const auto tangent = fall_n::test::tangent(concrete, sheared, alpha);
        CHECK(tangent(5, 5) < 0.25 * G_intact);

        // a closed fixed crack recovers the compression envelope
        const auto closed = make_strain(-2.0e-3, 0.0, 0.0);
        const auto closed_stress = fall_n::test::stress(concrete, closed, alpha);
        fall_n::test::commit(concrete, alpha, closed);
        CHECK((closed_stress[0] < -29.5 && closed_stress[0] > -30.5));
        CHECK(alpha.crack_closed[0]);
    }

    {
        // orthogonal tensile reversal may store a second crack normal
        const auto transverse_crack = make_strain(0.0, 1.0e-3, 0.0);
        fall_n::test::commit(concrete, alpha, transverse_crack);
        CHECK(alpha.num_cracks >= 2);
    }
}

TEST_CASE("rotated tension follows the principal direction")
{
    const auto concrete = make_concrete();
    auto rotated_state = fall_n::mat::FixedCrackBandVariables{};
    const double e = 1.0e-3;
    const auto rotated = make_strain(0.5 * e, 0.5 * e, 0.0, 0.0, 0.0, e);
    const auto stress = fall_n::test::stress(concrete, rotated, rotated_state);
    fall_n::test::commit(concrete, rotated_state, rotated);
    const Eigen::Vector3d n = Eigen::Vector3d{1.0, 1.0, 0.0}.normalized();

    CHECK(rotated_state.num_cracks == 1);
    // the fixed crack normal follows the principal tensile strain direction
    CHECK(std::abs(rotated_state.crack_normals[0].normalized().dot(n)) > 0.95);
    // the response is transformed back to global shear
    CHECK(std::abs(stress[5]) > 1.0e-2);
}

TEST_CASE("exported crack k carries the opening along its own normal")
{
    const auto concrete = make_concrete();
    const double eps_cr = concrete.cracking_strain();
    auto alpha = fall_n::mat::FixedCrackBandVariables{};

    fall_n::test::commit(concrete, alpha, make_strain(0.0, 0.0, 6.0 * eps_cr));
    fall_n::test::commit(concrete, alpha, make_strain(3.0 * eps_cr, 0.0, 4.0 * eps_cr));

    fall_n::mat::FieldSnapshot out;
    fields(alpha, out);
    REQUIRE(out.num_cracks == 2);
    CHECK(std::abs((*out.cracks[0].normal)[2]) == doctest::Approx(1.0));
    CHECK(*out.cracks[0].strain / eps_cr == doctest::Approx(3.0));
    CHECK(*out.cracks[0].max_strain / eps_cr == doctest::Approx(5.0));
    CHECK(std::abs((*out.cracks[1].normal)[0]) == doctest::Approx(1.0));
    CHECK(*out.cracks[1].strain / eps_cr == doctest::Approx(2.0));
    CHECK(*out.cracks[1].max_strain / eps_cr == doctest::Approx(2.0));
}

TEST_CASE("a second crack in an unstrained direction starts from the tensile strength")
{
    // Crack 1 opens across x. A biaxial strain with shear then stretches y without starting a
    // crack, because its principal direction is at 45 degrees from the first normal. The
    // second crack opens across z, which has had no strain before: it must soften from f_t
    // like a first crack, and y must keep the damage of its own history.
    const auto concrete = make_concrete();
    const double E = 30000.0, ft = 2.0;
    const double eps_cr = concrete.cracking_strain();
    const double y_peak = 20.0 * eps_cr;

    auto alpha = fall_n::mat::FixedCrackBandVariables{};
    fall_n::test::commit(concrete, alpha, make_strain(15.0 * eps_cr, 0.0, 0.0));
    fall_n::test::commit(concrete, alpha, make_strain(y_peak, y_peak, 0.0, 0.0, 0.0, 2.0 * y_peak));
    REQUIRE(alpha.num_cracks == 1);

    const double eps_z = 1.01 * eps_cr;
    auto virgin = fall_n::mat::FixedCrackBandVariables{};
    const double first = fall_n::test::stress(concrete, make_strain(0.0, 0.0, eps_z), virgin)[2];
    REQUIRE(first > 0.98 * ft);

    const double second = fall_n::test::stress(concrete, make_strain(0.0, 0.0, eps_z), alpha)[2];
    CHECK(second == doctest::Approx(first).epsilon(1.0e-10));

    // Reloading y after the second crack follows the damaged secant of y, with and without it.
    const double eps_y = 0.5 * eps_cr;
    const double y_before = fall_n::test::stress(concrete, make_strain(0.0, eps_y, 0.0), alpha)[1];
    REQUIRE(y_before < 0.2 * E * eps_y);
    fall_n::test::commit(concrete, alpha, make_strain(0.0, 0.0, eps_z));
    REQUIRE(alpha.num_cracks == 2);
    const double y_after = fall_n::test::stress(concrete, make_strain(0.0, eps_y, 0.0), alpha)[1];
    CHECK(y_after == doctest::Approx(y_before).epsilon(1.0e-10));
}

TEST_CASE("the history of the uncracked axes turns like a normal strain")
{
    // Crack across x, then y stretched to 20 ε_cr under shear. A second crack at 45 degrees
    // between y and z starts from half of that strain, as ε(θ) = ε_y cos²θ + ε_z sin²θ gives,
    // and so does the direction at right angles to it.
    const auto concrete = make_concrete();
    const double eps_cr = concrete.cracking_strain();
    const double y_peak = 20.0 * eps_cr;

    auto alpha = fall_n::mat::FixedCrackBandVariables{};
    fall_n::test::commit(concrete, alpha, make_strain(15.0 * eps_cr, 0.0, 0.0));
    fall_n::test::commit(concrete, alpha, make_strain(y_peak, y_peak, 0.0, 0.0, 0.0, 2.0 * y_peak));
    REQUIRE(alpha.num_cracks == 1);
    const double x_history = alpha.kappa[0];

    const double p = 1.01 * eps_cr;
    fall_n::test::commit(concrete, alpha, make_strain(0.0, 0.5 * p, 0.5 * p, p));
    REQUIRE(alpha.num_cracks == 2);
    const Eigen::Vector3d diagonal = Eigen::Vector3d{0.0, 1.0, 1.0}.normalized();
    REQUIRE(std::abs(alpha.crack_normals[1].dot(diagonal)) == doctest::Approx(1.0));

    CHECK(alpha.kappa[0] == x_history);
    CHECK(alpha.kappa[1] == doctest::Approx(0.5 * y_peak).epsilon(1.0e-12));
    CHECK(alpha.kappa[2] == doctest::Approx(0.5 * y_peak).epsilon(1.0e-12));
    CHECK(alpha.crack_strain_max[1] == doctest::Approx(0.5 * y_peak - eps_cr).epsilon(1.0e-12));
}
