// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for the 3D cyclic crack-band concrete model.

#include <fall_n/mat/ConjugatePair.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>

#include <Eigen/Dense>

#include "doctest.h"
#include "law_point.hh"

#include <algorithm>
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

fall_n::mat::CyclicCrackBand3D::tangent_type
numerical_tangent(const fall_n::mat::CyclicCrackBand3D& concrete,
                  const fall_n::mat::Strain<6>& strain,
                  const fall_n::mat::CyclicCrackBandVariables& alpha,
                  double step)
{
    fall_n::mat::CyclicCrackBand3D::tangent_type tangent =
        fall_n::mat::CyclicCrackBand3D::tangent_type::Zero();
    for (Eigen::Index j = 0; j < 6; ++j) {
        Eigen::Matrix<double, 6, 1> plus_values = strain.components();
        Eigen::Matrix<double, 6, 1> minus_values = strain.components();
        plus_values(j) += step;
        minus_values(j) -= step;

        fall_n::mat::Strain<6> plus;
        fall_n::mat::Strain<6> minus;
        plus.set_components(plus_values);
        minus.set_components(minus_values);

        const auto plus_stress = fall_n::test::stress(concrete, plus, alpha);
        const auto minus_stress = fall_n::test::stress(concrete, minus, alpha);
        tangent.col(j) = (plus_stress.components() - minus_stress.components()) / (2.0 * step);
    }
    return tangent;
}

fall_n::mat::CyclicCrackBand3D reference_concrete()
{
    return fall_n::mat::CyclicCrackBand3D{
        {.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 100.0}};
}

} // namespace

static_assert(fall_n::mat::LinearizableLaw<fall_n::mat::CyclicCrackBand3D>);

TEST_CASE("pure compression follows Kent-Park without crack damage")
{
    auto concrete = reference_concrete();
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};

    const auto peak_compression = make_strain(0.0, 0.0, -2.0e-3);
    const auto stress = fall_n::test::stress(concrete, peak_compression, alpha);
    fall_n::test::commit(concrete, alpha, peak_compression);

    // Kent-Park compression reaches fpc at eps0.
    CHECK(stress[2] < -29.5);
    CHECK(stress[2] > -30.5);
    CHECK(alpha.damage == 0.0);
    // No diagnostic cracks either.
    CHECK(alpha.num_cracks == 0);
}

TEST_CASE("tension cracks, unloads with degraded stiffness and closes in compression")
{
    auto concrete = reference_concrete();
    auto alpha = fall_n::mat::CyclicCrackBandVariables{};
    const double eps_crack = concrete.cracking_strain();

    // Subcritical tension stays undamaged with the full Kent-Park-compatible Ec.
    const auto below_onset = make_strain(0.5 * eps_crack, 0.0, 0.0);
    const auto stress_below = fall_n::test::stress(concrete, below_onset, alpha);
    fall_n::test::commit(concrete, alpha, below_onset);

    CHECK(alpha.damage == 0.0);
    CHECK(stress_below[0] > 0.95);
    CHECK(stress_below[0] < 1.05);

    // Post-peak tension creates strong crack-band damage with one diagnostic crack.
    const auto cracked = make_strain(1.0e-3, 0.0, 0.0);
    const auto stress = fall_n::test::stress(concrete, cracked, alpha);
    fall_n::test::commit(concrete, alpha, cracked);

    CHECK(alpha.damage > 0.95);
    CHECK(alpha.num_cracks == 1);
    CHECK(alpha.crack_strain[0] > 0.0);
    // Regularized softening drops below the tensile strength.
    CHECK(stress[0] < 0.25);
    // Objective equivalent crack opening and active retained shear fraction.
    CHECK(concrete.crack_opening(alpha) > 0.09);
    CHECK(concrete.shear_ratio(alpha) >= concrete.shear_retention().residual_ratio);

    // Damage is irreversible and the unloading stiffness stays degraded.
    const double committed_damage = alpha.damage;
    const auto unload = make_strain(0.5 * eps_crack, 0.0, 0.0);
    const auto unload_stress = fall_n::test::stress(concrete, unload, alpha);
    fall_n::test::commit(concrete, alpha, unload);

    CHECK(alpha.damage >= committed_damage);
    CHECK(unload_stress[0] < 0.05);

    // A large crack stays mostly open near zero compression.
    const auto barely_closed = make_strain(-1.0e-4, 0.0, 0.0);
    const auto open_stress = fall_n::test::stress(concrete, barely_closed, alpha);

    CHECK(std::abs(open_stress[0]) < 0.5);

    // The closed crack recovers the compression envelope and is marked closed.
    const auto closed = make_strain(-2.0e-3, 0.0, 0.0);
    const auto closed_stress = fall_n::test::stress(concrete, closed, alpha);
    fall_n::test::commit(concrete, alpha, closed);

    CHECK(closed_stress[0] < -29.5);
    CHECK(closed_stress[0] > -30.5);
    CHECK(alpha.num_cracks == 1);
    CHECK(alpha.crack_closed[0]);
}

TEST_CASE("larger crack-band length softens faster at fixed strain")
{
    fall_n::mat::CyclicCrackBand3D short_band{
        {.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 50.0}};
    fall_n::mat::CyclicCrackBand3D long_band{
        {.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 200.0}};
    auto short_state = fall_n::mat::CyclicCrackBandVariables{};
    auto long_state = fall_n::mat::CyclicCrackBandVariables{};
    const auto strain = make_strain(5.0e-4, 0.0, 0.0);
    fall_n::test::commit(short_band, short_state, strain);
    fall_n::test::commit(long_band, long_state, strain);

    CHECK(long_state.damage > short_state.damage);
}

TEST_CASE("confined concrete follows the confined Kent-Park envelope")
{
    const double confinement = 1.21;
    const double confined_fpc = confinement * 30.0;
    const double confined_eps0 = -0.002 * confinement;
    const double eps50u = (3.0 + 0.29 * 30.0) / (145.0 * 30.0 - 1000.0);
    const double eps50h = 0.75 * 0.015 * std::sqrt(0.19 / 0.08);
    const double z_slope = 0.5 / std::max(eps50u + eps50h + confined_eps0, 1.0e-6);
    fall_n::mat::CyclicCrackBand3D confined{
        {.fc = confined_fpc,
         .E = 30000.0,
         .nu = 0.20,
         .ft = 2.0,
         .Gf = 0.06,
         .band_width = 100.0,
         .tension_floor = 1.0e-6,
         .compression_transfer = 0.05,
         .peak_strain = confined_eps0,
         .residual_strength = 0.20,
         .z_slope = z_slope,
         .shear = {.residual_ratio = 0.20, .large_opening_ratio = 0.20}}};
    auto confined_state = fall_n::mat::CyclicCrackBandVariables{};
    const auto peak_strain = make_strain(0.0, 0.0, confined_eps0);
    const auto peak_stress = fall_n::test::stress(confined, peak_strain, confined_state);

    // Stores the Kent-Park peak strain, reaches K*fpc at eps0(K) and stores the descent slope.
    CHECK(std::abs(confined.peak_compressive_strain() - confined_eps0) < 1.0e-14);
    CHECK(peak_stress[2] < -36.0);
    CHECK(peak_stress[2] > -36.6);
    CHECK(std::abs(confined.z_slope() - z_slope) < 1.0e-12);
}

TEST_CASE("open-crack shear retention decays with crack opening")
{
    fall_n::mat::CyclicCrackBand3D degrading_shear{{.fc = 30.0,
                                                    .E = 30000.0,
                                                    .nu = 0.20,
                                                    .ft = 0.6,
                                                    .Gf = 0.06,
                                                    .band_width = 800.0,
                                                    .tension_floor = 1.0e-6,
                                                    .compression_transfer = 0.05,
                                                    .peak_strain = -0.002,
                                                    .residual_strength = 0.20,
                                                    .shear = {.residual_ratio = 0.01,
                                                              .large_opening_ratio = 0.001,
                                                              .opening_decay_strain = 0.015}}};
    const auto small_opening = make_strain(4.0e-3, 0.0, 0.0);
    const auto large_opening = make_strain(4.0e-2, 0.0, 0.0);
    const auto small_tangent = fall_n::test::tangent(degrading_shear, small_opening, {});
    const auto large_tangent = fall_n::test::tangent(degrading_shear, large_opening, {});

    // The large-opening shear floor lies below the residual ratio.
    CHECK(degrading_shear.shear_retention().large_opening_ratio <
          degrading_shear.shear_retention().residual_ratio);
    CHECK(large_tangent(3, 3) < small_tangent(3, 3));
}

TEST_CASE("adaptive central-difference tangent in a cracked state")
{
    const fall_n::mat::CrackBandParameters checked_concrete{
        .fc = 30.0,
        .E = 30000.0,
        .nu = 0.20,
        .ft = 2.0,
        .Gf = 0.06,
        .band_width = 100.0,
        .tension_floor = 0.02,
        .compression_transfer = 0.05,
        .shear = {.residual_ratio = 0.05, .large_opening_ratio = 0.05}};
    const fall_n::mat::CyclicCrackBand3D tangent_checked{
        checked_concrete, {.tangent = fall_n::mat::CrackBandTangent::central_fd}};
    auto state = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(tangent_checked, state,
                         make_strain(7.0e-4, 1.0e-4, -2.0e-4, 1.0e-4, 0.0, 0.0));
    const auto trial = make_strain(6.0e-4, 1.5e-4, -2.5e-4, 1.3e-4, 0.5e-4, 0.2e-4);

    const auto consistent = fall_n::test::tangent(tangent_checked, trial, state);
    const auto reference = numerical_tangent(tangent_checked, trial, state, 5.0e-8);
    const double relative_error = (consistent - reference).norm() / std::max(reference.norm(), 1.0);

    // Matches an independent finite difference and stays finite.
    CHECK(relative_error < 5.0e-3);
    CHECK(consistent.allFinite());

    // Captures active tensile softening.
    auto loading_state = fall_n::mat::CyclicCrackBandVariables{};
    const auto active_softening = make_strain(3.5e-4, 0.0, 0.0, 0.0, 0.0, 0.0);
    const auto soft_tangent =
        fall_n::test::tangent(tangent_checked, active_softening, loading_state);

    CHECK(soft_tangent(0, 0) < 0.0);

    // The variant with a secant fallback stays finite as well.
    const fall_n::mat::CyclicCrackBand3D with_fallback{
        checked_concrete, {.tangent = fall_n::mat::CrackBandTangent::central_fallback}};
    const auto fallback_tangent = fall_n::test::tangent(with_fallback, trial, state);
    CHECK(fallback_tangent.allFinite());
}

TEST_CASE("compression gate with a rotating crack keeps committed stresses")
{
    // Committing a state must not change its stress, even when the principal
    // direction has rotated since the previous step.
    using fall_n::mat::RetentionKind;
    const auto make_concrete = [](fall_n::mat::RetentionKind kind) {
        return fall_n::mat::CyclicCrackBand3D{{.fc = 30.0,
                                               .E = 30000.0,
                                               .nu = 0.20,
                                               .ft = 2.0,
                                               .Gf = 0.06,
                                               .band_width = 100.0,
                                               .tension_floor = 1.0e-6,
                                               .compression_transfer = 0.05,
                                               .peak_strain = -0.002,
                                               .residual_strength = 0.20,
                                               .shear = {.kind = kind,
                                                         .residual_ratio = 0.05,
                                                         .large_opening_ratio = 0.05,
                                                         .opening_decay_strain = 1.0,
                                                         .closure_shear_gain = 1.0}}};
    };
    const auto gated = make_concrete(fall_n::mat::RetentionKind::closure_gated);
    const auto ungated = make_concrete(fall_n::mat::RetentionKind::exponential);
    const double shear_modulus = 30000.0 / (2.0 * 1.20);

    // First cracking stores the principal tension direction.
    auto cracked_x = fall_n::mat::CyclicCrackBandVariables{};
    fall_n::test::commit(gated, cracked_x, make_strain(1.0e-3, 0.0, 0.0));
    CHECK(std::abs(cracked_x.crack_normals[0].dot(Eigen::Vector3d::UnitX())) > 0.999);

    // The committed crack (normal x) is compressed while a principal
    // tension appears near y.
    const auto rotated = make_strain(-3.0e-4, 2.0e-4, 0.0, 0.0, 0.0, 1.0e-4);
    const auto before = fall_n::test::stress(gated, rotated, cracked_x);
    const auto open_reference = fall_n::test::stress(ungated, rotated, cracked_x);
    auto confirmed = cracked_x;
    fall_n::test::commit(gated, confirmed, rotated);
    const auto after = fall_n::test::stress(gated, rotated, confirmed);

    CHECK((before.components() - after.components()).norm() < 1.0e-12);
    // The committed stress equals the stress evaluated after the commit.
    CHECK((confirmed.sigma_committed - after.components()).norm() < 1.0e-12);
    // The gate stays open while a principal tension exists.
    CHECK((before.components() - open_reference.components()).norm() < 1.0e-12);
    // The committed crack normal follows the rotated principal tension.
    CHECK(std::abs(confirmed.crack_normals[0].dot(Eigen::Vector3d::UnitY())) > 0.9);

    // Without a principal tension the gate measures compression across the
    // last committed normal and restores shear transfer.
    const auto compressed = make_strain(-1.0e-3, -1.0e-5, -1.0e-5, 0.0, 0.0, 1.0e-6);
    const auto closed_tangent = fall_n::test::tangent(gated, compressed, cracked_x);
    const auto open_tangent = fall_n::test::tangent(ungated, compressed, cracked_x);
    CHECK(closed_tangent(5, 5) > 0.9 * shear_modulus);
    // Without the gate the compressed crack keeps the open shear floor.
    CHECK(open_tangent(5, 5) < 0.1 * shear_modulus);

    const auto closed_before = fall_n::test::stress(gated, compressed, cracked_x);
    auto closed_state = cracked_x;
    fall_n::test::commit(gated, closed_state, compressed);
    const auto closed_after = fall_n::test::stress(gated, compressed, closed_state);
    CHECK((closed_before.components() - closed_after.components()).norm() < 1.0e-12);
    // Without principal tension the committed crack normal is kept.
    CHECK(std::abs(closed_state.crack_normals[0].dot(Eigen::Vector3d::UnitX())) > 0.999);
}
