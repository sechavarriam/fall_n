// Unit tests for the 3D cyclic crack-band concrete model.

#include "../src/materials/ConstitutiveRelation.hh"
#include "../src/materials/constitutive_models/non_lineal/CyclicCrackBandConcrete3D.hh"

#include <Eigen/Dense>

#include "doctest.h"

#include <algorithm>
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

fall_n::mat::CyclicCrackBandConcrete3D::TangentT finite_difference_tangent(
    const fall_n::mat::CyclicCrackBandConcrete3D& concrete,
    const fall_n::mat::Strain<6>& strain,
    const CyclicCrackBandConcrete3DState& alpha,
    double step)
{
    fall_n::mat::CyclicCrackBandConcrete3D::TangentT tangent =
        fall_n::mat::CyclicCrackBandConcrete3D::TangentT::Zero();
    for (Eigen::Index j = 0; j < 6; ++j) {
        Eigen::Matrix<double, 6, 1> plus_values = strain.components();
        Eigen::Matrix<double, 6, 1> minus_values = strain.components();
        plus_values(j) += step;
        minus_values(j) -= step;

        fall_n::mat::Strain<6> plus;
        fall_n::mat::Strain<6> minus;
        plus.set_components(plus_values);
        minus.set_components(minus_values);

        const auto plus_stress = concrete.compute_response(plus, alpha);
        const auto minus_stress = concrete.compute_response(minus, alpha);
        tangent.col(j) =
            (plus_stress.components() - minus_stress.components()) /
            (2.0 * step);
    }
    return tangent;
}

fall_n::mat::CyclicCrackBandConcrete3D reference_concrete()
{
    return fall_n::mat::CyclicCrackBandConcrete3D{30.0, 30000.0, 0.20, 2.0, 0.06, 100.0};
}

} // namespace

static_assert(fall_n::mat::ConstitutiveRelation<fall_n::mat::CyclicCrackBandConcrete3D>);
static_assert(fall_n::mat::InelasticConstitutiveRelation<fall_n::mat::CyclicCrackBandConcrete3D>);
static_assert(
    fall_n::mat::ExternallyStateDrivenConstitutiveRelation<fall_n::mat::CyclicCrackBandConcrete3D>);

TEST_CASE("pure compression follows Kent-Park without crack damage") {
    auto concrete = reference_concrete();
    auto alpha = CyclicCrackBandConcrete3DState{};

    const auto peak_compression = make_strain(0.0, 0.0, -2.0e-3);
    const auto stress = concrete.compute_response(peak_compression, alpha);
    concrete.commit(alpha, peak_compression);

    // Kent-Park compression reaches fpc at eps0.
    CHECK(stress[2] < -29.5);
    CHECK(stress[2] > -30.5);
    CHECK(alpha.damage == 0.0);
    // No diagnostic cracks either.
    CHECK(alpha.num_cracks == 0);
}

TEST_CASE("tension cracks, unloads with degraded stiffness and closes in compression") {
    auto concrete = reference_concrete();
    auto alpha = CyclicCrackBandConcrete3DState{};
    const double eps_crack = concrete.tensile_cracking_strain();

    // Subcritical tension stays undamaged with the full Kent-Park-compatible Ec.
    const auto below_onset = make_strain(0.5 * eps_crack, 0.0, 0.0);
    const auto stress_below = concrete.compute_response(below_onset, alpha);
    concrete.commit(alpha, below_onset);

    CHECK(alpha.damage == 0.0);
    CHECK(stress_below[0] > 0.95);
    CHECK(stress_below[0] < 1.05);

    // Post-peak tension creates strong crack-band damage with one diagnostic crack.
    const auto cracked = make_strain(1.0e-3, 0.0, 0.0);
    const auto stress = concrete.compute_response(cracked, alpha);
    concrete.commit(alpha, cracked);

    CHECK(alpha.damage > 0.95);
    CHECK(alpha.num_cracks == 1);
    CHECK(alpha.crack_strain[0] > 0.0);
    // Regularized softening drops below the tensile strength.
    CHECK(stress[0] < 0.25);
    // Objective equivalent crack opening and active retained shear fraction.
    CHECK(concrete.equivalent_crack_opening_mm(alpha) > 0.09);
    CHECK(concrete.retained_shear_stiffness_ratio(alpha) >=
          concrete.residual_shear_stiffness_ratio());

    // Damage is irreversible and the unloading stiffness stays degraded.
    const double committed_damage = alpha.damage;
    const auto unload = make_strain(0.5 * eps_crack, 0.0, 0.0);
    const auto unload_stress = concrete.compute_response(unload, alpha);
    concrete.commit(alpha, unload);

    CHECK(alpha.damage >= committed_damage);
    CHECK(unload_stress[0] < 0.05);

    // A large crack stays mostly open near zero compression.
    const auto barely_closed = make_strain(-1.0e-4, 0.0, 0.0);
    const auto barely_closed_stress =
        concrete.compute_response(barely_closed, alpha);

    CHECK(std::abs(barely_closed_stress[0]) < 0.5);

    // The closed crack recovers the compression envelope and is marked closed.
    const auto closed = make_strain(-2.0e-3, 0.0, 0.0);
    const auto closed_stress = concrete.compute_response(closed, alpha);
    concrete.commit(alpha, closed);

    CHECK(closed_stress[0] < -29.5);
    CHECK(closed_stress[0] > -30.5);
    CHECK(alpha.num_cracks == 1);
    CHECK(alpha.crack_closed[0]);
}

TEST_CASE("larger crack-band length softens faster at fixed strain") {
    fall_n::mat::CyclicCrackBandConcrete3D short_band{
        30.0, 30000.0, 0.20, 2.0, 0.06, 50.0};
    fall_n::mat::CyclicCrackBandConcrete3D long_band{
        30.0, 30000.0, 0.20, 2.0, 0.06, 200.0};
    auto short_state = CyclicCrackBandConcrete3DState{};
    auto long_state = CyclicCrackBandConcrete3DState{};
    const auto strain = make_strain(5.0e-4, 0.0, 0.0);
    short_band.commit(short_state, strain);
    long_band.commit(long_state, strain);

    CHECK(long_state.damage > short_state.damage);
}

TEST_CASE("confined concrete follows the confined Kent-Park envelope") {
    const double confinement_factor = 1.21;
    const double confined_fpc = confinement_factor * 30.0;
    const double confined_eps0 = -0.002 * confinement_factor;
    const double eps50u =
        (3.0 + 0.29 * 30.0) / (145.0 * 30.0 - 1000.0);
    const double eps50h = 0.75 * 0.015 * std::sqrt(0.19 / 0.08);
    const double z_slope =
        0.5 / std::max(eps50u + eps50h + confined_eps0, 1.0e-6);
    fall_n::mat::CyclicCrackBandConcrete3D confined{
        confined_fpc,
        30000.0,
        0.20,
        2.0,
        0.06,
        100.0,
        1.0e-6,
        0.20,
        0.05,
        confined_eps0,
        0.20,
        z_slope};
    auto confined_state = CyclicCrackBandConcrete3DState{};
    const auto peak_strain = make_strain(0.0, 0.0, confined_eps0);
    const auto peak_stress =
        confined.compute_response(peak_strain, confined_state);

    // Stores the Kent-Park peak strain, reaches K*fpc at eps0(K) and stores the descent slope.
    CHECK(std::abs(confined.peak_compressive_strain() - confined_eps0) <
          1.0e-14);
    CHECK(peak_stress[2] < -36.0);
    CHECK(peak_stress[2] > -36.6);
    CHECK(std::abs(confined.kent_park_z_slope() - z_slope) <
          1.0e-12);
}

TEST_CASE("open-crack shear retention decays with crack opening") {
    fall_n::mat::CyclicCrackBandConcrete3D degrading_shear{
        30.0,
        30000.0,
        0.20,
        0.6,
        0.06,
        800.0,
        1.0e-6,
        0.01,
        0.05,
        -0.002,
        0.20,
        0.0,
        0.001,
        0.015};
    const auto small_opening = make_strain(4.0e-3, 0.0, 0.0);
    const auto large_opening = make_strain(4.0e-2, 0.0, 0.0);
    const auto small_tangent =
        degrading_shear.tangent(small_opening, {});
    const auto large_tangent =
        degrading_shear.tangent(large_opening, {});

    // The large-opening shear floor lies below the residual ratio.
    CHECK(degrading_shear.large_opening_residual_shear_stiffness_ratio() <
          degrading_shear.residual_shear_stiffness_ratio());
    CHECK(large_tangent(3, 3) < small_tangent(3, 3));
}

TEST_CASE("adaptive central-difference tangent in a cracked state") {
    fall_n::mat::CyclicCrackBandConcrete3D tangent_checked{
        30.0,
        30000.0,
        0.20,
        2.0,
        0.06,
        100.0,
        0.02,
        0.05,
        0.05};
    auto state = CyclicCrackBandConcrete3DState{};
    tangent_checked.commit(
        state,
        make_strain(7.0e-4, 1.0e-4, -2.0e-4, 1.0e-4, 0.0, 0.0));
    const auto trial =
        make_strain(6.0e-4, 1.5e-4, -2.5e-4, 1.3e-4, 0.5e-4, 0.2e-4);

    tangent_checked.set_material_tangent_mode(
        fall_n::mat::CyclicCrackBandConcrete3DTangentMode::
            AdaptiveCentralDifference);
    const auto consistent = tangent_checked.tangent(trial, state);
    const auto reference =
        finite_difference_tangent(tangent_checked, trial, state, 5.0e-8);
    const double relative_error =
        (consistent - reference).norm() /
        std::max(reference.norm(), 1.0);

    // Matches an independent finite difference and stays finite.
    CHECK(relative_error < 5.0e-3);
    CHECK(consistent.allFinite());

    // Captures active tensile softening.
    auto loading_state = CyclicCrackBandConcrete3DState{};
    const auto active_softening =
        make_strain(3.5e-4, 0.0, 0.0, 0.0, 0.0, 0.0);
    const auto softening_tangent =
        tangent_checked.tangent(active_softening, loading_state);

    CHECK(softening_tangent(0, 0) < 0.0);

    // The variant with a secant fallback stays finite as well.
    tangent_checked.set_material_tangent_mode(
        fall_n::mat::CyclicCrackBandConcrete3DTangentMode::
            AdaptiveCentralDifferenceWithSecantFallback);
    const auto fallback_tangent =
        tangent_checked.tangent(trial, state);
    CHECK(fallback_tangent.allFinite());
}

TEST_CASE("compression gate with a rotating crack keeps committed stresses") {
    // Committing a state must not change its stress, even when the principal
    // direction has rotated since the previous step.
    using fall_n::mat::CrackShearTransferLawKind;
    const auto make_concrete = [](fall_n::mat::CrackShearTransferLawKind kind) {
        return fall_n::mat::CyclicCrackBandConcrete3D{
            30.0, 30000.0, 0.20, 2.0, 0.06, 100.0,
            1.0e-6, 0.05, 0.05, -0.002, 0.20, 0.0, -1.0, 1.0,
            kind, 1.0};
    };
    const auto gated =
        make_concrete(fall_n::mat::CrackShearTransferLawKind::compression_gated_opening);
    const auto ungated =
        make_concrete(fall_n::mat::CrackShearTransferLawKind::opening_exponential);
    const double shear_modulus = 30000.0 / (2.0 * 1.20);

    // First cracking stores the principal tension direction.
    auto cracked_x = CyclicCrackBandConcrete3DState{};
    gated.commit(cracked_x, make_strain(1.0e-3, 0.0, 0.0));
    CHECK(std::abs(cracked_x.crack_normals[0].dot(
              Eigen::Vector3d::UnitX())) > 0.999);

    // The committed crack (normal x) is compressed while a principal
    // tension appears near y.
    const auto rotated =
        make_strain(-3.0e-4, 2.0e-4, 0.0, 0.0, 0.0, 1.0e-4);
    const auto before = gated.compute_response(rotated, cracked_x);
    const auto open_reference =
        ungated.compute_response(rotated, cracked_x);
    auto confirmed = cracked_x;
    gated.commit(confirmed, rotated);
    const auto after = gated.compute_response(rotated, confirmed);

    CHECK((before.components() - after.components()).norm() < 1.0e-12);
    // The committed stress equals the stress evaluated after the commit.
    CHECK((confirmed.sigma_committed - after.components()).norm() <
          1.0e-12);
    // The gate stays open while a principal tension exists.
    CHECK((before.components() - open_reference.components()).norm() <
          1.0e-12);
    // The committed crack normal follows the rotated principal tension.
    CHECK(std::abs(confirmed.crack_normals[0].dot(
              Eigen::Vector3d::UnitY())) > 0.9);

    // Without a principal tension the gate measures compression across the
    // last committed normal and restores shear transfer.
    const auto compressed =
        make_strain(-1.0e-3, -1.0e-5, -1.0e-5, 0.0, 0.0, 1.0e-6);
    const auto closed_tangent = gated.tangent(compressed, cracked_x);
    const auto open_tangent = ungated.tangent(compressed, cracked_x);
    CHECK(closed_tangent(5, 5) > 0.9 * shear_modulus);
    // Without the gate the compressed crack keeps the open shear floor.
    CHECK(open_tangent(5, 5) < 0.1 * shear_modulus);

    const auto closed_before =
        gated.compute_response(compressed, cracked_x);
    auto closed_state = cracked_x;
    gated.commit(closed_state, compressed);
    const auto closed_after =
        gated.compute_response(compressed, closed_state);
    CHECK((closed_before.components() - closed_after.components())
              .norm() < 1.0e-12);
    // Without principal tension the committed crack normal is kept.
    CHECK(std::abs(closed_state.crack_normals[0].dot(
              Eigen::Vector3d::UnitX())) > 0.999);
}
