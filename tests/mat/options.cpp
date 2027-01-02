// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks the default of every field of the parameter and option structures of the material laws,
// value by value, and that a law built from a structure keeps its values.

#include <algorithm>
#include <cmath>
#include <optional>

#include "check.hh"
#include "doctest.h"
#include "law_point.hh"

#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBatheParameters.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>

TEST_CASE("MenegottoPintoParameters defaults are the curvature and hardening defaults of the law")
{
    const fall_n::mat::MenegottoPintoParameters defaults{};
    // E, fy and b have no default; R0, cR1, cR2, a1 and a2 are the defaults of the law
    CHECK(defaults == fall_n::mat::MenegottoPintoParameters{.E = 0.0,
                                                            .fy = 0.0,
                                                            .b = 0.0,
                                                            .R0 = 20.0,
                                                            .cR1 = 18.5,
                                                            .cR2 = 0.15,
                                                            .a1 = 0.0,
                                                            .a2 = 1.0});

    const fall_n::mat::MenegottoPinto steel{{.E = 200000.0, .fy = 420.0, .b = 0.01}};
    CHECK(steel.young_modulus() == 200000.0);
    CHECK(steel.yield_stress() == 420.0);
    CHECK(steel.hardening_ratio() == 0.01);
    CHECK(steel.R0() == 20.0);
    CHECK(steel.cR1() == 18.5);
    CHECK(steel.cR2() == 0.15);
    // the law returns the structure it was built from
    CHECK(steel.parameters() ==
          fall_n::mat::MenegottoPintoParameters{.E = 200000.0, .fy = 420.0, .b = 0.01});
}

TEST_CASE("KentParkParameters defaults are the unconfined concrete and the tension cut-off")
{
    const fall_n::mat::KentParkParameters defaults{};
    // f'c has no default; f_t empty selects 0.10 f'c, ρ_s = 0 is unconfined concrete and the
    // tension branch is a cut-off at the cracking strain
    CHECK(defaults == fall_n::mat::KentParkParameters{.fc = 0.0,
                                                      .ft = std::nullopt,
                                                      .rho_s = 0.0,
                                                      .fy_hoop = 0.0,
                                                      .h_core = 0.0,
                                                      .s_hoop = 0.0,
                                                      .softening = 0.0,
                                                      .residual_tangent = 1.0e-6,
                                                      .transition = 0.0});

    const fall_n::mat::KentPark unconfined{{.fc = 30.0}};
    CHECK(unconfined.tensile_strength() == 0.10 * 30.0);
    CHECK(unconfined.confinement_factor() == 1.0);
    CHECK(unconfined.strain_at_peak() == -0.002);
    CHECK(unconfined.initial_modulus() == 2.0 * 30.0 / 0.002);
    CHECK(unconfined.tension_softening() == 0.0);
    CHECK(unconfined.tension_transition() == 0.0);
    // a cut-off: the softening line ends where it starts
    CHECK(unconfined.zero_stress_strain() == unconfined.cracking_strain());

    const fall_n::mat::KentPark confined{
        {.fc = 30.0, .ft = 3.0, .rho_s = 0.01, .fy_hoop = 300.0, .h_core = 250.0, .s_hoop = 100.0}};
    CHECK(confined.confinement_factor() == 1.0 + 0.01 * 300.0 / 30.0);
    CHECK(confined.strain_at_peak() == -0.002 * (1.0 + 0.01 * 300.0 / 30.0));
    CHECK(confined.tensile_strength() == 3.0);
}

TEST_CASE("section parameter defaults are zero properties and the 5/6 shear factor")
{
    CHECK(fall_n::mat::Section3DParameters{} == fall_n::mat::Section3DParameters{.E = 0.0,
                                                                                 .G = 0.0,
                                                                                 .A = 0.0,
                                                                                 .Iy = 0.0,
                                                                                 .Iz = 0.0,
                                                                                 .J = 0.0,
                                                                                 .ky = 5.0 / 6.0,
                                                                                 .kz = 5.0 / 6.0});
    CHECK(fall_n::mat::Section2DParameters{} ==
          fall_n::mat::Section2DParameters{.E = 0.0, .G = 0.0, .A = 0.0, .I = 0.0, .k = 5.0 / 6.0});
    CHECK(fall_n::mat::ShellParameters{} ==
          fall_n::mat::ShellParameters{.E = 0.0, .nu = 0.0, .t = 0.0, .k = 5.0 / 6.0});

    // each section keeps its constants and fills the diagonal of D from them
    const fall_n::mat::Section3DParameters beam{
        .E = 200.0, .G = 80.0, .A = 0.01, .Iy = 8.0e-6, .Iz = 9.0e-6, .J = 1.0e-5};
    const fall_n::mat::ElasticSection3D section3{beam};
    CHECK(section3.parameters() == beam);
    CHECK(section3.shear_correction_y() == 5.0 / 6.0);
    CHECK(section3.shear_stiffness_z() == 5.0 / 6.0 * 80.0 * 0.01);

    const fall_n::mat::Section2DParameters plane{.E = 10.0, .G = 5.0, .A = 2.0, .I = 0.5};
    const fall_n::mat::ElasticSection2D section2{plane};
    CHECK(section2.parameters() == plane);
    CHECK(section2.shear_stiffness() == 5.0 / 6.0 * 5.0 * 2.0);

    const fall_n::mat::ShellParameters slab{.E = 100.0, .nu = 0.25, .t = 0.2};
    const fall_n::mat::ElasticShellSection shell{slab};
    CHECK(shell.parameters() == slab);
    CHECK(shell.shear_factor() == 5.0 / 6.0);
}

TEST_CASE("CrackBandParameters and CyclicCrackBand3DOptions defaults are those of the laws")
{
    using fall_n::mat::RetentionKind;
    using Mode = fall_n::mat::CrackBandTangent;

    // the member defaults of the laws, field by field
    CHECK(
        fall_n::mat::CrackBandParameters{} ==
        fall_n::mat::CrackBandParameters{.fc = 30.0,
                                         .E = 30000.0,
                                         .nu = 0.20,
                                         .ft = 0.6,
                                         .Gf = 0.06,
                                         .band_width = 100.0,
                                         .tension_floor = 1.0e-6,
                                         .compression_transfer = 0.05,
                                         .peak_strain = -0.002,
                                         .residual_strength = 0.20,
                                         .z_slope = std::nullopt,
                                         .shear = {.kind = fall_n::mat::RetentionKind::exponential,
                                                   .residual_ratio = 0.20,
                                                   .large_opening_ratio = 0.20,
                                                   .opening_decay_strain = 1.0,
                                                   .closure_shear_gain = 1.0,
                                                   .max_closed_ratio = 1.0,
                                                   .closure_scale = 1.0,
                                                   .stirrup_floor_ratio = 0.0,
                                                   .shield_strain = 0.0,
                                                   .shield_ratio = 1.0}});
    CHECK(fall_n::mat::CrackBandOptions{} ==
          fall_n::mat::CrackBandOptions{.driver = fall_n::mat::EquivalentStrain::mazars,
                                        .de_vree_k = 10.0,
                                        .shield_strain = 1.0e-3,
                                        .shield_residual = 0.0,
                                        .tangent = Mode::secant,
                                        .h_rel = 1.0e-4,
                                        .fd_rtol = 0.50});

    // a law built from the defaults keeps them, with G = E/(2(1 + ν)) and Z from f'c
    const fall_n::mat::CyclicCrackBand3D cyclic{fall_n::mat::CrackBandParameters{}};
    const fall_n::mat::FixedCrackBand3D fixed{fall_n::mat::CrackBandParameters{}};
    const double eps_50u = (3.0 + 0.29 * 30.0) / (145.0 * 30.0 - 1000.0);
    CHECK(cyclic.z_slope() == 0.5 / (eps_50u - 0.002));
    CHECK(fixed.z_slope() == cyclic.z_slope());
    CHECK(cyclic.fpc_mpa() == 30.0);
    CHECK(cyclic.cracking_strain() == 0.6 / 30000.0);
    fall_n::mat::CyclicCrackBand3D::strain_type shear;
    shear.set_components(
        (Eigen::Matrix<double, 6, 1>{} << 0.0, 0.0, 0.0, 1.0e-6, 0.0, 0.0).finished());
    const auto cyclic_tangent = fall_n::test::tangent(cyclic, shear, {});
    CHECK(cyclic_tangent(3, 3) == 12500.0);
    CHECK(cyclic.options() == fall_n::mat::CrackBandOptions{});
    CHECK(cyclic.shear_retention().residual_ratio == 0.20);
    CHECK(cyclic.shear_retention().large_opening_ratio == 0.20);

    // a field out of its range is ignored and keeps the default
    const fall_n::mat::CyclicCrackBand3D ignored{fall_n::mat::CrackBandParameters{},
                                                 {.de_vree_k = 0.5, .h_rel = -1.0, .fd_rtol = 0.0}};
    CHECK(ignored.options() == fall_n::mat::CrackBandOptions{});
}

TEST_CASE("PlasticityParameters defaults are zero and reach the J2 law")
{
    CHECK(fall_n::mat::PlasticityParameters{} ==
          fall_n::mat::PlasticityParameters{.E = 0.0, .nu = 0.0, .sigma_y = 0.0, .H = 0.0});

    const fall_n::mat::J2Plasticity<fall_n::mat::Solid3D> law{
        {.E = 200.0, .nu = 0.3, .sigma_y = 0.25, .H = 10.0}};
    CHECK(law.initial_yield_stress() == 0.25);
    CHECK(law.hardening_modulus({}) == 10.0);
    // the zero defaults leave E undefined, which the law rejects
    CHECK_THROWS_KIND(
        (fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>{fall_n::mat::PlasticityParameters{}}),
        fall_n::ErrorKind::input);
}

TEST_CASE("DamageParameters defaults are those of the exponential damage evolution")
{
    CHECK(fall_n::mat::DamageParameters{} ==
          fall_n::mat::DamageParameters{.kappa0 = 1.0e-4, .kappa_f = 5.0e-3, .residual = 1.0e-8});

    constexpr fall_n::mat::ExponentialDamage defaults{};
    static_assert(defaults.threshold() == 1.0e-4);
    static_assert(defaults.softening_scale() == 5.0e-3);
    static_assert(defaults.residual_stiffness() == 1.0e-8);

    constexpr fall_n::mat::ExponentialDamage given{
        {.kappa0 = 0.02, .kappa_f = 0.05, .residual = 1.0e-6}};
    static_assert(given.threshold() == 0.02);
    static_assert(given.softening_scale() == 0.05);
    static_assert(given.residual_stiffness() == 1.0e-6);
}

TEST_CASE("KoBatheSpec defaults are the automatic tensile ratio and the default crack band")
{
    using fall_n::mat::KoBatheParameters;
    using fall_n::mat::KoBatheSpec;

    // f'c has no default; an empty ratio selects the automatic one
    CHECK(KoBatheSpec{} ==
          KoBatheSpec{.fc_MPa = 0.0, .ft_ratio = std::nullopt, .Gf_Nmm = 0.06, .lb_mm = 100.0});

    // the empty ratio gives the automatic ratio clamp(0.3·f'c^(−1/3), 0.05, 0.10), at both
    // bounds and between them, and G_f and l_b keep their defaults
    for (const double fc : {20.0, 30.0, 60.0, 250.0}) {
        const KoBatheParameters automatic{{.fc_MPa = fc}};
        CHECK(automatic.fc == fc);
        CHECK(automatic.tp == std::clamp(0.3 * std::pow(fc, -1.0 / 3.0), 0.05, 0.10));
        CHECK(automatic.Gf == 0.06);
        CHECK(automatic.lb == 100.0);
    }

    // a given ratio is clamped to [0.01, 0.10], and G_f and l_b are taken as given
    const KoBatheParameters given{
        {.fc_MPa = 30.0, .ft_ratio = 0.08, .Gf_Nmm = 0.11, .lb_mm = 180.0}};
    CHECK(given.tp == 0.08);
    CHECK(given.Gf == 0.11);
    CHECK(given.lb == 180.0);
    CHECK(KoBatheParameters{{.fc_MPa = 30.0, .ft_ratio = 0.005}}.tp == 0.01);
    CHECK(KoBatheParameters{{.fc_MPa = 30.0, .ft_ratio = 0.2}}.tp == 0.10);
}
