// Fase 4 CAMP-F5.1 — drivers de deformacion equivalente y escudos de la
// banda ciclica: paridad bit-exacta del default, identidades de Vree a
// nu=0, escudo de compresion (pegajoso) y escudo de puntal en cortante,
// con retencion del ratchet de kappa.

#include "../src/materials/ConstitutiveRelation.hh"
#include "../src/materials/constitutive_models/non_lineal/CyclicCrackBandConcrete3D.hh"

#include <Eigen/Dense>

#include <cmath>
#include <iostream>

namespace {

int total_tests = 0;
int passed_tests = 0;

void check(bool condition, const char* message)
{
    ++total_tests;
    if (condition) {
        ++passed_tests;
        std::cout << "[PASS] " << message << "\n";
    } else {
        std::cout << "[FAIL] " << message << "\n";
    }
}

Strain<6> make_strain(double exx,
                      double eyy,
                      double ezz,
                      double gyz = 0.0,
                      double gxz = 0.0,
                      double gxy = 0.0)
{
    Eigen::Matrix<double, 6, 1> v;
    v << exx, eyy, ezz, gyz, gxz, gxy;
    Strain<6> strain;
    strain.set_components(v);
    return strain;
}

// Material A-3 congelado (fpc, E, nu, ft, Gf, lc).
CyclicCrackBandConcrete3D make_a3()
{
    return CyclicCrackBandConcrete3D{
        35.1, 27845.1, 0.20, 3.51, 0.06, 100.0};
}

bool rel_close(double a, double b, double tol)
{
    return std::abs(a - b) <=
           tol * std::max({std::abs(a), std::abs(b), 1.0e-30});
}

} // namespace

int main()
{
    const auto battery = {
        make_strain(0.0, 0.0, 1.0e-3),
        make_strain(2.0e-4, 2.0e-4, -1.0e-3),
        make_strain(0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0),
        make_strain(-2.0e-4, 3.0e-4, 5.0e-4, 2.0e-4, 0.0, 0.0)};

    // 1. Paridad bit-exacta del default (mazars explicito == implicito).
    {
        auto a = make_a3();
        auto b = make_a3();
        b.set_damage_driver(
            CyclicCrackBandDamageDriver::mazars_positive_principal);
        auto alpha_a = CyclicCrackBandConcrete3DState{};
        auto alpha_b = CyclicCrackBandConcrete3DState{};
        bool identical = true;
        for (const auto& strain : battery) {
            const auto sa = a.compute_response(strain, alpha_a);
            const auto sb = b.compute_response(strain, alpha_b);
            identical = identical &&
                        (sa.components() == sb.components());
            a.commit(alpha_a, strain);
            b.commit(alpha_b, strain);
            identical = identical && (alpha_a.kappa == alpha_b.kappa) &&
                        (alpha_a.damage == alpha_b.damage);
        }
        check(identical,
              "default parity: explicit mazars driver is bit-identical");
    }

    // 2. de Vree, traccion uniaxial-de-deformacion: kappa == eps (id. nu=0).
    {
        auto m = make_a3();
        m.set_damage_driver(
            CyclicCrackBandDamageDriver::de_vree_modified_von_mises);
        auto alpha = CyclicCrackBandConcrete3DState{};
        m.commit(alpha, make_strain(0.0, 0.0, 1.0e-3));
        check(rel_close(alpha.kappa, 1.0e-3, 1.0e-10),
              "devree: uniaxial-strain tension kappa == eps");
    }

    // 3. de Vree, compresion uniaxial: kappa == eps/k, sin dano ni fisura.
    {
        auto m = make_a3();
        m.set_damage_driver(
            CyclicCrackBandDamageDriver::de_vree_modified_von_mises);
        auto alpha = CyclicCrackBandConcrete3DState{};
        m.commit(alpha, make_strain(0.0, 0.0, -1.0e-3));
        check(rel_close(alpha.kappa, 1.0e-4, 1.0e-10),
              "devree: uniaxial compression kappa == eps/k (k=10)");
        check(alpha.damage == 0.0 && alpha.num_cracks == 0,
              "devree: compression below onset -> no damage, no crack");
    }

    // 4. de Vree, splitting: descuento frente a Mazars (forma cerrada).
    {
        auto m = make_a3();
        m.set_damage_driver(
            CyclicCrackBandDamageDriver::de_vree_modified_von_mises);
        auto alpha = CyclicCrackBandConcrete3DState{};
        m.commit(alpha, make_strain(2.0e-4, 2.0e-4, -1.0e-3));
        check(rel_close(alpha.kappa, 1.9572e-4, 1.0e-3),
              "devree: splitting state kappa ~= 1.957e-4 (closed form)");
        auto mz = make_a3();
        auto alpha_mz = CyclicCrackBandConcrete3DState{};
        mz.commit(alpha_mz, make_strain(2.0e-4, 2.0e-4, -1.0e-3));
        check(alpha.kappa < 0.8 * alpha_mz.kappa,
              "devree: splitting kappa < 0.8x mazars kappa");
    }

    // 5. Escudo de compresion (pegajoso): splitting profundo -> kappa 0;
    //    medio enganche -> mitad de la norma; traccion pura == mazars.
    {
        auto m = make_a3();
        m.set_damage_driver(
            CyclicCrackBandDamageDriver::mazars_compression_shielded);
        m.set_compression_shield(1.0e-3);
        auto alpha = CyclicCrackBandConcrete3DState{};
        m.commit(alpha, make_strain(2.0e-4, 2.0e-4, -1.0e-3));
        check(alpha.kappa == 0.0 && alpha.damage == 0.0,
              "shielded: deep splitting -> kappa exactly 0");
        auto alpha2 = CyclicCrackBandConcrete3DState{};
        m.commit(alpha2, make_strain(2.0e-4, 2.0e-4, -0.5e-3));
        check(rel_close(alpha2.kappa, 0.5 * 2.8284e-4 * 1.0, 2.0e-3),
              "shielded: half engagement -> kappa == 0.5 * mazars norm");
        auto alpha3 = CyclicCrackBandConcrete3DState{};
        m.commit(alpha3, make_strain(0.0, 0.0, 1.0e-3));
        check(rel_close(alpha3.kappa, 1.0e-3, 1.0e-12),
              "shielded: pure tension untouched (gamma = 1)");
    }

    // 6. Retencion del ratchet (fix del verificador): traccion primero,
    //    luego estado blindado — kappa NO retrocede.
    {
        auto m = make_a3();
        m.set_damage_driver(
            CyclicCrackBandDamageDriver::mazars_compression_shielded);
        m.set_compression_shield(1.0e-3);
        auto alpha = CyclicCrackBandConcrete3DState{};
        m.commit(alpha, make_strain(0.0, 0.0, 1.0e-3));
        const double kappa_tension = alpha.kappa;
        m.commit(alpha, make_strain(2.0e-4, 2.0e-4, -1.2e-3));
        check(alpha.kappa == kappa_tension,
              "shielded: kappa ratchet retained under shielded state");
    }

    // 7. Escudo pegajoso: compresion profunda primero, luego el mismo
    //    estado de splitting ya no genera kappa (memoria en
    //    compression_strain_min).
    {
        auto m = make_a3();
        m.set_damage_driver(
            CyclicCrackBandDamageDriver::mazars_compression_shielded);
        m.set_compression_shield(1.0e-3);
        auto alpha = CyclicCrackBandConcrete3DState{};
        m.commit(alpha, make_strain(0.0, 0.0, -1.5e-3));
        m.commit(alpha, make_strain(2.0e-4, 2.0e-4, -0.3e-3));
        check(alpha.kappa == 0.0,
              "shielded sticky: prior deep compression keeps shield closed");
    }

    // 8. Escudo de puntal end-to-end: dano alto por traccion, luego
    //    estado de puntal + cortante — C(4,4) se recupera hacia G.
    {
        const double g_mpa = 27845.1 / (2.0 * (1.0 + 0.20));
        auto sin_escudo = make_a3();
        auto con_escudo = make_a3();
        con_escudo.set_strut_shear_shield(1.0e-3);
        auto alpha_a = CyclicCrackBandConcrete3DState{};
        auto alpha_b = CyclicCrackBandConcrete3DState{};
        sin_escudo.commit(alpha_a, make_strain(0.0, 0.0, 2.0e-3));
        con_escudo.commit(alpha_b, make_strain(0.0, 0.0, 2.0e-3));
        const auto strut = make_strain(2.0e-4, 1.0e-4, -1.2e-3,
                                       0.0, 5.0e-4, 0.0);
        const auto Ca = sin_escudo.tangent(strut, alpha_a);
        const auto Cb = con_escudo.tangent(strut, alpha_b);
        check(Ca(4, 4) < 0.3 * g_mpa,
              "strut shield off: shear collapsed to floor");
        check(Cb(4, 4) > 0.95 * g_mpa,
              "strut shield on: shear recovered toward G");
        const auto tension = make_strain(0.0, 0.0, 5.0e-4);
        const auto Ta = sin_escudo.tangent(tension, alpha_a);
        const auto Tb = con_escudo.tangent(tension, alpha_b);
        check(Ta(4, 4) == Tb(4, 4),
              "strut shield: tension states bit-identical");
    }

    // 9. Cordura de tangente: drivers nuevos producen tangentes finitas.
    {
        for (const int mode : {0, 1}) {
            auto m = make_a3();
            m.set_damage_driver(
                mode == 0
                    ? CyclicCrackBandDamageDriver::de_vree_modified_von_mises
                    : CyclicCrackBandDamageDriver::
                          mazars_compression_shielded);
            m.set_consistent_tangent(true);
            auto alpha = CyclicCrackBandConcrete3DState{};
            m.commit(alpha, make_strain(1.0e-4, 5.0e-5, -8.0e-4, 1.0e-4,
                                        0.0, 0.0));
            const auto C = m.tangent(
                make_strain(2.0e-4, 1.0e-4, -1.0e-3, 2.0e-4, 0.0, 0.0),
                alpha);
            check(C.allFinite(), mode == 0
                                     ? "devree: consistent tangent finite"
                                     : "shielded: consistent tangent finite");
        }
    }

    std::cout << passed_tests << "/" << total_tests << " passed\n";
    return passed_tests == total_tests ? 0 : 1;
}
