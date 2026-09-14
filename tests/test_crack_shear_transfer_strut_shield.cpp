// Fase 4 CAMP-F5.1 — escudo de puntal en CrackShearTransferLaw: unit gate.
// Paridad exacta con el escudo desarmado (campo nuevo inerte), paridad en
// estados de traccion, forma cerrada del enganche smoothstep, saturacion y
// monotonia.

#include <cassert>

//  CHECK() se compila fuera con -DNDEBUG, que es la configuracion de todas
//  las campanas, asi que una prueba que solo usa CHECK() pasa vacia. CHECK
//  cuenta el fallo, lo imprime con su linea y sobrevive a Release. El
//  contador se devuelve desde main, que es lo que lee ctest.
static int g_failed = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++g_failed;                                                      \
            std::println("[FAIL] {}:{}  {}", __FILE__, __LINE__, #cond);     \
        }                                                                    \
    } while (0)
#include <cmath>
#include <print>

#include "src/fracture/CrackShearTransferLaw.hh"

int main() {
    using namespace fall_n::fracture;

    const CrackShearTransferInput base_input{
        .opening_strain = 2.0e-3,
        .normal_strain = 2.0e-3,
        .damage = 0.95,
        .crack_onset_strain = 1.2e-4};

    // 1. Campo inerte: con reference = 0, un strut_compression_strain
    //    cualquiera no cambia NINGUNA variante.
    for (const auto kind : {CrackShearTransferLawKind::constant_residual,
                            CrackShearTransferLawKind::opening_exponential,
                            CrackShearTransferLawKind::
                                compression_gated_opening,
                            CrackShearTransferLawKind::stirrup_informed}) {
        CrackShearTransferLawParameters p{.kind = kind};
        CrackShearTransferInput con_strut = base_input;
        con_strut.strut_compression_strain = -1.0e-3;
        CHECK(retained_crack_shear_ratio(p, base_input) ==
               retained_crack_shear_ratio(p, con_strut));
    }

    // 2. Paridad en traccion: escudo armado pero estado sin compresion.
    {
        CrackShearTransferLawParameters armado{
            .kind = CrackShearTransferLawKind::constant_residual,
            .strut_shield_reference_strain = 1.0e-3};
        CrackShearTransferInput tension = base_input;
        tension.strut_compression_strain = 2.0e-4;
        CrackShearTransferLawParameters desarmado{
            .kind = CrackShearTransferLawKind::constant_residual};
        CHECK(retained_crack_shear_ratio(armado, tension) ==
               retained_crack_shear_ratio(desarmado, base_input));
    }

    // 3. Enganche en forma cerrada (residual 0.20 -> base 0.20).
    {
        CrackShearTransferLawParameters armado{
            .kind = CrackShearTransferLawKind::constant_residual,
            .residual_ratio = 0.20,
            .strut_shield_reference_strain = 1.0e-3};
        CrackShearTransferInput pleno = base_input;
        pleno.strut_compression_strain = -1.0e-3;
        CHECK(std::abs(retained_crack_shear_ratio(armado, pleno) - 1.0) <
               1.0e-14);
        CrackShearTransferInput medio = base_input;
        medio.strut_compression_strain = -0.5e-3;
        // smoothstep01(0.5) = 0.5 -> 0.2 + 0.8*0.5 = 0.6
        CHECK(std::abs(retained_crack_shear_ratio(armado, medio) - 0.6) <
               1.0e-14);
    }

    // 4. Saturacion en max_ratio y nunca por debajo de la base.
    {
        CrackShearTransferLawParameters capado{
            .kind = CrackShearTransferLawKind::constant_residual,
            .residual_ratio = 0.20,
            .strut_shield_reference_strain = 1.0e-3,
            .strut_shield_max_ratio = 0.6};
        CrackShearTransferInput pleno = base_input;
        pleno.strut_compression_strain = -2.0e-3;
        CHECK(std::abs(retained_crack_shear_ratio(capado, pleno) - 0.6) <
               1.0e-14);
        CrackShearTransferInput poco_danado = pleno;
        poco_danado.damage = 0.10;   // base = 1 - d = 0.90 > max_ratio
        const double r = retained_crack_shear_ratio(capado, poco_danado);
        CHECK(r >= 0.90 - 1.0e-14);
    }

    // 5. Monotonia en la compresion de puntal.
    {
        CrackShearTransferLawParameters armado{
            .kind = CrackShearTransferLawKind::constant_residual,
            .residual_ratio = 0.20,
            .strut_shield_reference_strain = 1.0e-3};
        double prev = 0.0;
        for (const double s : {0.0, -2.0e-4, -4.0e-4, -6.0e-4, -8.0e-4,
                               -1.0e-3, -2.0e-3}) {
            CrackShearTransferInput in = base_input;
            in.strut_compression_strain = s;
            const double r = retained_crack_shear_ratio(armado, in);
            CHECK(r >= prev - 1.0e-14);
            prev = r;
        }
    }

    std::println("test_crack_shear_transfer_strut_shield: {}", g_failed ? "FAILED" : "OK");
    return g_failed;
}
