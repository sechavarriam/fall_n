// E1 (nota-diseno-estribos-vtk.md) — ley stirrup_informed: unit gate.
// Paridad de las variantes existentes con el campo nuevo en cero y con
// valores arbitrarios (el campo solo actua bajo stirrup_informed), piso
// elevado exactamente en la contribucion de celosia, y saturacion.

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

    const CrackShearTransferInput open_input{
        .opening_strain = 2.0e-3,
        .normal_strain = 2.0e-3,
        .damage = 0.95,
        .crack_onset_strain = 1.2e-4};
    const CrackShearTransferInput closed_input{
        .opening_strain = 0.0,
        .normal_strain = -1.0e-3,
        .damage = 0.95,
        .crack_onset_strain = 1.2e-4};

    // 1. Paridad: las tres variantes existentes ignoran stirrup_floor_ratio.
    for (const auto kind : {CrackShearTransferLawKind::constant_residual,
                            CrackShearTransferLawKind::opening_exponential,
                            CrackShearTransferLawKind::
                                compression_gated_opening}) {
        for (const auto* input : {&open_input, &closed_input}) {
            CrackShearTransferLawParameters base{.kind = kind};
            CrackShearTransferLawParameters con_estribo = base;
            con_estribo.stirrup_floor_ratio = 0.44;
            CHECK(retained_crack_shear_ratio(base, *input) ==
                   retained_crack_shear_ratio(con_estribo, *input));
        }
    }

    // 2. stirrup_informed con contribucion cero == opening_exponential.
    {
        CrackShearTransferLawParameters abierto{
            .kind = CrackShearTransferLawKind::opening_exponential};
        CrackShearTransferLawParameters estribo{
            .kind = CrackShearTransferLawKind::stirrup_informed,
            .stirrup_floor_ratio = 0.0};
        CHECK(retained_crack_shear_ratio(abierto, open_input) ==
               retained_crack_shear_ratio(estribo, open_input));
    }

    // 3. Piso elevado exactamente en rho_v*fy_v/tau_ref (sin clamps
    //    activos) e independiente de la apertura.
    {
        const double contribucion = 0.093;   // A-3: 0.001*325/3.51
        CrackShearTransferLawParameters abierto{
            .kind = CrackShearTransferLawKind::opening_exponential};
        CrackShearTransferLawParameters estribo{
            .kind = CrackShearTransferLawKind::stirrup_informed,
            .stirrup_floor_ratio = contribucion};
        for (const double opening : {1.0e-4, 2.0e-3, 5.0e-2}) {
            CrackShearTransferInput in = open_input;
            in.opening_strain = opening;
            const double sin_estribo = retained_crack_shear_ratio(
                abierto, in);
            const double con_estribo = retained_crack_shear_ratio(
                estribo, in);
            CHECK(std::abs(con_estribo - (sin_estribo + contribucion)) <
                   1.0e-14);
        }
    }

    // 4. Saturacion: contribucion enorme se recorta a 1 (y el clamp de
    //    parametros recorta ratios fuera de [0,1]).
    {
        CrackShearTransferLawParameters estribo{
            .kind = CrackShearTransferLawKind::stirrup_informed,
            .stirrup_floor_ratio = 7.5};
        const double r = retained_crack_shear_ratio(estribo, open_input);
        CHECK(r <= 1.0 + 1.0e-15);
        CHECK(r >= 1.0 - 1.0e-12);
    }

    // 5. Etiqueta para registros/manifiestos.
    static_assert(to_string(CrackShearTransferLawKind::stirrup_informed) ==
                  "stirrup_informed");

    std::println("test_crack_shear_transfer_stirrup: {}", g_failed ? "FAILED" : "OK");
    return g_failed;
}
