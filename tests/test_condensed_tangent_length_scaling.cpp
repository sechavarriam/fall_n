// =============================================================================
//  Escala de longitud de la tangente homogeneizada (CAMP-F1.7, prueba T2)
// =============================================================================
//
//  La tangente seccional que el modelo local devuelve a la escala macro es
//  la derivada de las resultantes respecto de la deformacion generalizada
//  (curvatura, deformacion axial). Hay dos rutas para calcularla, la
//  condensacion linealizada y las diferencias finitas adaptativas, y deben
//  coincidir para cualquier longitud del tramo local.
//
//  Las pruebas anteriores comparaban las dos rutas con un tramo de longitud
//  unitaria. Aqui se repite la comparacion con tres longitudes, a curvatura
//  fija y en regimen elastico.
//
// =============================================================================

#include "header_files.hh"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include <Eigen/Dense>
#include <petsc.h>

using namespace fall_n;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg)
{
    if (cond) {
        ++g_pass;
        std::cout << "  [PASS] " << msg << "\n";
    } else {
        ++g_fail;
        std::cout << "  [FAIL] " << msg << "\n";
    }
}

[[nodiscard]] ElementKinematics make_ek(double length, double curvature)
{
    ElementKinematics ek;
    ek.element_id = 0;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {length, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};

    ek.kin_A.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ek.kin_A.R = Eigen::Matrix3d::Identity();
    ek.kin_A.u_local = Eigen::Vector3d::Zero();
    ek.kin_A.theta_local = Eigen::Vector3d::Zero();
    ek.kin_A.E = 200.0;
    ek.kin_A.G = 80.0;
    ek.kin_A.nu = 0.25;

    ek.kin_B = ek.kin_A;
    ek.kin_B.centroid = Eigen::Vector3d{length, 0.0, 0.0};
    ek.kin_B.u_local = Eigen::Vector3d::Zero();
    // Flexion pura: la rotacion relativa de la cara B da la misma curvatura
    // para cualquier longitud.
    ek.kin_B.theta_local = Eigen::Vector3d{0.0, 0.0, curvature * length};
    return ek;
}

struct TangentPair {
    bool ok{false};
    Eigen::Matrix<double, 6, 6> condensed =
        Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> finite_difference =
        Eigen::Matrix<double, 6, 6>::Zero();
    TangentLinearizationScheme condensed_scheme{
        TangentLinearizationScheme::Unknown};
};

[[nodiscard]] TangentPair tangents_for_length(double length)
{
    const double width = 0.20;
    const double height = 0.20;
    const double curvature = 1.0e-4;

    MultiscaleCoordinator coord;
    coord.add_critical_element(make_ek(length, curvature));
    coord.build_sub_models(SubModelSpec{width, height, 2, 2, 4});

    NonlinearSubModelEvolver ev(coord.sub_models()[0], 30.0, ".", 9999);
    ev.set_regularization_policy(RegularizationPolicyKind::None, 0.0);

    TangentPair out;
    const auto solve = ev.solve_step(0.0);
    if (!solve.converged) {
        return out;
    }

    ev.set_tangent_computation_mode(
        TangentComputationMode::PreferLinearizedCondensation);
    const auto condensed = ev.section_response(width, height, 1.0e-6);
    out.condensed = condensed.tangent;
    out.condensed_scheme = condensed.tangent_scheme;

    ev.set_tangent_computation_mode(
        TangentComputationMode::ForceAdaptiveFiniteDifference);
    const auto fd = ev.section_response(width, height, 1.0e-6);
    out.finite_difference = fd.tangent;
    out.ok = true;
    return out;
}

void test_length_scaling()
{
    std::cout << "\n== Tangente condensada frente a diferencias finitas, "
                 "por longitud de tramo ==\n";
    std::cout << std::setprecision(6);

    // Componentes: 0 axial, 1 flexion respecto de y, 2 flexion respecto de z.
    const std::array<const char*, 3> names{"axial", "flexion y", "flexion z"};
    const std::array<double, 3> lengths{1.0, 0.4, 0.125};
    for (const double length : lengths) {
        const auto pair = tangents_for_length(length);
        const std::string tag = "L = " + std::to_string(length) + " m";
        check(pair.ok, tag + ": el modelo local converge");
        if (!pair.ok) {
            continue;
        }
        check(pair.condensed_scheme
                  == TangentLinearizationScheme::LinearizedCondensation,
              tag + ": la ruta condensada es la que responde");
        for (int i = 0; i < 3; ++i) {
            const double fd = pair.finite_difference(i, i);
            const double condensed = pair.condensed(i, i);
            const double ratio = fd / condensed;
            std::cout << "  [T2] " << tag << " " << names[static_cast<std::size_t>(i)]
                      << ": diferencias finitas " << fd << ", condensada "
                      << condensed << ", cociente " << ratio << "\n";
            check(std::abs(ratio - 1.0) < 0.02,
                  tag + ", " + names[static_cast<std::size_t>(i)]
                      + ": las dos rutas dan la misma tangente");
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel", "");

    test_length_scaling();

    std::cout << "\n  Summary: " << g_pass << " passed, " << g_fail
              << " failed\n";

    PetscFinalize();
    return (g_fail == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
