// Bresler-Scordelis three-point beam benchmark (CAMP-F5.1).
//
// Simply supported prismatic RC beam, monotonic center-point loading by
// displacement control at the top mid-span node line. Two operating modes:
//   * continuum-only (A-3): cyclic-crack-band host + embedded longitudinal
//     bars + embedded stirrup loops (penalty coupling), no XFEM planes.
//   * XFEM probe (OA-3): one (or more) prescribed shifted-Heaviside crack
//     planes crossed by the bottom bars with bounded-slip dowel bridges.
//
// The driver is a focused sibling of the column reference benchmark
// (main_reduced_rc_xfem_reference_benchmark.cpp) sharing the same model,
// material and continuation machinery. It writes beam_progress.csv,
// beam_hysteresis.csv and beam_manifest.json into --output-dir, and echoes
// its argv into the manifest.
#include "src/validation/ReducedRCColumnReferenceSpec.hh"
#include "src/post-processing/VTK/VTKModelExporter.hh"
#include "src/analysis/DynamicAnalysis.hh"
#include "src/analysis/MixedControlArcLengthContinuation.hh"
#include "src/analysis/NLAnalysis.hh"
#include "src/analysis/PenaltyCoupling.hh"
#include "src/analysis/RegularizedNewtonContinuation.hh"
#include "src/analysis/TaoEnergyContinuation.hh"
#include "src/xfem/CohesiveCrackLaw.hh"
#include "src/xfem/ShiftedHeavisideCrackCrossingRebarElement.hh"
#include "src/xfem/ShiftedHeavisideRebarCoupling.hh"
#include "src/xfem/ShiftedHeavisideSolidElement.hh"
#include "src/xfem/XFEMDofManager.hh"
#include "src/xfem/XFEMEnrichment.hh"
#include "src/elements/ElementPolicy.hh"
#include "src/elements/TimoshenkoBeamN.hh"
#include "src/elements/TrussElement.hh"
#include "src/model/Model.hh"
#include "src/model/ReinforcedDomainBuilder.hh"
#include "src/materials/LinealElasticMaterial.hh"
#include "src/materials/Material.hh"
#include "src/materials/MaterialPolicy.hh"
#include "src/materials/constitutive_models/non_lineal/KoBatheConcrete3D.hh"
#include "src/materials/constitutive_models/non_lineal/MenegottoPintoSteel.hh"
#include "src/validation/KoBathe3DEnvironmentOptions.hh"

#include <Eigen/Dense>
#include <petsc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using fall_n::validation_reboot::ReducedRCColumnReferenceSpec;
using fall_n::validation_reboot::default_reduced_rc_column_reference_spec_v;
using fall_n::RebarBar;
using fall_n::RebarSpec;
using fall_n::ReinforcedDomainResult;

// ─── Especimen ─────────────────────────────────────────────────────────────
// Capas de barras longitudinales: (x_m, y_m, area_m2) por barra; y medido
// desde el CENTRO de la seccion (el mallador usa origen en el centro?
// PrismaticSpec construye [0,b]x[0,h]? -> comprobado: la columna posiciona
// barras con rc_column_longitudinal_bar_positions que da coordenadas
// centradas; RebarBar{ly,lz} se interpreta en el mismo marco que la seccion
// del mallador. Este driver usa el marco del mallador tal cual y coloca las
// barras con el mismo convenio que la columna (coordenadas centradas).
struct BeamBar {
    double x_m{0.0};
    double y_m{0.0};
    double area_m2{0.0};
};

struct BeamSpecimen {
    std::string name;
    double span_m{0.0};
    double b_m{0.0};
    double h_m{0.0};
    double fpc_mpa{0.0};
    double fy_long_mpa{0.0};
    double fu_long_mpa{0.0};
    double steel_E_mpa{200000.0};
    double steel_b{0.01};
    std::vector<BeamBar> bars;          // longitudinales (abajo y arriba)
    bool has_stirrups{false};
    double stirrup_spacing_m{0.0};
    double stirrup_area_m2{0.0};
    double stirrup_fy_mpa{0.0};
    double cover_m{0.0};
};

struct Options {
    std::filesystem::path output_dir{"data/output/beam_benchmark"};
    std::string specimen{"a3"};
    // overrides (NaN => usa el preset congelado)
    double span_m{std::numeric_limits<double>::quiet_NaN()};
    double fpc_mpa{std::numeric_limits<double>::quiet_NaN()};
    double fy_long_mpa{std::numeric_limits<double>::quiet_NaN()};
    // protocolo monotono
    double peak_deflection_mm{40.0};
    int steps{80};
    // malla
    int nx{2};
    int ny{4};
    int nz{16};
    std::string hex_order{"hex8"};
    double bias_power{0.7};
    std::string bias_location{"both-ends"};
    // material
    std::string concrete_material{"cyclic-crack-band"};
    double characteristic_length_mm{100.0};
    double residual_tension_fraction{0.02};
    double residual_shear_fraction{0.15};
    std::string shear_transfer_law{"constant-residual"};
    double cohesive_penalty_scale{1.0};
    double shear_cap_mpa{0.02};
    std::string crack_band_tangent{"secant"};
    // Fase 4: driver de deformacion equivalente del dano de banda y
    // escudos de compresion (defaults = comportamiento historico).
    std::string damage_driver{"mazars"};
    double devree_k{std::numeric_limits<double>::quiet_NaN()};
    double compression_shield_strain{
        std::numeric_limits<double>::quiet_NaN()};
    double strut_shear_shield_strain{0.0};
    double strut_shear_shield_max{1.0};
    // Fase 4b: bulto KoBathe (plastico-fracturante, triaxial completo).
    double fracture_energy_nmm{0.06};      // convencion de campana KoBathe: 0.14
    double kobathe_damage_rate_cap{-1.0};  // -1 = delay-damage apagado
    // K1a: tangente del bulto KoBathe (secant = FractureSecant de campana;
    // central-fallback = consistente adaptativa con caida a secante).
    std::string kobathe_tangent{"secant"};
    std::string cohesive_tangent{"central-fallback"};
    // planos XFEM
    std::vector<fall_n::xfem::XFEMCrackPlane> crack_planes;
    bool no_crack_planes{false};
    // puente de cruce
    double bridge_area_scale{1.0};
    std::string bridge_mode{"axial+dowel-y"};
    double bridge_gauge_length_mm{100.0};
    double bridge_yield_slip_mm{0.25};
    double bridge_yield_force_mn{std::numeric_limits<double>::quiet_NaN()};
    double bridge_force_cap_mn{std::numeric_limits<double>::quiet_NaN()};
    double bridge_hardening_ratio{0.0};
    // acoplamientos
    double rebar_coupling_alpha_over_ec{1.0e4};
    double stirrup_coupling_alpha_over_ec{1.0e4};
    bool stirrups{true};   // solo surte efecto si el especimen los tiene
    // truss = axial MenegottoPinto (historico); beam = Timoshenko ELASTICO
    // de 6 DOF/nodo que ademas aporta rigidez transversal (dowel de rama,
    // E2b de nota-diseno-estribos-vtk.md).
    std::string stirrup_model{"truss"};
    // E3: uniform (historico) | cover-core (nucleo confinado Kent-Park
    // dentro de la huella de estribos, recubrimiento sin confinar).
    std::string concrete_zoning{"uniform"};
    // E3: semiancho de la placa de carga en m; 0 = linea(s) historica(s).
    double plate_half_width_m{0.0};
    // solucionador
    std::string continuation{"fixed-increment"};
    double mixed_arc_target{0.5};
    double mixed_arc_reaction_scale_mn{0.2};
    double mixed_arc_damage_weight{0.1};
    // continuacion regularized-newton (Levenberg-Marquardt): defaults del
    // baseline de columna (KOBATHE_LMNEWTON). Solo se exponen estos campos
    // reales de LevenbergMarquardt / RegularizedNewtonConfig; el resto
    // (grow, drop, stag_max, accept_floor, predictor secante) queda fijo.
    double lm_mu0{1.0e-2};
    double lm_mu_max_frac{1.0e-1};
    int lm_max_newton{80};
    double lm_tol_abs{1.0e-8};
    double lm_tol_rel{1.0e-8};
    // continuacion quasistatic-dynamic (Ko & Bathe, C&S 321, 2026): rampa
    // lenta de la deflexion impuesta integrada con DynamicAnalysis (TS
    // alpha2). Unidades coherentes del driver: malla en m, E en MPa
    // (= MN/m²), fuerzas en MN, tiempo en s. De M·ü ~ f [MN] con ü en m/s²
    // sale [M] = MN·s²/m y [rho] = [M]/m³ = MN·s²/m⁴. Como 1 kg = 1 N·s²/m y
    // 1 MN = 1e6 N: hormigon armado 2400 kg/m³ = 2400 N·s²/m⁴ =
    // 2.4e-3 MN·s²/m⁴; acero 7850 kg/m³ = 7.85e-3 MN·s²/m⁴.
    double dyn_ramp_seconds{45.0};   // 0 -> peak en T s (def. 1 mm/s a 45 mm)
    double dyn_dt{std::numeric_limits<double>::quiet_NaN()};   // NaN = T/steps
    double dyn_density{2.4e-3};
    double dyn_steel_density{7.85e-3};
    double dyn_rayleigh_xi{0.05};
    double dyn_rayleigh_f1_hz{std::numeric_limits<double>::quiet_NaN()};
    double dyn_rayleigh_f2_hz{std::numeric_limits<double>::quiet_NaN()};
    double dyn_rayleigh_alpha_m{std::numeric_limits<double>::quiet_NaN()};
    double dyn_rayleigh_beta_k{std::numeric_limits<double>::quiet_NaN()};
    double dyn_rho_inf{0.7};
    std::string dyn_integrator{"alpha2"};
    int max_bisections{12};
    int solver_max_iterations{120};
    std::string solver_profile{"l2"};
    bool adaptive_increments{true};
    bool incremental_logging{false};
    int vtk_every{0};   // 0 = sin VTK; N>0 = frame cada N filas aceptadas
    std::vector<std::string> argv_echo;
};

// ─── Datos congelados (rellenados desde la investigacion de fuentes; los
//     valores marcados PROVISIONAL se sustituyen al congelar la tabla) ─────
[[nodiscard]] BeamSpecimen make_specimen(const Options& options)
{
    // Datos CONGELADOS de Vecchio & Shim (2004), ASCE JSE 130(3):460, Tablas
    // 1/2/5/6 (leidas del PDF del autor, jp49) — bitacora de campaña
    // camp-f5.1-bresler-scordelis.md. Areas nominales VS04: #9 = 645 mm²,
    // #4 = 127 mm², No.2 = 32.2 mm². Acero #9: fy 555 / fu 933 / Es 218 GPa
    // (lote serie-3 segun Yamamoto 1999: 553/958/205.6 — anotado, no usado).
    // Los centroides de capa se derivan de d (462/466 mm) con separacion
    // vertical de 64 mm entre capas; las posiciones x de barra (±95, 0) son
    // el unico dato PROVISIONAL (el reporte 1963 no fue accesible).
    const std::string name = options.specimen;
    BeamSpecimen s;
    const double a9 = 645.0e-6;
    const double a4 = 127.0e-6;
    const double a2 = 32.2e-6;
    if (name == "a3" || name == "A3") {
        s.name = "A-3";
        s.span_m = 6.40;
        s.b_m = 0.307;
        s.h_m = 0.561;                 // d = 466 mm
        s.fpc_mpa = 35.1;
        s.fy_long_mpa = 555.0;
        s.fu_long_mpa = 933.0;
        s.steel_E_mpa = 218000.0;
        s.cover_m = 0.063;
        const double hd = s.h_m - 0.466;    // 95 mm al centroide inferior
        const double y_bot1 = -s.h_m / 2.0 + hd - 0.032;
        const double y_bot2 = -s.h_m / 2.0 + hd + 0.032;
        const double y_top = s.h_m / 2.0 - 0.045;   // 2#4, d' PROVISIONAL
        const double dx = 0.095;
        for (const double x : {-dx, 0.0, dx}) {
            s.bars.push_back({x, y_bot1, a9});
            s.bars.push_back({x, y_bot2, a9});
        }
        s.bars.push_back({-dx, y_top, a4});
        s.bars.push_back({dx, y_top, a4});
        s.has_stirrups = true;
        s.stirrup_spacing_m = 0.210;
        s.stirrup_area_m2 = a2;
        s.stirrup_fy_mpa = 325.0;
    } else if (name == "oa3" || name == "OA3") {
        s.name = "OA-3";
        s.span_m = 6.40;
        s.b_m = 0.307;
        s.h_m = 0.556;                 // d = 462 mm
        s.fpc_mpa = 37.6;
        s.fy_long_mpa = 555.0;
        s.fu_long_mpa = 933.0;
        s.steel_E_mpa = 218000.0;
        s.cover_m = 0.062;
        const double hd = s.h_m - 0.462;    // 94 mm al centroide inferior
        const double y_bot1 = -s.h_m / 2.0 + hd - 0.032;
        const double y_bot2 = -s.h_m / 2.0 + hd + 0.032;
        const double dx = 0.095;
        for (const double x : {-dx, 0.0, dx}) {
            s.bars.push_back({x, y_bot1, a9});
            s.bars.push_back({x, y_bot2, a9});
        }
        s.has_stirrups = false;
    } else {
        throw std::invalid_argument(
            "Unsupported beam specimen (use a3 or oa3): " + name);
    }
    if (std::isfinite(options.span_m)) {
        s.span_m = options.span_m;
    }
    if (std::isfinite(options.fpc_mpa)) {
        s.fpc_mpa = options.fpc_mpa;
    }
    if (std::isfinite(options.fy_long_mpa)) {
        s.fy_long_mpa = options.fy_long_mpa;
    }
    return s;
}

// ─── parsers pequenos (copiados del benchmark de columna) ─────────────────
[[nodiscard]] std::string normalized_token(std::string value)
{
    std::ranges::replace(value, '_', '-');
    std::ranges::transform(value, value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

[[nodiscard]] fall_n::mat::CrackShearTransferLawKind
parse_shear_law(std::string value)
{
    value = normalized_token(std::move(value));
    if (value == "constant-residual") {
        return fall_n::mat::CrackShearTransferLawKind::constant_residual;
    }
    if (value == "opening-exponential") {
        return fall_n::mat::CrackShearTransferLawKind::opening_exponential;
    }
    if (value == "compression-gated-opening") {
        return fall_n::mat::CrackShearTransferLawKind::
            compression_gated_opening;
    }
    if (value == "stirrup-informed") {
        return fall_n::mat::CrackShearTransferLawKind::
            stirrup_informed;
    }
    throw std::invalid_argument("Unsupported shear transfer law.");
}

[[nodiscard]] fall_n::mesh::Hex parse_hex_order(std::string value)
{
    value = normalized_token(std::move(value));
    if (value == "hex8" || value == "linear") {
        return fall_n::mesh::Hex::hex8;
    }
    if (value == "hex20" || value == "serendipity") {
        return fall_n::mesh::Hex::hex20;
    }
    if (value == "hex27" || value == "quadratic") {
        return fall_n::mesh::Hex::hex27;
    }
    throw std::invalid_argument("Unsupported hex order.");
}

[[nodiscard]] fall_n::mesh::BiasEnd parse_bias_location(
    std::string value)
{
    value = normalized_token(std::move(value));
    if (value == "fixed-end") {
        return fall_n::mesh::BiasEnd::z_min;
    }
    if (value == "loaded-end") {
        return fall_n::mesh::BiasEnd::z_max;
    }
    if (value == "both-ends") {
        return fall_n::mesh::BiasEnd::both;
    }
    throw std::invalid_argument("Unsupported bias location.");
}

[[nodiscard]] fall_n::mat::CyclicCrackBandConcrete3DTangentMode parse_crack_band_tangent(
    std::string value)
{
    value = normalized_token(std::move(value));
    if (value == "secant") {
        return fall_n::mat::CyclicCrackBandConcrete3DTangentMode::SecantPositive;
    }
    if (value == "central") {
        return fall_n::mat::CyclicCrackBandConcrete3DTangentMode::
            AdaptiveCentralDifference;
    }
    return fall_n::mat::CyclicCrackBandConcrete3DTangentMode::
        AdaptiveCentralDifferenceWithSecantFallback;
}

[[nodiscard]] fall_n::xfem::CohesiveCrackTangentMode
parse_cohesive_tangent(std::string value)
{
    value = normalized_token(std::move(value));
    if (value == "secant") {
        return fall_n::xfem::CohesiveCrackTangentMode::secant_positive;
    }
    if (value == "active-set") {
        return fall_n::xfem::CohesiveCrackTangentMode::active_set_consistent;
    }
    if (value == "central") {
        return fall_n::xfem::CohesiveCrackTangentMode::
            adaptive_central_difference;
    }
    return fall_n::xfem::CohesiveCrackTangentMode::
        adaptive_central_difference_with_secant_fallback;
}

[[nodiscard]] std::vector<Eigen::Vector3d> parse_bridge_axes(std::string mode)
{
    mode = normalized_token(std::move(mode));
    if (mode == "none" || mode == "off") {
        return {};
    }
    if (mode == "axial") {
        return {Eigen::Vector3d::UnitZ()};
    }
    if (mode == "dowel-y") {
        return {Eigen::Vector3d::UnitY()};
    }
    if (mode == "axial+dowel-y") {
        return {Eigen::Vector3d::UnitZ(), Eigen::Vector3d::UnitY()};
    }
    throw std::invalid_argument("Unsupported bridge mode: " + mode);
}

// plano prescrito "id:seq:px,py,pz:nx,ny,nz"
[[nodiscard]] fall_n::xfem::XFEMCrackPlane parse_crack_plane(
    const std::string& text)
{
    auto split = [](const std::string& s, char sep) {
        std::vector<std::string> parts;
        std::stringstream stream{s};
        std::string item;
        while (std::getline(stream, item, sep)) {
            parts.push_back(item);
        }
        return parts;
    };
    const auto fields = split(text, ':');
    if (fields.size() != 4) {
        throw std::invalid_argument(
            "--xfem-crack-plane expects id:seq:px,py,pz:nx,ny,nz");
    }
    auto vec3 = [&](const std::string& s) {
        const auto c = split(s, ',');
        if (c.size() != 3) {
            throw std::invalid_argument(
                "--xfem-crack-plane expects three components: " + s);
        }
        return Eigen::Vector3d{
            std::stod(c[0]), std::stod(c[1]), std::stod(c[2])};
    };
    const Eigen::Vector3d point = vec3(fields[2]);
    Eigen::Vector3d normal = vec3(fields[3]);
    if (normal.norm() <= 0.0) {
        throw std::invalid_argument("--xfem-crack-plane normal is zero.");
    }
    normal.normalize();
    return fall_n::xfem::XFEMCrackPlane{
        fall_n::xfem::PlaneCrackLevelSet{point, normal},
        std::stoi(fields[0]),
        std::stoi(fields[1]),
        fall_n::xfem::XFEMCrackPlaneSource::prescribed,
        0,
        0.0,
        true};
}

void write_usage(const char* argv0)
{
    std::cerr
        << "Usage: " << argv0 << " --output-dir <dir> [options]\n"
        << "  --specimen a3|oa3          (frozen Bresler-Scordelis presets)\n"
        << "  --peak-deflection-mm F --steps N\n"
        << "  --nx N --ny N --nz N --hex-order hex8|hex20|hex27\n"
        << "  --bias-power F --bias-location fixed-end|loaded-end|both-ends\n"
        << "  --concrete-material elastic|cyclic-crack-band|kobathe\n"
        << "  --fracture-energy-nmm F --kobathe-damage-rate-cap F\n"
        << "  --kobathe-tangent secant|forward|central|central-fallback\n"
        << "  --crack-band-tangent secant|central|central-fallback\n"
        << "  --damage-driver mazars|devree|mazars-shielded\n"
        << "  --devree-k F --compression-shield-strain F\n"
        << "  --strut-shear-shield-strain F --strut-shear-shield-max F\n"
        << "  --shear-transfer-law constant-residual|opening-exponential|\n"
        << "      compression-gated-opening|stirrup-informed\n"
        << "  --characteristic-length-mm F --shear-cap-mpa F\n"
        << "  --vtk-every N   (frames .vtu/.pvd cada N filas aceptadas)\n"
        << "  --xfem-crack-plane id:seq:px,py,pz:nx,ny,nz   (repeatable)\n"
        << "  --no-crack-planes\n"
        << "  --bridge-mode none|axial|dowel-y|axial+dowel-y\n"
        << "  --bridge-yield-force-mn F --bridge-force-cap-mn F\n"
        << "  --no-stirrups --stirrup-model truss|beam\n"
        << "  --concrete-zoning uniform|cover-core|cover-core-blend\n"
        << "  --plate-half-width-m F\n"
        << "  --continuation fixed-increment|mixed-arc-length|\n"
        << "      regularized-newton (alias lm)|quasistatic-dynamic\n"
        << "  --mixed-arc-target F --mixed-arc-reaction-scale-mn F\n"
        << "  --lm-mu0 F --lm-mu-max-frac F --lm-max-newton N\n"
        << "  --lm-tol-abs F --lm-tol-rel F\n"
        << "  --dyn-ramp-seconds T   (rampa lineal 0 -> peak en T s; def. 45)\n"
        << "  --dyn-dt DT            (paso; def. T/steps; se admite mas fino)\n"
        << "  --dyn-density F --dyn-steel-density F\n"
        << "      (MN*s^2/m^4; def. 2.4e-3 y 7.85e-3)\n"
        << "  --dyn-rayleigh-xi F    (def. 0.05) con\n"
        << "      --dyn-rayleigh-f1 HZ --dyn-rayleigh-f2 HZ (def. f1 = primer\n"
        << "      modo elastico estimado, f2 = 10 f1) o bien explicitos\n"
        << "      --dyn-rayleigh-alpha-m F --dyn-rayleigh-beta-k F\n"
        << "  --dyn-rho-inf F        (radio espectral alpha2; def. 0.7)\n"
        << "  --dyn-integrator alpha2|newmark\n"
        << "  --span-m F --fpc-mpa F --fy-long-mpa F   (overrides)\n";
}

[[nodiscard]] Options parse_args(int argc, char** argv)
{
    Options o;
    o.argv_echo.assign(argv, argv + argc);
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag{argv[i]};
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(
                    "Missing value after " + std::string{flag});
            }
            return argv[++i];
        };
        if (flag == "--help" || flag == "-h") {
            write_usage(argv[0]);
            std::exit(0);
        } else if (flag == "--output-dir") {
            o.output_dir = value();
        } else if (flag == "--specimen") {
            o.specimen = value();
        } else if (flag == "--peak-deflection-mm") {
            o.peak_deflection_mm = std::stod(value());
        } else if (flag == "--steps") {
            o.steps = std::stoi(value());
        } else if (flag == "--nx") {
            o.nx = std::stoi(value());
        } else if (flag == "--ny") {
            o.ny = std::stoi(value());
        } else if (flag == "--nz") {
            o.nz = std::stoi(value());
        } else if (flag == "--hex-order") {
            o.hex_order = value();
        } else if (flag == "--bias-power") {
            o.bias_power = std::stod(value());
        } else if (flag == "--bias-location") {
            o.bias_location = value();
        } else if (flag == "--concrete-material") {
            o.concrete_material = value();
        } else if (flag == "--crack-band-tangent") {
            o.crack_band_tangent = value();
        } else if (flag == "--damage-driver") {
            o.damage_driver = value();
        } else if (flag == "--devree-k") {
            o.devree_k = std::stod(value());
        } else if (flag == "--compression-shield-strain") {
            o.compression_shield_strain = std::stod(value());
        } else if (flag == "--strut-shear-shield-strain") {
            o.strut_shear_shield_strain = std::stod(value());
        } else if (flag == "--strut-shear-shield-max") {
            o.strut_shear_shield_max = std::stod(value());
        } else if (flag == "--fracture-energy-nmm") {
            o.fracture_energy_nmm = std::stod(value());
        } else if (flag == "--kobathe-damage-rate-cap") {
            o.kobathe_damage_rate_cap = std::stod(value());
        } else if (flag == "--kobathe-tangent") {
            o.kobathe_tangent = value();
        } else if (flag == "--characteristic-length-mm") {
            o.characteristic_length_mm = std::stod(value());
        } else if (flag == "--shear-cap-mpa") {
            o.shear_cap_mpa = std::stod(value());
        } else if (flag == "--xfem-crack-plane") {
            o.crack_planes.push_back(parse_crack_plane(value()));
        } else if (flag == "--no-crack-planes") {
            o.no_crack_planes = true;
        } else if (flag == "--bridge-mode") {
            o.bridge_mode = value();
        } else if (flag == "--bridge-area-scale") {
            o.bridge_area_scale = std::stod(value());
        } else if (flag == "--bridge-yield-force-mn") {
            o.bridge_yield_force_mn = std::stod(value());
        } else if (flag == "--bridge-force-cap-mn") {
            o.bridge_force_cap_mn = std::stod(value());
        } else if (flag == "--bridge-yield-slip-mm") {
            o.bridge_yield_slip_mm = std::stod(value());
        } else if (flag == "--bridge-gauge-length-mm") {
            o.bridge_gauge_length_mm = std::stod(value());
        } else if (flag == "--no-stirrups") {
            o.stirrups = false;
        } else if (flag == "--stirrup-model") {
            o.stirrup_model = value();
        } else if (flag == "--concrete-zoning") {
            o.concrete_zoning = value();
        } else if (flag == "--plate-half-width-m") {
            o.plate_half_width_m = std::stod(value());
        } else if (flag == "--continuation") {
            o.continuation = value();
        } else if (flag == "--mixed-arc-target") {
            o.mixed_arc_target = std::stod(value());
        } else if (flag == "--mixed-arc-reaction-scale-mn") {
            o.mixed_arc_reaction_scale_mn = std::stod(value());
        } else if (flag == "--lm-mu0") {
            o.lm_mu0 = std::stod(value());
        } else if (flag == "--lm-mu-max-frac") {
            o.lm_mu_max_frac = std::stod(value());
        } else if (flag == "--lm-max-newton") {
            o.lm_max_newton = std::stoi(value());
        } else if (flag == "--lm-tol-abs") {
            o.lm_tol_abs = std::stod(value());
        } else if (flag == "--lm-tol-rel") {
            o.lm_tol_rel = std::stod(value());
        } else if (flag == "--dyn-ramp-seconds") {
            o.dyn_ramp_seconds = std::stod(value());
        } else if (flag == "--dyn-dt") {
            o.dyn_dt = std::stod(value());
        } else if (flag == "--dyn-density") {
            o.dyn_density = std::stod(value());
        } else if (flag == "--dyn-steel-density") {
            o.dyn_steel_density = std::stod(value());
        } else if (flag == "--dyn-rayleigh-xi") {
            o.dyn_rayleigh_xi = std::stod(value());
        } else if (flag == "--dyn-rayleigh-f1") {
            o.dyn_rayleigh_f1_hz = std::stod(value());
        } else if (flag == "--dyn-rayleigh-f2") {
            o.dyn_rayleigh_f2_hz = std::stod(value());
        } else if (flag == "--dyn-rayleigh-alpha-m") {
            o.dyn_rayleigh_alpha_m = std::stod(value());
        } else if (flag == "--dyn-rayleigh-beta-k") {
            o.dyn_rayleigh_beta_k = std::stod(value());
        } else if (flag == "--dyn-rho-inf") {
            o.dyn_rho_inf = std::stod(value());
        } else if (flag == "--dyn-integrator") {
            o.dyn_integrator = value();
        } else if (flag == "--max-bisections") {
            o.max_bisections = std::stoi(value());
        } else if (flag == "--solver-max-iterations") {
            o.solver_max_iterations = std::stoi(value());
        } else if (flag == "--solver-profile") {
            o.solver_profile = value();
        } else if (flag == "--span-m") {
            o.span_m = std::stod(value());
        } else if (flag == "--fpc-mpa") {
            o.fpc_mpa = std::stod(value());
        } else if (flag == "--fy-long-mpa") {
            o.fy_long_mpa = std::stod(value());
        } else if (flag == "--shear-transfer-law") {
            o.shear_transfer_law = value();
        } else if (flag == "--vtk-every") {
            o.vtk_every = std::stoi(value());
        } else if (flag == "--incremental-logging") {
            o.incremental_logging = true;
        } else {
            write_usage(argv[0]);
            throw std::invalid_argument(
                "Unknown argument: " + std::string{flag});
        }
    }
    return o;
}

// ─── fila de registro ─────────────────────────────────────────────────────
struct BeamRow {
    int step{0};
    double p{0.0};
    double deflection_mm{0.0};
    double load_mn{0.0};
    double max_abs_steel_stress_mpa{0.0};
    double max_host_damage{0.0};
    int damaged_host_points{0};
    int accepted_substeps{0};
    int total_newton_iterations{0};
    int failed_attempts{0};
    int max_bisection_level{0};
    double residual_norm{0.0};
    std::string solver_profile_label;
    // R0 fase 4: censo de dano por tercios del canto (centroide y del
    // elemento). Columnas ANEXADAS al final para no romper lectores
    // posicionales de las columnas historicas.
    double max_damage_top_third{0.0};
    double max_damage_mid_third{0.0};
    double max_damage_bottom_third{0.0};
};

void write_row_header(std::ostream& out)
{
    out << "step,p,deflection_mm,load_MN,max_abs_steel_stress_MPa,"
           "max_host_damage,damaged_host_points,accepted_substeps,"
           "total_newton_iterations,failed_attempts,max_bisection_level,"
           "residual_norm,solver_profile_label,"
           "max_damage_top_third,max_damage_mid_third,"
           "max_damage_bottom_third\n";
}

void write_row(std::ostream& out, const BeamRow& r)
{
    out << r.step << ',' << r.p << ',' << r.deflection_mm << ','
        << r.load_mn << ',' << r.max_abs_steel_stress_mpa << ','
        << r.max_host_damage << ',' << r.damaged_host_points << ','
        << r.accepted_substeps << ',' << r.total_newton_iterations << ','
        << r.failed_attempts << ',' << r.max_bisection_level << ','
        << r.residual_norm << ',' << r.solver_profile_label << ','
        << r.max_damage_top_third << ',' << r.max_damage_mid_third << ','
        << r.max_damage_bottom_third << '\n';
}

template <typename ModelT>
[[nodiscard]] double sum_internal_force_component(
    const ModelT& model,
    const std::vector<std::size_t>& nodes,
    std::size_t component)
{
    Vec f_int = nullptr;
    VecDuplicate(model.state_vector(), &f_int);
    VecSet(f_int, 0.0);
    auto& mutable_model = const_cast<ModelT&>(model);
    for (auto& element : mutable_model.elements()) {
        element.compute_internal_forces(model.state_vector(), f_int);
    }
    VecAssemblyBegin(f_int);
    VecAssemblyEnd(f_int);
    double resultant = 0.0;
    for (const auto node_id : nodes) {
        const auto dofs = model.get_domain().node(node_id).dofs();
        if (component >= dofs.size()) {
            continue;
        }
        PetscScalar value{};
        const PetscInt dof_index = static_cast<PetscInt>(dofs[component]);
        VecGetValues(f_int, 1, &dof_index, &value);
        resultant += static_cast<double>(value);
    }
    VecDestroy(&f_int);
    return resultant;
}

struct AxisLocation {
    int element_index{0};
    double parent_coordinate{0.0};
};

[[nodiscard]] std::vector<double> corner_levels(
    const std::vector<double>& expanded_levels,
    int element_count,
    int step)
{
    std::vector<double> levels;
    levels.reserve(static_cast<std::size_t>(element_count + 1));
    for (int i = 0; i <= element_count; ++i) {
        levels.push_back(
            expanded_levels.at(static_cast<std::size_t>(i * step)));
    }
    return levels;
}

[[nodiscard]] AxisLocation locate(
    const std::vector<double>& levels,
    double coordinate)
{
    const double lo = levels.front();
    const double hi = levels.back();
    const double tol = 1.0e-12 * std::max(1.0, std::abs(hi - lo));
    if (coordinate < lo - tol || coordinate > hi + tol) {
        throw std::out_of_range("Coordinate outside the host mesh.");
    }
    for (std::size_t i = 0; i + 1 < levels.size(); ++i) {
        const double a = levels[i];
        const double b = levels[i + 1];
        const bool last = (i + 2 == levels.size());
        if (coordinate < a - tol || coordinate > b + (last ? tol : -tol)) {
            continue;
        }
        return AxisLocation{
            static_cast<int>(i),
            -1.0 + 2.0 * (coordinate - a) / (b - a)};
    }
    throw std::out_of_range("Coordinate not located in the host mesh.");
}

struct BridgeSite {
    std::size_t host_element_index{0};
    std::array<double, 3> local_coordinates{};
    double area{0.0};
};

}  // namespace

// ─── nucleo del trial ─────────────────────────────────────────────────────
namespace {

template <typename KinematicPolicy>
int run_beam_trial(const Options& options)
{
    using fall_n::mesh::Hex;
    using fall_n::mesh::BoxFace;
    using fall_n::mesh::BoxSpec;
    using fall_n::RebarLineInterpolation;
    using fall_n::make_reinforced_prismatic_domain;
    using fall_n::xfem::PlaneCrackLevelSet;

    const BeamSpecimen sp = make_specimen(options);
    std::filesystem::create_directories(options.output_dir);

    // barras
    RebarSpec rebar;
    for (const auto& bar : sp.bars) {
        const double d = std::sqrt(4.0 * bar.area_m2 / std::numbers::pi);
        rebar.bars.push_back(RebarBar{
            .ly = bar.x_m,
            .lz = bar.y_m,
            .area = bar.area_m2,
            .diameter = d,
            .group = "BeamLongitudinalRebar"});
    }

    // estribos como lazos embebidos
    fall_n::EmbeddedRebarSpec embedded{};
    const bool use_stirrups =
        options.stirrups && sp.has_stirrups;
    if (use_stirrups) {
        if (!options.no_crack_planes && !options.crack_planes.empty()) {
            throw std::invalid_argument(
                "Stirrup loops are only supported without XFEM planes in "
                "this driver (the embedded penalty coupling is not "
                "enrichment-aware). Use --no-stirrups or --no-crack-planes.");
        }
        const double core_x = sp.b_m / 2.0 - 0.035;
        const double core_y = sp.h_m / 2.0 - 0.035;
        const int loops = static_cast<int>(
            std::floor(sp.span_m / sp.stirrup_spacing_m)) - 1;
        for (int k = 1; k <= loops; ++k) {
            const double z = k * sp.stirrup_spacing_m;
            fall_n::EmbeddedRebarPolyline loop{};
            loop.closed = true;
            loop.area = sp.stirrup_area_m2;
            loop.group = "BeamStirrupLoop";
            // Timoshenko (modo beam) exige 1 estacion por segmento.
            loop.line_integration_points =
                normalized_token(options.stirrup_model) == "beam" ? 1u : 2u;
            loop.local_points = {
                std::array<double, 3>{-core_x, -core_y, z},
                std::array<double, 3>{core_x, -core_y, z},
                std::array<double, 3>{core_x, core_y, z},
                std::array<double, 3>{-core_x, core_y, z}};
            embedded.polylines.push_back(std::move(loop));
        }
    }

    auto reinforced = make_reinforced_prismatic_domain(
        fall_n::mesh::BoxSpec{
            .width = sp.b_m,
            .height = sp.h_m,
            .length = sp.span_m,
            .nx = std::max(options.nx, 1),
            .ny = std::max(options.ny, 1),
            .nz = std::max(options.nz, 2),
            .hex = parse_hex_order(options.hex_order),
            .longitudinal_bias_power =
                std::max(options.bias_power, 1.0e-6),
            .longitudinal_bias_location =
                parse_bias_location(options.bias_location),
            .group = "BeamConcrete"},
        rebar,
        RebarLineInterpolation::two_node_linear,
        embedded);
    auto& domain = reinforced.domain;
    auto& grid = reinforced.grid;

    // planos. El elemento exige al menos un plano; el modo continuo (sin
    // XFEM) usa un plano lejano que no corta ningun elemento, de modo que
    // ninguna malla se enriquece y el solido se comporta como continuo puro.
    std::vector<fall_n::xfem::XFEMCrackPlane> crack_planes =
        options.no_crack_planes
            ? std::vector<fall_n::xfem::XFEMCrackPlane>{}
            : options.crack_planes;
    const bool continuum_only = crack_planes.empty();
    if (continuum_only) {
        crack_planes.push_back(fall_n::xfem::XFEMCrackPlane{
            fall_n::xfem::PlaneCrackLevelSet{
                Eigen::Vector3d{0.0, 0.0, -10.0 * sp.span_m},
                Eigen::Vector3d::UnitZ()},
            999,
            1,
            fall_n::xfem::XFEMCrackPlaneSource::prescribed,
            0,
            0.0,
            true});
    }

    // materiales
    // G5 (auditoria KoBathe): el modelo plastico-fracturante deriva sus
    // propias constantes elasticas de f'c; el resto del driver (cohesiva,
    // penalizaciones) debe usar LAS MISMAS para no divergir.
    const bool kobathe_bulk =
        normalized_token(options.concrete_material) == "kobathe";
    const fall_n::mat::KoBatheParameters kobathe_params{
        sp.fpc_mpa,
        0.0,   // tp automatico = clamp(0.3*fc^-1/3, 0.05, 0.10)
        options.fracture_energy_nmm,
        options.characteristic_length_mm};
    const double ec_mpa = kobathe_bulk
        ? kobathe_params.Ee
        : 4700.0 * std::sqrt(sp.fpc_mpa);
    const double gc_mpa = kobathe_bulk ? kobathe_params.Ge : ec_mpa / 2.6;
    const double ft_mpa = kobathe_bulk
        ? kobathe_params.tp * sp.fpc_mpa
        : 0.10 * sp.fpc_mpa;
    auto make_concrete = [&](double fpc_eff_mpa,
                             double peak_compressive_strain,
                             double kent_park_z_slope) {
        const std::string token =
            normalized_token(options.concrete_material);
        if (token == "elastic") {
            return fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                fall_n::mat::ContinuumIsotropicElasticMaterial{ec_mpa, 0.2},
                fall_n::mat::ElasticUpdate{}};
        }
        if (token == "kobathe") {
            // G3: palancas de la banda sin receptor en KoBathe — rechazo
            // ruidoso en vez de ignorar en silencio.
            if (normalized_token(options.damage_driver) != "mazars" ||
                options.strut_shear_shield_strain > 0.0 ||
                normalized_token(options.shear_transfer_law) ==
                    "stirrup-informed" ||
                normalized_token(options.concrete_zoning) != "uniform") {
                throw std::invalid_argument(
                    "KoBathe bulk does not receive damage-driver/shield/"
                    "stirrup-law/zoning levers (band-only).");
            }
            // Convenciones de campana KoBathe (kobathe_ladder.sh):
            // production-stabilized, damage-secant, eta_N 0.01, eta_S 0.25.
            const fall_n::mat::KoBathe3DCrackStabilization stabilization{
                .eta_N = 0.01,
                .eta_S = 0.25,
                .closure_transition_strain = 1.0e-4,
                .smooth_closure = true,
                .softening_law = fall_n::mat::KoBathe3DCrackSofteningLaw::damage_secant,
                .damage_strain_rate_cap = options.kobathe_damage_rate_cap};
            fall_n::mat::KoBatheConcrete3D relation{
                kobathe_params, stabilization,
                fall_n::kobathe3d_options_from_environment()};
            const auto tangent_token = normalized_token(options.kobathe_tangent);
            if (tangent_token == "secant") {
                relation.set_material_tangent_mode(
                    fall_n::mat::KoBathe3DMaterialTangentMode::FractureSecant);
            } else if (tangent_token == "forward") {
                relation.set_material_tangent_mode(
                    fall_n::mat::KoBathe3DMaterialTangentMode::LegacyForwardDifference);
            } else if (tangent_token == "central") {
                relation.set_material_tangent_mode(
                    fall_n::mat::KoBathe3DMaterialTangentMode::AdaptiveCentralDifference);
            } else if (tangent_token == "central-fallback") {
                relation.set_material_tangent_mode(
                    fall_n::mat::KoBathe3DMaterialTangentMode::
                        AdaptiveCentralDifferenceWithSecantFallback);
            } else {
                throw std::invalid_argument(
                    "--kobathe-tangent must be secant|forward|central|"
                    "central-fallback");
            }
            return fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
                fall_n::mat::InelasticMaterial<fall_n::mat::KoBatheConcrete3D>{std::move(relation)},
                fall_n::mat::InelasticUpdate{}};
        }
        fall_n::mat::CyclicCrackBandConcrete3D relation{
            fpc_eff_mpa,
            ec_mpa,
            0.2,
            ft_mpa,
            options.fracture_energy_nmm,
            options.characteristic_length_mm,
            std::clamp(options.residual_tension_fraction, 1.0e-8, 1.0),
            options.residual_shear_fraction,
            0.05,
            peak_compressive_strain,
            0.20,
            kent_park_z_slope,
            options.residual_shear_fraction,
            1.0,
            parse_shear_law(options.shear_transfer_law),
            1.0};
        relation.set_material_tangent_mode(
            parse_crack_band_tangent(options.crack_band_tangent));
        // Fase 4: driver de dano y escudos (defaults inertes).
        const std::string driver_token =
            normalized_token(options.damage_driver);
        if (driver_token == "devree") {
            relation.set_damage_driver(
                fall_n::mat::CyclicCrackBandDamageDriver::de_vree_modified_von_mises);
            relation.set_de_vree_k_ratio(
                std::isfinite(options.devree_k)
                    ? options.devree_k
                    : fpc_eff_mpa / std::max(ft_mpa, 1.0e-12));
        } else if (driver_token == "mazars-shielded") {
            relation.set_damage_driver(
                fall_n::mat::CyclicCrackBandDamageDriver::mazars_compression_shielded);
            relation.set_compression_shield(
                std::isfinite(options.compression_shield_strain)
                    ? options.compression_shield_strain
                    : 0.5 * std::abs(peak_compressive_strain));
        } else if (driver_token != "mazars") {
            throw std::invalid_argument(
                "Unsupported damage driver "
                "(mazars|devree|mazars-shielded).");
        }
        if (options.strut_shear_shield_strain > 0.0) {
            relation.set_strut_shear_shield(
                options.strut_shear_shield_strain,
                options.strut_shear_shield_max);
        }
        if (parse_shear_law(options.shear_transfer_law) ==
            fall_n::mat::CrackShearTransferLawKind::stirrup_informed) {
            // E1 (nota-diseno-estribos-vtk.md): piso de celosia
            // rho_v*fy_v/tau_ref con tau_ref = f_t de la banda. Anclado a
            // fisica del especimen, sin calibracion contra la curva.
            const double rho_v =
                (sp.has_stirrups && options.stirrups &&
                 sp.stirrup_spacing_m > 1.0e-9)
                    ? 2.0 * sp.stirrup_area_m2 /
                          (sp.b_m * sp.stirrup_spacing_m)
                    : 0.0;
            relation.set_stirrup_shear_floor_ratio(
                rho_v * sp.stirrup_fy_mpa / std::max(ft_mpa, 1.0e-12));
        }
        return fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>{
            fall_n::mat::ContinuumCyclicCrackBandConcreteMaterial{relation},
            fall_n::mat::InelasticUpdate{}};
    };
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> concrete =
        make_concrete(sp.fpc_mpa, -0.002, 0.0);

    // ── E3: confinamiento Kent-Park del nucleo (convenciones del
    //    precedente de columna, ReducedRCColumnContinuumBaseline:
    //    K = 1 + rho_s*fyh/f'c, eps0 = -0.002K, eps50h, Z confinado).
    //    El modulo elastico se mantiene igual en nucleo y recubrimiento
    //    (solo cambia la rama de compresion); desviacion declarada del
    //    Ec-matched de la columna.
    const std::string zoning_token =
        normalized_token(options.concrete_zoning);
    const bool zoning_core = zoning_token == "cover-core";
    // Blend por volumen parcial: parametros confinados escalados por la
    // fraccion de volumen del elemento dentro de la caja del nucleo —
    // para mallas cuyo recubrimiento es sub-elemento (leccion E3 v1).
    const bool zoning_blend = zoning_token == "cover-core-blend";
    if (!zoning_core && !zoning_blend && zoning_token != "uniform") {
        throw std::invalid_argument(
            "Unsupported concrete zoning "
            "(use uniform, cover-core or cover-core-blend).");
    }
    const double conf_core_bx = sp.b_m - 2.0 * 0.035;   // huella del lazo
    const double conf_core_by = sp.h_m - 2.0 * 0.035;
    const double conf_rho_s =
        (sp.has_stirrups && options.stirrups &&
         sp.stirrup_spacing_m > 1.0e-9)
            ? 2.0 * (conf_core_bx + conf_core_by) * sp.stirrup_area_m2 /
                  (conf_core_bx * conf_core_by * sp.stirrup_spacing_m)
            : 0.0;
    const double conf_k =
        1.0 + conf_rho_s * sp.stirrup_fy_mpa / sp.fpc_mpa;
    const double conf_eps0 = -0.002 * conf_k;
    const double conf_eps50u =
        (3.0 + 0.29 * sp.fpc_mpa) / (145.0 * sp.fpc_mpa - 1000.0);
    const double conf_eps50h =
        conf_rho_s > 0.0
            ? 0.75 * conf_rho_s *
                  std::sqrt(std::min(conf_core_bx, conf_core_by) /
                            sp.stirrup_spacing_m)
            : 0.0;
    const double conf_z =
        0.5 / std::max(conf_eps50u + conf_eps50h + conf_eps0, 1.0e-6);
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> concrete_core =
        zoning_core ? make_concrete(conf_k * sp.fpc_mpa, conf_eps0, conf_z)
                    : concrete;
    fall_n::Material<fall_n::mat::UniaxialMaterial> long_steel{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPintoSteel>{
            fall_n::mat::MenegottoPintoSteel{sp.steel_E_mpa, sp.fy_long_mpa, sp.steel_b}},
        fall_n::mat::InelasticUpdate{}};
    fall_n::Material<fall_n::mat::UniaxialMaterial> stirrup_steel{
        fall_n::mat::InelasticMaterial<fall_n::mat::MenegottoPintoSteel>{
            fall_n::mat::MenegottoPintoSteel{
                sp.steel_E_mpa,
                sp.has_stirrups ? sp.stirrup_fy_mpa : sp.fy_long_mpa,
                sp.steel_b}},
        fall_n::mat::InelasticUpdate{}};

    // ley cohesiva (salto en metros)
    auto cohesive = fall_n::xfem::
        make_metre_jump_crack_band_consistent_cohesive_law_from_mpa_n_per_mm(
            ec_mpa,
            gc_mpa,
            ft_mpa,
            0.06,
            options.characteristic_length_mm / 1000.0,
            options.cohesive_penalty_scale,
            1.0,
            1.0,
            options.residual_shear_fraction);
    cohesive.shear_transfer_law.kind =
        parse_shear_law(options.shear_transfer_law);
    cohesive.shear_transfer_law.residual_ratio =
        options.residual_shear_fraction;
    cohesive.shear_transfer_law.large_opening_ratio =
        options.residual_shear_fraction;
    cohesive.shear_transfer_law.opening_decay_strain =
        std::max(options.characteristic_length_mm / 1000.0, 1.0e-12);
    cohesive.shear_transfer_law.max_closed_ratio = 1.0;
    cohesive.shear_traction_cap = std::max(options.shear_cap_mpa, 1.0e-12);
    cohesive.tangent_mode =
        parse_cohesive_tangent(options.cohesive_tangent);

    // sitios de puente en el primer plano
    const auto bridge_axes = parse_bridge_axes(options.bridge_mode);
    std::vector<BridgeSite> bridge_sites;
    if (!continuum_only && !bridge_axes.empty() &&
        options.bridge_area_scale > 0.0) {
        const auto x_levels =
            corner_levels(grid.x_coordinates, grid.nx, grid.step);
        const auto y_levels =
            corner_levels(grid.y_coordinates, grid.ny, grid.step);
        const auto z_levels =
            corner_levels(grid.z_coordinates, grid.nz, grid.step);
        const auto& plane = crack_planes.front().geometry;
        const Eigen::Vector3d n = plane.normal;
        const Eigen::Vector3d p0 = plane.point;
        if (std::abs(n.z()) < 1.0e-9) {
            throw std::invalid_argument(
                "Bridge sites need a crack plane with a longitudinal "
                "normal component.");
        }
        for (const auto& bar : rebar.bars) {
            // cruce del eje de barra (x=ly, y=lz, z libre) con el plano
            const double z_cross =
                p0.z() -
                (n.x() * (bar.ly - p0.x()) + n.y() * (bar.lz - p0.y())) /
                    n.z();
            const auto lx = locate(x_levels, bar.ly);
            const auto ly = locate(y_levels, bar.lz);
            const auto lz = locate(z_levels, z_cross);
            const auto host = static_cast<std::size_t>(
                lz.element_index * grid.nx * grid.ny +
                ly.element_index * grid.nx +
                lx.element_index);
            bridge_sites.push_back(BridgeSite{
                .host_element_index = host,
                .local_coordinates = {
                    lx.parent_coordinate,
                    ly.parent_coordinate,
                    lz.parent_coordinate},
                .area = options.bridge_area_scale * bar.area});
        }
    }
    const double bridge_yield_slip_m =
        std::max(options.bridge_yield_slip_mm, 1.0e-9) / 1000.0;
    const double bridge_yield_force =
        std::isfinite(options.bridge_yield_force_mn)
            ? options.bridge_yield_force_mn
            : 1.9e-3;
    const double bridge_cap =
        std::isfinite(options.bridge_force_cap_mn)
            ? options.bridge_force_cap_mn
            : bridge_yield_force;
    const fall_n::xfem::BoundedSlipBridgeParameters bridge_params{
        .initial_stiffness_mn_per_m =
            std::max(bridge_yield_force, 1.0e-18) / bridge_yield_slip_m,
        .yield_force_mn = std::max(bridge_yield_force, 0.0),
        .hardening_ratio =
            std::clamp(options.bridge_hardening_ratio, 0.0, 0.999),
        .force_cap_mn = std::max(bridge_cap, 0.0)};
    const fall_n::xfem::ShiftedHeavisideCrackCrossingRebarElement::Options
        bridge_options{
            .axis_frame_kind = fall_n::xfem::
                CrackCrossingRebarAxisFrameKind::corotational_host,
            .include_corotational_host_axis_tangent = true};

    // elementos
    using XFEMElement = fall_n::xfem::ShiftedHeavisideSolidElement<
        fall_n::mat::ThreeDimensionalMaterial,
        KinematicPolicy>;
    fall_n::xfem::ShiftedHeavisideSolidOptions xfem_solid_options;

    std::vector<FEM_Element> elements;
    elements.reserve(domain.num_cells() + bridge_sites.size() * 2);
    // E3: clasificacion por centroide (precedente
    // ReducedRCColumnContinuumBaseline:3074-3099). Nucleo = huella de
    // estribos en seccion Y dentro del campo as-built de lazos en z
    // (z en [s, loops*s], NO centrado — auditado).
    const double stirrup_z_min = sp.stirrup_spacing_m;
    const double stirrup_z_max =
        sp.stirrup_spacing_m *
        std::max(static_cast<double>(static_cast<int>(std::floor(
                     sp.span_m / std::max(sp.stirrup_spacing_m, 1.0e-9))) -
                 1), 0.0);
    auto element_is_core = [&](std::size_t e) {
        if (!zoning_core) {
            return false;
        }
        const int ex = static_cast<int>(e) % grid.nx;
        const int ey = (static_cast<int>(e) / grid.nx) % grid.ny;
        const int ez = static_cast<int>(e) / (grid.nx * grid.ny);
        const double cx = 0.5 * (grid.x(grid.step * ex) +
                                 grid.x(grid.step * (ex + 1)));
        const double cy = 0.5 * (grid.y(grid.step * ey) +
                                 grid.y(grid.step * (ey + 1)));
        const double cz = 0.5 * (grid.z(grid.step * ez) +
                                 grid.z(grid.step * (ez + 1)));
        return std::abs(cx) <= 0.5 * conf_core_bx &&
               std::abs(cy) <= 0.5 * conf_core_by &&
               cz >= stirrup_z_min && cz <= stirrup_z_max;
    };
    auto element_bounds_1d = [&](std::size_t e) {
        const int ex = static_cast<int>(e) % grid.nx;
        const int ey = (static_cast<int>(e) / grid.nx) % grid.ny;
        const int ez = static_cast<int>(e) / (grid.nx * grid.ny);
        return std::array<double, 6>{
            grid.x(grid.step * ex),
            grid.x(grid.step * (ex + 1)),
            grid.y(grid.step * ey),
            grid.y(grid.step * (ey + 1)),
            grid.z(grid.step * ez),
            grid.z(grid.step * (ez + 1))};
    };
    auto core_volume_fraction = [&](std::size_t e) {
        const auto b = element_bounds_1d(e);
        auto overlap = [](double a0, double a1, double c0, double c1) {
            const double lo = std::max(a0, c0);
            const double hi = std::min(a1, c1);
            return std::max(hi - lo, 0.0) / std::max(a1 - a0, 1.0e-12);
        };
        return overlap(b[0], b[1], -0.5 * conf_core_bx, 0.5 * conf_core_bx) *
               overlap(b[2], b[3], -0.5 * conf_core_by, 0.5 * conf_core_by) *
               overlap(b[4], b[5], stirrup_z_min, stirrup_z_max);
    };
    auto concrete_for_element = [&](std::size_t e) {
        if (zoning_blend) {
            const double frac = core_volume_fraction(e);
            if (frac <= 1.0e-12) {
                return concrete;
            }
            const double k_e = 1.0 + frac * (conf_k - 1.0);
            const double eps0_e = -0.002 * k_e;
            const double z_e = 0.5 / std::max(
                conf_eps50u + frac * conf_eps50h + eps0_e, 1.0e-6);
            return make_concrete(k_e * sp.fpc_mpa, eps0_e, z_e);
        }
        return element_is_core(e) ? concrete_core : concrete;
    };
    for (std::size_t e = 0; e < reinforced.rebar_range.first; ++e) {
        elements.emplace_back(XFEMElement{
            &domain.cell(e),
            concrete_for_element(e),
            crack_planes,
            cohesive,
            xfem_solid_options});
    }
    for (std::size_t e = reinforced.rebar_range.first;
         e < reinforced.rebar_range.last;
         ++e) {
        const auto bar_index =
            (e - reinforced.rebar_range.first) /
            static_cast<std::size_t>(grid.nz);
        elements.emplace_back(TrussElement<3, 2>{
            &domain.cell(e),
            long_steel,
            rebar.bars.at(bar_index).area});
    }
    const bool stirrup_beams =
        normalized_token(options.stirrup_model) == "beam";
    if (!stirrup_beams &&
        normalized_token(options.stirrup_model) != "truss") {
        throw std::invalid_argument(
            "Unsupported stirrup model (use truss or beam).");
    }
    // Seccion elastica del estribo para el modo beam: barra circular
    // equivalente al area del preset. La rigidez transversal (GA_k, EI)
    // aporta el dowel de rama que el truss axial no puede representar.
    fall_n::Material<fall_n::mat::TimoshenkoBeam3D> stirrup_beam_section = [&]() {
        const double area = std::max(sp.stirrup_area_m2, 1.0e-12);
        const double diameter = std::sqrt(4.0 * area / std::numbers::pi);
        const double inertia =
            std::numbers::pi * std::pow(diameter, 4) / 64.0;
        const double e_mpa = 200000.0;
        const double g_mpa = e_mpa / (2.0 * (1.0 + 0.3));
        return fall_n::Material<fall_n::mat::TimoshenkoBeam3D>{
            fall_n::mat::TimoshenkoBeamMaterial3D{
                e_mpa, g_mpa, area, inertia, inertia, 2.0 * inertia},
            fall_n::mat::ElasticUpdate{}};
    }();
    for (std::size_t e = reinforced.embedded_rebar_range.first;
         e < reinforced.embedded_rebar_range.last;
         ++e) {
        if (stirrup_beams) {
            // TimoshenkoBeamN<2> exige exactamente 1 estacion de seccion;
            // las lineas embebidas del mallador traen la cuadratura del
            // truss. Orden 0 => 1 punto.
            domain.cell(e).setup_integration_points(0);
            elements.emplace_back(TimoshenkoBeamN<2>{
                &domain.cell(e),
                stirrup_beam_section});
        } else {
            elements.emplace_back(TrussElement<3, 2>{
                &domain.cell(e),
                stirrup_steel,
                sp.stirrup_area_m2});
        }
    }
    const std::size_t bridge_first = elements.size();
    const double bridge_gauge_m =
        std::max(options.bridge_gauge_length_mm, 1.0e-9) / 1000.0;
    for (const auto& site : bridge_sites) {
        for (const auto& axis : bridge_axes) {
            elements.emplace_back(
                fall_n::xfem::ShiftedHeavisideCrackCrossingRebarElement{
                    &domain.cell(site.host_element_index),
                    site.local_coordinates,
                    axis,
                    site.area,
                    bridge_gauge_m,
                    bridge_params,
                    bridge_options});
        }
    }
    const std::size_t bridge_last = elements.size();

    using BeamModel = Model<
        fall_n::mat::ThreeDimensionalMaterial,
        KinematicPolicy,
        3,
        MultiElementPolicy>;
    BeamModel model{domain, std::move(elements)};

    // ── apoyos y linea de carga ───────────────────────────────────────────
    auto node_ok = [&](PetscInt id) { return id >= 0; };
    std::vector<std::size_t> support_a;
    std::vector<std::size_t> support_b;
    std::vector<std::size_t> load_line;
    const int nyn = grid.step * grid.ny;    // indice del nivel superior
    const int nzn = grid.step * grid.nz;    // indice del nivel final en z
    // nzn par: linea unica de nodos en z=L/2. nzn impar: el centro de luz
    // cae en la MITAD del elemento central (necesario para prescribir un
    // plano vertical en el centro exacto sin coincidir con un plano
    // nodal); la carga se impone entonces en las DOS lineas de nodos que
    // flanquean el centro, como una placa rigida corta.
    std::vector<int> load_levels;
    if (options.plate_half_width_m > 0.0) {
        // E3: placa de carga — mismo desplazamiento impuesto en TODAS las
        // lineas superiores dentro de la huella |z - L/2| <= W (placa
        // rigida; huella simetrica para no sesgar el momento).
        for (int iz = 0; iz <= nzn; ++iz) {
            if (std::abs(grid.z(iz) - sp.span_m / 2.0) <=
                options.plate_half_width_m) {
                load_levels.push_back(iz);
            }
        }
    }
    if (load_levels.empty()) {
        if (nzn % 2 == 0) {
            load_levels.push_back(nzn / 2);
        } else {
            load_levels.push_back(nzn / 2);
            load_levels.push_back(nzn / 2 + 1);
        }
    }
    for (int ix = 0; ix <= grid.step * grid.nx; ++ix) {
        const auto a = grid.node_id(ix, 0, 0);
        const auto b = grid.node_id(ix, 0, nzn);
        if (node_ok(a)) {
            support_a.push_back(static_cast<std::size_t>(a));
        }
        if (node_ok(b)) {
            support_b.push_back(static_cast<std::size_t>(b));
        }
        for (const int iz : load_levels) {
            const auto c = grid.node_id(ix, nyn, iz);
            if (node_ok(c)) {
                load_line.push_back(static_cast<std::size_t>(c));
            }
        }
    }
    if (support_a.empty() || support_b.empty() || load_line.empty()) {
        throw std::runtime_error(
            "Beam trial generated an empty support or load line.");
    }
    for (const auto n : support_a) {
        model.constrain_dof(n, 1, 0.0);
        model.constrain_dof(n, 2, 0.0);
    }
    for (const auto n : support_b) {
        model.constrain_dof(n, 1, 0.0);
    }
    model.constrain_dof(support_a.front(), 0, 0.0);
    model.constrain_dof(support_b.front(), 0, 0.0);
    for (const auto n : load_line) {
        model.constrain_dof(n, 1, 0.0);
    }
    // Solo los nodos de la RETICULA solida pueden estar enriquecidos por
    // XFEM. Los nodos embebidos (barras y, en modo beam, estribos con 6
    // DOF: 3 rotaciones) quedan FUERA de toda fijacion c>=3 — clavar las
    // rotaciones del estribo lo vuelve biempotrado y pelea contra la
    // rotacion de secciones planas (+21% de rigidez espuria medida en el
    // humo elastico A/B).
    PetscInt max_grid_node = -1;
    for (int giz = 0; giz <= grid.step * grid.nz; ++giz) {
        for (int giy = 0; giy <= grid.step * grid.ny; ++giy) {
            for (int gix = 0; gix <= grid.step * grid.nx; ++gix) {
                max_grid_node =
                    std::max(max_grid_node, grid.node_id(gix, giy, giz));
            }
        }
    }
    const std::size_t solid_node_count =
        static_cast<std::size_t>(max_grid_node + 1);
    if (continuum_only) {
        // El plano lejano no corta nada: los componentes enriquecidos de
        // los nodos solidos quedarian con rigidez nula. Se fijan a cero.
        for (std::size_t n = 0; n < solid_node_count; ++n) {
            const auto num_dof = domain.node(n).num_dofs();
            for (std::size_t c = 3; c < num_dof; ++c) {
                model.constrain_dof(n, c, 0.0);
            }
        }
    } else if (crack_planes.size() > 1) {
        // Multi-plano: todo nodo de un elemento cortado por CUALQUIER plano
        // recibe el layout 3+3P completo, pero el ensamblaje solo llena el
        // bloque del plano p en nodos de elementos cortados por ESE plano.
        // Los bloques restantes quedarian con pivote nulo (LU sin shift).
        // Se replican aqui el predicado de corte del elemento (la distancia
        // firmada es lineal, las esquinas acotan todos los nodos del hex) y
        // se fijan los bloques no vivos nodo a nodo.
        const double tol = xfem_solid_options.cut_tolerance;
        const std::size_t plane_count = crack_planes.size();
        std::vector<std::uint8_t> live(
            domain.num_nodes() * plane_count, std::uint8_t{0});
        for (int cz = 0; cz < grid.nz; ++cz) {
            for (int cy = 0; cy < grid.ny; ++cy) {
                for (int cx = 0; cx < grid.nx; ++cx) {
                    for (std::size_t p = 0; p < plane_count; ++p) {
                        const auto& ls = crack_planes[p].geometry;
                        bool pos = false;
                        bool neg = false;
                        bool iface = false;
                        for (int lx = 0; lx <= 1; ++lx) {
                            for (int ly = 0; ly <= 1; ++ly) {
                                for (int lz = 0; lz <= 1; ++lz) {
                                    const Eigen::Vector3d x{
                                        grid.x(
                                            (cx + lx) * grid.step),
                                        grid.y(
                                            (cy + ly) * grid.step),
                                        grid.z(
                                            (cz + lz) * grid.step)};
                                    const double d = ls.signed_distance(x);
                                    if (d > tol) {
                                        pos = true;
                                    } else if (d < -tol) {
                                        neg = true;
                                    } else {
                                        iface = true;
                                    }
                                }
                            }
                        }
                        const bool cut = (pos && neg) ||
                                         (iface && (pos || neg));
                        if (!cut) {
                            continue;
                        }
                        for (int lx = 0; lx <= grid.step; ++lx) {
                            for (int ly = 0; ly <= grid.step; ++ly) {
                                for (int lz = 0; lz <= grid.step; ++lz) {
                                    const auto id = grid.node_id(
                                        cx * grid.step + lx,
                                        cy * grid.step + ly,
                                        cz * grid.step + lz);
                                    if (id >= 0) {
                                        live[static_cast<std::size_t>(id) *
                                                 plane_count + p] = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (std::size_t n = 0; n < solid_node_count; ++n) {
            const auto num_dof = domain.node(n).num_dofs();
            if (num_dof <= 3) {
                continue;
            }
            for (std::size_t p = 0; p < plane_count; ++p) {
                if (live[n * plane_count + p] != 0) {
                    continue;
                }
                for (std::size_t c = 0; c < 3; ++c) {
                    model.constrain_dof(n, 3 + 3 * p + c, 0.0);
                }
            }
        }
    }
    model.setup();

    // acoplamientos
    const PlaneCrackLevelSet coupling_plane =
        crack_planes.empty()
            ? PlaneCrackLevelSet{
                  Eigen::Vector3d{0.0, 0.0, -1.0e6},
                  Eigen::Vector3d::UnitZ()}
            : crack_planes.front().geometry;
    fall_n::xfem::ShiftedHeavisideRebarCoupling rebar_coupling;
    // skip_minz_maxz=false: en la viga los extremos de barra no estan
    // fijados por BCs (a diferencia de la columna) y deben acoplarse al
    // host tambien, o quedan flotantes y la matriz es singular. Ademas es
    // fiel al anclaje de placa extrema del ensayo.
    rebar_coupling.setup_longitudinal_bars(
        domain,
        grid,
        reinforced.embeddings,
        rebar.bars.size(),
        options.rebar_coupling_alpha_over_ec * ec_mpa,
        coupling_plane,
        false);
    fall_n::PenaltyCoupling stirrup_coupling;
    if (use_stirrups) {
        stirrup_coupling.setup_embedded_nodes(
            domain,
            grid,
            reinforced.embedded_rebar_embeddings,
            options.stirrup_coupling_alpha_over_ec * ec_mpa,
            parse_hex_order(options.hex_order));
    }

    // ── analisis ──────────────────────────────────────────────────────────
    using BeamAnalysis = fall_n::NonlinearAnalysis<
        fall_n::mat::ThreeDimensionalMaterial,
        KinematicPolicy,
        3,
        MultiElementPolicy>;
    // Acoplamientos penalty (barra-host, estribos): los mismos hooks sirven
    // al cuasi-estatico (NLAnalysis) y a la continuacion quasistatic-dynamic
    // (DynamicAnalysis), donde sin ellos la barra embebida quedaria suelta.
    auto coupling_residual_hook =
        [&](Vec u_local, Vec residual_global, DM dm) {
            rebar_coupling.add_to_global_residual(
                u_local, residual_global, dm);
            if (use_stirrups) {
                stirrup_coupling.add_to_global_residual(
                    u_local, residual_global, dm);
            }
        };
    auto coupling_jacobian_hook = [&](Vec u_local, Mat jacobian, DM dm) {
        rebar_coupling.add_to_jacobian(jacobian, dm);
        if (use_stirrups) {
            stirrup_coupling.add_to_jacobian(u_local, jacobian, dm);
        }
    };
    BeamAnalysis analysis{&model};
    analysis.set_global_residual_hook(coupling_residual_hook);
    analysis.set_jacobian_hook(coupling_jacobian_hook);
    analysis.set_incremental_logging(options.incremental_logging);
    // Escalera de perfiles SNES compartida por el cuasi-estatico y por la
    // continuacion quasistatic-dynamic (set_nonlinear_solve_profiles).
    std::vector<fall_n::NonlinearSolveProfile> solve_profiles;
    {
        auto tune = [&](fall_n::NonlinearSolveProfile profile) {
            profile.max_iterations =
                std::max(options.solver_max_iterations, 20);
            profile.atol = 1.0e-9;
            profile.rtol = 1.0e-9;
            profile.divergence_tolerance = 1.0e12;
            profile.small_residual_acceptance.profile_atol_multiplier =
                10.0;
            profile.small_residual_acceptance.accept_diverged_dtol = true;
            profile.small_residual_acceptance.accept_diverged_line_search =
                true;
            profile.small_residual_acceptance.accept_diverged_max_it = true;
            profile.small_residual_acceptance.accept_diverged_tr_delta =
                true;
            profile.linear_tuning.factor_reuse_ordering = true;
            profile.linear_tuning.factor_reuse_fill = true;
            return profile;
        };
        auto& profiles = solve_profiles;
        const std::string token =
            normalized_token(options.solver_profile);
        if (token == "l2") {
            profiles.push_back(
                tune(fall_n::make_newton_l2_profile("beam_newton_l2_lu")));
        } else if (token == "cascade") {
            profiles.push_back(tune(fall_n::make_newton_backtracking_profile(
                "beam_newton_backtracking_lu")));
            profiles.push_back(
                tune(fall_n::make_newton_l2_profile("beam_newton_l2_lu")));
            profiles.push_back(tune(fall_n::make_newton_trust_region_profile(
                "beam_newton_trust_region_lu")));
        } else if (token == "robust-cascade") {
            profiles.push_back(tune(fall_n::make_newton_backtracking_profile(
                "beam_newton_backtracking_lu")));
            profiles.push_back(
                tune(fall_n::make_newton_l2_profile("beam_newton_l2_lu")));
            profiles.push_back(tune(fall_n::make_newton_trust_region_profile(
                "beam_newton_trust_region_lu")));
            profiles.push_back(
                tune(fall_n::make_newton_trust_region_dogleg_profile(
                    "beam_newton_trust_region_dogleg_lu")));
            profiles.push_back(tune(fall_n::make_quasi_newton_profile(
                "beam_quasi_newton_lu")));
        } else {
            throw std::invalid_argument(
                "Unsupported solver profile: " + token);
        }
        analysis.set_solve_profiles(profiles);
    }
    const int steps = std::max(options.steps, 1);
    if (options.adaptive_increments) {
        typename BeamAnalysis::IncrementAdaptationSettings adaptation{};
        adaptation.enabled = true;
        adaptation.min_increment_size =
            1.0 / static_cast<double>(std::max(steps * 2048, 1));
        adaptation.max_increment_size =
            1.0 / static_cast<double>(std::max(steps, 1));
        adaptation.max_cutbacks_per_step = 10;
        adaptation.easy_newton_iterations = 8;
        adaptation.difficult_newton_iterations = 24;
        adaptation.easy_steps_before_growth = 3;
        analysis.set_increment_adaptation(adaptation);
    }

    // registros
    std::ofstream progress_csv(options.output_dir / "beam_progress.csv");
    progress_csv << std::setprecision(10);
    write_row_header(progress_csv);
    std::vector<BeamRow> rows;

    // ── VTK: secuencia de evolucion (frame en filas aceptadas) ─────────
    const std::filesystem::path vtk_dir = options.output_dir / "vtk";
    std::vector<std::pair<double, std::string>> vtk_frames_mesh;
    std::vector<std::pair<double, std::string>> vtk_frames_gauss;
    auto rewrite_pvd = [](const std::filesystem::path& path,
                          const std::vector<std::pair<double, std::string>>&
                              frames) {
        std::ofstream pvd(path);
        pvd << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"Collection\" version=\"0.1\">\n"
            << "  <Collection>\n";
        for (const auto& [t, file] : frames) {
            pvd << "    <DataSet timestep=\"" << t
                << "\" group=\"\" part=\"0\" file=\"" << file << "\"/>\n";
        }
        pvd << "  </Collection>\n</VTKFile>\n";
    };
    auto write_vtk_frame = [&](std::size_t frame_index,
                               double deflection_mm) {
        std::filesystem::create_directories(vtk_dir);
        std::ostringstream tag;
        tag << "beam_" << std::setw(5) << std::setfill('0') << frame_index;
        fall_n::vtk::VTKModelExporter exporter{model};
        exporter.set_displacement();
        exporter.compute_material_fields();
        const std::string mesh_name = tag.str() + "_mesh.vtu";
        const std::string gauss_name = tag.str() + "_gauss.vtu";
        exporter.write_mesh((vtk_dir / mesh_name).string());
        exporter.write_gauss_points((vtk_dir / gauss_name).string());
        vtk_frames_mesh.emplace_back(deflection_mm, mesh_name);
        vtk_frames_gauss.emplace_back(deflection_mm, gauss_name);
        rewrite_pvd(vtk_dir / "beam_evolution_mesh.pvd", vtk_frames_mesh);
        rewrite_pvd(vtk_dir / "beam_evolution_gauss.pvd", vtk_frames_gauss);
    };

    auto record = [&](BeamRow row) {
        rows.push_back(std::move(row));
        write_row(progress_csv, rows.back());
        progress_csv.flush();
        const std::size_t idx = rows.size() - 1;
        if (options.vtk_every > 0 &&
            idx % static_cast<std::size_t>(options.vtk_every) == 0) {
            write_vtk_frame(idx, rows.back().deflection_mm);
        }
    };
    record(BeamRow{});

    std::vector<std::size_t> support_all = support_a;
    support_all.insert(
        support_all.end(), support_b.begin(), support_b.end());

    auto make_row = [&](int step, double p, const BeamModel& solved) {
        const double deflection_mm = p * options.peak_deflection_mm;
        const double load_mn = sum_internal_force_component(
            solved, support_all, 1);
        double max_steel = 0.0;
        double max_damage = 0.0;
        double max_damage_top = 0.0;
        double max_damage_mid = 0.0;
        double max_damage_bot = 0.0;
        int damaged = 0;
        for (std::size_t e = 0; e < reinforced.rebar_range.first; ++e) {
            const int ey = (static_cast<int>(e) / grid.nx) % grid.ny;
            const double cy = 0.5 * (grid.y(grid.step * ey) +
                                     grid.y(grid.step * (ey + 1)));
            double band_max = 0.0;
            for (const auto& snapshot :
                 solved.elements()[e].material_point_snapshots()) {
                // G1 (auditoria KoBathe): el estado KoBathe no expone
                // `damage`; equivalente = crack_strain_max_1 / eps_tu
                // (exacto bajo damage-secant). La banda ciclica sigue por
                // su campo `damage` — bit-identica.
                double d = 0.0;
                if (snapshot.damage.has_value()) {
                    d = *snapshot.damage;
                } else if (snapshot.crack_strain_max_1.has_value()) {
                    const double eps_tu =
                        2.0 * options.fracture_energy_nmm /
                        std::max(ft_mpa * options.characteristic_length_mm,
                                 1.0e-12);
                    d = std::clamp(*snapshot.crack_strain_max_1 /
                                       std::max(eps_tu, 1.0e-12),
                                   0.0, 1.0);
                } else {
                    continue;
                }
                max_damage = std::max(max_damage, d);
                band_max = std::max(band_max, d);
                if (d > 1.0e-6) {
                    ++damaged;
                }
            }
            if (cy > sp.h_m / 6.0) {
                max_damage_top = std::max(max_damage_top, band_max);
            } else if (cy < -sp.h_m / 6.0) {
                max_damage_bot = std::max(max_damage_bot, band_max);
            } else {
                max_damage_mid = std::max(max_damage_mid, band_max);
            }
        }
        for (std::size_t e = reinforced.rebar_range.first;
             e < reinforced.embedded_rebar_range.last;
             ++e) {
            for (const auto& gp :
                 solved.elements()[e].collect_gauss_fields(
                     solved.state_vector())) {
                max_steel = std::max(max_steel, std::abs(gp.stress[0]));
            }
        }
        for (std::size_t e = bridge_first; e < bridge_last; ++e) {
            for (const auto& gp :
                 solved.elements()[e].collect_gauss_fields(
                     solved.state_vector())) {
                max_steel = std::max(max_steel, std::abs(gp.stress[0]));
            }
        }
        const auto& diagnostics =
            analysis.last_increment_step_diagnostics();
        return BeamRow{
            .step = step,
            .p = p,
            .deflection_mm = deflection_mm,
            .load_mn = load_mn,
            .max_abs_steel_stress_mpa = max_steel,
            .max_host_damage = max_damage,
            .damaged_host_points = damaged,
            .accepted_substeps = diagnostics.accepted_substep_count,
            .total_newton_iterations =
                diagnostics.total_newton_iterations,
            .failed_attempts = diagnostics.failed_attempt_count,
            .max_bisection_level = diagnostics.max_bisection_level,
            .residual_norm = diagnostics.last_function_norm,
            .solver_profile_label =
                diagnostics.last_solver_profile_label,
            .max_damage_top_third = max_damage_top,
            .max_damage_mid_third = max_damage_mid,
            .max_damage_bottom_third = max_damage_bot};
    };

    BeamRow mixed_candidate{};
    BeamRow lm_candidate{};
    const std::string continuation = [&] {
        std::string token = normalized_token(options.continuation);
        if (token == "lm") {   // alias corto de regularized-newton
            token = "regularized-newton";
        }
        if (token == "dynamic" || token == "qsd") {   // alias
            token = "quasistatic-dynamic";
        }
        return token;
    }();
    if (continuation == "mixed-arc-length") {
        analysis.set_step_callback(
            [&](int step, double p, const BeamModel& solved) {
                mixed_candidate = make_row(step, p, solved);
            });
    } else if (continuation == "regularized-newton") {
        // accept_external_solution_step dispara este callback en CADA
        // advance_to del LM, incluidos los pasos que el cutback revierte:
        // se captura el candidato y solo se registra al aceptar el paso.
        analysis.set_step_callback(
            [&](int step, double p, const BeamModel& solved) {
                lm_candidate = make_row(step, p, solved);
            });
    } else {
        analysis.set_step_callback(
            [&](int step, double p, const BeamModel& solved) {
                record(make_row(step, p, solved));
            });
    }

    // Deflexion impuesta en la linea de carga para el progreso p in [0,1]:
    // compartida por el control cuasi-estatico y por la prescripcion
    // temporal de la continuacion quasistatic-dynamic.
    auto apply_load_line_deflection =
        [&load_line, &options](double p, BeamModel* model_ptr) {
            const double deflection_m =
                -p * options.peak_deflection_mm / 1000.0;
            for (const auto n : load_line) {
                model_ptr->set_imposed_value_unassembled(
                    n, 1, deflection_m);
            }
            model_ptr->finalize_imposed_solution();
        };
    auto scheme = fall_n::make_control(
        [&apply_load_line_deflection](
            double p, Vec f_full, Vec f_ext, BeamModel* model_ptr) {
            VecCopy(f_full, f_ext);
            apply_load_line_deflection(p, model_ptr);
        });

    bool ok = false;
    fall_n::MixedControlArcLengthResult mixed_result{};
    // contabilidad de la continuacion regularized-newton (para el manifiesto)
    struct RegularizedNewtonStats {
        bool completed{false};
        int accepted_steps{0};
        int cutbacks{0};
        int total_iterations{0};
        double final_mu{0.0};
        double final_p{0.0};
        std::string abort_note;
    } lm_stats{};
    // contabilidad de la continuacion quasistatic-dynamic (manifiesto)
    struct QuasistaticDynamicStats {
        bool completed{false};
        int accepted_steps{0};
        int failed_attempts{0};
        int cutbacks{0};
        int total_iterations{0};
        double ramp_seconds{0.0};
        double dt_nominal{0.0};
        double dt_min{0.0};
        double f1_estimate_hz{0.0};
        double f1_hz{0.0};
        double f2_hz{0.0};
        double alpha_m{0.0};
        double beta_k{0.0};
        std::string damping_source;
        std::string integrator;
        double final_time{0.0};
        double final_p{0.0};
        double final_kinetic_energy{0.0};
        double external_work{0.0};
        double final_kinetic_to_work_ratio{0.0};
        double max_kinetic_to_work_ratio{0.0};
        std::string abort_note;
    } qsd_stats{};
    const auto tic = std::chrono::steady_clock::now();
    if (continuation == "fixed-increment") {
        ok = analysis.solve_incremental(
            steps,
            std::max(options.max_bisections, 0),
            scheme);
    } else if (continuation == "mixed-arc-length") {
        const double nominal = 1.0 / static_cast<double>(steps);
        analysis.begin_incremental(
            steps,
            std::max(options.max_bisections, 0),
            std::move(scheme));
        analysis.set_increment_size(nominal);
        auto sample = [&]() {
            const auto& row =
                mixed_candidate.step > 0 ? mixed_candidate : rows.back();
            return fall_n::MixedControlArcLengthObservation{
                .control = row.deflection_mm,
                .reaction = row.load_mn,
                .internal = row.max_host_damage};
        };
        mixed_result = fall_n::run_mixed_control_arc_length_continuation(
            analysis,
            sample,
            fall_n::MixedControlArcLengthSettings{
                .target_p = 1.0,
                .initial_increment = nominal,
                .min_increment = nominal / 2048.0,
                .max_increment = nominal,
                .target_arc_length = options.mixed_arc_target,
                .reject_arc_length_factor = 1.5,
                .max_cutbacks_per_step =
                    std::max(options.max_bisections, 0),
                .max_total_steps = std::max(steps * 4096, 1),
                .guard_points = [&]() {
                    std::vector<double> points;
                    for (int i = 1; i <= steps; ++i) {
                        points.push_back(
                            static_cast<double>(i) /
                            static_cast<double>(steps));
                    }
                    return points;
                }(),
                .scales = {
                    .control = options.peak_deflection_mm,
                    .reaction = options.mixed_arc_reaction_scale_mn,
                    .internal = 1.0},
                .weights = {
                    .control = 1.0,
                    .reaction = 1.0,
                    .internal = options.mixed_arc_damage_weight}},
            [&](const fall_n::MixedControlArcLengthStepRecord&) {
                record(mixed_candidate);
            });
        ok = mixed_result.completed();
    } else if (continuation == "regularized-newton") {
        // ── Continuacion NEWTON REGULARIZADO (Levenberg-Marquardt) ────────
        //  (K + mu*I) du = -R con mu adaptativo sobre las costuras de
        //  NLAnalysis (evaluate_residual_at / evaluate_tangent_at /
        //  accept_external_solution_step), como en el baseline de columna
        //  (KOBATHE_LMNEWTON). Sin deflacion, sin TAO, sin proximal.
        //  El solver comitea INCONDICIONALMENTE en advance_to (tambien un
        //  paso no convergido), asi que el cutback restaura el checkpoint
        //  del analisis y el estado del solver y reintenta con la mitad del
        //  incremento hasta el piso nominal/2048 (el mismo del modo
        //  mixed-arc-length); al tocar el piso se aborta y se anota en el
        //  manifiesto. Los puntos i/steps actuan como guardas: un incremento
        //  reducido nunca los salta, y tras converger se duplica hasta el
        //  nominal.
        const double nominal = 1.0 / static_cast<double>(steps);
        const double min_increment = nominal / 2048.0;
        analysis.begin_incremental(
            steps,
            std::max(options.max_bisections, 0),
            std::move(scheme));
        const fall_n::LevenbergMarquardt lm_reg{
            .mu0 = options.lm_mu0,
            .grow = 4.0,
            .drop = 0.3,
            .mu_min = 0.0};
        const fall_n::RegularizedNewtonConfig lm_cfg{
            .max_newton = std::max(options.lm_max_newton, 1),
            .tol_abs = options.lm_tol_abs,
            .tol_rel = options.lm_tol_rel,
            .mu_max_frac = options.lm_mu_max_frac,
            .stag_max = 12,
            .accept_floor = 1.0e-5,
            .secant_predictor = true,
            .secant_max_scale = 4.0,
            .energy_linesearch = false,
            .linesearch_max_backtracks = 4,
            .proximal_frac = 0.0};
        fall_n::RegularizedNewtonContinuation<
            fall_n::NLAnalysisEnergyBackend<BeamAnalysis>,
            fall_n::LevenbergMarquardt,
            fall_n::NoDeflation>
            solver{fall_n::NLAnalysisEnergyBackend<BeamAnalysis>{analysis},
                   lm_cfg,
                   lm_reg};
        double p_done = 0.0;
        double dp = nominal;
        int guard_index = 1;          // proxima guarda i/steps
        int failed_since_accept = 0;  // cutbacks del paso en curso
        while (p_done < 1.0 - 1.0e-12) {
            const double guard = std::min(
                1.0,
                static_cast<double>(guard_index) /
                    static_cast<double>(steps));
            const double p_try = std::min(p_done + dp, guard);
            const auto analysis_checkpoint = analysis.capture_checkpoint();
            const auto solver_state = solver.capture_state();
            const auto res = solver.advance_to(p_try);
            lm_stats.total_iterations += res.iterations;
            if (res.converged) {
                p_done = p_try;
                if (p_try >= guard - 1.0e-12) {
                    ++guard_index;
                }
                ++lm_stats.accepted_steps;
                lm_stats.final_mu = res.mu_final;
                // El callback ya capturo el censo del modelo comiteado
                // (guarda contra un candidato rancio si no disparo); se
                // completan los campos del solver que accept deja por
                // defecto en el diagnostico.
                BeamRow row =
                    std::abs(lm_candidate.p - p_try) <= 1.0e-12
                        ? lm_candidate
                        : make_row(lm_stats.accepted_steps, p_try, model);
                row.total_newton_iterations = res.iterations;
                row.failed_attempts = failed_since_accept;
                row.max_bisection_level = static_cast<int>(
                    std::lround(std::log2(nominal / dp)));
                row.residual_norm = res.residual;
                row.solver_profile_label = "regularized_newton_lm";
                record(row);
                failed_since_accept = 0;
                dp = std::min(nominal, 2.0 * dp);
                continue;
            }
            analysis.restore_checkpoint(analysis_checkpoint);
            solver.restore_state(solver_state);
            ++lm_stats.cutbacks;
            ++failed_since_accept;
            dp *= 0.5;
            std::cerr << "[lm] p=" << p_try << " NO-CONV (it="
                      << res.iterations << " mu=" << res.mu_final
                      << " |R|=" << res.residual << ") -> cutback dp="
                      << dp << "\n";
            if (dp < min_increment) {
                std::ostringstream note;
                note << std::setprecision(10)
                     << "increment floor nominal/2048 reached at p="
                     << p_done << " (dp=" << dp << ", cutbacks="
                     << lm_stats.cutbacks << ")";
                lm_stats.abort_note = note.str();
                std::cerr << "[lm] ABORT: " << lm_stats.abort_note << "\n";
                break;
            }
        }
        lm_stats.completed = p_done >= 1.0 - 1.0e-12;
        lm_stats.final_p = p_done;
        std::cerr << "[lm] DONE accepted=" << lm_stats.accepted_steps
                  << " cutbacks=" << lm_stats.cutbacks
                  << " iters=" << lm_stats.total_iterations
                  << " mu_final=" << lm_stats.final_mu
                  << " completed=" << (lm_stats.completed ? 1 : 0) << "\n";
        ok = lm_stats.completed;
    } else if (continuation == "quasistatic-dynamic") {
        // ── Continuacion CUASI-ESTATICA DINAMICA (Ko & Bathe, C&S 321, 2026) ─
        //  La deflexion de centro de luz se impone como funcion del tiempo,
        //  rampa lineal 0 -> peak en T segundos, y el sistema
        //  M·ü + C·u̇ + f_int(u) = 0 (solo Dirichlet, sin cargas externas)
        //  se integra con el TS alpha2 de PETSc a traves de DynamicAnalysis.
        //  La inercia, el amortiguamiento de Rayleigh y la disipacion
        //  algoritmica (rho_inf < 1) dan al residuo un camino fisico de
        //  relajacion para atravesar las formaciones de fisuras en cadena en
        //  las que el Newton cuasi-estatico se estanca. Cuan cuasi-estatico
        //  es el recorrido se audita con la energia cinetica frente al
        //  trabajo externo acumulado (beam_dynamic.csv y manifiesto).
        //
        //  Cableado de la deflexion impuesta: DynamicAnalysis suma el vector
        //  imposed_solution del modelo al estado local en cada evaluacion de
        //  residuo/jacobiano y antes llama al evaluador prescrito con el
        //  tiempo de la etapa (t_{n+alpha_f} en alpha2, coherente con la
        //  interpolacion del metodo), asi que basta reutilizar
        //  apply_load_line_deflection(t/T). Los apoyos conservan sus
        //  fijaciones estaticas. Los DOF impuestos no viven en el vector
        //  global de PETSc, de modo que los acoplamientos M_fc·ü_D y C_fc·u̇_D
        //  no entran en el residuo: con rampa lineal ü_D = 0 y el segundo vale
        //  beta_K·K_fc·u̇_D, equivalente a un error de desplazamiento
        //  beta_K·u̇_D (~1e-8 m a 1 mm/s), despreciable.
        //
        //  Semantica de fallo: TS marca TS_DIVERGED_NONLINEAR_SOLVE al primer
        //  fallo del SNES (max_snes_failures = 1) y, con
        //  TSSetErrorIfStepFails(false), step() devuelve false sin lanzar. El
        //  driver restaura el checkpoint de DynamicAnalysis (historial de
        //  material, U, V, tiempo y reinicio del integrador, que recomputa la
        //  aceleracion inicial con dos medios pasos de Euler implicito),
        //  escala la escalera de perfiles SNES y, agotada, corta dt a la
        //  mitad hasta dt_nominal/2^max_bisections; al tocar el piso aborta
        //  con nota en el manifiesto. Las guardas i·T/steps nunca se saltan
        //  (un paso reducido se recorta para caer sobre ellas) y tras cada
        //  paso aceptado dt se duplica hasta el nominal. Las tolerancias del
        //  SNES son las del perfil; la aceptacion de residuo pequeno del
        //  cuasi-estatico no se aplica aqui (TS rechaza toda divergencia).
        using BeamDynamics = fall_n::DynamicAnalysis<
            fall_n::mat::ThreeDimensionalMaterial,
            KinematicPolicy,
            3,
            MultiElementPolicy>;
        if (!(options.dyn_ramp_seconds > 0.0)) {
            throw std::invalid_argument("--dyn-ramp-seconds must be > 0.");
        }
        if (!(options.dyn_density > 0.0)) {
            throw std::invalid_argument("--dyn-density must be > 0.");
        }
        BeamDynamics dynamics{&model};
        dynamics.set_internal_residual_hook(coupling_residual_hook);
        dynamics.set_internal_jacobian_hook(coupling_jacobian_hook);

        // masa: hormigon en el solido (ShiftedHeavisideSolidElement, masa
        // consistente), acero en barras y estribos; los puentes XFEM no
        // aportan masa.
        dynamics.set_density(options.dyn_density);
        for (std::size_t e = reinforced.rebar_range.first;
             e < reinforced.rebar_range.last;
             ++e) {
            model.elements()[e].set_density(options.dyn_steel_density);
        }
        for (std::size_t e = reinforced.embedded_rebar_range.first;
             e < reinforced.embedded_rebar_range.last;
             ++e) {
            model.elements()[e].set_density(options.dyn_steel_density);
        }

        // amortiguamiento de Rayleigh: xi en (f1, f2). f1 se estima con el
        // primer modo de flexion de la viga simplemente apoyada de seccion
        // bruta (sin acero, sin fisurar): omega1 = (pi/L)^2 sqrt(EI/(rho A)).
        const double gross_area = sp.b_m * sp.h_m;
        const double gross_inertia = sp.b_m * std::pow(sp.h_m, 3) / 12.0;
        const double omega1_estimate =
            std::pow(std::numbers::pi / sp.span_m, 2) *
            std::sqrt(ec_mpa * gross_inertia /
                      (options.dyn_density * gross_area));
        qsd_stats.f1_estimate_hz = omega1_estimate / (2.0 * std::numbers::pi);
        qsd_stats.f1_hz = std::isfinite(options.dyn_rayleigh_f1_hz)
            ? options.dyn_rayleigh_f1_hz
            : qsd_stats.f1_estimate_hz;
        qsd_stats.f2_hz = std::isfinite(options.dyn_rayleigh_f2_hz)
            ? options.dyn_rayleigh_f2_hz
            : 10.0 * qsd_stats.f1_hz;
        const bool explicit_alpha = std::isfinite(options.dyn_rayleigh_alpha_m);
        const bool explicit_beta = std::isfinite(options.dyn_rayleigh_beta_k);
        if (explicit_alpha != explicit_beta) {
            throw std::invalid_argument(
                "--dyn-rayleigh-alpha-m and --dyn-rayleigh-beta-k must be "
                "given together.");
        }
        if (explicit_alpha) {
            qsd_stats.alpha_m = options.dyn_rayleigh_alpha_m;
            qsd_stats.beta_k = options.dyn_rayleigh_beta_k;
            qsd_stats.damping_source = "explicit-alpha-beta";
        } else {
            if (!(qsd_stats.f1_hz > 0.0) || !(qsd_stats.f2_hz > 0.0) ||
                options.dyn_rayleigh_xi < 0.0) {
                throw std::invalid_argument(
                    "Rayleigh damping needs f1 > 0, f2 > 0 and xi >= 0.");
            }
            const double omega1 = 2.0 * std::numbers::pi * qsd_stats.f1_hz;
            const double omega2 = 2.0 * std::numbers::pi * qsd_stats.f2_hz;
            qsd_stats.alpha_m = 2.0 * options.dyn_rayleigh_xi * omega1 *
                                omega2 / (omega1 + omega2);
            qsd_stats.beta_k =
                2.0 * options.dyn_rayleigh_xi / (omega1 + omega2);
            qsd_stats.damping_source = "xi-f1-f2";
        }
        dynamics.set_rayleigh_damping(qsd_stats.alpha_m, qsd_stats.beta_k);
        std::cerr << std::setprecision(6)
                  << "[qsd] f1 estimate = " << qsd_stats.f1_estimate_hz
                  << " Hz (E=" << ec_mpa << " MPa, I=" << gross_inertia
                  << " m^4, L=" << sp.span_m << " m, rho*A="
                  << options.dyn_density * gross_area
                  << " MN*s^2/m^2); Rayleigh xi=" << options.dyn_rayleigh_xi
                  << " f1=" << qsd_stats.f1_hz << " f2=" << qsd_stats.f2_hz
                  << " -> alpha_M=" << qsd_stats.alpha_m
                  << " 1/s, beta_K=" << qsd_stats.beta_k << " s ("
                  << qsd_stats.damping_source << ")\n";

        // integrador: alpha2 (Chung-Hulbert, rho_inf) o Newmark de
        // aceleracion media (beta 1/4, gamma 1/2 = alpha2 con
        // alpha_m = alpha_f = 1, sin disipacion algoritmica; rho_inf no
        // aplica). PETSc no trae un TS Newmark propio.
        TS ts = dynamics.get_ts();
        qsd_stats.integrator = normalized_token(options.dyn_integrator);
        if (qsd_stats.integrator == "alpha2") {
            TSAlpha2SetRadius(ts, std::clamp(options.dyn_rho_inf, 0.0, 1.0));
        } else if (qsd_stats.integrator == "newmark") {
            TSAlpha2SetParams(ts, 1.0, 1.0, 0.5, 0.25);
        } else {
            throw std::invalid_argument(
                "--dyn-integrator must be alpha2|newmark");
        }
        {
            TSAdapt adapt = nullptr;
            TSGetAdapt(ts, &adapt);
            TSAdaptSetType(adapt, TSADAPTNONE);   // dt lo gobierna el driver
        }
        TSSetExactFinalTime(ts, TS_EXACTFINALTIME_MATCHSTEP);
        TSSetMaxSNESFailures(ts, 1);            // cada fallo aflora al driver
        TSSetErrorIfStepFails(ts, PETSC_FALSE); // step() devuelve false
        dynamics.set_nonlinear_solve_profiles(solve_profiles);
        // el commit del historial se hace en el driver, en t_{n+1} y con
        // u_D(t_{n+1}) (el post-paso interno lo haria con u_D de la etapa).
        dynamics.set_auto_commit(false);

        const double ramp_seconds = options.dyn_ramp_seconds;
        auto ramp_progress = [ramp_seconds](double t) {
            return std::clamp(t / ramp_seconds, 0.0, 1.0);
        };
        dynamics.set_prescribed_function([&](double t) {
            apply_load_line_deflection(ramp_progress(t), &model);
        });
        dynamics.setup();

        const double guard_dt = ramp_seconds / static_cast<double>(steps);
        const double dt_nominal =
            (std::isfinite(options.dyn_dt) && options.dyn_dt > 0.0)
                ? options.dyn_dt
                : guard_dt;
        const double dt_min =
            dt_nominal / std::pow(2.0, std::max(options.max_bisections, 0));
        qsd_stats.ramp_seconds = ramp_seconds;
        qsd_stats.dt_nominal = dt_nominal;
        qsd_stats.dt_min = dt_min;
        dynamics.set_time_step(dt_nominal);

        std::ofstream dynamic_csv(options.output_dir / "beam_dynamic.csv");
        dynamic_csv << std::setprecision(12)
                    << "step,time_s,p,deflection_mm,reaction_mn,"
                       "kinetic_energy,velocity_norm,newton_iterations,"
                       "external_work_mnm,kinetic_over_work,dt_s,"
                       "failed_attempts,solver_profile_label\n";

        SNES ts_snes = nullptr;
        TSGetSNES(ts, &ts_snes);
        auto snes_iterations_total = [&]() {
            PetscInt n = 0;
            TSGetSNESIterations(ts, &n);
            return static_cast<int>(n);
        };
        auto last_residual_norm = [&]() {
            Vec residual = nullptr;
            SNESGetFunction(ts_snes, &residual, nullptr, nullptr);
            PetscReal norm = 0.0;
            if (residual != nullptr) {
                VecNorm(residual, NORM_2, &norm);
            }
            return static_cast<double>(norm);
        };
        const std::size_t profile_count = std::max<std::size_t>(
            dynamics.nonlinear_solve_profiles().size(), 1);

        const double t_tol = 1.0e-9 * ramp_seconds;
        double t_done = 0.0;
        double dt = dt_nominal;
        int guard_index = 1;
        std::size_t profile_index = 0;
        int failed_since_accept = 0;
        int iterations_since_accept = 0;
        int iterations_mark = snes_iterations_total();
        double prev_deflection_m = 0.0;
        double prev_load_mn = rows.back().load_mn;
        double external_work = 0.0;
        while (t_done < ramp_seconds - t_tol) {
            const double guard = std::min(
                ramp_seconds, static_cast<double>(guard_index) * guard_dt);
            const double dt_try = std::min(dt, guard - t_done);
            const auto checkpoint = dynamics.capture_checkpoint();
            dynamics.set_active_nonlinear_solve_profile_index(profile_index);
            dynamics.set_time_step(dt_try);
            const bool converged = dynamics.step();
            const int iterations_now = snes_iterations_total();
            const int attempt_iterations = iterations_now - iterations_mark;
            iterations_since_accept += attempt_iterations;
            qsd_stats.total_iterations += attempt_iterations;
            iterations_mark = iterations_now;
            if (converged) {
                t_done = dynamics.current_time();
                const bool at_guard = t_done >= guard - t_tol;
                const double p_row = std::min(
                    at_guard ? guard / ramp_seconds : t_done / ramp_seconds,
                    1.0);
                // estado coherente en t_{n+1}: u_D(t_{n+1}) + commit
                apply_load_line_deflection(p_row, &model);
                dynamics.commit_trial_state();
                ++qsd_stats.accepted_steps;
                BeamRow row = make_row(qsd_stats.accepted_steps, p_row, model);
                row.accepted_substeps = 1;
                row.total_newton_iterations = iterations_since_accept;
                row.failed_attempts = failed_since_accept;
                row.max_bisection_level = static_cast<int>(
                    std::lround(std::log2(dt_nominal / dt)));
                row.residual_norm = last_residual_norm();
                row.solver_profile_label =
                    dynamics.active_nonlinear_solve_profile().label;
                record(row);
                // auditoria cuasi-estatica: W_ext = integral de la reaccion
                // por el incremento de deflexion (trapecio) frente a la
                // energia cinetica 1/2 v^T M v (ambas en MN*m).
                const double deflection_m =
                    -p_row * options.peak_deflection_mm / 1000.0;
                external_work += 0.5 * (prev_load_mn + row.load_mn) *
                                 (deflection_m - prev_deflection_m);
                prev_load_mn = row.load_mn;
                prev_deflection_m = deflection_m;
                const double kinetic = dynamics.kinetic_energy();
                const double ratio =
                    std::abs(external_work) > 0.0
                        ? kinetic / std::abs(external_work)
                        : 0.0;
                qsd_stats.max_kinetic_to_work_ratio =
                    std::max(qsd_stats.max_kinetic_to_work_ratio, ratio);
                dynamic_csv << qsd_stats.accepted_steps << ',' << t_done
                            << ',' << p_row << ',' << row.deflection_mm
                            << ',' << row.load_mn << ',' << kinetic << ','
                            << dynamics.velocity_norm() << ','
                            << iterations_since_accept << ','
                            << external_work << ',' << ratio << ','
                            << dt_try << ',' << failed_since_accept << ','
                            << row.solver_profile_label << '\n';
                dynamic_csv.flush();
                std::cerr << "[qsd] t=" << t_done << " s p=" << p_row
                          << " V=" << row.load_mn * 1.0e3 << " kN ke/W="
                          << ratio << " its=" << iterations_since_accept
                          << " dt=" << dt_try << " ("
                          << row.solver_profile_label << ")\n";
                if (at_guard) {
                    ++guard_index;
                }
                iterations_since_accept = 0;
                failed_since_accept = 0;
                profile_index = 0;
                dt = std::min(dt_nominal, 2.0 * dt);
                continue;
            }
            // diagnostico del intento fallido ANTES de restaurar (el SNES
            // conserva la razon, el iterado y el residuo del ultimo solve).
            const std::string failure_note = [&]() {
                SNESConvergedReason snes_reason = SNES_CONVERGED_ITERATING;
                PetscInt snes_its = 0;
                SNESGetConvergedReason(ts_snes, &snes_reason);
                SNESGetIterationNumber(ts_snes, &snes_its);
                TSConvergedReason ts_reason = TS_CONVERGED_ITERATING;
                TSGetConvergedReason(ts, &ts_reason);
                std::ostringstream text;
                text << "snes=" << SNESConvergedReasons[snes_reason]
                     << " its=" << snes_its << " (attempt " << attempt_iterations
                     << ") |F|=" << last_residual_norm()
                     << " ts=" << TSConvergedReasons[ts_reason];
                return text.str();
            }();
            dynamics.restore_checkpoint(checkpoint);
            ++failed_since_accept;
            ++qsd_stats.failed_attempts;
            if (profile_index + 1 < profile_count) {
                ++profile_index;
                std::cerr << "[qsd] t=" << t_done << " dt=" << dt_try
                          << " NO-CONV [" << failure_note << "] -> perfil "
                          << profile_index << "\n";
                continue;
            }
            profile_index = 0;
            dt *= 0.5;
            ++qsd_stats.cutbacks;
            std::cerr << "[qsd] t=" << t_done << " dt=" << dt_try
                      << " NO-CONV [" << failure_note
                      << "] (ladder agotada) -> cutback dt=" << dt << "\n";
            if (dt < dt_min) {
                std::ostringstream note;
                note << std::setprecision(10)
                     << "time-step floor dt_nominal/2^" << options.max_bisections
                     << " reached at t=" << t_done << " s (p="
                     << t_done / ramp_seconds << ", dt=" << dt
                     << ", cutbacks=" << qsd_stats.cutbacks << ")";
                qsd_stats.abort_note = note.str();
                std::cerr << "[qsd] ABORT: " << qsd_stats.abort_note << "\n";
                break;
            }
        }
        qsd_stats.completed = t_done >= ramp_seconds - t_tol;
        qsd_stats.final_time = t_done;
        qsd_stats.final_p = std::min(t_done / ramp_seconds, 1.0);
        qsd_stats.final_kinetic_energy = dynamics.kinetic_energy();
        qsd_stats.external_work = external_work;
        qsd_stats.final_kinetic_to_work_ratio =
            std::abs(external_work) > 0.0
                ? qsd_stats.final_kinetic_energy / std::abs(external_work)
                : 0.0;
        std::cerr << "[qsd] DONE accepted=" << qsd_stats.accepted_steps
                  << " failed=" << qsd_stats.failed_attempts
                  << " cutbacks=" << qsd_stats.cutbacks
                  << " iters=" << qsd_stats.total_iterations
                  << " t=" << t_done << "/" << ramp_seconds
                  << " s | kinetic/work final="
                  << qsd_stats.final_kinetic_to_work_ratio
                  << " max=" << qsd_stats.max_kinetic_to_work_ratio
                  << " (W_ext=" << external_work << " MN*m)"
                  << " completed=" << (qsd_stats.completed ? 1 : 0) << "\n";
        ok = qsd_stats.completed;
    } else {
        throw std::invalid_argument(
            "Unsupported continuation: " + continuation);
    }
    const auto toc = std::chrono::steady_clock::now();
    const double wall_s =
        std::chrono::duration<double>(toc - tic).count();

    // hysteresis final + manifiesto
    {
        std::ofstream hysteresis(
            options.output_dir / "beam_hysteresis.csv");
        hysteresis << std::setprecision(10);
        write_row_header(hysteresis);
        for (const auto& r : rows) {
            write_row(hysteresis, r);
        }
    }
    {
        const auto& diagnostics =
            analysis.last_increment_step_diagnostics();
        std::ofstream manifest(options.output_dir / "beam_manifest.json");
        manifest << std::setprecision(12) << "{\n"
                 << "  \"driver_kind\": \"bresler_scordelis_three_point_beam\",\n"
                 << "  \"specimen\": \"" << sp.name << "\",\n"
                 << "  \"status\": \"" << (ok ? "completed" : "aborted")
                 << "\",\n"
                 << "  \"span_m\": " << sp.span_m << ",\n"
                 << "  \"section_b_m\": " << sp.b_m << ",\n"
                 << "  \"section_h_m\": " << sp.h_m << ",\n"
                 << "  \"fpc_mpa\": " << sp.fpc_mpa << ",\n"
                 << "  \"fy_long_mpa\": " << sp.fy_long_mpa << ",\n"
                 << "  \"bar_count\": " << rebar.bars.size() << ",\n"
                 << "  \"stirrup_loops\": "
                 << (use_stirrups ? embedded.polylines.size() : 0) << ",\n"
                 << "  \"crack_plane_count\": " << crack_planes.size()
                 << ",\n"
                 << "  \"bridge_element_count\": "
                 << (bridge_last - bridge_first) << ",\n"
                 << "  \"mesh\": \"" << options.hex_order << " "
                 << options.nx << "x" << options.ny << "x" << options.nz
                 << "\",\n"
                 << "  \"element_count\": " << domain.num_cells()
                 << ",\n"
                 << "  \"node_count\": " << domain.num_nodes() << ",\n"
                 << "  \"continuation\": \"" << continuation << "\",\n";
        if (continuation == "regularized-newton") {
            manifest << "  \"regularized_newton\": {\n"
                     << "    \"completed\": "
                     << (lm_stats.completed ? "true" : "false") << ",\n"
                     << "    \"accepted_steps\": " << lm_stats.accepted_steps
                     << ",\n"
                     << "    \"cutbacks\": " << lm_stats.cutbacks << ",\n"
                     << "    \"total_iterations\": "
                     << lm_stats.total_iterations << ",\n"
                     << "    \"final_mu\": " << lm_stats.final_mu << ",\n"
                     << "    \"final_p\": " << lm_stats.final_p << ",\n"
                     << "    \"min_increment\": "
                     << 1.0 / static_cast<double>(steps) / 2048.0 << ",\n"
                     << "    \"mu0\": " << options.lm_mu0 << ",\n"
                     << "    \"mu_max_frac\": " << options.lm_mu_max_frac
                     << ",\n"
                     << "    \"max_newton\": " << options.lm_max_newton
                     << ",\n"
                     << "    \"tol_abs\": " << options.lm_tol_abs << ",\n"
                     << "    \"tol_rel\": " << options.lm_tol_rel << ",\n"
                     << "    \"abort_note\": \"" << lm_stats.abort_note
                     << "\"\n"
                     << "  },\n";
        }
        if (continuation == "quasistatic-dynamic") {
            manifest << "  \"quasistatic_dynamic\": {\n"
                     << "    \"completed\": "
                     << (qsd_stats.completed ? "true" : "false") << ",\n"
                     << "    \"ramp_seconds\": " << qsd_stats.ramp_seconds
                     << ",\n"
                     << "    \"dt_nominal_s\": " << qsd_stats.dt_nominal
                     << ",\n"
                     << "    \"dt_min_s\": " << qsd_stats.dt_min << ",\n"
                     << "    \"density_mn_s2_m4\": " << options.dyn_density
                     << ",\n"
                     << "    \"steel_density_mn_s2_m4\": "
                     << options.dyn_steel_density << ",\n"
                     << "    \"rayleigh_xi\": " << options.dyn_rayleigh_xi
                     << ",\n"
                     << "    \"rayleigh_f1_estimate_hz\": "
                     << qsd_stats.f1_estimate_hz << ",\n"
                     << "    \"rayleigh_f1_hz\": " << qsd_stats.f1_hz << ",\n"
                     << "    \"rayleigh_f2_hz\": " << qsd_stats.f2_hz << ",\n"
                     << "    \"rayleigh_alpha_m\": " << qsd_stats.alpha_m
                     << ",\n"
                     << "    \"rayleigh_beta_k\": " << qsd_stats.beta_k
                     << ",\n"
                     << "    \"damping_source\": \""
                     << qsd_stats.damping_source << "\",\n"
                     << "    \"rho_inf\": " << options.dyn_rho_inf << ",\n"
                     << "    \"integrator\": \"" << qsd_stats.integrator
                     << "\",\n"
                     << "    \"accepted_steps\": " << qsd_stats.accepted_steps
                     << ",\n"
                     << "    \"failed_attempts\": "
                     << qsd_stats.failed_attempts << ",\n"
                     << "    \"cutbacks\": " << qsd_stats.cutbacks << ",\n"
                     << "    \"total_newton_iterations\": "
                     << qsd_stats.total_iterations << ",\n"
                     << "    \"final_time_s\": " << qsd_stats.final_time
                     << ",\n"
                     << "    \"final_p\": " << qsd_stats.final_p << ",\n"
                     << "    \"final_kinetic_energy_mnm\": "
                     << qsd_stats.final_kinetic_energy << ",\n"
                     << "    \"external_work_mnm\": "
                     << qsd_stats.external_work << ",\n"
                     << "    \"final_kinetic_to_work_ratio\": "
                     << qsd_stats.final_kinetic_to_work_ratio << ",\n"
                     << "    \"max_kinetic_to_work_ratio\": "
                     << qsd_stats.max_kinetic_to_work_ratio << ",\n"
                     << "    \"abort_note\": \"" << qsd_stats.abort_note
                     << "\"\n"
                     << "  },\n";
        }
        manifest << "  \"accepted_substeps\": "
                 << diagnostics.accepted_substep_count << ",\n"
                 << "  \"total_newton_iterations\": "
                 << diagnostics.total_newton_iterations << ",\n"
                 << "  \"failed_attempts\": "
                 << diagnostics.failed_attempt_count << ",\n"
                 << "  \"max_bisection_level\": "
                 << diagnostics.max_bisection_level << ",\n"
                 << "  \"wall_seconds\": " << wall_s << ",\n"
                 << "  \"argv\": [";
        // Rutas de Windows: la barra invertida y la comilla se escapan
        // para que el manifiesto sea JSON valido (antes lo rompian).
        for (std::size_t i = 0; i < options.argv_echo.size(); ++i) {
            manifest << (i ? ", " : "") << '"';
            for (const char c : options.argv_echo[i]) {
                if (c == '\\' || c == '"') {
                    manifest << '\\';
                }
                manifest << c;
            }
            manifest << '"';
        }
        manifest << "]\n}\n";
    }

    std::cout << "Beam benchmark " << sp.name << " | status="
              << (ok ? "completed" : "aborted") << " | rows="
              << rows.size() << " | wall=" << wall_s << " s\n";
    return ok ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    int status = 1;
    try {
        const Options options = parse_args(argc, argv);
        status = run_beam_trial<fall_n::kin::Corotational>(options);
    } catch (const std::exception& error) {
        std::cerr << "beam benchmark error: " << error.what() << "\n";
        status = 2;
    }
    PetscFinalize();
    return status;
}
