// =============================================================================
//  main_rc_column_multiscale.cpp
// =============================================================================
//
//  Single RC cantilever column — quasi-static cyclic FE² driver.
//
//  Macro scale : 3.2 m vertical cantilever, 8 two-node Timoshenko beam
//                elements with REDUCED (1-point) integration — the pattern
//                validated in tests/test_timoshenko_cantilever_benchmark.cpp
//                (Test 4: 2-node elements + GaussLegendreCellIntegrator<1>;
//                full 2-point integration shear-locks the linear element,
//                adding a parasitic kGA·l²/12 to EI).  RC fiber section from
//                ReducedRCColumnReferenceSpec (0.25 × 0.25 m, f'c = 30 MPa).
//  Micro scale : one persistent KoBathe RVE (Hex27 + 8 embedded rebar bars)
//                coupled at the BASE element (plastic-hinge region).
//
//  Purpose: probe whether macro/RVE information passing (FE²) smooths the
//  noisy hysteresis loops the monolithic continuum baseline shows at cyclic
//  reversals, and compare the section-force homogenisation operator
//  (boundary reactions vs volume average) as the lever.
//
//  Protocol (mirrors the monolithic reduced-column driver defaults):
//    - constant axial preload of 0.02 MN, equilibrated over 4 steps,
//    - imposed lateral tip displacement cycling ±50/100/150/200 mm,
//      0 → +A → −A → 0 per amplitude in linear segments, 8 steps per
//      segment × substep factor 2  →  4 + 4·3·8·2 = 196 targets.
//
//  Output: <out>/fe2_column_hysteresis.csv
//      step,p,drift_m,base_shear_MN,staggered_iters,macro_converged
//
//  Units: [m, MN, MPa = MN/m²]
//
// =============================================================================

#include "header_files.hh"
#include "src/materials/SubmodelMaterialFactoryDefaults.hh"
#include "src/materials/constitutive_models/non_lineal/CyclicCrackBandConcrete3D.hh"
#include "src/validation/KoBathe3DEnvironmentOptions.hh"
#include "src/validation/ReducedRCColumnProtocolCsv.hh"
#include "src/validation/ReducedRCColumnReferenceSpec.hh"
#include "src/validation/ReducedRCColumnSolveControl.hh"
#include "src/validation/ReducedRCColumnSpecimenPresets.hh"

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <print>
#include <span>
#include <string>
#include <vector>

using namespace fall_n;

// =============================================================================
//  Constants
// =============================================================================
namespace {

[[nodiscard]] bool local_solve_trace_from_environment()
{
    // The library takes the trace as an evolver option; this program keeps
    // the environment switch it was launched with.
    const char* v = std::getenv("FALL_N_LOCAL_SOLVE_LOG");
    return v != nullptr && v[0] == '1';
}

//  Capacidad lateral de referencia del miembro [MN], la meseta del modelo de
//  fibras Timoshenko de la misma columna. Solo se usa para decidir si la
//  tolerancia absoluta local es tan grande que el test no puede fallar.
constexpr double kMemberCapacityGuardMn = 0.0237;

// ── Column geometry / materials ──────────────────────────────────────────────
//  Sourced from a runtime ReducedRCColumnReferenceSpec so the FE² probe can
//  run specimen presets (--specimen thesis|tana90u6|tana90u7|saatu6). The
//  default reproduces the reference monolithic column bit for bit.
static fall_n::validation_reboot::ReducedRCColumnReferenceSpec
    REFERENCE_SPEC{};
static double COL_HEIGHT = 3.2;     // column height [m]
static double COL_B      = 0.25;    // section width  [m]
static double COL_H      = 0.25;    // section height [m]
static double COL_CVR    = 0.03;    // cover [m]
static double COL_BAR    = 0.016;   // longitudinal bar ∅ [m]
static double COL_FPC    = 30.0;    // f'c [MPa]
static double STEEL_E    = 200000.0;
static double STEEL_FY   = 420.0;
static double STEEL_B    = 0.01;
static double NU_RC      = 0.20;

static double EC_COL = 4700.0 * std::sqrt(30.0);
static double GC_COL = EC_COL / (2.0 * (1.0 + 0.20));

static void apply_reference_spec(
    const fall_n::validation_reboot::ReducedRCColumnReferenceSpec& spec)
{
    REFERENCE_SPEC = spec;
    COL_HEIGHT = spec.column_height_m;
    COL_B      = spec.section_b_m;
    COL_H      = spec.section_h_m;
    COL_CVR    = spec.cover_m;
    COL_BAR    = spec.longitudinal_bar_diameter_m;
    COL_FPC    = spec.concrete_fpc_mpa;
    STEEL_E    = spec.steel_E_mpa;
    STEEL_FY   = spec.steel_fy_mpa;
    STEEL_B    = spec.steel_b;
    NU_RC      = spec.concrete_nu;
    EC_COL     = 4700.0 * std::sqrt(COL_FPC);
    GC_COL     = EC_COL / (2.0 * (1.0 + NU_RC));
}

// ── Cyclic protocol (monolithic reduced-column driver defaults) ─────────────
//  STEPS_PER_SEGMENT y la malla del RVE son configurables por CLI
//  (--steps-per-segment, --sub-nx/-ny/-nz) para los estudios de
//  refinamiento temporal y espacial; los conteos derivados se recomputan
//  tras el parseo con recompute_protocol_counts().
static constexpr std::array<double, 4> AMPLITUDES_M{0.050, 0.100, 0.150, 0.200};
static int              STEPS_PER_SEGMENT      = 8;
static constexpr int    SEGMENT_SUBSTEP_FACTOR = 2;   // monolithic default
static constexpr int    AXIAL_PRELOAD_STEPS    = 4;   // monolithic default
static double           AXIAL_COMPRESSION_MN   = 0.02;
static constexpr int    MAX_BISECTIONS         = 8;

//  Optional prescribed displacement history [m] (PEER digitized protocols).
//  When non-empty it replaces the triangular generator sample for sample.
static std::vector<double> PRESCRIBED_HISTORY_M{};

//  12 segments × 8 steps × 2 = 192 lateral targets (+4 preload = 196 total)
static int LATERAL_STEPS = 0;
static int TOTAL_STEPS = 0;

static void recompute_protocol_counts()
{
    if (PRESCRIBED_HISTORY_M.size() >= 2u) {
        LATERAL_STEPS =
            static_cast<int>(PRESCRIBED_HISTORY_M.size()) - 1;
    } else {
        LATERAL_STEPS =
            fall_n::cyclic_step_count(AMPLITUDES_M.size(), STEPS_PER_SEGMENT)
            * SEGMENT_SUBSTEP_FACTOR;
    }
    TOTAL_STEPS = AXIAL_PRELOAD_STEPS + LATERAL_STEPS;
}

// ── RVE mesh (base hinge sub-model) ─────────────────────────────────────────
static int SUB_NX = 2;
static int SUB_NY = 2;
static int SUB_NZ = 4;
//  Longitudinal bias of the RVE mesh along the beam axis (sub-nz direction).
//  Power 1.0 = uniform levels; the location selects which end(s) concentrate
//  resolution. Infrastructure lives in PrismaticDomainBuilder and is already
//  forwarded by MultiscaleCoordinator::build_sub_models via SubModelSpec.
static double SUB_BIAS_POWER = 1.0;
static mesh::LongitudinalBiasLocation SUB_BIAS_LOC =
    mesh::LongitudinalBiasLocation::FixedEnd;

// ── Macro node / element layout ──────────────────────────────────────────────
//  N_ELEMS two-node elements stacked along z: nodes 0 (base) … N_ELEMS (top).
//  Element 0 (z in [0, H/8] = hinge region) hosts the FE² coupling site.
static constexpr int N_ELEMS = 8;
static constexpr std::size_t BASE_NODE = 0;
static constexpr std::size_t TOP_NODE  = N_ELEMS;
static constexpr std::size_t HINGE_ELEMENT = 0;

// ── Type aliases (table-driver pattern) ──────────────────────────────────────
static constexpr std::size_t NDOF = 6;
using StructPolicy = SingleElementPolicy<StructuralElement>;
using StructModel  = Model<TimoshenkoBeam3D, continuum::SmallStrain, NDOF, StructPolicy>;
using BeamElemT    = BeamElement<TimoshenkoBeam3D, 3, beam::SmallRotation>;
using ShellElemT   = MITC16Shell<>;
using MacroSolver  = fall_n::NonlinearAnalysis<TimoshenkoBeam3D, continuum::SmallStrain,
                                       NDOF, StructPolicy>;
using MacroBridge  = BeamMacroBridge<StructModel, BeamElemT>;
using ColumnFE2Analysis = MultiscaleAnalysis<
    MacroSolver, MacroBridge, NonlinearSubModelEvolver, SerialExecutor>;

// ── Local concrete law of the RVE ────────────────────────────────────────────
//  kobathe : stabilized Ko-Bathe (historical default of this driver);
//  ccb     : cyclic crack-band damage law with the Kent-Park confinement of
//            the specimen (the variant promoted on the PEER continuum runs),
//            single material for the whole local section using the confined
//            core descriptor (declared simplification: the RVE factory has no
//            per-role material assignment).
enum class LocalMaterialChoice { KoBathe, CyclicCrackBand };

//  Kent-Park confinement descriptor, replicated verbatim from
//  describe_reduced_rc_column_concrete_confinement (validation continuum
//  baseline) because this driver links only the header-only multiscale API.
struct LocalConfinement {
    double factor{1.0};
    double effective_fpc_mpa{30.0};
    double peak_compressive_strain{-0.002};
    double kent_park_z_slope{0.0};
};

[[nodiscard]] static LocalConfinement
kent_park_confinement(const fall_n::validation_reboot::ReducedRCColumnReferenceSpec& spec,
                      bool confined) noexcept
{
    const double core_x = 0.5 * spec.section_b_m - spec.cover_m;
    const double core_y = 0.5 * spec.section_h_m - spec.cover_m;
    const double h_prime = 2.0 * std::min(core_x, core_y);
    const double K = confined
        ? 1.0 + spec.rho_s * spec.tie_fy_mpa / std::max(spec.concrete_fpc_mpa, 1.0e-12)
        : 1.0;
    const double eps50_u = std::max(
        (3.0 + 0.29 * spec.concrete_fpc_mpa) / (145.0 * spec.concrete_fpc_mpa - 1000.0),
        1.0e-6);
    const double eps50_h = confined
        ? 0.75 * spec.rho_s * std::sqrt(std::max(h_prime / std::max(spec.tie_spacing_m, 1.0e-12), 0.0))
        : 0.0;
    const double eps0 = -0.002 * K;
    const double denom_z = std::max(eps50_u + eps50_h + eps0, 1.0e-6);
    return {K, K * spec.concrete_fpc_mpa, eps0, 0.5 / denom_z};
}

class CyclicCrackBandSubmodelConcreteFactory final : public ConcreteMaterialFactory {
    double fpc_, ec_, nu_, ft_, gf_, lc_, eps0_, z_slope_;
public:
    CyclicCrackBandSubmodelConcreteFactory(double fpc_eff_mpa, double ec_mpa,
                                           double nu, double ft_mpa,
                                           double gf_nmm, double lc_mm,
                                           double eps0, double z_slope)
        : fpc_{fpc_eff_mpa}, ec_{ec_mpa}, nu_{nu}, ft_{ft_mpa}, gf_{gf_nmm},
          lc_{lc_mm}, eps0_{eps0}, z_slope_{z_slope} {}

    Material<ThreeDimensionalMaterial> create() const override
    {
        //  Parameter set of the promoted PEER continuum runs
        //  (material_mode cyclic_crack_band_concrete): residual tension 1e-6,
        //  residual shear 0.20, open-crack compression transfer 0.05, residual
        //  compressive strength 0.20, large-opening shear 0.20, decay strain 1,
        //  opening-exponential shear transfer, closure shear gain 1.
        CyclicCrackBandConcrete3D impl{
            fpc_, ec_, nu_, ft_, gf_, lc_,
            1.0e-6, 0.20, 0.05, eps0_, 0.20, z_slope_, 0.20, 1.0,
            fall_n::fracture::CrackShearTransferLawKind::opening_exponential,
            1.0};
        InelasticMaterial<CyclicCrackBandConcrete3D> mat_inst{std::move(impl)};
        return Material<ThreeDimensionalMaterial>{mat_inst, InelasticUpdate{}};
    }
    std::unique_ptr<ConcreteMaterialFactory> clone() const override
    {
        return std::make_unique<CyclicCrackBandSubmodelConcreteFactory>(*this);
    }
};

// ── CLI ──────────────────────────────────────────────────────────────────────
enum class CouplingChoice { MacroOnly, OneWay, TwoWay };
enum class HomogChoice { Boundary, Volume };

struct CliOptions {
    std::string output_dir{};
    CouplingChoice coupling{CouplingChoice::TwoWay};
    HomogChoice homog{HomogChoice::Boundary};
    int    max_staggered_iter{6};
    double staggered_tol{0.03};
    double staggered_relax{0.7};
    int    coupling_start_step{1};
    double force_gap_limit{0.05};   // clamp del limitador de fuerzas two-way
    bool   aitken_relaxation{false};   // Aitken dinamico vs constante
    //  Warmup escalonado del two-way: los primeros N pasos corren en
    //  one-way (el RVE trackea y COMITEA la historia sin retroalimentar,
    //  fisurando gradualmente fuera del lazo acoplado) y el two-way arranca
    //  CALIENTE en N+1 — sin el salto frio del primer feedback de un RVE
    //  virgen ni el transitorio de primera fisuracion dentro del lazo.
    //  0 = two-way desde el primer paso.
    int    two_way_warmup_steps{0};
    int    steps_cap{0};   // 0 = full protocol
    //  Two-way stabilisers (MultiscaleAnalysis built-ins).  The default
    //  tangent regularisation mirrors the L-shaped 16-storey campaign
    //  (cutback_retry_blend_spectral) with the framework default ratios
    //  (blend_alpha 0.35, eigen floors 0.25/0.02).
    TwoWayTangentRegularizationMode tangent_reg{
        TwoWayTangentRegularizationMode::BlendSpectral};
    int    macro_cutback_attempts{3};
    double macro_cutback_factor{0.5};
    //  Local (RVE) SNES tolerances for the per-step solves.  The historical
    //  defaults (max_it 100, atol 2.0, rtol 1e-3) are kept; the flags exist so
    //  a tolerance-robustness audit can tighten them without rebuilding.
    //
    //  El atol de 2.0 MN esta MEDIDO como inactivo (ver la guarda mas abajo,
    //  junto al println del RVE). Desde el 2026-09-12 el default es 1e-6
    //  y el historico se pide con --legacy-local-tolerance; el driver lo
    //  sigue denunciando al arrancar cuando se usa.
    int    local_snes_max_it{100};
    //  Default CERTIFICADO desde el 2026-09-12 (1 N sobre el balance local,
    //  unas 4e-5 veces la capacidad lateral del miembro). El historico
    //  2.0 MN se pide con --legacy-local-tolerance y solo sirve para
    //  reproducir las campanas de acople de F1, F3 y F6.
    double local_snes_atol{1.0e-6};
    double local_snes_rtol{1.0e-3};
    //  Local robustness / observability knobs for the certified-tolerance
    //  parameter search (all off by default = historical behaviour):
    //   --local-adaptive-substeps : retry a diverged full-step local solve
    //                               with adaptive sub-stepping of the imposed
    //                               kinematics (as the building driver does),
    //   --vtk-stride N            : write the sub-model VTK snapshots every N
    //                               committed steps (0 = off),
    //   --sites N                 : couple the first N macro elements from the
    //                               base as independent local domains.
    bool   local_adaptive_substeps{false};
    int    local_adaptive_max_substeps{30};
    int    local_adaptive_max_bisections{10};
    double local_adaptive_growth{2.0};
    int    local_tail_rescue_attempts{0};
    int    local_tail_rescue_substep_bonus{12};
    //   --local-arc-length        : local arc-length continuation from the
    //                               start (otherwise auto-switch only after
    //                               three consecutive divergences).
    bool   local_arc_length{false};
    //   --local-material kobathe|ccb : concrete law of the local domain.
    LocalMaterialChoice local_material{LocalMaterialChoice::KoBathe};
    //   --local-gf F : fracture energy of the local concrete [N/mm]
    //                  (historical RVE default 0.06; the monolithic PEER
    //                  continuum runs used 0.14).
    double local_gf_nmm{0.06};
    int    vtk_stride{0};
    int    coupled_sites{1};
    int    macro_backtrack_attempts{3};
    double macro_backtrack_factor{0.5};
    //  B1: macro-guided interior kinematics of the RVE (element-layer planes)
    bool interior_kinematics{false};
    //  D: local nonlinear engine for the RVE ramp sub-increments
    LocalSolveEngine local_engine{LocalSolveEngine::Snes};
    //  PEER specimen protocol (digitized displacement history)
    std::string protocol_csv{};
    std::string protocol_units{"mm"};
    int protocol_stride{1};
};

[[nodiscard]] TwoWayTangentRegularizationMode
parse_tangent_regularization_mode(std::string_view raw)
{
    std::string value{raw};
    std::ranges::replace(value, '-', '_');
    if (value == "none" || value == "off") {
        return TwoWayTangentRegularizationMode::None;
    }
    if (value == "blend") {
        return TwoWayTangentRegularizationMode::Blend;
    }
    if (value == "spectral_floor" || value == "spectral") {
        return TwoWayTangentRegularizationMode::SpectralFloor;
    }
    if (value == "blend_spectral" || value == "blend_spectral_floor") {
        return TwoWayTangentRegularizationMode::BlendSpectral;
    }
    if (value == "secant_column_floor" || value == "secant_columns" ||
        value == "column_floor") {
        return TwoWayTangentRegularizationMode::SecantColumnFloor;
    }
    throw std::invalid_argument(
        "unknown --tangent-reg: use none, blend, spectral-floor, "
        "blend-spectral, or secant-column-floor");
}

void print_usage(const char* prog)
{
    std::println(stderr,
        "Usage: {} --output-dir DIR [--coupling macro-only|one-way|two-way]\n"
        "          [--homog boundary|volume] [--max-staggered-iter N]\n"
        "          [--staggered-tol x] [--staggered-relax x]\n"
        "          [--coupling-start-step N] [--steps-cap N]\n"
        "          [--tangent-reg none|blend|spectral-floor|blend-spectral|"
        "secant-column-floor]\n"
        "          [--kin-transfer faces|layers] [--local-engine snes|energy-lm]",
        prog);
}

[[nodiscard]] CliOptions parse_cli(int argc, char* argv[])
{
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(arg + " requires a value");
            }
            return argv[++i];
        };

        if (arg == "--output-dir") {
            opts.output_dir = next();
        } else if (arg == "--coupling") {
            const auto value = next();
            if (value == "macro-only")   opts.coupling = CouplingChoice::MacroOnly;
            else if (value == "one-way") opts.coupling = CouplingChoice::OneWay;
            else if (value == "two-way") opts.coupling = CouplingChoice::TwoWay;
            else throw std::invalid_argument("unknown --coupling: " + value);
        } else if (arg == "--homog") {
            const auto value = next();
            if (value == "boundary")    opts.homog = HomogChoice::Boundary;
            else if (value == "volume") opts.homog = HomogChoice::Volume;
            else throw std::invalid_argument("unknown --homog: " + value);
        } else if (arg == "--max-staggered-iter") {
            opts.max_staggered_iter = std::stoi(next());
        } else if (arg == "--staggered-tol") {
            opts.staggered_tol = std::stod(next());
        } else if (arg == "--staggered-relax") {
            opts.staggered_relax = std::stod(next());
        } else if (arg == "--coupling-start-step") {
            opts.coupling_start_step = std::stoi(next());
        } else if (arg == "--two-way-warmup") {
            opts.two_way_warmup_steps = std::stoi(next());
        } else if (arg == "--force-gap-limit") {
            opts.force_gap_limit = std::stod(next());
        } else if (arg == "--relaxation") {
            const auto value = next();
            if (value == "constant")    opts.aitken_relaxation = false;
            else if (value == "aitken") opts.aitken_relaxation = true;
            else throw std::invalid_argument(
                "unknown --relaxation: " + value + " (use constant|aitken)");
        } else if (arg == "--steps-per-segment") {
            STEPS_PER_SEGMENT = std::stoi(next());
        } else if (arg == "--sub-nx") {
            SUB_NX = std::stoi(next());
        } else if (arg == "--sub-ny") {
            SUB_NY = std::stoi(next());
        } else if (arg == "--sub-nz") {
            SUB_NZ = std::stoi(next());
        } else if (arg == "--sub-bias-power") {
            SUB_BIAS_POWER = std::stod(next());
        } else if (arg == "--sub-bias-location") {
            const auto value = next();
            if (value == "fixed-end")
                SUB_BIAS_LOC = mesh::LongitudinalBiasLocation::FixedEnd;
            else if (value == "loaded-end")
                SUB_BIAS_LOC = mesh::LongitudinalBiasLocation::LoadedEnd;
            else if (value == "both-ends")
                SUB_BIAS_LOC = mesh::LongitudinalBiasLocation::BothEnds;
            else throw std::invalid_argument(
                "unknown --sub-bias-location: " + value +
                " (use fixed-end|loaded-end|both-ends)");
        } else if (arg == "--steps-cap") {
            opts.steps_cap = std::stoi(next());
        } else if (arg == "--tangent-reg") {
            opts.tangent_reg = parse_tangent_regularization_mode(next());
        } else if (arg == "--kin-transfer") {
            const auto value = next();
            if (value == "faces")       opts.interior_kinematics = false;
            else if (value == "layers") opts.interior_kinematics = true;
            else throw std::invalid_argument(
                "unknown --kin-transfer: " + value + " (use faces|layers)");
        } else if (arg == "--local-engine") {
            const auto value = next();
            if (value == "snes") {
                opts.local_engine = LocalSolveEngine::Snes;
            } else if (value == "energy-lm") {
                opts.local_engine = LocalSolveEngine::EnergyLM;
            } else {
                throw std::invalid_argument(
                    "unknown --local-engine: " + value
                    + " (use snes|energy-lm)");
            }
        } else if (arg == "--macro-cutback-attempts") {
            opts.macro_cutback_attempts = std::stoi(next());
        } else if (arg == "--local-adaptive-substeps") {
            opts.local_adaptive_substeps = true;
        } else if (arg == "--local-arc-length") {
            opts.local_arc_length = true;
        } else if (arg == "--local-material") {
            const auto value = next();
            if (value == "kobathe") opts.local_material = LocalMaterialChoice::KoBathe;
            else if (value == "ccb" || value == "cyclic-crack-band")
                opts.local_material = LocalMaterialChoice::CyclicCrackBand;
            else throw std::invalid_argument(
                "unknown --local-material: " + value + " (use kobathe|ccb)");
        } else if (arg == "--local-gf") {
            opts.local_gf_nmm = std::stod(next());
        } else if (arg == "--local-adaptive-max-substeps") {
            opts.local_adaptive_max_substeps = std::max(1, std::stoi(next()));
        } else if (arg == "--local-adaptive-max-bisections") {
            opts.local_adaptive_max_bisections = std::max(1, std::stoi(next()));
        } else if (arg == "--local-adaptive-growth") {
            opts.local_adaptive_growth = std::stod(next());
        } else if (arg == "--local-tail-rescue-attempts") {
            opts.local_tail_rescue_attempts = std::max(0, std::stoi(next()));
        } else if (arg == "--local-tail-rescue-substep-bonus") {
            opts.local_tail_rescue_substep_bonus = std::max(0, std::stoi(next()));
        } else if (arg == "--vtk-stride") {
            opts.vtk_stride = std::max(0, std::stoi(next()));
        } else if (arg == "--sites") {
            opts.coupled_sites = std::max(1, std::stoi(next()));
        } else if (arg == "--local-snes-max-it") {
            opts.local_snes_max_it = std::stoi(next());
        } else if (arg == "--local-snes-atol") {
            opts.local_snes_atol = std::stod(next());
        } else if (arg == "--legacy-local-tolerance") {
            //  Valor historico de las campanas de acople de F1, F3 y F6
            //  (ca_fe2_*, ca_v3_*, postfix_fe2_*, postfix_casoD). Solo
            //  para reproducirlas: con 2.0 MN el test local no puede fallar.
            opts.local_snes_atol = 2.0;
        } else if (arg == "--local-snes-rtol") {
            opts.local_snes_rtol = std::stod(next());
        } else if (arg == "--macro-backtrack-attempts") {
            opts.macro_backtrack_attempts = std::stoi(next());
        } else if (arg == "--specimen") {
            const auto preset = fall_n::validation_reboot::
                parse_reduced_rc_column_specimen_preset(next());
            apply_reference_spec(
                fall_n::validation_reboot::
                    make_reduced_rc_column_reference_spec(preset));
            AXIAL_COMPRESSION_MN = fall_n::validation_reboot::
                default_axial_compression_mn(preset);
        } else if (arg == "--protocol-csv") {
            opts.protocol_csv = next();
        } else if (arg == "--protocol-units") {
            opts.protocol_units = next();
        } else if (arg == "--protocol-stride") {
            opts.protocol_stride = std::max(std::stoi(next()), 1);
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }

    if (opts.output_dir.empty()) {
        print_usage(argv[0]);
        throw std::invalid_argument("--output-dir is required");
    }
    return opts;
}

[[nodiscard]] const char* to_label(CouplingChoice c) noexcept
{
    switch (c) {
        case CouplingChoice::MacroOnly: return "macro-only";
        case CouplingChoice::OneWay:    return "one-way";
        case CouplingChoice::TwoWay:    return "two-way";
    }
    return "?";
}

[[nodiscard]] const char* to_label(HomogChoice h) noexcept
{
    return h == HomogChoice::Boundary ? "boundary" : "volume";
}

// ── Control path: 4 preload targets, then 192 lateral targets ────────────────
[[nodiscard]] double preload_completion_p() noexcept
{
    return static_cast<double>(AXIAL_PRELOAD_STEPS)
         / static_cast<double>(TOTAL_STEPS);
}

[[nodiscard]] double lateral_progress(double runtime_p) noexcept
{
    const double p0 = preload_completion_p();
    if (runtime_p <= p0) {
        return 0.0;
    }
    return std::clamp((runtime_p - p0) / (1.0 - p0), 0.0, 1.0);
}

[[nodiscard]] double target_drift(double runtime_p) noexcept
{
    if (PRESCRIBED_HISTORY_M.size() >= 2u) {
        return fall_n::sampled_displacement(
            lateral_progress(runtime_p),
            std::span<const double>{PRESCRIBED_HISTORY_M});
    }
    return fall_n::cyclic_displacement(
        lateral_progress(runtime_p),
        std::span<const double>{AMPLITUDES_M});
}

// ── Base shear = Σ f_int,x at the base node (structural-baseline mechanism) ─
[[nodiscard]] double extract_base_shear_x(const StructModel& model)
{
    Vec f_int;
    VecDuplicate(model.state_vector(), &f_int);
    VecSet(f_int, 0.0);

    auto& mut_model = const_cast<StructModel&>(model);
    for (auto& elem : mut_model.elements()) {
        elem.compute_internal_forces(model.state_vector(), f_int);
    }
    VecAssemblyBegin(f_int);
    VecAssemblyEnd(f_int);

    PetscScalar val{};
    const PetscInt idx = static_cast<PetscInt>(
        model.get_domain().node(BASE_NODE).dof_index()[0]);
    VecGetValues(f_int, 1, &idx, &val);

    VecDestroy(&f_int);
    return static_cast<double>(val);
}

}  // anonymous namespace


// =============================================================================
//  Main
// =============================================================================
//  All PETSc-owning objects live inside this function so their destructors
//  run BEFORE PetscFinalize() (otherwise VecDestroy fires after MPI teardown).
static int run_column_fe2(const CliOptions& opts)
{
    std::println("========================================================");
    std::println("  fall_n — RC cantilever column, quasi-static cyclic FE²");
    std::println("  coupling={}  homog={}  targets={} (preload {} + lateral {})",
                 to_label(opts.coupling), to_label(opts.homog),
                 TOTAL_STEPS, AXIAL_PRELOAD_STEPS, LATERAL_STEPS);
    std::println("========================================================");

    // ─────────────────────────────────────────────────────────────────────
    //  1. Macro domain: N_ELEMS two-node beams with 1-point (reduced)
    //     integration — benchmark-validated pattern (Test 4).  Full 2-point
    //     integration on the linear element shear-locks the cantilever
    //     (parasitic EI += kGA·l²/12 ≈ 119 MN·m² per 1.6 m element).
    // ─────────────────────────────────────────────────────────────────────
    Domain<3> domain;
    PetscInt tag = 0;

    for (int i = 0; i <= N_ELEMS; ++i) {
        domain.add_node(i, 0.0, 0.0,
                        COL_HEIGHT * static_cast<double>(i) / N_ELEMS);
    }

    for (int e = 0; e < N_ELEMS; ++e) {
        PetscInt conn[2] = {e, e + 1};
        auto& geom = domain.make_element<mesh::LagrangeElement<3, 2>>(
            gauss::Legendre<1>{}, tag++, conn);
        geom.set_physical_group("Columns");
    }

    domain.assemble_sieve();

    // ─────────────────────────────────────────────────────────────────────
    //  2. Macro fiber-section material (reduced-column reference spec)
    // ─────────────────────────────────────────────────────────────────────
    const auto col_mat = fall_n::make_rc_column_section(
        validation_reboot::to_rc_column_section_spec(REFERENCE_SPEC));

    auto builder = StructuralModelBuilder<
        BeamElemT, ShellElemT,
        TimoshenkoBeam3D, MindlinReissnerShell3D>{};
    builder.set_frame_material("Columns", col_mat);

    StructModel model{domain, builder.build_elements(domain)};

    //  Base clamped (6 DOFs), lateral tip displacement imposed (DOF x).
    model.fix_z(0.0);
    model.constrain_dof(TOP_NODE, 0, 0.0);
    model.setup();

    //  Constant axial preload (compression) at the tip; the control scheme
    //  ramps it during the preload stage and holds it afterwards.
    model.apply_node_force(
        TOP_NODE, 0.0, 0.0, -AXIAL_COMPRESSION_MN, 0.0, 0.0, 0.0);

    std::println("  Macro: {} nodes, {} beam elements, H={} m, section {}x{} m",
                 domain.num_nodes(), model.elements().size(),
                 COL_HEIGHT, COL_B, COL_H);

    //  Reference elastic lateral stiffness from the pristine section tangent
    //  (frozen copy, baseline pattern): k = [H³/(3EI) + H/(kGA)]⁻¹.
    //  Used after the first lateral step to catch macro stiffness defects
    //  (e.g. shear locking or spuriously clamped rotations).
    double k_theory = 0.0;
    {
        const auto* hinge_beam =
            model.elements()[HINGE_ELEMENT].as<BeamElemT>();
        const auto u0 = hinge_beam->local_state_vector(model.state_vector());
        const auto strain0 = hinge_beam->sample_generalized_strain_at_gp(0, u0);
        auto frozen_section = hinge_beam->sections()[0];
        const auto D0 = frozen_section.tangent(strain0);
        const double EI_y = D0(1, 1);
        const double kGA  = D0(4, 4);
        double flexibility = 0.0;
        if (EI_y > 0.0) {
            flexibility += COL_HEIGHT * COL_HEIGHT * COL_HEIGHT / (3.0 * EI_y);
        }
        if (kGA > 0.0) {
            flexibility += COL_HEIGHT / kGA;
        }
        k_theory = flexibility > 0.0 ? 1.0 / flexibility : 0.0;
        std::println("  Section tangent: EI_y = {:.4f} MN·m², kGA = {:.2f} MN"
                     "  →  k_lateral (3EI/H³ + shear) = {:.4f} MN/m",
                     EI_y, kGA, k_theory);
    }

    // ─────────────────────────────────────────────────────────────────────
    //  3. Sub-model at the base (hinge) element — skipped for macro-only
    // ─────────────────────────────────────────────────────────────────────
    MultiscaleCoordinator coordinator;
    std::vector<NonlinearSubModelEvolver> nl_evolvers;
    const bool local_solve_trace = local_solve_trace_from_environment();

    if (opts.coupling != CouplingChoice::MacroOnly) {
        auto extract_beam_kinematics =
            [&](std::size_t e_idx) -> ElementKinematics {
            const auto& se = model.elements()[e_idx];
            const auto* beam = se.as<BeamElemT>();
            const auto u_e = se.extract_element_dofs(model.state_vector());

            auto kin_A = extract_section_kinematics(*beam, u_e, -1.0);
            auto kin_B = extract_section_kinematics(*beam, u_e, +1.0);
            kin_A.E = EC_COL; kin_A.G = GC_COL; kin_A.nu = NU_RC;
            kin_B.E = EC_COL; kin_B.G = GC_COL; kin_B.nu = NU_RC;

            ElementKinematics ek;
            ek.element_id   = e_idx;
            ek.kin_A        = kin_A;
            ek.kin_B        = kin_B;
            ek.endpoint_A   = beam->geometry().map_local_point(std::array{-1.0});
            ek.endpoint_B   = beam->geometry().map_local_point(std::array{+1.0});
            ek.up_direction = std::array<double, 3>{1.0, 0.0, 0.0};
            return ek;
        };

        {
            const std::size_t n_sites = std::min<std::size_t>(
                static_cast<std::size_t>(opts.coupled_sites),
                model.elements().size());
            for (std::size_t e = 0; e < n_sites; ++e) {
                coordinator.add_critical_element(extract_beam_kinematics(e));
            }
        }

        //  Count-aware rebar layout matching the fiber section (8-bar
        //  canonical or 12-bar PEER pattern, from the specimen preset).
        const double bar_a = std::numbers::pi / 4.0 * COL_BAR * COL_BAR;
        const auto bar_positions = fall_n::rc_column_longitudinal_bar_layout(
            validation_reboot::to_rc_column_section_spec(REFERENCE_SPEC));

        std::vector<SubModelSpec::RebarBar> bars;
        bars.reserve(bar_positions.size());
        for (const auto& [by, bz] : bar_positions) {
            bars.push_back({by, bz, bar_a, COL_BAR});
        }

        coordinator.build_sub_models(SubModelSpec{
            .section_width  = COL_B,
            .section_height = COL_H,
            .nx = SUB_NX,
            .ny = SUB_NY,
            .nz = SUB_NZ,
            .hex_order = mesh::HexOrder::Quadratic,
            .longitudinal_bias_power = SUB_BIAS_POWER,
            .longitudinal_bias_location = SUB_BIAS_LOC,
            .rebar_bars = std::move(bars),
            .rebar_E  = STEEL_E,
            .rebar_fy = STEEL_FY,
            .rebar_b  = STEEL_B,
        });

        {
            const auto rpt = coordinator.report();
            std::println("  RVE:   {} sub-model(s), {} hex/sub, {} nodes/sub",
                         rpt.num_elements, rpt.total_elements, rpt.total_nodes);
            std::println("  RVE:   z_bias power={} location={}",
                         SUB_BIAS_POWER, fall_n::util::to_string(SUB_BIAS_LOC));
        }

        const std::string evol_dir = opts.output_dir + "/sub_models";
        std::filesystem::create_directories(evol_dir);

        for (auto& sub : coordinator.sub_models()) {
            //  vtk_interval = 0 disables all sub-model VTK output.
            //  Explicit factories: the specimen steel (fy of the preset, not
            //  the 420 MPa default of the evolver) and the chosen concrete law.
            const double lb_mm =
                1.0e3 * std::max({sub.grid.dx, sub.grid.dy, sub.grid.dz});
            std::unique_ptr<ConcreteMaterialFactory> concrete_factory;
            if (opts.local_material == LocalMaterialChoice::CyclicCrackBand) {
                const auto conf = kent_park_confinement(REFERENCE_SPEC, true);
                const double ec_kp =
                    2.0 * conf.effective_fpc_mpa /
                    std::abs(conf.peak_compressive_strain);
                concrete_factory =
                    std::make_unique<CyclicCrackBandSubmodelConcreteFactory>(
                        conf.effective_fpc_mpa, ec_kp, NU_RC,
                        0.02 * COL_FPC, opts.local_gf_nmm, lb_mm,
                        conf.peak_compressive_strain, conf.kent_park_z_slope);
            } else {
                concrete_factory =
                    std::make_unique<KoBatheConcreteMaterialFactory>(
                        COL_FPC, lb_mm, opts.local_gf_nmm, 0.0,
                        KoBathe3DCrackStabilization::stabilized_default(),
                        false,
                        fall_n::kobathe3d_options_from_environment());
            }
            nl_evolvers.emplace_back(
                sub, COL_FPC, std::move(concrete_factory),
                make_default_submodel_rebar_factory(STEEL_E, STEEL_FY, STEEL_B),
                evol_dir, opts.vtk_stride);
            nl_evolvers.back().set_incremental_params(60, 8);
            nl_evolvers.back().set_solve_trace(local_solve_trace);
            if (opts.local_adaptive_substeps) {
                nl_evolvers.back().enable_adaptive_subsequent_steps(true);
                nl_evolvers.back().set_adaptive_substepping_limits(
                    opts.local_adaptive_max_substeps,
                    opts.local_adaptive_max_bisections);
                nl_evolvers.back().set_adaptive_growth_factor(
                    opts.local_adaptive_growth);
                nl_evolvers.back().set_adaptive_tail_rescue_policy(
                    opts.local_tail_rescue_attempts, 0.75,
                    opts.local_tail_rescue_substep_bonus, 4, 0.5);
            }
            if (opts.local_arc_length) {
                nl_evolvers.back().enable_arc_length(true);
            }
            nl_evolvers.back().set_penalty_alpha(EC_COL * 10.0);
            nl_evolvers.back().set_snes_params(
                opts.local_snes_max_it, opts.local_snes_atol,
                opts.local_snes_rtol);
            if (opts.homog == HomogChoice::Volume) {
                nl_evolvers.back().set_homogenization_operator(
                    HomogenizationOperator::VolumeAverage);
            }
            //  B1: macro-guided interior section planes (layers mode).
            nl_evolvers.back().set_interior_kinematics(
                opts.interior_kinematics);
            //  D: local engine for the ramp sub-increments.
            nl_evolvers.back().set_local_solve_engine(opts.local_engine);
        }

        std::println("  RVE:   kin_transfer={}  local_engine={}",
                     opts.interior_kinematics ? "layers" : "faces",
                     opts.local_engine == LocalSolveEngine::EnergyLM
                         ? "energy-lm" : "snes");
        std::println("  RVE:   local SNES max_it={} atol={:.2e} rtol={:.2e}",
                     opts.local_snes_max_it, opts.local_snes_atol,
                     opts.local_snes_rtol);
        //  Guarda de tolerancia local INACTIVA.
        //
        //  El atol historico de este driver es 2.0 MN sobre el balance de
        //  fuerzas del subescala, y la capacidad lateral del miembro es de
        //  0.0237 MN. Son 84 veces. Instrumentando el driver se comprueba lo
        //  que eso implica: los 224 solves locales de una corrida de 48 pasos
        //  terminan por el test ABSOLUTO en la iteracion CERO, el test
        //  relativo no dispara nunca y la norma del residuo al salir es la de
        //  entrar, con mediana de 0.128 MN. El subescala nunca llega al
        //  equilibrio.
        //
        //  El defecto NO se corrige cambiando el defecto en silencio. Apretar
        //  la tolerancia mueve el pico de cortante basal un 20 % y vuelve
        //  dificil el intercambio macro, asi que no es sustitucion directa y
        //  ademas rompe la reproducibilidad de todas las campanas del
        //  registro. Lo que si se puede hacer sin romper nada es que sea
        //  imposible no verlo.
        if (opts.local_snes_atol > 0.01 * kMemberCapacityGuardMn) {
            std::println(
                "  RVE:   AVISO -- atol local {:.2e} MN es {:.0f} veces la "
                "capacidad lateral de referencia ({:.4f} MN). El test "
                "absoluto local NO puede fallar y el subescala puede salir "
                "en la iteracion cero. Toda cuenta de pasos convergidos de "
                "esta corrida es una cuenta MACRO. Sin --legacy-local-tolerance "
                "el default es 1e-6, que si certifica.",
                opts.local_snes_atol,
                opts.local_snes_atol / kMemberCapacityGuardMn,
                kMemberCapacityGuardMn);
        }
        std::println("  RVE:   adaptive_substeps={} (max_substeps={} max_bisections={} growth={} tail_rescue={}+{}) vtk_stride={} sites={}",
                     opts.local_adaptive_substeps ? "on" : "off",
                     opts.local_adaptive_max_substeps,
                     opts.local_adaptive_max_bisections,
                     opts.local_adaptive_growth,
                     opts.local_tail_rescue_attempts,
                     opts.local_tail_rescue_substep_bonus,
                     opts.vtk_stride, opts.coupled_sites);
        std::println("  RVE:   local_material={} Gf={:.3f} N/mm  rebar fy={:.0f} MPa (E={:.0f}, b={})",
                     opts.local_material == LocalMaterialChoice::CyclicCrackBand
                         ? "cyclic-crack-band" : "kobathe-stabilized",
                     opts.local_gf_nmm, STEEL_FY, STEEL_E, STEEL_B);
    }

    // ─────────────────────────────────────────────────────────────────────
    //  4. MultiscaleModel + MultiscaleAnalysis
    // ─────────────────────────────────────────────────────────────────────
    MultiscaleModel<MacroBridge, NonlinearSubModelEvolver> ms_model{
        MacroBridge{model}};

    for (auto& ev : nl_evolvers) {
        const auto eid = ev.parent_element_id();
        ms_model.register_local_model(
            ms_model.macro_bridge().default_site(eid),
            std::move(ev));
    }

    std::unique_ptr<CouplingAlgorithm> algorithm =
        (opts.coupling == CouplingChoice::TwoWay)
            ? std::unique_ptr<CouplingAlgorithm>(
                  std::make_unique<IteratedTwoWayFE2>(opts.max_staggered_iter))
            : std::unique_ptr<CouplingAlgorithm>(
                  std::make_unique<OneWayDownscaling>());

    MacroSolver nl{&model};

    //  Macro solver configuration aligned with the VALIDATED reduced-column
    //  structural baseline (ReducedRCColumnStructuralBaseline.cpp), which
    //  completed this same cyclic protocol on the same fiber column:
    //    - canonical Newton profile cascade (basic → backtracking → l2 →
    //      trust region) with the small-residual acceptance band,
    //    - cutback-based increment adaptation around the softening peaks.
    nl.set_solve_profiles(
        validation_reboot::make_reduced_rc_validation_solve_profiles(
            validation_reboot::ReducedRCColumnSolverPolicyKind::
                canonical_newton_profile_cascade));
    {
        using Adapt = MacroSolver::IncrementAdaptationSettings;
        const double nominal_increment =
            1.0 / static_cast<double>(TOTAL_STEPS);
        nl.set_increment_adaptation(Adapt{
            .enabled = true,
            .min_increment_size =
                std::ldexp(nominal_increment, -(MAX_BISECTIONS + 3)),
            .max_increment_size = nominal_increment,
            .cutback_factor = 0.5,
            .growth_factor = 1.15,
            .max_cutbacks_per_step = std::max(8, MAX_BISECTIONS * 2),
            .easy_newton_iterations = 6,
            .difficult_newton_iterations = 12,
            .easy_steps_before_growth = 2,
        });
    }

    ColumnFE2Analysis analysis(
        nl,
        std::move(ms_model),
        std::move(algorithm),
        std::make_unique<ForceAndTangentConvergence>(
            opts.staggered_tol, opts.staggered_tol),
        opts.aitken_relaxation
            ? std::unique_ptr<RelaxationPolicy>(
                  std::make_unique<AitkenRelaxation>(opts.staggered_relax))
            : std::unique_ptr<RelaxationPolicy>(
                  std::make_unique<ConstantRelaxation>(opts.staggered_relax)),
        SerialExecutor{});
    analysis.set_coupling_start_step(opts.coupling_start_step);
    analysis.set_section_dimensions(COL_B, COL_H);

    //  When the staggered loop oscillates between the fiber-section and the
    //  RVE operators (typical at cyclic reversals — the very phenomenon this
    //  driver probes), advance the step with the last converged homogenised
    //  feedback instead of aborting the whole protocol.
    if (opts.coupling == CouplingChoice::TwoWay) {
        TwoWayFailureRecoveryPolicy recovery{};
        recovery.mode = TwoWayFailureRecoveryMode::HybridObservationWindow;
        recovery.max_hybrid_steps = 0;   // unlimited observation window
        //  Without this the RVE freezes at the last strict step while the
        //  macro cycles on: every hybrid step then imposes a growing
        //  total-kinematics jump on a stale material state and the staggered
        //  loop can never recover (res_F pinned at ~1). Evolving + committing
        //  the locals under the final macro state keeps the micro history
        //  tracking the protocol and refreshes the affine feedback anchor.
        recovery.evolve_locals_in_hybrid = true;
        //  En reversas con cinemática de capas, la tangente condensada del
        //  RVE muy fisurado puede ser demasiado degradada para el Newton
        //  macro incluso en ventana híbrida: como último recurso el paso se
        //  reintenta con la inyección limpia (one-way de emergencia).
        recovery.clear_feedback_on_hybrid_macro_failure = true;
        analysis.set_two_way_failure_recovery_policy(recovery);

        //  Stabilisers for the injected cracked-RVE operator, so a macro
        //  divergence at a reversal retries with a regularised tangent and
        //  bounded feedback jumps instead of aborting the protocol.
        TwoWayTangentRegularizationSettings tangent_reg{};
        tangent_reg.mode = opts.tangent_reg;
        analysis.set_two_way_tangent_regularization(tangent_reg);

        TwoWayFeedbackLimiterSettings feedback_limiter{};
        feedback_limiter.enabled = true;   // work_gap_limit 0.05, min_alpha 0.01
        analysis.set_two_way_feedback_limiter(feedback_limiter);

        TwoWayForceFeedbackLimiterSettings force_limiter{};
        force_limiter.enabled = true;
        //  El clamp del gap de fuerzas fija la amplitud del "diente" que un
        //  paso híbrido no convergido puede comitear: apretarlo suaviza el
        //  serrucho paso a paso a costa de feedback más lento.
        force_limiter.force_gap_limit = opts.force_gap_limit;
        analysis.set_two_way_force_feedback_limiter(force_limiter);
    }

    //  On macro failure, retry with a reduced increment and with the
    //  predictor blended back toward the last accepted feedback.
    analysis.set_macro_step_cutback(
        opts.macro_cutback_attempts, opts.macro_cutback_factor);
    analysis.set_macro_failure_backtracking(
        opts.macro_backtrack_attempts, opts.macro_backtrack_factor);

    std::println("  FE²:   staggered max_iter={}, tol={}, relax={}, start_step={}",
                 opts.max_staggered_iter, opts.staggered_tol,
                 opts.staggered_relax, opts.coupling_start_step);
    std::println("  FE²:   tangent_reg={} (alpha=0.35, floors 0.25/0.02), "
                 "feedback limiters on (gap 0.05), macro cutback {}x{}, "
                 "macro backtracking {}x{}",
                 to_string(opts.tangent_reg),
                 opts.macro_cutback_attempts, opts.macro_cutback_factor,
                 opts.macro_backtrack_attempts, opts.macro_backtrack_factor);

    //  Seed the RVE at the unloaded state so the first coupled step starts
    //  from the homogenised elastic operator instead of an empty predictor
    //  (same pattern as main_table_multiscale: initialize, then evolve).
    if (opts.coupling != CouplingChoice::MacroOnly) {
        std::println("  Initializing RVE at the unloaded state...");
        if (!analysis.initialize_local_models()) {
            std::println(stderr,
                "[fe2-column] RVE initialization FAILED ({} sub-models)",
                analysis.last_report().failed_submodels);
            PetscFinalize();
            return 1;
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    //  5. Incremental displacement control: preload ramp, then cyclic drift
    // ─────────────────────────────────────────────────────────────────────
    auto scheme = fall_n::make_control(
        [](double p, Vec f_full, Vec f_ext, StructModel* m) {
            const double p0 = preload_completion_p();
            if (p <= p0) {
                //  Preload stage: ramp the axial force, keep the tip fixed.
                VecCopy(f_full, f_ext);
                VecScale(f_ext, std::clamp(p / p0, 0.0, 1.0));
                m->update_imposed_value(TOP_NODE, 0, 0.0);
                return;
            }
            //  Lateral stage: full axial force + imposed cyclic tip drift.
            VecCopy(f_full, f_ext);
            m->update_imposed_value(TOP_NODE, 0, target_drift(p));
        });

    nl.begin_incremental(TOTAL_STEPS, MAX_BISECTIONS, scheme);

    const int executed_steps =
        (opts.steps_cap > 0) ? std::min(TOTAL_STEPS, opts.steps_cap)
                             : TOTAL_STEPS;

    // ─────────────────────────────────────────────────────────────────────
    //  6. Step loop + hysteresis CSV (flushed row by row)
    // ─────────────────────────────────────────────────────────────────────
    std::filesystem::create_directories(opts.output_dir);
    std::ofstream csv(opts.output_dir + "/fe2_column_hysteresis.csv");
    csv << "step,p,drift_m,base_shear_MN,staggered_iters,macro_converged\n";
    csv << std::scientific << std::setprecision(8);

    bool ok = true;
    bool stiffness_checked = false;
    int completed_steps = 0;
    int nonconverged_rows = 0;
    int strict_two_way_steps = 0;
    int hybrid_window_steps = 0;
    int one_way_steps = 0;
    double abs_shear_max = 0.0;
    for (int step = 1; step <= executed_steps; ++step) {
        //  Baseline drive pattern: aim each macro step at the exact protocol
        //  target so internal cutbacks never desynchronise the 196 targets.
        const double target =
            static_cast<double>(step) / static_cast<double>(TOTAL_STEPS);
        const double delta = target - nl.current_time();
        if (delta <= 1.0e-14) {
            completed_steps = step;
            continue;
        }
        nl.set_increment_size(delta);

        //  Warmup escalonado: conmuta la política de recuperación por paso.
        //  Durante el warmup el modo OneWayOnly hace que el two-way degrade
        //  a one-way (el RVE evoluciona y comitea sin retroalimentar); al
        //  cruzar N vuelve la ventana híbrida y el acople arranca con la
        //  historia local completa y consistente.
        if (opts.coupling == CouplingChoice::TwoWay &&
            opts.two_way_warmup_steps > 0) {
            TwoWayFailureRecoveryPolicy staged{};
            staged.mode = step <= opts.two_way_warmup_steps
                ? TwoWayFailureRecoveryMode::OneWayOnly
                : TwoWayFailureRecoveryMode::HybridObservationWindow;
            staged.max_hybrid_steps = 0;
            staged.evolve_locals_in_hybrid = true;
            staged.clear_feedback_on_hybrid_macro_failure = true;
            analysis.set_two_way_failure_recovery_policy(staged);
        }

        const bool step_ok = analysis.step();
        const auto& report = analysis.last_report();

        if (!step_ok) {
            //  No CSV row for the failed trial (the state was rolled back and
            //  its shear would be stale); report to stderr and abort.
            const double p_fail = report.attempted_state_valid
                ? report.attempted_macro_time
                : target;
            std::println(stderr,
                "[fe2-column] step {} FAILED at p={:.6f} (target drift "
                "{:+.5e} m): reason={} failed_submodels={} rollback={}",
                step, p_fail, target_drift(target),
                to_string(report.termination_reason),
                report.failed_submodels,
                report.rollback_performed ? "yes" : "no");
            ok = false;
            break;
        }

        completed_steps = step;
        const double p = nl.current_time();
        const double drift = model.prescribed_value(TOP_NODE, 0);
        const double shear = extract_base_shear_x(model);
        const int staggered_iters = analysis.last_staggered_iterations();
        if (!report.converged) {
            ++nonconverged_rows;
        }
        switch (report.coupling_regime) {
            case CouplingRegime::StrictTwoWay:            ++strict_two_way_steps; break;
            case CouplingRegime::HybridObservationWindow: ++hybrid_window_steps;  break;
            case CouplingRegime::OneWayOnly:              ++one_way_steps;        break;
        }
        abs_shear_max = std::max(abs_shear_max, std::abs(shear));

        csv << step << ","
            << p << ","
            << drift << ","
            << shear << ","
            << staggered_iters << ","
            << (report.converged ? 1 : 0) << "\n" << std::flush;

        std::println(stderr,
            "[fe2-column] step={:3d}/{}  p={:.6f}  drift={:+.5e} m  "
            "V={:+.5e} MN  stag_iters={}  converged={}  "
            "res_F={:.3e}  res_K={:.3e}  regime={}",
            step, executed_steps, p, drift, shear, staggered_iters,
            report.converged ? 1 : 0,
            report.max_force_residual_rel,
            report.max_tangent_residual_rel,
            to_string(report.coupling_regime));

        //  Elastic-stiffness sanity check on the first lateral step:
        //  the secant k = V/drift must be of the order of 3EI/H³.
        if (!stiffness_checked
            && std::abs(drift) > 1.0e-12 && std::isfinite(shear))
        {
            stiffness_checked = true;
            const double k_measured = std::abs(shear / drift);
            const double ratio =
                k_theory > 0.0 ? k_measured / k_theory
                               : std::numeric_limits<double>::quiet_NaN();
            std::println(
                "  [stiffness-check] first lateral step: k = |V/drift| = "
                "{:.4f} MN/m  vs  3EI/H³(+shear) = {:.4f} MN/m  (ratio {:.2f})",
                k_measured, k_theory, ratio);
            if (!(ratio > 1.0 / 3.0 && ratio < 3.0)) {
                std::println(stderr,
                    "[fe2-column] WARNING: elastic lateral stiffness differs "
                    "from 3EI/H³ by more than 3x (k={:.4f}, k_ref={:.4f}) — "
                    "check element locking / spurious DOF constraints",
                    k_measured, k_theory);
            }
        }
    }
    csv.close();

    for (auto& ev : analysis.model().local_models()) {
        ev.finalize();
    }

    std::println("  Result: {}  ({} of {} protocol steps completed)",
                 ok ? "COMPLETED" : "ABORTED", completed_steps, TOTAL_STEPS);
    std::println("  |V|max: {:.6f} MN   non-converged rows: {}",
                 abs_shear_max, nonconverged_rows);
    std::println("  Regimes: strict_two_way={}  hybrid_window={}  one_way={}",
                 strict_two_way_steps, hybrid_window_steps, one_way_steps);
    std::println("  CSV:    {}/fe2_column_hysteresis.csv", opts.output_dir);

    return ok ? 0 : 1;
}


// =============================================================================
//  Entry point
// =============================================================================
int main(int argc, char* argv[])
{
    setvbuf(stdout, nullptr, _IONBF, 0);

    CliOptions opts;
    try {
        opts = parse_cli(argc, argv);
    } catch (const std::exception& ex) {
        std::println(stderr, "[fe2-column] CLI error: {}", ex.what());
        return 2;
    }
    if (!opts.protocol_csv.empty()) {
        PRESCRIBED_HISTORY_M =
            fall_n::validation_reboot::read_prescribed_displacement_history(
                opts.protocol_csv,
                opts.protocol_units == "m" ? 1.0 : 1.0e-3,
                opts.protocol_stride);
    }
    recompute_protocol_counts();   // tras el parseo (--steps-per-segment)

    PetscInitialize(&argc, &argv, nullptr, nullptr);
    PetscOptionsSetValue(nullptr, "-snes_monitor_cancel", "");
    PetscOptionsSetValue(nullptr, "-ksp_monitor_cancel",  "");
    PetscOptionsSetValue(nullptr, "-snes_linesearch_type", "bt");
    PetscOptionsSetValue(nullptr, "-snes_max_it", "100");
    PetscOptionsSetValue(nullptr, "-ksp_type", "preonly");
    PetscOptionsSetValue(nullptr, "-pc_type", "lu");

    const int rc = run_column_fe2(opts);

    PetscFinalize();
    return rc;
}
