// Consistency checks of the two-scale section coupling on an elastic local model.
//
// The local model is a prism of 27-node hexahedra made of an isotropic elastic
// material with Poisson's ratio zero, and both end faces move as rigid sections.
// Under these conditions the uniform stretch and the pure-bending field are exact
// three-dimensional solutions that the quadratic mesh represents exactly, so the
// homogenized response must reproduce EA, EI_y and EI_z to round-off. Shear and
// torsion are not reproduced exactly: the rigid faces restrain the warping of the
// section, and the shear mode of a prism held at both faces bends in double
// curvature. Those terms are checked against energy bounds instead.
//
// The local tangent is expressed in chord coordinates: the motion of face B
// relative to face A divided by the prism length L, ordered
// [u_x, theta_y, theta_z, u_y, u_z, theta_x]. For a two-node beam with constant
// section strains e = [eps, kappa_y, kappa_z, gamma_y, gamma_z, kappa_x] the chord
// coordinates are q / L = T e, with
//     q_y / L = gamma_y + kappa_z L / 2,    q_z / L = gamma_z - kappa_y L / 2,
// and the identity on the other components.
//
// Units: m, MN, MPa.

#include "header_files.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <numbers>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

constexpr double kYoung = 30000.0;
constexpr double kPoisson = 0.0;
constexpr double kShearModulus = kYoung / (2.0 * (1.0 + kPoisson));
constexpr double kWidth = 0.20;   // along the local z axis of the beam
constexpr double kHeight = 0.30;  // along the local y axis of the beam
constexpr int kLayers = 4;        // hexahedra along the prism axis
constexpr double kShearCoefficient = 5.0 / 6.0;

// Tolerance of the checks that are exact up to round-off.
constexpr double kTolerance = 1.0e-8;

// Saint-Venant torsion constant of an a x b rectangle (series solution).
[[nodiscard]] double saint_venant_torsion_constant(double a, double b)
{
    const double t = std::min(a, b);
    const double w = std::max(a, b);
    double series = 0.0;
    for (int n = 1; n < 200; n += 2) {
        series += std::tanh(n * std::numbers::pi * w / (2.0 * t)) / std::pow(n, 5);
    }
    return t * t * t * w / 3.0
         * (1.0 - 192.0 / std::pow(std::numbers::pi, 5) * (t / w) * series);
}

struct SectionProperties {
    double area{kWidth * kHeight};
    double inertia_y{kHeight * kWidth * kWidth * kWidth / 12.0};   // integral of z^2
    double inertia_z{kWidth * kHeight * kHeight * kHeight / 12.0}; // integral of y^2
    double polar{inertia_y + inertia_z};
    double torsion{saint_venant_torsion_constant(kWidth, kHeight)};
};

// Beam section stiffness [EA, EI_y, EI_z, kGA, kGA, GJ]. The first three are the
// expected values; the last three only set the scale of the comparisons.
[[nodiscard]] Vector6 reference_section_stiffness()
{
    const SectionProperties section{};
    const double shear = kShearCoefficient * kShearModulus * section.area;
    Vector6 k;
    k << kYoung * section.area,
         kYoung * section.inertia_y,
         kYoung * section.inertia_z,
         shear,
         shear,
         kShearModulus * section.torsion;
    return k;
}

// Tolerances for component i of a section force and of a section strain, scaled
// by the energy of the reference strain so that forces and moments compare alike.
[[nodiscard]] double force_tolerance(const Vector6& k, const Vector6& strain, int i)
{
    return kTolerance * std::sqrt(k[i] * strain.dot(k.cwiseProduct(strain)));
}

[[nodiscard]] double strain_tolerance(const Vector6& k, const Vector6& strain, int i)
{
    return kTolerance * std::sqrt(strain.dot(k.cwiseProduct(strain)) / k[i]);
}

// Map from section strains to chord coordinates, q / L = T e.
[[nodiscard]] Matrix6 chord_map(double length)
{
    Matrix6 t = Matrix6::Identity();
    t(3, 2) = 0.5 * length;
    t(4, 1) = -0.5 * length;
    return t;
}

[[nodiscard]] SectionKinematics fixed_face()
{
    SectionKinematics kin;
    kin.centroid = Eigen::Vector3d::Zero();
    kin.R = Eigen::Matrix3d::Identity();
    return kin;
}

// Face B of a prism along the global x axis whose face A is held fixed, moved as
// the end section of a two-node beam with constant section strains.
[[nodiscard]] SectionKinematics moving_face(double length, const Vector6& strain)
{
    const Vector6 q = length * chord_map(length) * strain;
    SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{length, 0.0, 0.0};
    kin.R = Eigen::Matrix3d::Identity();
    kin.u_local = Eigen::Vector3d{q[0], q[3], q[4]};
    kin.theta_local = Eigen::Vector3d{q[5], q[1], q[2]};
    return kin;
}

[[nodiscard]] ElementKinematics prism_kinematics(double length, const Vector6& strain)
{
    ElementKinematics ek;
    ek.element_id = 0;
    ek.endpoint_A = {0.0, 0.0, 0.0};
    ek.endpoint_B = {length, 0.0, 0.0};
    ek.up_direction = {0.0, 1.0, 0.0};
    ek.kin_A = fixed_face();
    ek.kin_B = moving_face(length, strain);
    return ek;
}

[[nodiscard]] SubModelSpec prism_spec()
{
    return SubModelSpec{
        .section_width = kWidth,
        .section_height = kHeight,
        .nx = 2,
        .ny = 2,
        .nz = kLayers,
        .hex_order = HexOrder::Quadratic,
    };
}

class ElasticContinuumFactory final : public ConcreteMaterialFactory {
    double young_;
    double poisson_;

public:
    ElasticContinuumFactory(double young, double poisson)
        : young_{young}, poisson_{poisson} {}

    Material<ThreeDimensionalMaterial> create() const override
    {
        ContinuumIsotropicElasticMaterial site{young_, poisson_};
        return Material<ThreeDimensionalMaterial>{site, ElasticUpdate{}};
    }

    std::unique_ptr<ConcreteMaterialFactory> clone() const override
    {
        return std::make_unique<ElasticContinuumFactory>(*this);
    }
};

// Local model with the elastic material, one load increment, tight local
// tolerances, no tangent regularization and the condensed tangent.
[[nodiscard]] NonlinearSubModelEvolver make_elastic_evolver(MultiscaleSubModel& sub)
{
    NonlinearSubModelEvolver evolver{
        sub,
        30.0,
        std::make_unique<ElasticContinuumFactory>(kYoung, kPoisson),
        make_default_submodel_rebar_factory(),
        ".",
        0};
    evolver.set_incremental_params(1, 0);
    evolver.set_snes_params(20, 1.0e-12, 1.0e-12);
    evolver.set_regularization_policy(RegularizationPolicyKind::None, 0.0);
    evolver.set_tangent_computation_mode(
        TangentComputationMode::PreferLinearizedCondensation);
    return evolver;
}

struct PrismSolve {
    bool converged{false};
    SectionHomogenizedResponse response{};
};

[[nodiscard]] PrismSolve solve_prism(double length, const Vector6& strain)
{
    MultiscaleCoordinator coordinator;
    coordinator.add_critical_element(prism_kinematics(length, strain));
    coordinator.build_sub_models(prism_spec());
    auto evolver = make_elastic_evolver(coordinator.sub_models()[0]);

    PrismSolve out;
    out.converged = evolver.solve_step(0.0).converged;
    if (out.converged) {
        out.response = evolver.section_response(kWidth, kHeight, 1.0e-6);
    }
    return out;
}

// ── Gauss-point integration over the local model ────────────────────────────

using GaussStates = std::vector<std::vector<GaussPointSnapshot>>;
using QuadratureWeights = std::vector<std::vector<double>>;

// Weight times Jacobian determinant of every Gauss point, the same factors the
// continuum elements use to assemble their internal forces.
[[nodiscard]] QuadratureWeights quadrature_weights(Domain<3>& domain)
{
    QuadratureWeights weights;
    weights.reserve(domain.num_elements());
    for (auto& geometry : domain.elements()) {
        std::vector<double> element_weights;
        element_weights.reserve(geometry.num_integration_points());
        for (std::size_t gp = 0; gp < geometry.num_integration_points(); ++gp) {
            element_weights.push_back(
                geometry.weight(gp)
                * geometry.differential_measure(
                    geometry.reference_integration_point(gp)));
        }
        weights.push_back(std::move(element_weights));
    }
    return weights;
}

// Integral of sigma(stress) : (eps(to) - eps(from)) over the local model.
[[nodiscard]] double stress_work(const QuadratureWeights& weights,
                                 const GaussStates& stress,
                                 const GaussStates& from,
                                 const GaussStates& to)
{
    double work = 0.0;
    for (std::size_t e = 0; e < weights.size(); ++e) {
        for (std::size_t gp = 0; gp < weights[e].size(); ++gp) {
            work += weights[e][gp]
                  * stress[e][gp].stress.dot(to[e][gp].strain - from[e][gp].strain);
        }
    }
    return work;
}

// Integral of (sigma(to) - sigma(from)) : (eps(to) - eps(from)) over the local model.
[[nodiscard]] double increment_energy(const QuadratureWeights& weights,
                                      const GaussStates& from,
                                      const GaussStates& to)
{
    double work = 0.0;
    for (std::size_t e = 0; e < weights.size(); ++e) {
        for (std::size_t gp = 0; gp < weights[e].size(); ++gp) {
            work += weights[e][gp]
                  * (to[e][gp].stress - from[e][gp].stress)
                        .dot(to[e][gp].strain - from[e][gp].strain);
        }
    }
    return work;
}

// ── Macro cantilever ────────────────────────────────────────────────────────

constexpr std::size_t kBeamDofs = 6;
constexpr int kBeamElements = 4;
constexpr double kSpan = 2.0;
constexpr std::size_t kCoupledElement = 1;  // an interior element, x in [0.5, 1.0]
constexpr int kLoadSteps = 2;

using StructPolicy = SingleElementPolicy<StructuralElement>;
using StructModel = Model<TimoshenkoBeam3D, continuum::SmallStrain, kBeamDofs, StructPolicy>;
using BeamElemT = BeamElement<TimoshenkoBeam3D, 3, beam::SmallRotation>;
using MacroSolver = fall_n::NonlinearAnalysis<TimoshenkoBeam3D,
                                              continuum::SmallStrain,
                                              kBeamDofs,
                                              StructPolicy>;
using MacroBridge = BeamMacroBridge<StructModel, BeamElemT>;
using TwoScaleAnalysis =
    MultiscaleAnalysis<MacroSolver, MacroBridge, NonlinearSubModelEvolver, SerialExecutor>;

// Cantilever along the global x axis: two-node beams with one-point integration,
// which give the exact nodal solution under end moments and axial force.
void build_cantilever_mesh(Domain<3>& domain)
{
    for (int i = 0; i <= kBeamElements; ++i) {
        domain.add_node(i, kSpan * static_cast<double>(i) / kBeamElements, 0.0, 0.0);
    }
    for (int e = 0; e < kBeamElements; ++e) {
        PetscInt conn[2] = {e, e + 1};
        static_cast<void>(domain.make_element<LagrangeElement3D<2>>(
            gauss::GaussLegendreCellIntegrator<1>{}, static_cast<std::size_t>(e), conn));
    }
    domain.assemble_sieve();
}

[[nodiscard]] StructPolicy::container_type elastic_beam_elements(Domain<3>& domain)
{
    const SectionProperties section{};
    TimoshenkoBeamMaterial3D section_law{
        kYoung, kShearModulus, section.area, section.inertia_y, section.inertia_z,
        section.torsion, kShearCoefficient, kShearCoefficient};
    Material<TimoshenkoBeam3D> material{section_law, ElasticUpdate{}};

    StructPolicy::container_type elements;
    elements.reserve(domain.num_elements());
    for (auto& geometry : domain.elements()) {
        elements.emplace_back(BeamElemT{&geometry, material});
    }
    return elements;
}

// Clamps the base and applies [F_x, F_y, F_z, M_x, M_y, M_z] at the tip.
void clamp_and_load(StructModel& model, const std::array<double, 6>& tip_load)
{
    model.fix_x(0.0);
    model.setup();
    model.apply_node_force(static_cast<std::size_t>(kBeamElements),
                           tip_load[0], tip_load[1], tip_load[2],
                           tip_load[3], tip_load[4], tip_load[5]);
}

[[nodiscard]] std::array<double, 6> node_dofs(const StructModel& model, std::size_t node_id)
{
    std::array<double, 6> out{};
    const auto& node = model.get_domain().node(node_id);
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.state_vector(), &values);
    std::size_t k = 0;
    for (const auto index : node.dof_index()) {
        if (k < out.size()) {
            out[k++] = values[index];
        }
    }
    VecRestoreArrayRead(model.state_vector(), &values);
    return out;
}

// Translations and rotations are compared against their own scales.
void check_tip(const std::array<double, 6>& actual,
               const std::array<double, 6>& expected,
               const char* what)
{
    const double translation_scale = std::max(
        {std::abs(expected[0]), std::abs(expected[1]), std::abs(expected[2])});
    const double rotation_scale = std::max(
        {std::abs(expected[3]), std::abs(expected[4]), std::abs(expected[5])});
    for (std::size_t i = 0; i < 6; ++i) {
        const double scale = i < 3 ? translation_scale : rotation_scale;
        INFO(what << ", tip dof " << i << ": " << actual[i]
             << " against " << expected[i]);
        CHECK(std::abs(actual[i] - expected[i]) <= kTolerance * scale);
    }
}

}  // namespace

// ── 1. Section stiffness of the local model ─────────────────────────────────

TEST_CASE("an elastic local prism returns EA, EI_y and EI_z as its section stiffness")
{
    constexpr double length = 0.6;
    const Vector6 k = reference_section_stiffness();

    // A uniform stretch plus pure bending about both axes, without shear or twist.
    Vector6 strain;
    strain << 2.0e-4, 1.5e-3, -1.0e-3, 0.0, 0.0, 0.0;

    const auto solve = solve_prism(length, strain);
    REQUIRE(solve.converged);
    const auto& response = solve.response;

    // the tangent is the condensed local stiffness, not regularized
    CHECK(response.status == ResponseStatus::Ok);
    CHECK(response.tangent_scheme == TangentLinearizationScheme::LinearizedCondensation);
    CHECK(response.condensed_tangent_status == CondensedTangentStatus::Success);
    CHECK_FALSE(response.tangent_regularized);
    const Matrix6 tangent = response.tangent;
    CHECK(response.tangent_symmetry_error <= kTolerance * tangent.norm());

    // the section forces are EA eps, EI_y kappa_y and EI_z kappa_z, the rest zero
    const Vector6 expected_forces = k.cwiseProduct(strain);
    for (int i = 0; i < 6; ++i) {
        INFO("force " << i << ": " << response.forces[i]
             << " against " << expected_forces[i]);
        CHECK(std::abs(response.forces[i] - expected_forces[i])
              <= force_tolerance(k, strain, i));
    }

    // In section strains the tangent is T^T D T: EA, EI_y and EI_z on the
    // diagonal and no coupling between any two section strains.
    const Matrix6 chord = chord_map(length);
    const Matrix6 section_tangent = chord.transpose() * tangent * chord;
    for (int i = 0; i < 3; ++i) {
        INFO("section stiffness " << i << ": " << section_tangent(i, i)
             << " against " << k[i]);
        CHECK(std::abs(section_tangent(i, i) - k[i]) <= kTolerance * k[i]);
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            INFO("coupling (" << i << ", " << j << "): " << section_tangent(i, j));
            CHECK(std::abs(section_tangent(i, j))
                  <= kTolerance * std::sqrt(k[i] * k[j]));
        }
    }

    MESSAGE("chord-coordinate diagonal: D(1,1) = " << tangent(1, 1)
            << " for EI_y = " << k[1] << ", D(2,2) = " << tangent(2, 2)
            << " for EI_z = " << k[2]);
}

TEST_CASE("the shear and torsion terms of an elastic local prism lie within their energy bounds")
{
    constexpr double length = 0.6;
    const SectionProperties section{};
    const Vector6 k = reference_section_stiffness();

    Vector6 strain;
    strain << 2.0e-4, 1.5e-3, -1.0e-3, 4.0e-4, -3.0e-4, 1.0e-3;

    const auto solve = solve_prism(length, strain);
    REQUIRE(solve.converged);
    const Matrix6 chord = chord_map(length);
    const Matrix6 section_tangent =
        chord.transpose() * solve.response.tangent * chord;

    // Shear with both faces held. Lower bound: complementary energy of the
    // elementary flexure stresses, exact for any Poisson's ratio, which gives
    // 1 / (L^2 / (12 EI) + 1 / (k G A)) with k = 5/6. Upper bound: energy of a
    // C1 quadratic spline deflection that the quadratic mesh contains, valid for
    // Poisson's ratio zero: 12 EI / L^2 * n^2 / (n^2 - 1) for n layers.
    const double kga = k[3];
    const double n2 = static_cast<double>(kLayers * kLayers);
    auto lower_shear = [&](double ei) {
        return 1.0 / (length * length / (12.0 * ei) + 1.0 / kga);
    };
    auto upper_shear = [&](double ei) {
        return 12.0 * ei / (length * length) * n2 / (n2 - 1.0);
    };

    // shear along y works with bending about z, shear along z with bending about y
    for (const int index : {3, 4}) {
        const double ei = index == 3 ? k[2] : k[1];
        const double value = section_tangent(index, index);
        const double implied_coefficient =
            1.0 / (kShearModulus * section.area
                   * (1.0 / value - length * length / (12.0 * ei)));
        MESSAGE("shear term " << index << ": " << value << " in ["
                << lower_shear(ei) << ", " << upper_shear(ei)
                << "], implied shear coefficient " << implied_coefficient);
        CHECK(value >= lower_shear(ei) * (1.0 - kTolerance));
        CHECK(value <= upper_shear(ei) * (1.0 + kTolerance));
    }

    // Torsion with warping restrained at both faces. Lower bound G J from the
    // Saint-Venant stresses, upper bound G I_p from rigid rotation of the sections.
    const double torsion = section_tangent(5, 5);
    MESSAGE("torsion term: " << torsion << " in [" << kShearModulus * section.torsion
            << ", " << kShearModulus * section.polar << "]");
    CHECK(torsion >= kShearModulus * section.torsion * (1.0 - kTolerance));
    CHECK(torsion <= kShearModulus * section.polar * (1.0 + kTolerance));
}

// ── 2. Elastic two-scale cantilever ─────────────────────────────────────────

TEST_CASE("an elastic two-scale cantilever under end moments and axial force matches the single-scale beam")
{
    const Vector6 k = reference_section_stiffness();

    // Uniform section strains of the exact solution.
    constexpr double axial_strain = 1.0e-3;
    constexpr double curvature_y = 4.0e-3;
    constexpr double curvature_z = -3.0e-3;
    Vector6 exact_strain;
    exact_strain << axial_strain, curvature_y, curvature_z, 0.0, 0.0, 0.0;
    const std::array<double, 6> tip_load{
        k[0] * axial_strain, 0.0, 0.0, 0.0, k[1] * curvature_y, k[2] * curvature_z};

    // u_z' = -theta_y and u_y' = theta_z follow from zero shear strain.
    const std::array<double, 6> exact_tip{
        axial_strain * kSpan,
        0.5 * curvature_z * kSpan * kSpan,
        -0.5 * curvature_y * kSpan * kSpan,
        0.0,
        curvature_y * kSpan,
        curvature_z * kSpan};

    // single-scale elastic beam
    Domain<3> reference_domain;
    build_cantilever_mesh(reference_domain);
    StructModel reference_model{reference_domain, elastic_beam_elements(reference_domain)};
    clamp_and_load(reference_model, tip_load);
    MacroSolver reference_solver{&reference_model};
    reference_solver.set_incremental_logging(false);
    REQUIRE(reference_solver.solve());
    const auto reference_tip =
        node_dofs(reference_model, static_cast<std::size_t>(kBeamElements));
    check_tip(reference_tip, exact_tip, "single-scale beam against the closed form");

    // the same beam with one element replaced by the elastic local prism
    Domain<3> domain;
    build_cantilever_mesh(domain);
    StructModel model{domain, elastic_beam_elements(domain)};
    clamp_and_load(model, tip_load);

    MultiscaleCoordinator coordinator;
    coordinator.add_critical_element(
        MacroBridge{model}.extract_element_kinematics(kCoupledElement));
    coordinator.build_sub_models(prism_spec());

    MultiscaleModel<MacroBridge, NonlinearSubModelEvolver> two_scale_model{
        MacroBridge{model}};
    two_scale_model.register_local_model(
        two_scale_model.macro_bridge().default_site(kCoupledElement),
        make_elastic_evolver(coordinator.sub_models()[0]));

    MacroSolver solver{&model};
    solver.set_incremental_logging(false);
    TwoScaleAnalysis analysis(
        solver,
        std::move(two_scale_model),
        std::make_unique<IteratedTwoWayFE2>(8),
        std::make_unique<ForceAndTangentConvergence>(1.0e-10, 1.0e-10),
        std::make_unique<NoRelaxation>(),
        SerialExecutor{});
    analysis.set_coupling_start_step(1);
    analysis.set_section_dimensions(kWidth, kHeight);

    REQUIRE(analysis.initialize_local_models());
    solver.begin_incremental(kLoadSteps, 0);
    for (int step = 1; step <= kLoadSteps; ++step) {
        INFO("load step " << step);
        REQUIRE(analysis.step());
        CHECK(analysis.last_converged());
        CHECK(analysis.last_report().termination_reason
              == CouplingTerminationReason::Converged);
        MESSAGE("load step " << step << ": "
                << analysis.last_staggered_iterations() << " staggered iterations");
    }

    // the coupled section carries the local response
    const auto* coupled_beam = model.elements()[kCoupledElement].as<BeamElemT>();
    REQUIRE(coupled_beam != nullptr);
    CHECK(coupled_beam->has_homogenized_override_at_gp(0));

    // the local forces and the macro section strain are those of the exact solution
    REQUIRE(analysis.last_responses().size() == 1);
    const Vector6 local_forces = analysis.last_responses()[0].forces;
    const Vector6 expected_forces = k.cwiseProduct(exact_strain);
    const Vector6 macro_strain =
        MacroBridge{model}.extract_section_state(analysis.model().site(0)).strain;
    for (int i = 0; i < 6; ++i) {
        INFO("component " << i << ": local force " << local_forces[i]
             << " against " << expected_forces[i] << ", macro strain "
             << macro_strain[i] << " against " << exact_strain[i]);
        CHECK(std::abs(local_forces[i] - expected_forces[i])
              <= force_tolerance(k, exact_strain, i));
        CHECK(std::abs(macro_strain[i] - exact_strain[i])
              <= strain_tolerance(k, exact_strain, i));
    }

    const auto tip = node_dofs(model, static_cast<std::size_t>(kBeamElements));
    check_tip(tip, reference_tip, "two-scale against single-scale beam");
    check_tip(tip, exact_tip, "two-scale beam against the closed form");
}

// ── 3. Hill-Mandel condition ────────────────────────────────────────────────

TEST_CASE("the section forces of an elastic local prism satisfy the Hill-Mandel condition")
{
    constexpr double length = 0.6;
    const Vector6 k = reference_section_stiffness();

    Vector6 first;
    first << 2.0e-4, 1.0e-3, -1.5e-3, 3.0e-4, -2.0e-4, 1.0e-3;
    Vector6 second;
    second << 5.0e-4, 2.5e-3, -2.5e-3, 5.0e-4, -6.0e-4, 1.5e-3;
    // a state without shear strain, whose face shear forces vanish
    Vector6 third;
    third << 8.0e-4, 3.0e-3, -3.5e-3, 0.0, 0.0, 2.0e-3;

    MultiscaleCoordinator coordinator;
    coordinator.add_critical_element(prism_kinematics(length, first));
    coordinator.build_sub_models(prism_spec());
    auto& sub = coordinator.sub_models()[0];
    auto evolver = make_elastic_evolver(sub);

    // The state-transfer hook receives the element container of the local model
    // once it is built; keep a reader of the Gauss-point states.
    std::function<GaussStates()> read_gauss_states;
    evolver.set_state_transfer([&read_gauss_states](auto& elements) {
        const auto* container = &elements;
        read_gauss_states = [container]() {
            GaussStates states;
            states.reserve(container->size());
            for (const auto& element : *container) {
                states.push_back(element.gauss_point_snapshots(nullptr));
            }
            return states;
        };
    });

    const auto weights = quadrature_weights(sub.domain);
    double volume = 0.0;
    for (const auto& element_weights : weights) {
        for (const double w : element_weights) {
            volume += w;
        }
    }
    const double prism_volume = kWidth * kHeight * length;
    CHECK(std::abs(volume - prism_volume) <= 1.0e-12 * prism_volume);

    struct LocalState {
        Vector6 strain{Vector6::Zero()};
        Vector6 chord{Vector6::Zero()};  // q = L T e, face A fixed
        Vector6 forces{Vector6::Zero()};
        Matrix6 tangent{Matrix6::Zero()};
        GaussStates gauss{};
    };
    auto solve_state = [&](const Vector6& strain) {
        evolver.update_kinematics(fixed_face(), moving_face(length, strain));
        REQUIRE(evolver.solve_step(0.0).converged);
        REQUIRE(static_cast<bool>(read_gauss_states));
        LocalState state;
        state.strain = strain;
        state.chord = length * chord_map(length) * strain;
        state.gauss = read_gauss_states();
        const auto response = evolver.section_response(kWidth, kHeight, 1.0e-6);
        state.forces = response.forces;
        state.tangent = response.tangent;
        return state;
    };

    const LocalState s1 = solve_state(first);
    const LocalState s2 = solve_state(second);
    const LocalState s3 = solve_state(third);
    REQUIRE(s1.gauss.size() == weights.size());
    for (std::size_t e = 0; e < weights.size(); ++e) {
        REQUIRE(s1.gauss[e].size() == weights[e].size());
        REQUIRE(s2.gauss[e].size() == weights[e].size());
        REQUIRE(s3.gauss[e].size() == weights[e].size());
    }

    // A general increment, measured in the chord coordinates of the tangent:
    // L s . (dq / L) equals the volume integral of sigma : d eps.
    const Vector6 chord_increment = (s2.chord - s1.chord) / length;
    const double micro_work = stress_work(weights, s2.gauss, s1.gauss, s2.gauss);
    const double macro_work = length * s2.forces.dot(chord_increment);
    INFO("work over the general increment: macro " << macro_work
         << ", local " << micro_work);
    CHECK(std::abs(macro_work - micro_work) <= kTolerance * std::abs(micro_work));

    // The tangent stores the same energy as the local model for that increment.
    const double micro_energy = increment_energy(weights, s1.gauss, s2.gauss);
    const double macro_energy =
        length * chord_increment.dot(s2.tangent * chord_increment);
    INFO("energy of the increment: tangent " << macro_energy
         << ", local " << micro_energy);
    CHECK(std::abs(macro_energy - micro_energy) <= kTolerance * micro_energy);

    // In section strains the work misses (L^2 / 2) (V_y dkappa_z - V_z dkappa_y):
    // the face-B moment is paired with the mean curvature of the prism.
    const Vector6 section_increment = second - first;
    const double section_work = length * s2.forces.dot(section_increment);
    const double moment_shift = 0.5 * length * length
        * (s2.forces[3] * section_increment[2] - s2.forces[4] * section_increment[1]);
    MESSAGE("work in section strains differs from the local work by "
            << (micro_work - section_work) / micro_work << " of it");
    CHECK(std::abs(micro_work - section_work - moment_shift)
          <= kTolerance * std::abs(micro_work));

    // An increment that ends at a state without face shear: the work in
    // section strains is then exact.
    for (int i = 3; i < 5; ++i) {
        INFO("face shear " << i << ": " << s3.forces[i]);
        CHECK(std::abs(s3.forces[i]) <= force_tolerance(k, third, i));
    }
    const double micro_work_23 = stress_work(weights, s3.gauss, s2.gauss, s3.gauss);
    const double section_work_23 = length * s3.forces.dot(third - second);
    INFO("work over the increment without shear: section " << section_work_23
         << ", local " << micro_work_23);
    CHECK(std::abs(section_work_23 - micro_work_23)
          <= kTolerance * std::abs(micro_work_23));
}
