// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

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

#include <fall_n/Domain.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/fe2/Analysis.hh>
#include <fall_n/fe2/BeamBridge.hh>
#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/CoupledModel.hh>
#include <fall_n/fe2/Executor.hh>
#include <fall_n/fe2/Relaxation.hh>
#include <fall_n/fe2/SectionKinematics.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/solve/Steppable.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <numbers>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"
#include "record.hh"

using namespace fall_n;

namespace {

using Vector6 = Eigen::Vector<double, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;

constexpr double E = 30000.0;
constexpr double nu = 0.0;
constexpr double G = E / (2.0 * (1.0 + nu));
constexpr double section_width = 0.20;  // along the local z axis of the beam
constexpr double section_height = 0.30; // along the local y axis of the beam
constexpr int layers = 4;               // hexahedra along the prism axis
constexpr double shear_coefficient = 5.0 / 6.0;

// Tolerance of the checks that are exact up to round-off.
constexpr double tolerance = 1.0e-8;

// Saint-Venant torsion constant of an a x b rectangle (series solution).
[[nodiscard]] double rectangle_torsion(double a, double b)
{
    const double t = std::min(a, b);
    const double w = std::max(a, b);
    double series = 0.0;
    for (int n = 1; n < 200; n += 2) {
        series += std::tanh(n * std::numbers::pi * w / (2.0 * t)) / std::pow(n, 5);
    }
    return t * t * t * w / 3.0 * (1.0 - 192.0 / std::pow(std::numbers::pi, 5) * (t / w) * series);
}

struct SectionProperties {
    double area{section_width * section_height};
    // integrals of z^2 and of y^2
    double inertia_y{section_height * section_width * section_width * section_width / 12.0};
    double inertia_z{section_width * section_height * section_height * section_height / 12.0};
    double polar{inertia_y + inertia_z};
    double torsion{rectangle_torsion(section_width, section_height)};
};

// Beam section stiffness [EA, EI_y, EI_z, kGA, kGA, GJ]. The first three are the
// expected values; the last three only set the scale of the comparisons.
[[nodiscard]] Vector6 reference_stiffness()
{
    const SectionProperties section{};
    const double shear = shear_coefficient * G * section.area;
    Vector6 k;
    k << E * section.area, E * section.inertia_y, E * section.inertia_z, shear, shear,
        G * section.torsion;
    return k;
}

// Tolerances for component i of a section force and of a section strain, scaled
// by the energy of the reference strain so that forces and moments compare alike.
[[nodiscard]] double force_tolerance(const Vector6& k, const Vector6& strain, int i)
{
    return tolerance * std::sqrt(k[i] * strain.dot(k.cwiseProduct(strain)));
}

[[nodiscard]] double strain_tolerance(const Vector6& k, const Vector6& strain, int i)
{
    return tolerance * std::sqrt(strain.dot(k.cwiseProduct(strain)) / k[i]);
}

// Map from section strains to chord coordinates, q / L = T e.
[[nodiscard]] Matrix6 chord_map(double length)
{
    Matrix6 t = Matrix6::Identity();
    t(3, 2) = 0.5 * length;
    t(4, 1) = -0.5 * length;
    return t;
}

[[nodiscard]] fe2::SectionKinematics fixed_face()
{
    fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d::Zero();
    kin.R = Eigen::Matrix3d::Identity();
    return kin;
}

// Face B of a prism along the global x axis whose face A is held fixed, moved as
// the end section of a two-node beam with constant section strains.
[[nodiscard]] fe2::SectionKinematics moving_face(double length, const Vector6& strain)
{
    const Vector6 q = length * chord_map(length) * strain;
    fe2::SectionKinematics kin;
    kin.centroid = Eigen::Vector3d{length, 0.0, 0.0};
    kin.R = Eigen::Matrix3d::Identity();
    kin.u_local = Eigen::Vector3d{q[0], q[3], q[4]};
    kin.theta_local = Eigen::Vector3d{q[5], q[1], q[2]};
    return kin;
}

[[nodiscard]] fe2::BeamEnds prism_kinematics(double length, const Vector6& strain)
{
    fe2::BeamEnds ek;
    ek.element_id = 0;
    ek.point_a = {0.0, 0.0, 0.0};
    ek.point_b = {length, 0.0, 0.0};
    ek.up = {0.0, 1.0, 0.0};
    ek.face_a = fixed_face();
    ek.face_b = moving_face(length, strain);
    return ek;
}

[[nodiscard]] fe2::LocalSpec prism_spec()
{
    return fe2::LocalSpec{
        .width = section_width,
        .height = section_height,
        .nx = 2,
        .ny = 2,
        .nz = layers,
        .hex_order = mesh::Hex::hex27,
    };
}

[[nodiscard]] Material<mat::Solid3D> elastic_continuum(double young, double poisson)
{
    mat::ElasticMaterial3D site{young, poisson};
    return Material<mat::Solid3D>{site, mat::ElasticUpdate{}};
}

// Local model with the elastic material, one load increment, tight local
// tolerances, no tangent regularization and the condensed tangent.
[[nodiscard]] fe2::ContinuumLocal<> make_elastic_local(fe2::LocalDomain& sub)
{
    fe2::ContinuumLocal<> local_model{sub,
                                      fe2::Materials{.concrete = elastic_continuum(E, nu)},
                                      {.newton = {.max_iter = 20, .atol = 1.0e-12, .rtol = 1.0e-12},
                                       .first = {.count = 1, .max_bisections = 0},
                                       .tangent = {.mode = fe2::TangentMode::condensed,
                                                   .correction = fe2::Correction::none,
                                                   .floor = 0.0},
                                       .vtk = {.interval = 0}}};
    return local_model;
}

struct PrismSolve {
    bool converged{false};
    fe2::SectionResponse response{};
};

[[nodiscard]] PrismSolve solve_prism(double length, const Vector6& strain)
{
    fe2::Coordinator coordinator;
    coordinator.add(prism_kinematics(length, strain));
    coordinator.build(prism_spec());
    auto local_model = make_elastic_local(coordinator.domains()[0]);

    PrismSolve out;
    out.converged = local_model.solve_step(0.0).converged;
    if (out.converged) {
        out.response = local_model.response(section_width, section_height, 1.0e-6);
    }
    return out;
}

// ── Gauss-point integration over the local model ────────────────────────────

using GaussStates = std::vector<std::vector<elem::PointSnapshot>>;
using QuadratureWeights = std::vector<std::vector<double>>;

// Weight times Jacobian determinant of every Gauss point, the same factors the
// continuum elements use to assemble their internal forces.
[[nodiscard]] QuadratureWeights quadrature_weights(Domain<3>& domain)
{
    QuadratureWeights weights;
    weights.reserve(domain.num_cells());
    for (auto& geometry : domain.cells()) {
        std::vector<double> element_weights;
        element_weights.reserve(geometry.num_points());
        for (std::size_t gp = 0; gp < geometry.num_points(); ++gp) {
            element_weights.push_back(geometry.weight(gp) *
                                      geometry.measure_density(geometry.xi(gp)));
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
            work +=
                weights[e][gp] * stress[e][gp].stress.dot(to[e][gp].strain - from[e][gp].strain);
        }
    }
    return work;
}

// Integral of (sigma(to) - sigma(from)) : (eps(to) - eps(from)) over the local model.
[[nodiscard]] double
increment_energy(const QuadratureWeights& weights, const GaussStates& from, const GaussStates& to)
{
    double work = 0.0;
    for (std::size_t e = 0; e < weights.size(); ++e) {
        for (std::size_t gp = 0; gp < weights[e].size(); ++gp) {
            work +=
                weights[e][gp] *
                (to[e][gp].stress - from[e][gp].stress).dot(to[e][gp].strain - from[e][gp].strain);
        }
    }
    return work;
}

// ── Macro cantilever ────────────────────────────────────────────────────────

constexpr std::size_t beam_dofs = 6;
constexpr int beam_elements = 4;
constexpr double span = 2.0;
constexpr std::size_t coupled_element = 1; // an interior element, x in [0.5, 1.0]
constexpr int load_steps = 2;

using StructModel = Model<elem::StructuralElement, mat::Timoshenko3D, beam_dofs>;
using BeamElement = elem::Beam<mat::Timoshenko3D, 3, kin::beam::SmallRotation>;
using MacroSolver = NonlinearAnalysis<StructModel>;
using MacroBridge = fe2::BeamBridge<StructModel, BeamElement>;
using TwoScaleAnalysis =
    fe2::Analysis<MacroSolver, MacroBridge, fe2::ContinuumLocal<>, fe2::SerialExecutor>;

// Cantilever along the global x axis: two-node beams with one-point integration,
// which give the exact nodal solution under end moments and axial force.
void build_cantilever_mesh(Domain<3>& domain)
{
    for (int i = 0; i <= beam_elements; ++i) {
        domain.add_node(i, span * static_cast<double>(i) / beam_elements, 0.0, 0.0);
    }
    for (int e = 0; e < beam_elements; ++e) {
        PetscInt conn[2] = {e, e + 1};
        static_cast<void>(domain.add_cell<mesh::Lagrange<3, 2>>(gauss::Legendre<1>{},
                                                                static_cast<std::size_t>(e), conn));
    }
    domain.build();
}

[[nodiscard]] StructModel::container_type elastic_beam_elements(Domain<3>& domain)
{
    const SectionProperties section{};
    mat::TimoshenkoMaterial3D section_law{{.E = E,
                                           .G = G,
                                           .A = section.area,
                                           .Iy = section.inertia_y,
                                           .Iz = section.inertia_z,
                                           .J = section.torsion,
                                           .ky = shear_coefficient,
                                           .kz = shear_coefficient}};
    Material<mat::Timoshenko3D> material{section_law, mat::ElasticUpdate{}};

    StructModel::container_type elements;
    elements.reserve(domain.num_cells());
    for (auto& geometry : domain.cells()) {
        elements.emplace_back(BeamElement{&geometry, material});
    }
    return elements;
}

// Clamps the base and applies [F_x, F_y, F_z, M_x, M_y, M_z] at the tip.
void load_tip(StructModel& model, const std::array<double, 6>& tip_load)
{
    model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});
    model.setup();
    model.add_load(static_cast<std::size_t>(beam_elements), tip_load[0], tip_load[1], tip_load[2],
                   tip_load[3], tip_load[4], tip_load[5]);
}

[[nodiscard]] std::array<double, 6> node_dofs(const StructModel& model, std::size_t node_id)
{
    std::array<double, 6> out{};
    const auto& node = model.domain().node(node_id);
    const PetscScalar* values = nullptr;
    VecGetArrayRead(model.displacement(), &values);
    std::size_t k = 0;
    for (const auto index : node.dofs()) {
        if (k < out.size()) {
            out[k++] = values[index];
        }
    }
    VecRestoreArrayRead(model.displacement(), &values);
    return out;
}

// Translations and rotations are compared against their own scales.
void check_tip(const std::array<double, 6>& actual,
               const std::array<double, 6>& expected,
               const char* what)
{
    const double translation_scale =
        std::max({std::abs(expected[0]), std::abs(expected[1]), std::abs(expected[2])});
    const double rotation_scale =
        std::max({std::abs(expected[3]), std::abs(expected[4]), std::abs(expected[5])});
    for (std::size_t i = 0; i < 6; ++i) {
        const double scale = i < 3 ? translation_scale : rotation_scale;
        INFO(what << ", tip dof " << i << ": " << actual[i] << " against " << expected[i]);
        CHECK(std::abs(actual[i] - expected[i]) <= tolerance * scale);
    }
}

// Writes the verification record of one quantity of this test.
void verify(std::string_view quantity,
            double observed,
            double reference,
            double tol,
            std::string_view source)
{
    fall_n::test::record({"fe2.consistency", quantity, observed, reference, tol, source});
}

// Writes the record of a value checked against the bounds [lower, upper]: the reference is
// their midpoint and the tolerance half their width, so the record passes when the check does.
void verify_bounds(
    std::string_view quantity, double value, double lower, double upper, std::string_view source)
{
    verify(quantity, value, 0.5 * (lower + upper), 0.5 * (upper - lower), source);
}

} // namespace

// ── 1. Section stiffness of the local model ─────────────────────────────────

TEST_CASE("an elastic local prism returns EA, EI_y and EI_z as its section stiffness")
{
    constexpr double length = 0.6;
    const Vector6 k = reference_stiffness();

    // A uniform stretch plus pure bending about both axes, without shear or twist.
    Vector6 strain;
    strain << 2.0e-4, 1.5e-3, -1.0e-3, 0.0, 0.0, 0.0;

    const auto solve = solve_prism(length, strain);
    REQUIRE(solve.converged);
    const auto& response = solve.response;

    // the tangent is the condensed local stiffness, not regularized
    CHECK(response.status == fe2::ResponseStatus::ok);
    CHECK(response.scheme == fe2::TangentScheme::condensed);
    CHECK(response.condensation.status == fe2::CondensationStatus::success);
    CHECK_FALSE(response.regularized);
    const Matrix6 tangent = response.tangent;
    CHECK(response.asymmetry <= tolerance * tangent.norm());

    // the section forces are EA eps, EI_y kappa_y and EI_z kappa_z, the rest zero
    const Vector6 expected_forces = k.cwiseProduct(strain);
    for (int i = 0; i < 6; ++i) {
        INFO("force " << i << ": " << response.forces[i] << " against " << expected_forces[i]);
        CHECK(std::abs(response.forces[i] - expected_forces[i]) <= force_tolerance(k, strain, i));
    }

    // In section strains the tangent is T^T D T: EA, EI_y and EI_z on the
    // diagonal and no coupling between any two section strains.
    const Matrix6 chord = chord_map(length);
    const Matrix6 section_tangent = chord.transpose() * tangent * chord;
    for (int i = 0; i < 3; ++i) {
        INFO("section stiffness " << i << ": " << section_tangent(i, i) << " against " << k[i]);
        CHECK(std::abs(section_tangent(i, i) - k[i]) <= tolerance * k[i]);
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            INFO("coupling (" << i << ", " << j << "): " << section_tangent(i, j));
            CHECK(std::abs(section_tangent(i, j)) <= tolerance * std::sqrt(k[i] * k[j]));
        }
    }

    constexpr std::string_view exact = "exact for uniform stretch and pure bending";
    verify("EA of the prism over E A", section_tangent(0, 0) / k[0], 1.0, tolerance, exact);
    verify("EI_y of the prism over E I_y", section_tangent(1, 1) / k[1], 1.0, tolerance, exact);
    verify("EI_z of the prism over E I_z", section_tangent(2, 2) / k[2], 1.0, tolerance, exact);
    double coupling = 0.0;
    double force_gap = 0.0;
    for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
            coupling = std::max(coupling, std::abs(section_tangent(i, j)) / std::sqrt(k[i] * k[j]));
        }
        force_gap = std::max(force_gap, std::abs(response.forces[i] - expected_forces[i]) /
                                            force_tolerance(k, strain, i) * tolerance);
    }
    verify("largest coupling term over sqrt(k_i k_j)", coupling, 0.0, tolerance, exact);
    verify("largest section force error over its energy scale", force_gap, 0.0, tolerance, exact);

    MESSAGE("chord-coordinate diagonal: D(1,1) = " << tangent(1, 1) << " for EI_y = " << k[1]
                                                   << ", D(2,2) = " << tangent(2, 2)
                                                   << " for EI_z = " << k[2]);
}

TEST_CASE("the shear and torsion terms of an elastic local prism lie within their energy bounds")
{
    constexpr double length = 0.6;
    const SectionProperties section{};
    const Vector6 k = reference_stiffness();

    Vector6 strain;
    strain << 2.0e-4, 1.5e-3, -1.0e-3, 4.0e-4, -3.0e-4, 1.0e-3;

    const auto solve = solve_prism(length, strain);
    REQUIRE(solve.converged);
    const Matrix6 chord = chord_map(length);
    const Matrix6 section_tangent = chord.transpose() * solve.response.tangent * chord;

    // Shear with both faces held. Lower bound: complementary energy of the
    // elementary flexure stresses, exact for any Poisson's ratio, which gives
    // 1 / (L^2 / (12 EI) + 1 / (k G A)) with k = 5/6. Upper bound: energy of a
    // C1 quadratic spline deflection that the quadratic mesh contains, valid for
    // Poisson's ratio zero: 12 EI / L^2 * n^2 / (n^2 - 1) for n layers.
    const double kga = k[3];
    const double n2 = static_cast<double>(layers * layers);
    auto lower_shear = [&](double ei) { return 1.0 / (length * length / (12.0 * ei) + 1.0 / kga); };
    auto upper_shear = [&](double ei) { return 12.0 * ei / (length * length) * n2 / (n2 - 1.0); };

    // shear along y works with bending about z, shear along z with bending about y
    for (const int index : {3, 4}) {
        const double ei = index == 3 ? k[2] : k[1];
        const double value = section_tangent(index, index);
        const double implied_shear =
            1.0 / (G * section.area * (1.0 / value - length * length / (12.0 * ei)));
        MESSAGE("shear term " << index << ": " << value << " in [" << lower_shear(ei) << ", "
                              << upper_shear(ei) << "], implied shear coefficient "
                              << implied_shear);
        CHECK(value >= lower_shear(ei) * (1.0 - tolerance));
        CHECK(value <= upper_shear(ei) * (1.0 + tolerance));
        verify_bounds(index == 3 ? "shear term along y, within its energy bounds"
                                 : "shear term along z, within its energy bounds",
                      value, lower_shear(ei) * (1.0 - tolerance),
                      upper_shear(ei) * (1.0 + tolerance),
                      "1 / (L^2 / (12 EI) + 1 / (k G A)) to (12 EI / L^2) n^2 / (n^2 - 1)");
    }

    // Torsion with warping restrained at both faces. Lower bound G J from the
    // Saint-Venant stresses, upper bound G I_p from rigid rotation of the sections.
    const double torsion = section_tangent(5, 5);
    MESSAGE("torsion term: " << torsion << " in [" << G * section.torsion << ", "
                             << G * section.polar << "]");
    CHECK(torsion >= G * section.torsion * (1.0 - tolerance));
    CHECK(torsion <= G * section.polar * (1.0 + tolerance));
    verify_bounds("torsion term, within its energy bounds", torsion,
                  G * section.torsion * (1.0 - tolerance), G * section.polar * (1.0 + tolerance),
                  "G J to G I_p");
}

// ── 2. Elastic two-scale cantilever ─────────────────────────────────────────

TEST_CASE(
    "an elastic two-scale cantilever under end moments and axial force matches the single-scale beam")
{
    const Vector6 k = reference_stiffness();

    // Uniform section strains of the exact solution.
    constexpr double axial_strain = 1.0e-3;
    constexpr double curvature_y = 4.0e-3;
    constexpr double curvature_z = -3.0e-3;
    Vector6 exact_strain;
    exact_strain << axial_strain, curvature_y, curvature_z, 0.0, 0.0, 0.0;
    const std::array<double, 6> tip_load{k[0] * axial_strain, 0.0, 0.0, 0.0, k[1] * curvature_y,
                                         k[2] * curvature_z};

    // u_z' = -theta_y and u_y' = theta_z follow from zero shear strain.
    const std::array<double, 6> exact_tip{axial_strain * span,
                                          0.5 * curvature_z * span * span,
                                          -0.5 * curvature_y * span * span,
                                          0.0,
                                          curvature_y * span,
                                          curvature_z * span};

    // single-scale elastic beam
    Domain<3> reference_domain;
    build_cantilever_mesh(reference_domain);
    StructModel reference_model{reference_domain, elastic_beam_elements(reference_domain)};
    load_tip(reference_model, tip_load);
    MacroSolver reference_solver{reference_model};
    reference_solver.set_log(fall_n::solve::Trace::off);
    REQUIRE(reference_solver.solve());
    const auto reference_tip = node_dofs(reference_model, static_cast<std::size_t>(beam_elements));
    check_tip(reference_tip, exact_tip, "single-scale beam against the closed form");

    // the same beam with one element replaced by the elastic local prism
    Domain<3> domain;
    build_cantilever_mesh(domain);
    StructModel model{domain, elastic_beam_elements(domain)};
    load_tip(model, tip_load);

    fe2::Coordinator coordinator;
    coordinator.add(MacroBridge{model}.extract_ends(coupled_element));
    coordinator.build(prism_spec());

    fe2::CoupledModel<MacroBridge, fe2::ContinuumLocal<>> two_scale_model{MacroBridge{model}};
    two_scale_model.add(two_scale_model.bridge().find_site(coupled_element),
                        make_elastic_local(coordinator.domains()[0]));

    MacroSolver solver{model};
    solver.set_log(fall_n::solve::Trace::off);
    TwoScaleAnalysis analysis(solver, std::move(two_scale_model),
                              {.coupling = fe2::Coupling::two_way,
                               .max_iter = 8,
                               .rtol = {.force = 1.0e-10, .tangent = 1.0e-10},
                               .relaxation = fe2::NoRelaxation{},
                               .start_step = 1,
                               .section = {.width = section_width, .height = section_height}},
                              fe2::SerialExecutor{});

    REQUIRE(analysis.initialize());
    solver.begin_incremental({.count = load_steps, .max_bisections = 0});
    for (int step = 1; step <= load_steps; ++step) {
        INFO("load step " << step);
        REQUIRE(analysis.step());
        CHECK(analysis.report().converged);
        CHECK(analysis.report().stop_reason == fe2::StopReason::converged);
        MESSAGE("load step " << step << ": " << analysis.report().num_iter
                             << " staggered iterations");
    }

    // the coupled section carries the local response
    const auto* coupled_beam = model.elements()[coupled_element].as<BeamElement>();
    REQUIRE(coupled_beam != nullptr);
    CHECK(coupled_beam->has_override(0));

    // the local forces and the macro section strain are those of the exact solution
    REQUIRE(analysis.responses().size() == 1);
    const Vector6 local_forces = analysis.responses()[0].forces;
    const Vector6 expected_forces = k.cwiseProduct(exact_strain);
    const Vector6 macro_strain = MacroBridge{model}.extract(analysis.model().site(0)).strain;
    double force_gap = 0.0;
    double strain_gap = 0.0;
    for (int i = 0; i < 6; ++i) {
        INFO("component " << i << ": local force " << local_forces[i] << " against "
                          << expected_forces[i] << ", macro strain " << macro_strain[i]
                          << " against " << exact_strain[i]);
        CHECK(std::abs(local_forces[i] - expected_forces[i]) <=
              force_tolerance(k, exact_strain, i));
        CHECK(std::abs(macro_strain[i] - exact_strain[i]) <= strain_tolerance(k, exact_strain, i));
        force_gap = std::max(force_gap, std::abs(local_forces[i] - expected_forces[i]) /
                                            force_tolerance(k, exact_strain, i) * tolerance);
        strain_gap = std::max(strain_gap, std::abs(macro_strain[i] - exact_strain[i]) /
                                              strain_tolerance(k, exact_strain, i) * tolerance);
    }
    constexpr std::string_view beam = "the single-scale beam";
    verify("two-way cantilever, largest local force error over its energy scale", force_gap, 0.0,
           tolerance, beam);
    verify("two-way cantilever, largest macro strain error over its energy scale", strain_gap, 0.0,
           tolerance, beam);

    const auto tip = node_dofs(model, static_cast<std::size_t>(beam_elements));
    check_tip(tip, reference_tip, "two-scale against single-scale beam");
    check_tip(tip, exact_tip, "two-scale beam against the closed form");
}

// ── 3. Hill-Mandel condition ────────────────────────────────────────────────

TEST_CASE("the section forces of an elastic local prism satisfy the Hill-Mandel condition")
{
    constexpr double length = 0.6;
    const Vector6 k = reference_stiffness();

    Vector6 first;
    first << 2.0e-4, 1.0e-3, -1.5e-3, 3.0e-4, -2.0e-4, 1.0e-3;
    Vector6 second;
    second << 5.0e-4, 2.5e-3, -2.5e-3, 5.0e-4, -6.0e-4, 1.5e-3;
    // a state without shear strain, whose face shear forces vanish
    Vector6 third;
    third << 8.0e-4, 3.0e-3, -3.5e-3, 0.0, 0.0, 2.0e-3;

    fe2::Coordinator coordinator;
    coordinator.add(prism_kinematics(length, first));
    coordinator.build(prism_spec());
    auto& sub = coordinator.domains()[0];
    auto local_model = make_elastic_local(sub);

    // The state-transfer hook receives the element container of the local model
    // once it is built; keep a reader of the Gauss-point states.
    std::function<GaussStates()> read_gauss_states;
    local_model.set_state_transfer([&read_gauss_states](auto& elements) {
        const auto* container = &elements;
        read_gauss_states = [container]() {
            GaussStates states;
            states.reserve(container->size());
            for (const auto& element : *container) {
                states.push_back(element.point_snapshots(nullptr));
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
    const double prism_volume = section_width * section_height * length;
    CHECK(std::abs(volume - prism_volume) <= 1.0e-12 * prism_volume);

    struct LocalState {
        Vector6 strain{Vector6::Zero()};
        Vector6 chord{Vector6::Zero()}; // q = L T e, face A fixed
        Vector6 forces{Vector6::Zero()};
        Matrix6 tangent{Matrix6::Zero()};
        GaussStates gauss{};
    };
    auto solve_state = [&](const Vector6& strain) {
        local_model.drive(fixed_face(), moving_face(length, strain));
        REQUIRE(local_model.solve_step(0.0).converged);
        REQUIRE(static_cast<bool>(read_gauss_states));
        LocalState state;
        state.strain = strain;
        state.chord = length * chord_map(length) * strain;
        state.gauss = read_gauss_states();
        const auto response = local_model.response(section_width, section_height, 1.0e-6);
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
    INFO("work over the general increment: macro " << macro_work << ", local " << micro_work);
    CHECK(std::abs(macro_work - micro_work) <= tolerance * std::abs(micro_work));
    verify("Hill-Mandel, macro work over the volume integral of sigma : d eps",
           macro_work / micro_work, 1.0, tolerance, "equal");

    // The tangent stores the same energy as the local model for that increment.
    const double micro_energy = increment_energy(weights, s1.gauss, s2.gauss);
    const double macro_energy = length * chord_increment.dot(s2.tangent * chord_increment);
    INFO("energy of the increment: tangent " << macro_energy << ", local " << micro_energy);
    CHECK(std::abs(macro_energy - micro_energy) <= tolerance * micro_energy);
    verify("energy stored by the tangent over that of the local model", macro_energy / micro_energy,
           1.0, tolerance, "equal");

    // In section strains the work misses (L^2 / 2) (V_y dkappa_z - V_z dkappa_y):
    // the face-B moment is paired with the mean curvature of the prism.
    const Vector6 section_delta = second - first;
    const double section_work = length * s2.forces.dot(section_delta);
    const double moment_shift =
        0.5 * length * length * (s2.forces[3] * section_delta[2] - s2.forces[4] * section_delta[1]);
    MESSAGE("work in section strains differs from the local work by "
            << (micro_work - section_work) / micro_work << " of it");
    CHECK(std::abs(micro_work - section_work - moment_shift) <= tolerance * std::abs(micro_work));

    // An increment that ends at a state without face shear: the work in
    // section strains is then exact.
    for (int i = 3; i < 5; ++i) {
        INFO("face shear " << i << ": " << s3.forces[i]);
        CHECK(std::abs(s3.forces[i]) <= force_tolerance(k, third, i));
    }
    const double micro_work_23 = stress_work(weights, s3.gauss, s2.gauss, s3.gauss);
    const double section_work_23 = length * s3.forces.dot(third - second);
    INFO("work over the increment without shear: section " << section_work_23 << ", local "
                                                           << micro_work_23);
    CHECK(std::abs(section_work_23 - micro_work_23) <= tolerance * std::abs(micro_work_23));
    verify("work in section strains over the local work, increment without face shear",
           section_work_23 / micro_work_23, 1.0, tolerance, "equal");
}
