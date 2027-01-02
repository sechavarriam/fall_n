// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// ExplicitAnalysis, the central difference method with a lumped mass.
//
// A chain of three springs with unit masses, written here without a mesh, has closed forms for
// everything the method does: a mode started at rest follows u_n = φ cos(ω̃ t_n) with
// cos(ω̃ Δt) = 1 − ω² Δt² / 2, to the last digits, and the stability bound is Δt_cr = 2/ω_max.
// An elastic bar of solid elements loaded by a step force at its free end is the verification
// against a wave: at the Courant number 1 the lumped central difference method carries the
// front one cell per step and gives the exact particle velocity P/(ρ c A) behind it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Damping.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/TimeSpan.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

constexpr PetscInt size = 3; // unknowns of the chain [-]

/// The values of a vector of `size` unknowns.
std::array<double, 3> values(Vec v)
{
    const PetscScalar* a = nullptr;
    REQUIRE(VecGetArrayRead(v, &a) == PETSC_SUCCESS);
    const std::array<double, 3> out{a[0], a[1], a[2]};
    REQUIRE(VecRestoreArrayRead(v, &a) == PETSC_SUCCESS);
    return out;
}

/// Writes three values into a vector of `size` unknowns.
void fill(Vec v, const std::array<double, 3>& entries)
{
    const std::array<PetscInt, 3> rows{0, 1, 2};
    REQUIRE(VecSetValues(v, size, rows.data(), entries.data(), INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(v) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(v) == PETSC_SUCCESS);
}

/// Three unknowns in a chain of springs of stiffness k fixed at both ends, with a mass m each:
/// r(u) = K u, K = k tridiag(−1, 2, −1), M_L = m I. Its modes are φ_j = sin(i j π / 4) with
/// ω_j² = (k/m) (2 − 2 cos(j π / 4)). It offers the four capabilities of the explicit analysis
/// and the tangent stiffness that the estimate of the stability bound uses.
class Chain {
    double k_;                         ///< stiffness of each spring [F/L]
    double m_;                         ///< mass of each unknown [M]
    std::array<double, 3> accepted_{}; ///< accepted unknowns [L]
    std::array<double, 3> trial_{};    ///< trial unknowns [L]
    double time_{0.0};                 ///< trial time [T]

public:
    /// A chain with stiffness k and mass m per unknown.
    Chain(double k, double m) : k_{k}, m_{m} {}

    [[nodiscard]] petsc::OwnedUnknowns make_vector() const
    {
        Vec v = nullptr;
        REQUIRE(VecCreateSeq(PETSC_COMM_SELF, size, &v) == PETSC_SUCCESS);
        REQUIRE(VecSet(v, 0.0) == PETSC_SUCCESS);
        return petsc::OwnedUnknowns{v};
    }
    [[nodiscard]] petsc::OwnedMat make_matrix() const
    {
        Mat A = nullptr;
        REQUIRE(MatCreateSeqDense(PETSC_COMM_SELF, size, size, nullptr, &A) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        return petsc::OwnedMat{A};
    }
    void assemble_residual(petsc::Unknowns u, petsc::Unknowns r)
    {
        set_trial(u);
        const auto& x = trial_;
        fill(r,
             {k_ * (2.0 * x[0] - x[1]), k_ * (2.0 * x[1] - x[0] - x[2]), k_ * (2.0 * x[2] - x[1])});
    }
    void assemble_K_T(petsc::Unknowns u, Mat K)
    {
        set_trial(u);
        const std::array<double, 9> entries{2.0 * k_, -k_, 0.0, -k_,     2.0 * k_,
                                            -k_,      0.0, -k_, 2.0 * k_};
        const std::array<PetscInt, 3> rows{0, 1, 2};
        REQUIRE(MatZeroEntries(K) == PETSC_SUCCESS);
        REQUIRE(MatSetValues(K, size, rows.data(), size, rows.data(), entries.data(),
                             INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    }
    void set_trial(petsc::Unknowns u) { trial_ = values(u); }
    void commit(petsc::Unknowns u)
    {
        accepted_ = values(u);
        trial_ = accepted_;
    }
    void revert() { trial_ = accepted_; }
    void unknowns(petsc::Unknowns u) const { fill(u, accepted_); }
    void lumped_mass(petsc::Unknowns m) { REQUIRE(VecSet(m, m_) == PETSC_SUCCESS); }
    void set_time(double t) { time_ = t; }

    /// The accepted unknowns, for the checks.
    [[nodiscard]] const std::array<double, 3>& accepted() const { return accepted_; }
    /// The trial time, for the checks.
    [[nodiscard]] double trial_time() const { return time_; }
};

// The chain offers what the explicit analysis asks for, and nothing of a mesh.
static_assert(solve::ResidualAssembling<Chain>);
static_assert(solve::HistoryCommitting<Chain>);
static_assert(solve::MassLumping<Chain>);
static_assert(solve::TimeDependent<Chain>);
static_assert(!solve::MassAssembling<Chain>);
static_assert(!solve::StateCheckpointing<Chain>);
static_assert(solve::Steppable<fall_n::ExplicitAnalysis<Chain>>);

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
static_assert(solve::Steppable<fall_n::ExplicitAnalysis<SolidModel>>);
static_assert(solve::Steppable<fall_n::ExplicitAnalysis<solve::Problem>>);

} // namespace

TEST_CASE("a mode of a chain follows the discrete solution of central differences")
{
    constexpr double k = 400.0;
    constexpr double m = 2.0;
    const double omega = std::sqrt((k / m) * (2.0 - 2.0 * std::cos(std::numbers::pi / 4.0)));
    const std::array<double, 3> mode{std::sin(std::numbers::pi / 4.0), 1.0,
                                     std::sin(3.0 * std::numbers::pi / 4.0)};

    Chain chain{k, m};
    fall_n::ExplicitAnalysis analysis{chain};
    const petsc::OwnedUnknowns start = chain.make_vector();
    fill(start, {1.0e-3 * mode[0], 1.0e-3 * mode[1], 1.0e-3 * mode[2]});
    analysis.set_initial_displacement(start);

    // Released from rest, the mode keeps its shape and its amplitude follows cos(ω̃ t_n) with
    // cos(ω̃ Δt) = 1 − ω² Δt² / 2: the frequency of the discrete method, not of the chain.
    const double dt = 0.2 / omega;
    const double discrete = std::acos(1.0 - 0.5 * omega * omega * dt * dt);
    analysis.set_time_step(dt);
    for (int n = 1; n <= 200; ++n) {
        REQUIRE(analysis.step());
        const double amplitude = 1.0e-3 * std::cos(discrete * n);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(chain.accepted()[i] == doctest::Approx(amplitude * mode[i]).epsilon(1.0e-9));
        }
    }
    CHECK(analysis.num_steps() == 200);
    CHECK(analysis.time() == doctest::Approx(200.0 * dt).epsilon(1.0e-12));
    CHECK(chain.trial_time() == doctest::Approx(analysis.time()).epsilon(1.0e-14));

    // The energy of the discrete method, with the velocity at the same instant, stays within
    // the factor 1 ± (ω Δt)² / 4 of its start.
    const std::array<double, 3> u = values(analysis.solution());
    const std::array<double, 3> v = values(analysis.velocity());
    double kinetic = 0.0;
    double strain = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
        kinetic += 0.5 * m * v[i] * v[i];
        strain += 0.5 * m * omega * omega * u[i] * u[i];
    }
    const double start_energy = 0.5 * m * omega * omega * 1.0e-6 * 2.0;
    CHECK(kinetic + strain == doctest::Approx(start_energy).epsilon(0.011));
}

TEST_CASE("the stability bound of central differences is two over the largest frequency")
{
    constexpr double k = 400.0;
    constexpr double m = 2.0;
    const double largest =
        std::sqrt((k / m) * (2.0 - 2.0 * std::cos(3.0 * std::numbers::pi / 4.0)));
    const double bound = 2.0 / largest;

    Chain chain{k, m};
    fall_n::ExplicitAnalysis analysis{chain};
    const double estimate = analysis.critical_time_step();
    // The Rayleigh quotient never exceeds the largest eigenvalue, so the estimate of the bound
    // is never below the bound.
    CHECK(estimate >= bound * (1.0 - 1.0e-12));
    CHECK(estimate == doctest::Approx(bound).epsilon(1.0e-6));

    // Just below the bound the highest mode stays bounded, and just above it grows.
    const std::array<double, 3> highest{std::sin(3.0 * std::numbers::pi / 4.0), -1.0,
                                        std::sin(9.0 * std::numbers::pi / 4.0)};
    const auto run = [&](double factor) {
        Chain trial{k, m};
        fall_n::ExplicitAnalysis explicit_run{trial};
        const petsc::OwnedUnknowns start = trial.make_vector();
        fill(start, {1.0e-3 * highest[0], 1.0e-3 * highest[1], 1.0e-3 * highest[2]});
        explicit_run.set_initial_displacement(start);
        explicit_run.set_time_step(factor * bound);
        double peak = 0.0;
        for (int n = 0; n < 400; ++n) {
            if (!explicit_run.step()) {
                return std::numeric_limits<double>::infinity();
            }
            peak = std::max(peak, std::abs(trial.accepted()[1]));
        }
        return peak;
    };
    CHECK(run(0.99) <= 1.0e-3 * (1.0 + 1.0e-9));
    CHECK(run(1.01) > 1.0);

    // A step needs a positive size.
    CHECK_THROWS_AS(analysis.set_time_step(0.0), fall_n::Error);
    fall_n::ExplicitAnalysis<Chain> unset{chain};
    CHECK_THROWS_AS(unset.step(), fall_n::Error);
}

TEST_CASE("a step load sends a wave along an elastic bar at its speed")
{
    // A bar of 20 cubic cells along z, with Poisson's ratio 0 so that the motion is uniaxial.
    constexpr int cells = 20;
    constexpr double side = 0.5;    // side of the square section [L]
    constexpr double length = 10.0; // length of the bar [L]
    constexpr double E = 200.0;     // Young's modulus [F/L²]
    constexpr double rho = 2.0;     // mass density [M/L³]
    constexpr double P = 0.3;       // total force on the free end [F]
    const double h = length / cells;
    const double c = std::sqrt(E / rho);
    const double area = side * side;

    auto mesh = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = side,
                                                             .height = side,
                                                             .length = length,
                                                             .num_cells_x = 1,
                                                             .num_cells_y = 1,
                                                             .num_cells_z = cells});
    SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{E, 0.0}};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    model.set_density(rho);

    // The step force, as a pattern in time: a quarter on each node of the free end.
    fall_n::bc::Pattern<3> step_load;
    for (const int i : {0, 1}) {
        for (const int j : {0, 1}) {
            fall_n::bc::NodalLoad<3> push{
                .node_id = static_cast<std::size_t>(mesh.second.node_id(i, j, cells)),
                .components = {}};
            push.components[2] = fall_n::bc::constant(0.25 * P);
            step_load.add_load(push);
        }
    }
    model.set_pattern(step_load);

    fall_n::ExplicitAnalysis analysis{model};

    // The uniaxial mode that alternates from layer to layer has the frequency 2 c / h, so the
    // stability bound of the mesh is at most the time of the wave across one cell.
    const double bound = analysis.critical_time_step(200);
    MESSAGE("critical step over h / c: " << bound / (h / c));
    CHECK(bound <= (h / c) * 1.001);
    CHECK(bound > 0.3 * h / c);

    // At the Courant number 1 the front moves one cell per step. After 10 steps the cells
    // behind it move at the particle velocity P / (ρ c A), and the ones ahead are at rest.
    const double dt = h / c;
    const double particle = P / (rho * c * area);
    REQUIRE(analysis.solve({.end = 10.0 * dt, .dt = dt}));
    CHECK(analysis.num_steps() == 10);

    for (int layer = 0; layer <= cells; ++layer) {
        const auto node = static_cast<std::size_t>(mesh.second.node_id(0, 0, layer));
        const double u = fall_n::io::nodal_dof_value(model, model.displacement(), node, 2);
        // The node at k cells from the free end has moved since the front reached it.
        const int k = cells - layer;
        const double expected = (k <= 10) ? particle * (10 - k) * dt : 0.0;
        CHECK(u == doctest::Approx(expected).epsilon(1.0e-9).scale(particle * dt));
    }

    // The state is of the model: the accepted time and the accepted displacement.
    CHECK(model.time() == doctest::Approx(10.0 * dt).epsilon(1.0e-12));
}

TEST_CASE("a cantilever of Timoshenko beams vibrates in its first bending mode")
{
    // A cantilever along x of 16 two-node beams with a square section of side b, L / b = 10.
    constexpr int count = 16;
    constexpr double L = 2.0;
    constexpr double b = 0.2;
    constexpr double E = 2.0e5;
    constexpr double G = 1.0e5;
    constexpr double rho = 8.0e-3;
    constexpr double area = b * b;
    constexpr double inertia = b * b * b * b / 12.0;
    const double h = L / count;

    fall_n::Domain<3> domain;
    for (int i = 0; i <= count; ++i) {
        domain.add_node(i, L * i / count, 0.0, 0.0);
    }
    for (int e = 0; e < count; ++e) {
        std::array<PetscInt, 2> conn{e, e + 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0, conn.data());
    }
    domain.build();
    const fall_n::Material section{fall_n::mat::ElasticSection3D{{.E = E,
                                                                  .G = G,
                                                                  .A = area,
                                                                  .Iy = inertia,
                                                                  .Iz = inertia,
                                                                  .J = 0.1406 * b * b * b * b,
                                                                  .ky = 5.0 / 6.0,
                                                                  .kz = 5.0 / 6.0}}};
    using BeamModel = fall_n::Model<fall_n::elem::TimoshenkoBeam<2>>;
    static_assert(solve::MassLumping<BeamModel>);
    BeamModel model{domain, section};
    model.fix(0);
    model.setup();
    model.set_density(rho);

    // The lumped mass of a beam along a global axis: ρ A h on the translations of an inner
    // node, and the rotary inertia of the section over h on its rotations, ρ (I_y + I_z) h
    // about the axis and ρ I h about the other two. The tip has half of each.
    const petsc::OwnedUnknowns m = model.make_vector();
    model.lumped_mass(m);
    const petsc::OwnedDofField m_field = petsc::make_dof_field(model.dm());
    petsc::to_dof_field(model.dm(), m, INSERT_VALUES, m_field);
    const auto mass_of = [&](std::size_t node, std::size_t dof) {
        return fall_n::io::nodal_dof_value(model, m_field, node, dof);
    };
    for (std::size_t dof = 0; dof < 3; ++dof) {
        CHECK(mass_of(5, dof) == doctest::Approx(rho * area * h).epsilon(1.0e-12));
        CHECK(mass_of(count, dof) == doctest::Approx(0.5 * rho * area * h).epsilon(1.0e-12));
    }
    CHECK(mass_of(5, 3) == doctest::Approx(rho * 2.0 * inertia * h).epsilon(1.0e-12));
    CHECK(mass_of(5, 4) == doctest::Approx(rho * inertia * h).epsilon(1.0e-12));
    CHECK(mass_of(5, 5) == doctest::Approx(rho * inertia * h).epsilon(1.0e-12));

    // The first mode of K φ = ω² M_L φ, from the stiffness and the lumped mass of the model.
    PetscInt n = 0;
    REQUIRE(VecGetSize(m, &n) == PETSC_SUCCESS);
    REQUIRE(n == 6 * count);
    const petsc::OwnedMat K = model.make_matrix();
    model.assemble_K(K);
    std::vector<PetscInt> rows(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) {
        rows[static_cast<std::size_t>(i)] = i;
    }
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> stiffness(n, n);
    REQUIRE(MatGetValues(K, n, rows.data(), n, rows.data(), stiffness.data()) == PETSC_SUCCESS);
    Eigen::VectorXd mass(n);
    REQUIRE(VecGetValues(m, n, rows.data(), mass.data()) == PETSC_SUCCESS);
    REQUIRE((mass.array() > 0.0).all());
    const Eigen::VectorXd root = mass.cwiseSqrt().cwiseInverse();
    const Eigen::MatrixXd scaled = root.asDiagonal() * stiffness * root.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes{0.5 * (scaled + scaled.transpose())};
    REQUIRE(modes.info() == Eigen::Success);
    const double omega = std::sqrt(modes.eigenvalues()[0]);
    const Eigen::VectorXd shape = root.asDiagonal() * modes.eigenvectors().col(0);

    // It is the first bending frequency of the cantilever, 1.8751² √(E I / (ρ A L⁴)) for the
    // slender beam, a little lower for the shear and the rotary inertia of this one.
    const double slender = 1.875104068711961 * 1.875104068711961 *
                           std::sqrt(E * inertia / (rho * area * L * L * L * L));
    MESSAGE("first frequency over the slender beam: " << omega / slender);
    CHECK(omega < slender);
    CHECK(omega == doctest::Approx(slender).epsilon(0.04));

    // Released from rest in that mode, the explicit analysis follows the discrete solution of
    // central differences for a quarter of a period.
    constexpr double amplitude = 1.0e-4;
    const petsc::OwnedUnknowns start = model.make_vector();
    const Eigen::VectorXd u0 = amplitude * shape / shape.cwiseAbs().maxCoeff();
    REQUIRE(VecSetValues(start, n, rows.data(), u0.data(), INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(start) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(start) == PETSC_SUCCESS);

    fall_n::ExplicitAnalysis analysis{model};
    analysis.set_initial_displacement(start);
    const double bound = analysis.critical_time_step(400);
    const double dt = 0.5 * bound;
    const double discrete = std::acos(1.0 - 0.5 * omega * omega * dt * dt);
    const int steps = static_cast<int>(std::ceil(0.5 * std::numbers::pi / (discrete)));
    MESSAGE("steps of a quarter period: " << steps << ", largest over first frequency: "
                                          << 2.0 / (bound * omega));
    REQUIRE(steps < 200000);
    analysis.set_time_step(dt);
    REQUIRE(analysis.step_n(steps) == solve::StepVerdict::proceed);

    Eigen::VectorXd u(n);
    REQUIRE(VecGetValues(analysis.solution(), n, rows.data(), u.data()) == PETSC_SUCCESS);
    const Eigen::VectorXd expected = std::cos(discrete * steps) * u0;
    CHECK((u - expected).cwiseAbs().maxCoeff() <= 1.0e-6 * amplitude);
}

TEST_CASE("the explicit analysis rejects what it cannot integrate")
{
    const auto make_mesh = [] {
        return fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 2.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 2});
    };

    // Without a density an unknown has no mass.
    {
        auto mesh = make_mesh();
        SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        fall_n::ExplicitAnalysis analysis{model};
        try {
            analysis.setup();
            FAIL("the setup of an explicit analysis without mass must throw");
        } catch (const fall_n::Error& error) {
            CHECK(error.kind() == fall_n::ErrorKind::usage);
            CHECK(std::string{error.what()}.find("lumped mass") != std::string::npos);
        }
    }

    // A damping is not integrated.
    {
        auto mesh = make_mesh();
        SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.set_density(2.0);
        model.set_damping(fall_n::solve::Rayleigh{.alpha_M = 1.0, .beta_K = 0.0});
        fall_n::ExplicitAnalysis analysis{model};
        try {
            analysis.setup();
            FAIL("the setup of an explicit analysis of a damped model must throw");
        } catch (const fall_n::Error& error) {
            CHECK(error.kind() == fall_n::ErrorKind::usage);
            CHECK(std::string{error.what()}.find("damping") != std::string::npos);
        }
    }

    // A model behind the handle is integrated as the model is.
    {
        auto mesh = make_mesh();
        SolidModel model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}};
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.set_density(2.0);
        solve::Problem problem{model};
        CHECK(problem.offers(solve::Capability::lumped_mass));
        fall_n::ExplicitAnalysis<solve::Problem> analysis{problem};
        analysis.set_time_step(1.0e-4);
        CHECK(analysis.step());
        CHECK(analysis.num_steps() == 1);
    }
}
