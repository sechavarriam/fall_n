// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Explicit dynamics of the elements with rotations and of the solid with a crack.
//
// The lumped mass of a plate of MITC4 shells gives its first frequency, and the explicit analysis
// follows the discrete solution of central differences in that mode. The lumped mass of a cut
// solid keeps the mass of the body on the standard degrees of freedom, and its critical step
// stays of the order of the one without a crack wherever the crack cuts the cells.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/ExplicitAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/io/query.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/StepDirector.hh>
#include <fall_n/xfem/Continuum.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/xfem/cohesive_law.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;
namespace xfem = fall_n::xfem;

using CutSolid = xfem::Continuum<fall_n::mat::Solid3D>;
using CutModel = fall_n::Model<CutSolid>;

// The lowest mode of K φ = ω² M_L φ of a small model, from its dense matrices.
struct Mode {
    double omega{0.0};
    Eigen::VectorXd shape{};
};

template <typename ModelType>
Mode lowest_mode(ModelType& model)
{
    const petsc::OwnedUnknowns m = model.make_vector();
    model.lumped_mass(m);
    PetscInt n = 0;
    REQUIRE(VecGetSize(m, &n) == PETSC_SUCCESS);
    std::vector<PetscInt> rows(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) {
        rows[static_cast<std::size_t>(i)] = i;
    }
    const petsc::OwnedMat K = model.make_matrix();
    model.assemble_K(K);
    Eigen::MatrixXd stiffness(n, n);
    REQUIRE(MatGetValues(K, n, rows.data(), n, rows.data(), stiffness.data()) == PETSC_SUCCESS);
    Eigen::VectorXd mass(n);
    REQUIRE(VecGetValues(m, n, rows.data(), mass.data()) == PETSC_SUCCESS);
    REQUIRE((mass.array() > 0.0).all());

    const Eigen::VectorXd root = mass.cwiseSqrt().cwiseInverse();
    const Eigen::MatrixXd scaled = root.asDiagonal() * stiffness * root.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> modes{0.5 * (scaled + scaled.transpose())};
    REQUIRE(modes.info() == Eigen::Success);
    return {std::sqrt(modes.eigenvalues()[0]), root.asDiagonal() * modes.eigenvectors().col(0)};
}

// A column of three unit cells along z, fixed at its foot, with the crack plane given. The
// cohesive tractions stay under 1e-6, so the crack is free from the start.
struct CutColumn {
    static constexpr double rho = 2.0; // mass density [M/L³]

    fall_n::Domain<3> domain;
    CutModel model;

    explicit CutColumn(const xfem::PlaneLevelSet& plane,
                       xfem::EnrichedMass enriched_mass = xfem::EnrichedMass::nodal_share)
        : domain{column()}, model{cut(domain, plane, enriched_mass)}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.set_density(rho);
    }

    static fall_n::Domain<3> column()
    {
        return std::move(fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                                      .height = 1.0,
                                                                      .length = 3.0,
                                                                      .num_cells_x = 1,
                                                                      .num_cells_y = 1,
                                                                      .num_cells_z = 3})
                             .first);
    }

    static CutModel cut(fall_n::Domain<3>& domain,
                        const xfem::PlaneLevelSet& plane,
                        xfem::EnrichedMass enriched_mass)
    {
        const xfem::ContinuumOptions options{.enriched_mass = enriched_mass};
        const fall_n::Material<fall_n::mat::Solid3D> material{
            fall_n::mat::LinearElastic3D{200.0, 0.2}};
        const xfem::CohesiveParameters open{.normal_stiffness = 1.0e-6,
                                            .shear_stiffness = 1.0e-6,
                                            .tensile_strength = 1.0e-6,
                                            .fracture_energy = 1.0,
                                            .mode_mixity_weight = 1.0,
                                            .contact_stiffness = 1.0e-6,
                                            .residual_shear = 0.0};
        std::vector<CutSolid> elements;
        for (auto& cell : domain.cells()) {
            elements.emplace_back(&cell, material, plane, open, options);
        }
        return CutModel{domain, std::move(elements)};
    }
};

// Sum of the lumped mass over the standard degrees of freedom and over the enriched ones [M].
std::array<double, 2> mass_of(CutModel& model)
{
    const petsc::OwnedUnknowns m = model.make_vector();
    model.lumped_mass(m);
    const petsc::OwnedDofField field = petsc::make_dof_field(model.dm());
    petsc::to_dof_field(model.dm(), m, INSERT_VALUES, field);
    std::array<double, 2> sums{};
    for (std::size_t node = 0; node < 16; ++node) {
        for (std::size_t dof = 0; dof < model.node(node).dofs().size(); ++dof) {
            sums[dof < 3 ? 0 : 1] += fall_n::io::nodal_dof_value(model, field, node, dof);
        }
    }
    return sums;
}

} // namespace

TEST_CASE("a plate of shells vibrates in its first mode")
{
    // A simply supported square plate of side 40 t.
    constexpr int cells = 8;
    constexpr int count = cells + 1;
    constexpr double a = 2.0;
    constexpr double t = 0.05;
    constexpr double E = 2.0e5;
    constexpr double nu = 0.3;
    constexpr double rho = 8.0e-3;
    const double h = a / cells;

    fall_n::Domain<3> domain;
    const auto id = [](int i, int j) { return static_cast<std::size_t>(j * count + i); };
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            domain.add_node(id(i, j), i * h, j * h, 0.0);
        }
    }
    std::size_t tag = 0;
    for (int j = 0; j < cells; ++j) {
        for (int i = 0; i < cells; ++i) {
            std::array<PetscInt, 4> conn{
                static_cast<PetscInt>(id(i, j)), static_cast<PetscInt>(id(i + 1, j)),
                static_cast<PetscInt>(id(i, j + 1)), static_cast<PetscInt>(id(i + 1, j + 1))};
            domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(fall_n::gauss::Legendre<2, 2>{}, tag++,
                                                             conn.data());
        }
    }
    domain.build();
    const fall_n::Material<fall_n::mat::Shell3D> section{
        fall_n::mat::ElasticShellSection{{.E = E, .nu = nu, .t = t}}};
    using PlateModel = fall_n::Model<fall_n::elem::MITC4<>>;
    PlateModel model{domain, section};
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            const bool side_x = i == 0 || i == cells;
            const bool side_y = j == 0 || j == cells;
            // The membrane is held everywhere, and the edges carry a hard simple support.
            model.prescribe(id(i, j), 0);
            model.prescribe(id(i, j), 1);
            if (side_x || side_y) {
                model.prescribe(id(i, j), 2);
            }
            if (side_x) {
                model.prescribe(id(i, j), 3);
            }
            if (side_y) {
                model.prescribe(id(i, j), 4);
            }
        }
    }
    model.setup();
    model.set_density(rho);

    // The thin plate has ω₁₁ = 2 (π/a)² √(D / ρ t).
    const Mode mode = lowest_mode(model);
    const double flexural = E * t * t * t / (12.0 * (1.0 - nu * nu));
    const double thin = 2.0 * std::pow(std::numbers::pi / a, 2) * std::sqrt(flexural / (rho * t));
    MESSAGE("first frequency over the thin plate: " << mode.omega / thin);
    CHECK(mode.omega == doctest::Approx(thin).epsilon(0.02));

    // Released from rest in that mode, the analysis follows cos(θ n) with
    // θ = arccos(1 − ω² Δt²/2) for a quarter of a period.
    PetscInt n = 0;
    const petsc::OwnedUnknowns start = model.make_vector();
    REQUIRE(VecGetSize(start, &n) == PETSC_SUCCESS);
    std::vector<PetscInt> rows(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) {
        rows[static_cast<std::size_t>(i)] = i;
    }
    constexpr double amplitude = 1.0e-5;
    const Eigen::VectorXd u0 = amplitude * mode.shape / mode.shape.cwiseAbs().maxCoeff();
    REQUIRE(VecSetValues(start, n, rows.data(), u0.data(), INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(start) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(start) == PETSC_SUCCESS);

    fall_n::ExplicitAnalysis analysis{model};
    analysis.set_initial_displacement(start);
    const double bound = analysis.critical_time_step(200);
    const double dt = 0.5 * bound;
    const double angle = std::acos(1.0 - 0.5 * mode.omega * mode.omega * dt * dt);
    const int steps = static_cast<int>(std::ceil(0.5 * std::numbers::pi / angle));
    MESSAGE("critical step over the wave time of a cell: "
            << bound / (h * std::sqrt(rho * (1.0 - nu * nu) / E)) << ", steps: " << steps);
    REQUIRE(steps < 20000);
    analysis.set_time_step(dt);
    REQUIRE(analysis.step_n(steps) == solve::StepVerdict::proceed);

    Eigen::VectorXd u(n);
    REQUIRE(VecGetValues(analysis.solution(), n, rows.data(), u.data()) == PETSC_SUCCESS);
    const Eigen::VectorXd expected = std::cos(angle * steps) * u0;
    CHECK((u - expected).cwiseAbs().maxCoeff() <= 1.0e-5 * amplitude);

    // With h = 5 t the scaled rotary inertia multiplies the stable step by about six, and lowers
    // the first frequency by the order of (h/a)².
    model.set_rotary_inertia(fall_n::elem::RotaryInertia::scaled);
    const Mode scaled = lowest_mode(model);
    const double longer = fall_n::ExplicitAnalysis{model}.critical_time_step(200);
    MESSAGE("scaled rotary inertia: step times " << longer / bound << ", first frequency times "
                                                 << scaled.omega / mode.omega);
    CHECK(longer > 5.0 * bound);
    CHECK(scaled.omega < mode.omega);
    CHECK(scaled.omega == doctest::Approx(mode.omega).epsilon(0.025));
}

TEST_CASE("the lumped mass of a cut solid keeps the mass of the body")
{
    // The column has the mass 3 ρ, of which the fixed foot takes ρ/2 in each direction. The
    // plane cuts the middle cell, whose mass ρ goes to the enriched degrees of freedom.
    constexpr double rho = CutColumn::rho;
    CutColumn cut{{Eigen::Vector3d{0.0, 0.0, 1.4}, Eigen::Vector3d::UnitZ()}};
    const std::array<double, 2> mass = mass_of(cut.model);
    CHECK(mass[0] == doctest::Approx(3.0 * 2.5 * rho).epsilon(1.0e-12));
    CHECK(mass[1] == doctest::Approx(3.0 * rho).epsilon(1.0e-12));

    // The lumped matrix is the same diagonal.
    cut.model.set_lumping(fall_n::elem::Lumping::row_sum);
    const petsc::OwnedMat M = cut.model.make_matrix();
    cut.model.assemble_M(M);
    const petsc::OwnedUnknowns gap = cut.model.make_vector();
    const petsc::OwnedUnknowns m = cut.model.make_vector();
    cut.model.lumped_mass(m);
    REQUIRE(MatGetDiagonal(M, gap) == PETSC_SUCCESS);
    REQUIRE(VecAXPY(gap, -1.0, m) == PETSC_SUCCESS);
    PetscReal largest = 0.0;
    REQUIRE(VecNorm(gap, NORM_INFINITY, &largest) == PETSC_SUCCESS);
    CHECK(largest == 0.0);

    // A plane that misses the column leaves the mass of the solid alone.
    CutColumn whole{{Eigen::Vector3d{0.0, 0.0, 9.0}, Eigen::Vector3d::UnitZ()}};
    const std::array<double, 2> plain = mass_of(whole.model);
    CHECK(plain[0] == doctest::Approx(mass[0]).epsilon(1.0e-12));
    CHECK(plain[1] == 0.0);
}

TEST_CASE("the critical step of a cut solid does not vanish with the size of the cut")
{
    CutColumn whole{{Eigen::Vector3d{0.0, 0.0, 9.0}, Eigen::Vector3d::UnitZ()}};
    const double reference = fall_n::ExplicitAnalysis{whole.model}.critical_time_step(300);

    // The least ratio over planes at five heights, straight and tilted.
    const std::array<Eigen::Vector3d, 2> normals{Eigen::Vector3d::UnitZ(),
                                                 Eigen::Vector3d{0.3, 0.2, 1.0}.normalized()};
    const auto least_ratio = [&](xfem::EnrichedMass enriched_mass) {
        double least = 1.0;
        for (const double z : {1.5, 1.3, 1.1, 1.02, 1.98}) {
            for (const Eigen::Vector3d& normal : normals) {
                CutColumn cut{{Eigen::Vector3d{0.5, 0.5, z}, normal}, enriched_mass};
                const double ratio =
                    fall_n::ExplicitAnalysis{cut.model}.critical_time_step(300) / reference;
                MESSAGE("plane at z = " << z << ", normal z " << normal[2] << ": " << ratio);
                least = std::min(least, ratio);
            }
        }
        return least;
    };
    CHECK(least_ratio(xfem::EnrichedMass::nodal_share) > 0.5);
    CHECK(least_ratio(xfem::EnrichedMass::kinetic_energy) > 0.25);
}

TEST_CASE("the free part of a cut solid moves away under a force")
{
    // A force P on the free end. The part above the crack has the mass 1.5 ρ. A part that
    // moves alone at the velocity v has the enriched velocities v/2, so a quarter of the lumped
    // enriched mass of the cut cell adds to it. That mass is ρ by the nodal share, and
    // ρ ∫ (2 min(z, 1 − z))² dz = ρ/3 by the kinetic energy of the shifted functions.
    constexpr double P = 0.01;
    xfem::EnrichedMass enriched_mass{};
    double share = 0.0;
    SUBCASE("with the nodal share")
    {
        enriched_mass = xfem::EnrichedMass::nodal_share;
        share = 1.0;
    }
    SUBCASE("with the kinetic energy")
    {
        enriched_mass = xfem::EnrichedMass::kinetic_energy;
        share = 1.0 / 3.0;
    }
    CutColumn cut{{Eigen::Vector3d{0.0, 0.0, 1.5}, Eigen::Vector3d::UnitZ()}, enriched_mass};
    fall_n::bc::Pattern<3> pull;
    for (const std::size_t node : {12, 13, 14, 15}) {
        fall_n::bc::NodalLoad<3> load{.node_id = node, .components = {}};
        load.components[2] = fall_n::bc::constant(0.25 * P);
        pull.add_load(load);
    }
    cut.model.set_pattern(pull);
    fall_n::ExplicitAnalysis analysis{cut.model};
    const double dt = 0.5 * analysis.critical_time_step(300);
    const double span = 10.0; // the time of 66 waves along the free part
    REQUIRE(analysis.solve({.end = span, .dt = dt}));

    double top = 0.0;
    double foot = 0.0;
    for (const std::size_t node : {12, 13, 14, 15}) {
        top += 0.25 * fall_n::io::nodal_dof_value(cut.model, cut.model.displacement(), node, 2);
    }
    for (const std::size_t node : {4, 5, 6, 7}) {
        foot += 0.25 * fall_n::io::nodal_dof_value(cut.model, cut.model.displacement(), node, 2);
    }
    const double rigid = 0.5 * P / (1.5 * CutColumn::rho) * span * span;
    MESSAGE("travel of the free part over that of its mass: " << top / rigid);
    CHECK(top / rigid == doctest::Approx(1.5 / (1.5 + 0.25 * share)).epsilon(0.03));
    CHECK(std::abs(foot) < 0.01 * top); // the clamped part stays
}
