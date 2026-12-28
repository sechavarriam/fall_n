// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the elem::Truss axial bar family, including the quadratic Truss<3, 3>:
// geometry, linear and tangent stiffness, internal forces, commit and revert of material
// state, Element wrapping, a model of handles that holds a truss without the local kernel and
// the consistent mass matrix.

#include <cmath>
#include <utility>
#include <cstddef>
#include <array>
#include <vector>
#include <algorithm>
#include <ranges>

#include <Eigen/Dense>
#include <petsc.h>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Node.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Steppable.hh>

#include <fall_n/elem/Truss.hh>
#include <fall_n/Element.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>

#include <fall_n/mat/spaces.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/MenegottoPinto.hh>

// ── Helpers ───────────────────────────────────────────────────────────────────

static bool approx_eq(double a, double b, double tol = 1e-6)
{
    return std::abs(a - b) < tol * (1.0 + std::abs(b));
}

static PetscScalar mat_val(Mat K, PetscInt i, PetscInt j)
{
    PetscScalar v;
    MatGetValues(K, 1, &i, 1, &j, &v);
    return v;
}

// ── Material factory ─────────────────────────────────────────────────────────
//
//  MenegottoPinto with very high yield stress → elastic response.
//  This gives exact σ = E·ε for any strain below fy/E ≈ 5e6.

static constexpr double Es = 200000.0;    // MPa
static constexpr double fy_high = 1.0e12; // MPa (effectively infinite yield)
static constexpr double hardening = 0.01; // hardening ratio (irrelevant)

fall_n::Material<fall_n::mat::Uniaxial> make_elastic_steel()
{
    fall_n::mat::MenegottoPinto inst{{.E = Es, .fy = fy_high, .b = hardening}};
    return fall_n::Material<fall_n::mat::Uniaxial>{std::move(inst)};
}

// ── Helper: create a 2-node line domain + element ────────────────────────────

struct TrussTestFixture {
    fall_n::Domain<3> domain;
    double area;

    TrussTestFixture(std::array<double, 3> p0,
                     std::array<double, 3> p1,
                     double A = 1.0e-4) // 100 mm² default
        : area{A}
    {
        domain.add_node(0, p0[0], p0[1], p0[2]);
        domain.add_node(1, p1[0], p1[1], p1[2]);

        PetscInt conn[2] = {0, 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, conn);

        domain.build();
    }

    fall_n::elem::Truss<3> make_truss(fall_n::Material<fall_n::mat::Uniaxial> mat)
    {
        return fall_n::elem::Truss<3>{&domain.cell(0), std::move(mat), area};
    }
};

struct QuadraticFixture {
    fall_n::Domain<3> domain;
    double area;

    explicit QuadraticFixture(std::array<double, 3> p0,
                              std::array<double, 3> p1,
                              std::array<double, 3> p2,
                              double A = 1.0e-4)
        : area{A}
    {
        domain.add_node(0, p0[0], p0[1], p0[2]);
        domain.add_node(1, p1[0], p1[1], p1[2]);
        domain.add_node(2, p2[0], p2[1], p2[2]);

        PetscInt conn[3] = {0, 1, 2};
        domain.add_cell<fall_n::mesh::Lagrange<3, 3>>(fall_n::gauss::Legendre<3>{}, 0, conn);

        domain.build();
    }

    fall_n::elem::Truss<3, 3> make_truss(fall_n::Material<fall_n::mat::Uniaxial> mat)
    {
        return fall_n::elem::Truss<3, 3>{&domain.cell(0), std::move(mat), area};
    }
};

// =============================================================================
//  Concept satisfaction (compile time)
// =============================================================================

static_assert(fall_n::FiniteElement<fall_n::elem::Truss<3>>, "Truss<3> must satisfy FiniteElement");
static_assert(fall_n::FiniteElement<fall_n::elem::Truss<2>>, "Truss<2> must satisfy FiniteElement");

// =============================================================================
//  Geometry — x-aligned bar
// =============================================================================

TEST_CASE("geometry of an x-aligned bar")
{
    TrussTestFixture fix({0, 0, 0}, {2, 0, 0});
    auto truss = fix.make_truss(make_elastic_steel());

    CHECK(truss.num_nodes() == 2);
    CHECK(truss.num_points() == 2);
    CHECK(approx_eq(truss.length(), 2.0));
}

// =============================================================================
//  Geometry — diagonal bar
// =============================================================================

TEST_CASE("geometry of a diagonal bar")
{
    TrussTestFixture fix({0, 0, 0}, {1, 1, 1});
    auto truss = fix.make_truss(make_elastic_steel());

    double L_ref = std::sqrt(3.0);
    CHECK(approx_eq(truss.length(), L_ref));
}

TEST_CASE("quadratic three-node truss stiffness and force")
{
    const double L = 2.0;
    const double A = 1.0e-4;
    QuadraticFixture fix({0, 0, 0}, {L / 2.0, 0, 0}, {L, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());
    truss.declare_dofs();

    CHECK(truss.num_nodes() == 3);
    CHECK(truss.num_points() == 3);
    CHECK(approx_eq(truss.length(), L));

    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes()) {
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    }
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    Mat K;
    DMCreateMatrix(fix.domain.plex.dm, &K);
    MatSetOption(K, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    MatZeroEntries(K);
    truss.add_K(K);
    MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY);

    const double EA_over_3L = Es * A / (3.0 * L);
    CHECK(approx_eq(mat_val(K, 0, 0), 7.0 * EA_over_3L, 1e-4));
    CHECK(approx_eq(mat_val(K, 0, 3), -8.0 * EA_over_3L, 1e-4));
    CHECK(approx_eq(mat_val(K, 0, 6), 1.0 * EA_over_3L, 1e-4));

    Vec u;
    DMCreateLocalVector(fix.domain.plex.dm, &u);
    VecSet(u, 0.0);
    VecSetValue(u, 3, 0.001, INSERT_VALUES);
    VecSetValue(u, 6, 0.002, INSERT_VALUES);
    VecAssemblyBegin(u);
    VecAssemblyEnd(u);

    Vec f;
    VecDuplicate(u, &f);
    VecSet(f, 0.0);
    truss.add_internal_force(fall_n::petsc::DofField{u}, fall_n::petsc::DofField{f});

    const double expected_force = Es * A * 0.001;
    PetscScalar f_vals[9];
    PetscInt idx[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    VecGetValues(f, 9, idx, f_vals);
    CHECK(approx_eq(f_vals[0], -expected_force, 1e-4));
    CHECK(approx_eq(f_vals[3], 0.0, 1e-8));
    CHECK(approx_eq(f_vals[6], expected_force, 1e-4));

    VecDestroy(&u);
    VecDestroy(&f);
    MatDestroy(&K);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Linear stiffness — x-aligned bar
// =============================================================================

TEST_CASE("stiffness of an x-aligned bar")
{
    // Bar along x, length = 1.5 m, area = 200 mm²
    const double L = 1.5;
    const double A = 200.0e-6; // m² (200 mm²... but units are consistent)
    TrussTestFixture fix({0, 0, 0}, {L, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());

    // Set up DOFs (needed for add_K)
    truss.declare_dofs();

    // Build PETSc DM + section for the domain
    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes())
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    // Assign DOF indices to nodes
    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    // Create matrix
    Mat K;
    DMCreateMatrix(fix.domain.plex.dm, &K);
    MatSetOption(K, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    MatZeroEntries(K);

    truss.add_K(K);
    MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY);

    // Read out entries
    const double EA_L = Es * A / L;

    // K[0,0] = EA/L (u1 self-coupling)
    PetscScalar val;
    val = mat_val(K, 0, 0);
    CHECK(approx_eq(val, EA_L, 1e-4));

    // K[0,3] = -EA/L (u1-u2 coupling)
    val = mat_val(K, 0, 3);
    CHECK(approx_eq(val, -EA_L, 1e-4));

    // K[3,3] = EA/L (u2 self-coupling)
    val = mat_val(K, 3, 3);
    CHECK(approx_eq(val, EA_L, 1e-4));

    // K[1,1] = 0 (transverse DOFs uncoupled)
    val = mat_val(K, 1, 1);
    CHECK(approx_eq(val, 0.0, 1e-10));

    // K[2,2] = 0
    val = mat_val(K, 2, 2);
    CHECK(approx_eq(val, 0.0, 1e-10));

    MatDestroy(&K);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Stiffness — diagonal bar (45° in x-y plane)
// =============================================================================

TEST_CASE("stiffness of a diagonal bar")
{
    // Bar from (0,0,0) to (1,1,0), length = sqrt(2)
    const double A = 1.0e-4;
    TrussTestFixture fix({0, 0, 0}, {1, 1, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());
    truss.declare_dofs();

    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes())
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    Mat K;
    DMCreateMatrix(fix.domain.plex.dm, &K);
    MatSetOption(K, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    MatZeroEntries(K);

    truss.add_K(K);
    MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY);

    const double L = std::sqrt(2.0);
    const double EA_L = Es * A / L;
    // Direction cosines: l = m = 1/sqrt(2), n = 0
    // K_11 = EA/L · l² = EA/L · 0.5
    // K_12 = EA/L · l·m = EA/L · 0.5
    // K_13 = 0

    PetscScalar val;
    val = mat_val(K, 0, 0);
    CHECK(approx_eq(val, 0.5 * EA_L, 1e-4));

    val = mat_val(K, 0, 1);
    CHECK(approx_eq(val, 0.5 * EA_L, 1e-4));

    val = mat_val(K, 0, 2);
    CHECK(approx_eq(val, 0.0, 1e-10));

    MatDestroy(&K);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Internal forces under axial extension
// =============================================================================

TEST_CASE("internal forces under axial extension")
{
    const double L = 2.0;
    const double A = 1.0e-4;
    TrussTestFixture fix({0, 0, 0}, {L, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());
    truss.declare_dofs();

    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes())
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    // Create displacement vector: node 1 fixed, node 2 displaced by δ in x
    Vec u;
    DMCreateLocalVector(fix.domain.plex.dm, &u);
    VecSet(u, 0.0);
    const double delta = 0.001;              // 1 mm extension
    VecSetValue(u, 3, delta, INSERT_VALUES); // u2_x = δ
    VecAssemblyBegin(u);
    VecAssemblyEnd(u);

    // Force vector
    Vec f;
    VecDuplicate(u, &f);
    VecSet(f, 0.0);

    truss.add_internal_force(fall_n::petsc::DofField{u}, fall_n::petsc::DofField{f});

    // Axial strain: ε = δ/L
    // Axial stress: σ = E · ε
    // Axial force:  F = σ · A = E · A · δ / L
    const double F_ref = Es * A * delta / L;

    PetscScalar f_vals[6];
    PetscInt idx[6] = {0, 1, 2, 3, 4, 5};
    VecGetValues(f, 6, idx, f_vals);

    CHECK(approx_eq(f_vals[0], -F_ref, 1e-4));
    CHECK(approx_eq(f_vals[3], F_ref, 1e-4));
    CHECK(approx_eq(f_vals[1], 0.0, 1e-10));
    CHECK(approx_eq(f_vals[4], 0.0, 1e-10));

    VecDestroy(&u);
    VecDestroy(&f);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Tangent stiffness equals linear K for elastic material
// =============================================================================

TEST_CASE("tangent stiffness equals the linear stiffness for an elastic material")
{
    const double L = 1.0;
    const double A = 1.0e-4;
    TrussTestFixture fix({0, 0, 0}, {L, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());
    truss.declare_dofs();

    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes())
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    // Linear stiffness
    Mat K_lin;
    DMCreateMatrix(fix.domain.plex.dm, &K_lin);
    MatSetOption(K_lin, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    MatZeroEntries(K_lin);
    truss.add_K(K_lin);
    MatAssemblyBegin(K_lin, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K_lin, MAT_FINAL_ASSEMBLY);

    // Tangent stiffness at u = 0
    Vec u;
    DMCreateLocalVector(fix.domain.plex.dm, &u);
    VecSet(u, 0.0);

    Mat K_tan;
    MatDuplicate(K_lin, MAT_DO_NOT_COPY_VALUES, &K_tan);
    MatZeroEntries(K_tan);
    truss.add_K_T(fall_n::petsc::DofField{u}, K_tan);
    MatAssemblyBegin(K_tan, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(K_tan, MAT_FINAL_ASSEMBLY);

    // Compare all entries
    bool match = true;
    for (PetscInt i = 0; i < 6; ++i) {
        for (PetscInt j = 0; j < 6; ++j) {
            PetscScalar v_lin, v_tan;
            MatGetValues(K_lin, 1, &i, 1, &j, &v_lin);
            MatGetValues(K_tan, 1, &i, 1, &j, &v_tan);
            if (!approx_eq(v_lin, v_tan, 1e-6))
                match = false;
        }
    }
    CHECK(match);

    VecDestroy(&u);
    MatDestroy(&K_lin);
    MatDestroy(&K_tan);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Quadratic truss local tangent consistency under nonuniform strain
// =============================================================================

TEST_CASE("quadratic truss local tangent under nonuniform strain")
{
    const double L = 2.0;
    const double A = 1.0e-4;
    QuadraticFixture fix({0, 0, 0}, {L / 2.0, 0, 0}, {L, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());

    Eigen::VectorXd u = Eigen::VectorXd::Zero(9);
    // Quadratic axial field u(x) = a x^2, represented exactly by the 3-node bar.
    // This produces a linearly varying compressive strain field, so the test
    // exercises the quadratic interpolation and the Gauss-point material loop
    // away from the uniform-strain special case.
    u[3] = -8.0e-4;
    u[6] = -3.2e-3;

    const auto gauss_fields = truss.fields(u);
    double min_gp_strain = gauss_fields.front().strain[0];
    double max_gp_strain = gauss_fields.front().strain[0];
    for (const auto& record : gauss_fields) {
        min_gp_strain = std::min(min_gp_strain, record.strain[0]);
        max_gp_strain = std::max(max_gp_strain, record.strain[0]);
    }
    CHECK(std::abs(max_gp_strain - min_gp_strain) > 1.0e-4);

    const Eigen::VectorXd force = truss.internal_force(u);
    const Eigen::MatrixXd tangent = truss.K_T(u);
    const Eigen::VectorXd residual = force - tangent * u;

    const double h = 1.0e-8;
    double max_column_error = 0.0;
    for (const int dof : {0, 3, 6}) {
        Eigen::VectorXd u_plus = u;
        Eigen::VectorXd u_minus = u;
        u_plus[dof] += h;
        u_minus[dof] -= h;

        const Eigen::VectorXd f_plus = truss.internal_force(u_plus);
        const Eigen::VectorXd f_minus = truss.internal_force(u_minus);
        const Eigen::VectorXd fd_column = (f_plus - f_minus) / (2.0 * h);
        const Eigen::VectorXd column_error = fd_column - tangent.col(dof);
        max_column_error = std::max(max_column_error, column_error.cwiseAbs().maxCoeff());
    }

    CHECK(residual.cwiseAbs().maxCoeff() < 1.0e-10);
    CHECK(max_column_error < 1.0e-6);
}

// =============================================================================
//  Element vectors of the wrong size
// =============================================================================

TEST_CASE("internal_force, K_T and commit reject an element vector of the wrong size")
{
    TrussTestFixture fix({0, 0, 0}, {1, 0, 0});
    auto truss = fix.make_truss(make_elastic_steel());

    for (const Eigen::Index size : {Eigen::Index{0}, Eigen::Index{5}, Eigen::Index{7}}) {
        CAPTURE(size);
        const Eigen::VectorXd u = Eigen::VectorXd::Zero(size);
        CHECK_THROWS_KIND(truss.internal_force(u), fall_n::ErrorKind::usage);
        CHECK_THROWS_KIND(truss.K_T(u), fall_n::ErrorKind::usage);
        CHECK_THROWS_KIND(truss.commit(u), fall_n::ErrorKind::usage);
    }
    const Eigen::VectorXd u = Eigen::VectorXd::Zero(6);
    CHECK(truss.internal_force(u).size() == 6);
    CHECK(truss.K_T(u).rows() == 6);
}

// =============================================================================
//  Commit / revert cycle
// =============================================================================

TEST_CASE("commit and revert of the material state")
{
    const double A = 1.0e-4;
    TrussTestFixture fix({0, 0, 0}, {1, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());
    truss.declare_dofs();

    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes())
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    // Step 1: commit with ε = 0.001 (extension)
    Vec u1;
    DMCreateLocalVector(fix.domain.plex.dm, &u1);
    VecSet(u1, 0.0);
    VecSetValue(u1, 3, 0.001, INSERT_VALUES);
    VecAssemblyBegin(u1);
    VecAssemblyEnd(u1);

    truss.commit(fall_n::petsc::DofField{u1});

    // The points store no strain: it is the kinematics of the element at a displacement.
    auto state1 = truss.fields(fall_n::petsc::DofField{u1}).front().strain;
    CHECK(approx_eq(state1[0], 0.001, 1e-8));

    // Step 2: commit with ε = 0.005
    VecSetValue(u1, 3, 0.005, INSERT_VALUES);
    VecAssemblyBegin(u1);
    VecAssemblyEnd(u1);

    truss.commit(fall_n::petsc::DofField{u1});
    auto state2 = truss.fields(fall_n::petsc::DofField{u1}).front().strain;
    CHECK(approx_eq(state2[0], 0.005, 1e-8));

    // Step 3: revert discards a trial and undoes no commit, and the strain at u1 is the same.
    truss.revert();
    auto state3 = truss.fields(fall_n::petsc::DofField{u1}).front().strain;
    CHECK(approx_eq(state3[0], 0.005, 1e-8));

    VecDestroy(&u1);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Point records
// =============================================================================

TEST_CASE("a point record of a yielded bar owns its plastic strain")
{
    // Uniaxial J2 plasticity with linear hardening, stretched to three times the yield strain
    // and committed: ε_p = (E ε − σ_y) / (E + H).
    constexpr double E = 200000.0;
    constexpr double yield_stress = 250.0;
    constexpr double plastic_modulus = 5000.0;
    constexpr double strain = 3.0 * yield_stress / E;
    constexpr double plastic_strain = (E * strain - yield_stress) / (E + plastic_modulus);

    TrussTestFixture fix({0, 0, 0}, {1, 0, 0});
    std::vector<fall_n::elem::PointRecord> records;
    {
        fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial> law{
            {.E = E, .nu = 0.0, .sigma_y = yield_stress, .H = plastic_modulus}};
        auto truss = fix.make_truss(fall_n::Material<fall_n::mat::Uniaxial>{std::move(law)});
        Eigen::VectorXd u = Eigen::VectorXd::Zero(6);
        u[3] = strain;
        truss.commit(u);
        records = truss.fields(u);
    }

    // The bar and its laws are gone; each record keeps the plastic strain by value.
    REQUIRE(records.size() == 2);
    for (const auto& record : records) {
        REQUIRE(record.fields.has_plastic_strain());
        REQUIRE(record.fields.plastic_strain->size() == 1);
        CHECK(std::abs((*record.fields.plastic_strain)[0] - plastic_strain) <=
              1.0e-12 * plastic_strain);
        CHECK(record.extra.num_fields() == 0);
    }
}

// =============================================================================
//  Element wrapping
// =============================================================================

TEST_CASE("FEM_Element wrapping")
{
    TrussTestFixture fix({0, 0, 0}, {3, 0, 0});
    auto truss = fix.make_truss(make_elastic_steel());

    // Wrap in type-erased Element
    fall_n::Element fem{std::move(truss)};

    CHECK(fem.num_nodes() == 2);
    CHECK(fem.num_points() == 2);
    CHECK(fem.plex_id() >= 0);
}

// A truss behind the FiniteElement protocol alone, without gather, internal_force, K_T and dofs.
struct ProtocolOnlyTruss {
    fall_n::elem::Truss<3> truss;

    void declare_dofs() { truss.declare_dofs(); }
    void add_K(Mat K) { truss.add_K(K); }
    void add_internal_force(fall_n::petsc::DofField u, fall_n::petsc::DofField f)
    {
        truss.add_internal_force(u, f);
    }
    void add_K_T(fall_n::petsc::DofField u, Mat K) { truss.add_K_T(u, K); }
    void commit(fall_n::petsc::DofField u) { truss.commit(u); }
    void revert() { truss.revert(); }
    std::size_t num_nodes() const { return truss.num_nodes(); }
    std::size_t num_points() const { return truss.num_points(); }
    PetscInt plex_id() const { return truss.plex_id(); }
};
static_assert(fall_n::FiniteElement<ProtocolOnlyTruss>);
static_assert(!fall_n::elem::KernelEvaluating<ProtocolOnlyTruss>);

TEST_CASE("a model of handles assembles an element without the local kernel")
{
    const double L = 2.0;
    const double A = 1.0e-4;
    const double F = 1.0e-3;
    TrussTestFixture fix({0, 0, 0}, {L, 0, 0}, A);

    std::vector<fall_n::Element> elements;
    elements.emplace_back(ProtocolOnlyTruss{fix.make_truss(make_elastic_steel())});
    CHECK_FALSE(elements.front().evaluates_kernel());
    CHECK_FALSE(fall_n::elem::evaluates_kernel(elements.front()));
    CHECK(fall_n::Element{fix.make_truss(make_elastic_steel())}.evaluates_kernel());
    fall_n::Model<fall_n::Element, fall_n::mat::Solid3D, 3> model{fix.domain, std::move(elements)};
    model.fix(0);
    model.prescribe(1, 1, 0.0);
    model.prescribe(1, 2, 0.0);
    model.setup();
    model.add_load(1, F, 0.0, 0.0);

    fall_n::NonlinearAnalysis analysis{model};
    analysis.set_log(fall_n::solve::Trace::off);
    REQUIRE(analysis.solve());

    // u = F L / (E A) at the free end.
    const auto& node = model.domain().node(1);
    PetscScalar u = 0.0;
    const PetscInt dof = node.dofs()[0];
    REQUIRE(VecGetValues(model.displacement(), 1, &dof, &u) == 0);
    CHECK(u == doctest::Approx(F * L / (Es * A)).epsilon(1e-10));
}

// =============================================================================
//  Mass matrix
// =============================================================================

TEST_CASE("consistent mass matrix")
{
    const double L = 2.0;
    const double A = 1.0e-4;
    const double rho = 7850.0; // kg/m³ (steel)
    TrussTestFixture fix({0, 0, 0}, {L, 0, 0}, A);
    auto truss = fix.make_truss(make_elastic_steel());
    truss.set_density(rho);
    truss.declare_dofs();

    DMSetVecType(fix.domain.plex.dm, VECSTANDARD);
    DMSetDimension(fix.domain.plex.dm, 3);
    DMSetBasicAdjacency(fix.domain.plex.dm, PETSC_FALSE, PETSC_TRUE);

    PetscSection section;
    PetscSectionCreate(PETSC_COMM_WORLD, &section);
    PetscInt pStart, pEnd;
    DMPlexGetChart(fix.domain.plex.dm, &pStart, &pEnd);
    PetscSectionSetChart(section, pStart, pEnd);
    for (auto& node : fix.domain.nodes())
        PetscSectionSetDof(section, node.plex_id.value(), 3);
    PetscSectionSetUp(section);
    DMSetLocalSection(fix.domain.plex.dm, section);
    DMSetUp(fix.domain.plex.dm);

    for (auto& node : fix.domain.nodes()) {
        PetscInt ndof, offset;
        PetscSectionGetDof(section, node.plex_id.value(), &ndof);
        PetscSectionGetOffset(section, node.plex_id.value(), &offset);
        node.set_dof_index(std::ranges::iota_view{offset, offset + ndof});
    }

    Mat M;
    DMCreateMatrix(fix.domain.plex.dm, &M);
    MatSetOption(M, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    MatZeroEntries(M);

    truss.add_mass(M);
    MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY);

    // Consistent mass: M = ρAL/6 · [2I, I; I, 2I]  (I = 3×3 identity)
    const double m = rho * A * L / 6.0;

    PetscScalar val;
    // Diagonal: M[0,0] = 2m
    val = mat_val(M, 0, 0);
    CHECK(approx_eq(val, 2.0 * m, 1e-4));

    // Off-diagonal within same direction: M[0,3] = m
    val = mat_val(M, 0, 3);
    CHECK(approx_eq(val, m, 1e-4));

    // Cross-direction: M[0,1] = 0
    val = mat_val(M, 0, 1);
    CHECK(approx_eq(val, 0.0, 1e-10));

    MatDestroy(&M);
    PetscSectionDestroy(&section);
}

// =============================================================================
//  Mass matrix on a reduced rule
// =============================================================================

namespace {

// A straight bar of NNodes nodes along x in a cell that carries the rule Rule.
template <std::size_t NNodes, typename Rule>
struct FreeBar {
    std::array<fall_n::Node<3>, NNodes> nodes;
    fall_n::mesh::Lagrange<3, NNodes> element;
    Rule integrator;
    fall_n::mesh::Cell<3> geom;

    explicit FreeBar(double length)
        : nodes{make_nodes(length)}, element{node_pointers()}, geom{element, integrator}
    {
        geom.set_plex_id(0);
    }
    FreeBar(const FreeBar&) = delete;
    FreeBar& operator=(const FreeBar&) = delete;

    [[nodiscard]] static std::array<fall_n::Node<3>, NNodes> make_nodes(double length)
    {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<fall_n::Node<3>, NNodes>{fall_n::Node<3>{
                I, length * static_cast<double>(I) / static_cast<double>(NNodes - 1), 0.0, 0.0}...};
        }(std::make_index_sequence<NNodes>{});
    }

    [[nodiscard]] std::array<fall_n::Node<3>*, NNodes> node_pointers()
    {
        std::array<fall_n::Node<3>*, NNodes> pointers{};
        for (std::size_t i = 0; i < NNodes; ++i) {
            pointers[i] = &nodes[i];
        }
        return pointers;
    }

    [[nodiscard]] Eigen::MatrixXd mass(double density, double area)
    {
        fall_n::elem::Truss<3, NNodes> bar{&geom, make_elastic_steel(), area};
        bar.set_density(density);
        return bar.consistent_mass();
    }
};

} // namespace

TEST_CASE("the consistent mass of a bar on a reduced rule is the full-rule mass")
{
    constexpr double length = 2.0;
    constexpr double area = 1.0e-4;
    constexpr double density = 7850.0;

    // Two nodes on one point, three nodes on two points: fewer points than nodes.
    FreeBar<2, fall_n::gauss::Legendre<1>> linear_short{length};
    FreeBar<2, fall_n::gauss::Legendre<2>> linear_full{length};
    FreeBar<3, fall_n::gauss::Legendre<2>> quadratic_short{length};
    FreeBar<3, fall_n::gauss::Legendre<3>> quadratic_full{length};

    const Eigen::MatrixXd M2 = linear_short.mass(density, area);
    const Eigen::MatrixXd M2_full = linear_full.mass(density, area);
    const Eigen::MatrixXd M3 = quadratic_short.mass(density, area);
    const Eigen::MatrixXd M3_full = quadratic_full.mass(density, area);

    CHECK((M2 - M2_full).norm() <= 1.0e-14 * M2_full.norm());
    CHECK((M3 - M3_full).norm() <= 1.0e-14 * M3_full.norm());
    // Full rank: every eigenvalue positive.
    CHECK(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>{M2}.eigenvalues().minCoeff() > 0.0);
    CHECK(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>{M3}.eigenvalues().minCoeff() > 0.0);
}
