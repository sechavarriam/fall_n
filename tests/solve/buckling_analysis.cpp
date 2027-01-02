// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// BucklingAnalysis, the load factors of (K + λ K_σ) φ = 0 by SLEPc.
//
// The elements that give a geometric stiffness are checked against closed forms: a cantilever
// of beams and one of solid cells against the column of Euler with the shear of Engesser, a
// simply supported square plate of MITC shells against 4 π² D / b², and the stiffness of a bar
// against its axial force. The factors scale with the inverse of the load, and those of the
// difference of tangents differ by the order of the strain at buckling.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/BucklingAnalysis.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace bc = fall_n::bc;
namespace elem = fall_n::elem;
namespace kin = fall_n::kin;
namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

template <typename Policy>
using Beam = elem::Beam<fall_n::mat::Timoshenko3D, 3, Policy>;
template <typename Policy>
using Solid = elem::Continuum<fall_n::mat::Solid3D, Policy>;

// The elements of linear and of nonlinear kinematics give their geometric stiffness; the
// curved Timoshenko beam does not.
static_assert(elem::GeometricAssembling<Beam<kin::beam::SmallRotation>>);
static_assert(elem::GeometricAssembling<Beam<kin::beam::Corotational>>);
static_assert(elem::GeometricAssembling<Solid<kin::SmallStrain>>);
static_assert(elem::GeometricAssembling<Solid<kin::TotalLagrangian>>);
static_assert(elem::GeometricAssembling<elem::Truss<3>>);
static_assert(elem::GeometricAssembling<elem::MITC4<>>);
static_assert(!elem::GeometricAssembling<elem::TimoshenkoBeam<2>>);
static_assert(solve::GeometricAssembling<fall_n::FrameModel<3>>);
static_assert(!solve::GeometricAssembling<fall_n::Model<elem::TimoshenkoBeam<2>>>);

/// The message of the usage error that `call` throws; empty when it throws none.
template <typename Call>
std::string usage_error(Call&& call)
{
    try {
        call();
    } catch (const fall_n::Error& error) {
        CHECK(error.kind() == fall_n::ErrorKind::usage);
        return error.what();
    }
    return {};
}

constexpr double length = 4.0;                              // length of the columns [L]
constexpr double E = 3.0e4;                                 // Young's modulus [F/L²]
constexpr double G = 1.25e4;                                // shear modulus [F/L²]
constexpr double wide = 0.40;                               // section along y [L]
constexpr double thin = 0.20;                               // section along z [L]
constexpr double area = wide * thin;                        // [L²]
constexpr double weak = wide * thin * thin * thin / 12.0;   // I about y, bending in z [L⁴]
constexpr double strong = thin * wide * wide * wide / 12.0; // I about z, bending in y [L⁴]

/// Load of Euler of the cantilever with the shear flexibility of Engesser [F].
double cantilever_load(double inertia)
{
    const double euler =
        std::numbers::pi * std::numbers::pi * E * inertia / (4.0 * length * length);
    return euler / (1.0 + euler / (5.0 / 6.0 * G * area));
}

/// A cantilever of 20 beams along x, fixed at node 0, with a unit compression at the tip as the
/// load case "axial" and a unit force along z as "lateral".
template <typename Policy>
struct Column {
    static constexpr int count = 20;
    fall_n::Domain<3> domain;
    fall_n::Model<Beam<Policy>> model;

    Column() : model{mesh(domain), section()}
    {
        model.fix(0);
        model.setup();
        model.load_case("axial").add_load(count, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        model.load_case("pull").add_load(count, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    static fall_n::Domain<3>& mesh(fall_n::Domain<3>& domain)
    {
        for (int i = 0; i <= count; ++i) {
            domain.add_node(i, length * i / count, 0.0, 0.0);
        }
        for (int e = 0; e < count; ++e) {
            std::array<PetscInt, 2> conn{e, e + 1};
            domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{},
                                                          static_cast<std::size_t>(e), conn.data());
        }
        domain.build();
        return domain;
    }
    static fall_n::Material<fall_n::mat::Timoshenko3D> section()
    {
        return fall_n::Material<fall_n::mat::Timoshenko3D>{
            fall_n::mat::ElasticSection3D{{.E = E,
                                           .G = G,
                                           .A = area,
                                           .Iy = weak,
                                           .Iz = strong,
                                           .J = 7.3e-4,
                                           .ky = 5.0 / 6.0,
                                           .kz = 5.0 / 6.0}}};
    }
};

} // namespace

TEST_CASE_TEMPLATE("a cantilever of beams buckles at the load of Euler",
                   Policy,
                   kin::beam::SmallRotation,
                   kin::beam::Corotational)
{
    Column<Policy> column;
    fall_n::BucklingAnalysis buckling{column.model};
    REQUIRE(buckling.solve(2, bc::LoadCombination{{"axial", 1.0}}));

    // The load is 1, so the factor is the load: first about the weak axis, then the strong one,
    // whose second weak mode is above it (9 times the first against 4).
    MESSAGE("over Euler-Engesser: " << buckling.critical_factor(0) / cantilever_load(weak) << ", "
                                    << buckling.critical_factor(1) / cantilever_load(strong));
    CHECK(buckling.critical_factor(0) == doctest::Approx(cantilever_load(weak)).epsilon(5.0e-3));
    CHECK(buckling.critical_factor(1) == doctest::Approx(cantilever_load(strong)).epsilon(5.0e-3));

    // The shape is 1 − cos(π x / 2 L) along z, with its largest entry equal to 1.
    PetscReal largest = 0.0;
    REQUIRE(VecMax(buckling.shape(0), nullptr, &largest) == PETSC_SUCCESS);
    CHECK(largest == doctest::Approx(1.0).epsilon(1.0e-12));

    // Twice the load, half the factor.
    const double single = buckling.critical_factor(0);
    REQUIRE(buckling.solve(1, bc::LoadCombination{{"axial", 2.0}}));
    CHECK(buckling.critical_factor(0) == doctest::Approx(0.5 * single).epsilon(1.0e-9));

    // The accepted state of the model is untouched, and a pull never buckles the column.
    CHECK(column.model.load_factor("axial") == 0.0);
    PetscReal norm = 1.0;
    REQUIRE(VecNorm(column.model.displacement(), NORM_INFINITY, &norm) == PETSC_SUCCESS);
    CHECK(norm == 0.0);
    CHECK_FALSE(buckling.solve(1, bc::LoadCombination{{"pull", 1.0}}));
    CHECK(buckling.num_modes() == 0);
}

TEST_CASE("a direction that the load does not see has no factor")
{
    // −K_σ of a pull has negative eigenvalues and zeros, and rounding gives a zero either sign,
    // by the processor. The matrices are A = S diag(−1, μ) S and K = S S, where S changes the
    // unit of the second unknown.
    const auto diagonal = [](double first, double second) {
        petsc::OwnedMat matrix;
        REQUIRE(MatCreateSeqAIJ(PETSC_COMM_SELF, 2, 2, 1, nullptr, matrix.ptr()) == PETSC_SUCCESS);
        REQUIRE(MatSetValue(matrix.get(), 0, 0, first, INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(MatSetValue(matrix.get(), 1, 1, second, INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyBegin(matrix.get(), MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(matrix.get(), MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        return matrix;
    };
    for (const double unit : {1.0, 1.0e4, 1.0e-4}) {
        CAPTURE(unit);
        const petsc::OwnedMat K = diagonal(1.0, unit * unit);
        for (const double rounding : {1.0e-20, 1.0e-16, 0.0, -1.0e-16}) {
            CAPTURE(rounding);
            const petsc::OwnedMat A = diagonal(-1.0, rounding * unit * unit);
            const auto none = solve::detail::critical_eigenpairs(A.get(), K.get(), 1, "none_");
            CHECK(none.values.empty());
            CHECK_FALSE(none.converged);
        }
        const petsc::OwnedMat A = diagonal(-1.0, 1.0e-6 * unit * unit);
        const auto one = solve::detail::critical_eigenpairs(A.get(), K.get(), 1, "one_");
        REQUIRE(one.values.size() == 1);
        CHECK(one.values[0] == doctest::Approx(1.0e6).epsilon(1.0e-9));
    }
}

TEST_CASE("the difference of tangents adds the stiffness of the initial displacements")
{
    // K_T(u) − K_T(0) holds, in the same order as K_σ, the stiffness of the initial
    // displacements. Its factor differs from that of the elements by the order of the strain at
    // buckling, P_cr / (E A), and not by the size of a small reference load.
    Column<kin::beam::Corotational> column;
    fall_n::BucklingAnalysis buckling{column.model};
    std::array<double, 2> gap{};
    for (std::size_t i = 0; i < 2; ++i) {
        const bc::LoadCombination reference{{"axial", i == 0 ? 1.0e-3 : 1.0e-4}};
        buckling.set_geometric_stiffness(solve::GeometricStiffness::element);
        REQUIRE(buckling.solve(1, reference));
        const double element = buckling.critical_factor(0);
        buckling.set_geometric_stiffness(solve::GeometricStiffness::difference);
        REQUIRE(buckling.solve(1, reference));
        gap[i] = std::abs(buckling.critical_factor(0) / element - 1.0);
    }
    const double strain = cantilever_load(weak) / (E * area);
    MESSAGE("relative gaps: " << gap[0] << ", " << gap[1] << "; strain at buckling " << strain);
    CHECK(gap[0] <= 3.0 * strain);
    CHECK(gap[1] == doctest::Approx(gap[0]).epsilon(1.0e-2));

    // Elements of linear kinematics have one tangent: the difference is nothing.
    Column<kin::beam::SmallRotation> flat;
    fall_n::BucklingAnalysis none{flat.model};
    none.set_geometric_stiffness(solve::GeometricStiffness::difference);
    CHECK(usage_error([&] {
              static_cast<void>(none.solve(1, bc::LoadCombination{{"axial", 1.0}}));
          }).find("no geometric stiffness") != std::string::npos);
}

TEST_CASE_TEMPLATE("a cantilever of solid cells buckles at the load of Euler",
                   Policy,
                   kin::SmallStrain,
                   kin::TotalLagrangian)
{
    auto mesh = fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = thin,
                                                             .height = wide,
                                                             .length = length,
                                                             .num_cells_x = 1,
                                                             .num_cells_y = 1,
                                                             .num_cells_z = 10,
                                                             .hex = fall_n::mesh::Hex::hex27});
    fall_n::Model<Solid<Policy>> model{mesh.first,
                                       fall_n::mat::LinearElastic3D{E, E / (2.0 * G) - 1.0}};
    model.fix(bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    // The unit compression, with the weights 1/6, 4/6, 1/6 of a quadratic face.
    const std::array<double, 3> share{1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            model.add_load(static_cast<std::size_t>(mesh.second.node_id(i, j, 20)), 0.0, 0.0,
                           -share[static_cast<std::size_t>(i)] *
                               share[static_cast<std::size_t>(j)]);
        }
    }
    fall_n::BucklingAnalysis buckling{model};
    REQUIRE(buckling.solve(1));
    MESSAGE("solid over Euler-Engesser: " << buckling.critical_factor(0) / cantilever_load(weak));
    CHECK(buckling.critical_factor(0) == doctest::Approx(cantilever_load(weak)).epsilon(1.0e-2));
}

TEST_CASE("a simply supported square plate buckles at four times pi squared D over b squared")
{
    constexpr int cells = 16;
    constexpr double b = 1.0;
    constexpr double t = 0.01;
    constexpr double young = 2.0e7;
    constexpr double nu = 0.3;
    constexpr int count = cells + 1;
    const auto id = [](int i, int j) { return static_cast<std::size_t>(j * count + i); };

    fall_n::Domain<3> domain;
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            domain.add_node(static_cast<PetscInt>(id(i, j)), b * i / cells, b * j / cells, 0.0);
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
        fall_n::mat::ElasticShellSection{{.E = young, .nu = nu, .t = t}}};
    fall_n::Model<elem::MITC4<>> model{domain, section};

    // w and the slope along each edge vanish on the four edges. In its plane the plate is held
    // at x = 0 along x and at one corner along y, so the compression along x is uniform.
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            const bool along_y = i == 0 || i == cells;
            const bool along_x = j == 0 || j == cells;
            if (along_y || along_x) {
                model.prescribe(id(i, j), 2);
            }
            if (along_y) {
                model.prescribe(id(i, j), 3);
            }
            if (along_x) {
                model.prescribe(id(i, j), 4);
            }
            if (i == 0) {
                model.prescribe(id(i, j), 0);
            }
        }
    }
    model.prescribe(id(0, 0), 1);
    model.setup();
    // A unit force per length on the edge x = b.
    for (int j = 0; j < count; ++j) {
        const double share = (j == 0 || j == cells) ? 0.5 : 1.0;
        model.add_load(id(cells, j), -share * b / cells, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    fall_n::BucklingAnalysis buckling{model};
    REQUIRE(buckling.solve(1));
    const double D = young * t * t * t / (12.0 * (1.0 - nu * nu));
    const double exact = 4.0 * std::numbers::pi * std::numbers::pi * D / (b * b);
    MESSAGE("plate over 4 pi^2 D / b^2: " << buckling.critical_factor(0) / exact);
    CHECK(buckling.critical_factor(0) == doctest::Approx(exact).epsilon(1.5e-2));
}

TEST_CASE("the geometric stiffness of a bar turns its axial force")
{
    // One bar of length 2 along x under the force N of a stretch: K_σ = N / L (I − t tᵀ) between
    // the translations of its ends.
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 2.0, 0.0, 0.0);
    std::array<PetscInt, 2> conn{0, 1};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, conn.data());
    domain.build();
    const fall_n::Material<fall_n::mat::Uniaxial> steel{fall_n::mat::LinearElastic1D{E}};
    fall_n::Model<elem::Truss<3>> model{domain, steel, 0.5};
    model.setup();
    const petsc::OwnedUnknowns u = model.make_vector();
    REQUIRE(VecSetValue(u, 3, 1.0e-3, INSERT_VALUES) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyBegin(u) == PETSC_SUCCESS);
    REQUIRE(VecAssemblyEnd(u) == PETSC_SUCCESS);
    const petsc::OwnedMat K = model.make_matrix();
    model.assemble_K_sigma(u, K);
    const double N = E * 0.5 * 1.0e-3 / 2.0;
    for (PetscInt i = 0; i < 6; ++i) {
        for (PetscInt j = 0; j < 6; ++j) {
            PetscScalar entry = 0.0;
            REQUIRE(MatGetValue(K, i, j, &entry) == PETSC_SUCCESS);
            const bool turns = i % 3 == j % 3 && i % 3 != 0;
            const double exact = turns ? ((i == j) ? N / 2.0 : -N / 2.0) : 0.0;
            CHECK(entry == doctest::Approx(exact).epsilon(1.0e-12).scale(N));
        }
    }
}

TEST_CASE("the buckling analysis rejects what it cannot solve")
{
    Column<kin::beam::SmallRotation> column;
    fall_n::BucklingAnalysis buckling{column.model};
    CHECK_FALSE(usage_error([&] { static_cast<void>(buckling.solve(0)); }).empty());
    CHECK_FALSE(usage_error([&] { static_cast<void>(buckling.critical_factor(0)); }).empty());
    CHECK_FALSE(usage_error([&] {
                    static_cast<void>(buckling.solve(1, bc::LoadCombination{{"wind", 1.0}}));
                }).empty());
    CHECK(usage_error([&] {
              static_cast<void>(buckling.solve(1, bc::LoadCombination{{"axial", 0.0}}));
          }).find("no geometric stiffness") != std::string::npos);

    // Behind the handle the factor is the same.
    REQUIRE(buckling.solve(1, bc::LoadCombination{{"axial", 1.0}}));
    solve::Problem problem{column.model};
    CHECK(problem.offers(solve::Capability::geometric));
    fall_n::BucklingAnalysis<solve::Problem> erased{problem};
    REQUIRE(erased.solve(1, bc::LoadCombination{{"axial", 1.0}}));
    CHECK(erased.critical_factor(0) ==
          doctest::Approx(buckling.critical_factor(0)).epsilon(1.0e-10));
}
