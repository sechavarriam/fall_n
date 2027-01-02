// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// ModalAnalysis, the modes of K φ = ω² M φ of lowest frequency by SLEPc.
//
// A chain of springs, written here without a mesh, gives the frequencies in closed form, a
// tangent stiffness that depends on the accepted state and a stiffness that is not symmetric. A
// box of solid elements is compared with a dense eigensolver, and its effective masses add up
// to the mass of its unknowns. A box without supports has six rigid modes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/ModalAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

constexpr PetscInt size = 5; // unknowns of the chain [-]

/// Five unknowns in a chain of springs of stiffness k fixed at both ends, with a mass m each:
/// ω_j² = (k/m) (2 − 2 cos(j π / 6)). `skew` is added to one entry off the diagonal.
class Chain {
protected:
    double k_;    ///< stiffness of each spring [F/L]
    double m_;    ///< mass of each unknown [M]
    double skew_; ///< asymmetry of the stiffness [F/L]

    /// Writes K + diag(extra) into A.
    void fill(Mat A, const std::array<double, 5>& extra) const
    {
        REQUIRE(MatZeroEntries(A) == PETSC_SUCCESS);
        for (PetscInt i = 0; i < size; ++i) {
            const double own = 2.0 * k_ + extra[static_cast<std::size_t>(i)];
            REQUIRE(MatSetValue(A, i, i, own, INSERT_VALUES) == PETSC_SUCCESS);
            if (i + 1 < size) {
                REQUIRE(MatSetValue(A, i, i + 1, -k_, INSERT_VALUES) == PETSC_SUCCESS);
                REQUIRE(MatSetValue(A, i + 1, i, -k_ + (i == 0 ? skew_ : 0.0), INSERT_VALUES) ==
                        PETSC_SUCCESS);
            }
        }
        REQUIRE(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    }

public:
    /// A chain with stiffness k and mass m per unknown.
    Chain(double k, double m, double skew = 0.0) : k_{k}, m_{m}, skew_{skew} {}

    [[nodiscard]] petsc::OwnedMat make_matrix() const
    {
        Mat A = nullptr;
        REQUIRE(MatCreateSeqAIJ(PETSC_COMM_SELF, size, size, 3, nullptr, &A) == PETSC_SUCCESS);
        return petsc::OwnedMat{A};
    }
    void assemble_K(Mat K) { fill(K, {}); }
    void assemble_M(Mat M)
    {
        for (PetscInt i = 0; i < size; ++i) {
            REQUIRE(MatSetValue(M, i, i, m_, INSERT_VALUES) == PETSC_SUCCESS);
        }
        REQUIRE(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    }
};

/// The chain with a cubic spring c u³ on each unknown and an accepted state: its tangent
/// stiffness is K + 3 c diag(u²).
class CubicChain : public Chain {
    double c_;                         ///< cubic stiffness [F/L³]
    std::array<double, 5> accepted_{}; ///< accepted unknowns [L]
    std::array<double, 5> trial_{};    ///< trial unknowns [L]

    static std::array<double, 5> values(Vec v)
    {
        const std::array<PetscInt, 5> rows{0, 1, 2, 3, 4};
        std::array<double, 5> out{};
        REQUIRE(VecGetValues(v, size, rows.data(), out.data()) == PETSC_SUCCESS);
        return out;
    }

public:
    /// A chain with cubic springs c at the accepted unknowns u.
    CubicChain(double k, double m, double c, const std::array<double, 5>& u)
        : Chain{k, m}, c_{c}, accepted_{u}, trial_{u}
    {
    }

    [[nodiscard]] petsc::OwnedUnknowns make_vector() const
    {
        Vec v = nullptr;
        REQUIRE(VecCreateSeq(PETSC_COMM_SELF, size, &v) == PETSC_SUCCESS);
        REQUIRE(VecSet(v, 0.0) == PETSC_SUCCESS);
        return petsc::OwnedUnknowns{v};
    }
    void assemble_residual(petsc::Unknowns u, petsc::Unknowns r)
    {
        set_trial(u);
        REQUIRE(VecSet(r, 0.0) == PETSC_SUCCESS);
    }
    void assemble_K_T(petsc::Unknowns u, Mat K)
    {
        set_trial(u);
        std::array<double, 5> extra{};
        for (std::size_t i = 0; i < extra.size(); ++i) {
            extra[i] = 3.0 * c_ * trial_[i] * trial_[i];
        }
        fill(K, extra);
    }
    void set_trial(petsc::Unknowns u) { trial_ = values(u); }
    void commit(petsc::Unknowns u) { accepted_ = trial_ = values(u); }
    void revert() { trial_ = accepted_; }
    void unknowns(petsc::Unknowns u) const
    {
        const std::array<PetscInt, 5> rows{0, 1, 2, 3, 4};
        REQUIRE(VecSetValues(u, size, rows.data(), accepted_.data(), INSERT_VALUES) ==
                PETSC_SUCCESS);
        REQUIRE(VecAssemblyBegin(u) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyEnd(u) == PETSC_SUCCESS);
    }
};

/// A problem of that kind without a mass, for the handle.
class MasslessChain : public CubicChain {
public:
    using CubicChain::CubicChain;
    void assemble_M(Mat) = delete;
};

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

// The stiffness and the mass are all that the analysis asks for. The participation factors
// exist for a problem that gives its rigid translations.
template <typename A>
concept Participating = requires(const A& analysis) { analysis.effective_mass(0, 0); };

static_assert(!solve::ResidualAssembling<Chain>);
static_assert(!solve::MassAssembling<MasslessChain>);
static_assert(solve::RigidMoving<SolidModel>);
static_assert(solve::RigidMoving<solve::Problem>);
static_assert(!solve::RigidMoving<Chain>);
static_assert(Participating<fall_n::ModalAnalysis<SolidModel>>);
static_assert(!Participating<fall_n::ModalAnalysis<Chain>>);

constexpr double rho = 2.0e-3; // mass density of the box [M/L³]

/// A box of 1 x 1 x 2 trilinear cells, clamped at z = 0 when `clamped`.
struct Box {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the box
    SolidModel model;

    explicit Box(bool clamped)
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.5,
                                                            .length = 4.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 2})},
          model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}}
    {
        if (clamped) {
            model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        }
        model.setup();
        model.set_density(rho);
    }
};

/// A matrix of PETSc as a dense one.
Eigen::MatrixXd dense(Mat A)
{
    PetscInt n = 0;
    REQUIRE(MatGetSize(A, &n, nullptr) == PETSC_SUCCESS);
    std::vector<PetscInt> rows(static_cast<std::size_t>(n));
    for (PetscInt i = 0; i < n; ++i) {
        rows[static_cast<std::size_t>(i)] = i;
    }
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> out(n, n);
    REQUIRE(MatGetValues(A, n, rows.data(), n, rows.data(), out.data()) == PETSC_SUCCESS);
    return out;
}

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

} // namespace

TEST_CASE("the modes of a chain of springs have their closed form")
{
    constexpr double k = 400.0;
    constexpr double m = 2.0;
    Chain chain{k, m};
    fall_n::ModalAnalysis modal{chain};
    CHECK(modal.num_modes() == 0);
    REQUIRE(modal.solve(3));
    REQUIRE(modal.num_modes() == 3);

    for (int j = 0; j < 3; ++j) {
        const double angle = (j + 1) * std::numbers::pi / 6.0;
        const double omega = std::sqrt((k / m) * (2.0 - 2.0 * std::cos(angle)));
        CHECK(modal.angular_frequency(j) == doctest::Approx(omega).epsilon(1.0e-11));
        CHECK(modal.eigenvalue(j) == doctest::Approx(omega * omega).epsilon(1.0e-11));
        CHECK(modal.frequency(j) ==
              doctest::Approx(omega / (2.0 * std::numbers::pi)).epsilon(1.0e-11));
        CHECK(modal.period(j) == doctest::Approx(2.0 * std::numbers::pi / omega).epsilon(1.0e-11));
    }

    // The first shape is sin(i π / 6), of unit modal mass: Σ m φ_i² = 1 with Σ sin² = 3. Its
    // largest entry, the middle one, is positive.
    const std::array<PetscInt, 5> rows{0, 1, 2, 3, 4};
    std::array<double, 5> phi{};
    REQUIRE(VecGetValues(modal.shape(0), size, rows.data(), phi.data()) == PETSC_SUCCESS);
    for (std::size_t i = 0; i < 5; ++i) {
        const double exact =
            std::sin(static_cast<double>(i + 1) * std::numbers::pi / 6.0) / std::sqrt(3.0 * m);
        CHECK(phi[i] == doctest::Approx(exact).epsilon(1.0e-9));
    }

    // More modes than the chain has: the five that exist, and false.
    CHECK_FALSE(modal.solve(8));
    CHECK(modal.num_modes() == 5);
}

TEST_CASE("the modes of a box are those of a dense solver and carry its mass")
{
    Box box{true};
    fall_n::ModalAnalysis modal{box.model};
    constexpr int count = 24; // every unknown: two free layers of four nodes
    REQUIRE(modal.solve(count));

    const petsc::OwnedMat K = box.model.make_matrix();
    const petsc::OwnedMat M = box.model.make_matrix();
    box.model.assemble_K(K);
    box.model.assemble_M(M);
    const Eigen::MatrixXd stiffness = dense(K);
    const Eigen::MatrixXd mass = dense(M);
    REQUIRE(stiffness.rows() == count);
    const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> reference{
        0.5 * (stiffness + stiffness.transpose()), 0.5 * (mass + mass.transpose())};
    REQUIRE(reference.info() == Eigen::Success);
    for (int j = 0; j < count; ++j) {
        CHECK(modal.eigenvalue(j) == doctest::Approx(reference.eigenvalues()[j]).epsilon(1.0e-9));
    }

    // The mass that the unknowns carry along each axis, and the effective masses add up to it.
    const std::array<double, 3> least{0.5, 0.5, 0.5};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const petsc::OwnedUnknowns g = box.model.make_vector();
        box.model.rigid_translation(axis, g);
        PetscScalar unknowns = 0.0;
        REQUIRE(VecSum(g, &unknowns) == PETSC_SUCCESS);
        CHECK(unknowns == 8.0);

        double total = 0.0;
        double first = 0.0;
        for (int j = 0; j < count; ++j) {
            total += modal.effective_mass(j, axis);
            first = std::max(first, modal.effective_mass(j, axis));
        }
        CHECK(total == doctest::Approx(modal.total_mass(axis)).epsilon(1.0e-10));
        CHECK(modal.total_mass(axis) < rho * 6.0); // the supports carry the rest
        CHECK(first > least[axis] * modal.total_mass(axis));
    }

    // The accepted state of the model is not touched.
    PetscReal norm = 1.0;
    REQUIRE(VecNorm(box.model.displacement(), NORM_INFINITY, &norm) == PETSC_SUCCESS);
    CHECK(norm == 0.0);
    CHECK_FALSE(usage_error([&] { static_cast<void>(modal.total_mass(3)); }).empty());

    // Behind the handle the numbers are the same.
    solve::Problem problem{box.model};
    fall_n::ModalAnalysis<solve::Problem> erased{problem};
    REQUIRE(erased.solve(4));
    for (int j = 0; j < 4; ++j) {
        CHECK(erased.eigenvalue(j) == doctest::Approx(modal.eigenvalue(j)).epsilon(1.0e-10));
    }
    CHECK(erased.total_mass(0) == doctest::Approx(modal.total_mass(0)).epsilon(1.0e-14));
}

TEST_CASE("a box without supports has six rigid modes once the shift leaves zero")
{
    Box box{false};
    fall_n::ModalAnalysis modal{box.model};
    REQUIRE(PetscOptionsSetValue(nullptr, "-modal_eps_target", "-100.0") == PETSC_SUCCESS);
    const bool found = modal.solve(8);
    REQUIRE(PetscOptionsClearValue(nullptr, "-modal_eps_target") == PETSC_SUCCESS);
    REQUIRE(found);

    const double elastic = modal.eigenvalue(6);
    CHECK(elastic > 1.0);
    double carried = 0.0;
    for (int j = 0; j < 6; ++j) {
        CHECK(std::abs(modal.eigenvalue(j)) <= 1.0e-8 * elastic);
        carried += modal.effective_mass(j, 1);
    }
    // The rigid modes carry the whole mass of the box, ρ V.
    CHECK(modal.total_mass(1) == doctest::Approx(rho * 6.0).epsilon(1.0e-12));
    CHECK(carried == doctest::Approx(rho * 6.0).epsilon(1.0e-8));
}

TEST_CASE("the tangent stiffness gives the modes at the accepted state")
{
    constexpr double k = 400.0;
    constexpr double m = 2.0;
    constexpr double c = 5.0e4;
    const std::array<double, 5> u{0.01, 0.02, 0.05, 0.03, 0.0};
    CubicChain chain{k, m, c, u};
    fall_n::ModalAnalysis modal{chain};
    REQUIRE(modal.solve(2));
    const double virgin = modal.eigenvalue(0);
    CHECK(virgin ==
          doctest::Approx((k / m) * (2.0 - 2.0 * std::cos(std::numbers::pi / 6.0))).epsilon(1e-11));

    modal.set_stiffness(solve::Stiffness::tangent);
    CHECK(modal.stiffness() == solve::Stiffness::tangent);
    REQUIRE(modal.solve(2));
    Eigen::MatrixXd tangent = Eigen::MatrixXd::Zero(size, size);
    for (Eigen::Index i = 0; i < size; ++i) {
        const double x = u[static_cast<std::size_t>(i)];
        tangent(i, i) = 2.0 * k + 3.0 * c * x * x;
        if (i + 1 < size) {
            tangent(i, i + 1) = tangent(i + 1, i) = -k;
        }
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> reference{tangent / m};
    CHECK(modal.eigenvalue(0) == doctest::Approx(reference.eigenvalues()[0]).epsilon(1.0e-10));
    CHECK(modal.eigenvalue(0) > virgin);

    // A softening chain past its limit point: the negative eigenvalue shows the instability.
    CubicChain soft{k, m, -5.0e5, {0.0, 0.0, 0.05, 0.0, 0.0}};
    fall_n::ModalAnalysis unstable{soft};
    unstable.set_stiffness(solve::Stiffness::tangent);
    REQUIRE(unstable.solve(5));
    int negative = 0;
    for (int j = 0; j < 5; ++j) {
        if (unstable.eigenvalue(j) < 0.0) {
            ++negative;
            CHECK(std::isnan(unstable.angular_frequency(j)));
        }
    }
    CHECK(negative == 1);
}

TEST_CASE("a direction without mass has no mode")
{
    // Three springs in a row with masses at the first and the last joint: two modes, however
    // many are asked for. The unit of the middle joint is its own.
    for (const double unit : {1.0, 1.0e4, 1.0e-4}) {
        CAPTURE(unit);
        const auto matrix = [](const std::array<double, 9>& entries) {
            petsc::OwnedMat made;
            REQUIRE(MatCreateSeqAIJ(PETSC_COMM_SELF, 3, 3, 3, nullptr, made.ptr()) ==
                    PETSC_SUCCESS);
            const std::array<PetscInt, 3> rows{0, 1, 2};
            REQUIRE(MatSetValues(made.get(), 3, rows.data(), 3, rows.data(), entries.data(),
                                 INSERT_VALUES) == PETSC_SUCCESS);
            REQUIRE(MatAssemblyBegin(made.get(), MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
            REQUIRE(MatAssemblyEnd(made.get(), MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
            return made;
        };
        const petsc::OwnedMat K =
            matrix({2.0, -unit, 0.0, -unit, 2.0 * unit * unit, -unit, 0.0, -unit, 1.0});
        const petsc::OwnedMat M = matrix({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0});
        const auto modes = solve::detail::smallest_eigenpairs(K.get(), M.get(), 3, "bare_");
        REQUIRE(modes.values.size() == 2);
        CHECK_FALSE(modes.converged);
        // The middle joint condensed: K = [3/2 −1/2; −1/2 1/2], with λ² − 2 λ + 1/2 = 0.
        CHECK(modes.values[0] == doctest::Approx(1.0 - std::sqrt(0.5)).epsilon(1.0e-9));
        CHECK(modes.values[1] == doctest::Approx(1.0 + std::sqrt(0.5)).epsilon(1.0e-9));

        // The size of the mass over the stiffness is that of the last joint, in any unit. A
        // mass so small that its mode is beyond 1e12 over that size does not make a mode.
        const petsc::OwnedVec scale = solve::detail::unknown_scale(K.get());
        CHECK(solve::detail::scaled_norm(M.get(), scale.get()) == doctest::Approx(1.0));
        const petsc::OwnedMat speck =
            matrix({1.0, 0.0, 0.0, 0.0, 1.0e-16 * unit * unit, 0.0, 0.0, 0.0, 1.0});
        CHECK(solve::detail::smallest_eigenpairs(K.get(), speck.get(), 3, "speck_").values.size() ==
              2);
    }
}

TEST_CASE("the modal analysis rejects what it cannot solve")
{
    Chain chain{400.0, 2.0};
    fall_n::ModalAnalysis modal{chain};
    CHECK(usage_error([&] { static_cast<void>(modal.solve(0)); }).find("positive") !=
          std::string::npos);
    CHECK(usage_error([&] { static_cast<void>(modal.period(0)); }).find("mode 0") !=
          std::string::npos);

    // The chain has a stiffness and a mass, and no tangent at an accepted state.
    modal.set_stiffness(solve::Stiffness::tangent);
    CHECK(usage_error([&] { static_cast<void>(modal.solve(1)); }).find("tangent") !=
          std::string::npos);

    Chain skewed{400.0, 2.0, 1.0};
    fall_n::ModalAnalysis lopsided{skewed};
    CHECK(usage_error([&] { static_cast<void>(lopsided.solve(1)); }).find("not symmetric") !=
          std::string::npos);

    Box weightless{true};
    weightless.model.set_density(0.0);
    fall_n::ModalAnalysis empty{weightless.model};
    CHECK(usage_error([&] { static_cast<void>(empty.solve(1)); }).find("density") !=
          std::string::npos);

    MasslessChain bare{400.0, 2.0, 0.0, {}};
    solve::Problem problem{bare};
    fall_n::ModalAnalysis<solve::Problem> erased{problem};
    CHECK(usage_error([&] { static_cast<void>(erased.solve(1)); }).find("'mass'") !=
          std::string::npos);
}
