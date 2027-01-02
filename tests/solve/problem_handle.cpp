// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The contract of a discrete problem and its type-erased handle, solve::Problem.
//
// Springs is a problem written here, without a domain, a mesh or a DM: three unknowns joined by
// springs, with a cubic hardening. It offers the operations of the capabilities and nothing
// else, and the analyses solve it. Behind solve::Problem it gives the same numbers, and a
// model behind the handle gives the numbers of the model. The handle answers at run time for
// the optional capabilities, and an analysis asks it in its setup.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <string>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/ArcLength.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>
#include <fall_n/solve/TimeSpan.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

constexpr PetscInt size = 3; // unknowns of the spring problems [-]

/// A zero vector of `size` unknowns.
petsc::OwnedUnknowns make_values()
{
    Vec v = nullptr;
    REQUIRE(VecCreateSeq(PETSC_COMM_SELF, size, &v) == PETSC_SUCCESS);
    REQUIRE(VecSet(v, 0.0) == PETSC_SUCCESS);
    return petsc::OwnedUnknowns{v};
}

/// A dense matrix of `size` rows, assembled at zero.
petsc::OwnedMat make_dense()
{
    Mat A = nullptr;
    REQUIRE(MatCreateSeqDense(PETSC_COMM_SELF, size, size, nullptr, &A) == PETSC_SUCCESS);
    REQUIRE(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    REQUIRE(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    return petsc::OwnedMat{A};
}

/// The values of a vector of `size` unknowns.
std::array<double, 3> values(Vec v)
{
    const PetscScalar* a = nullptr;
    REQUIRE(VecGetArrayRead(v, &a) == PETSC_SUCCESS);
    const std::array<double, 3> out{a[0], a[1], a[2]};
    REQUIRE(VecRestoreArrayRead(v, &a) == PETSC_SUCCESS);
    return out;
}

/// Three unknowns in a chain of springs of stiffness k fixed at both ends, each with a cubic
/// hardening c u³, under the load λ f with f = (0, 0, 1):
///
///     r(u) = K u + c u³ − λ f,   K = k tridiag(−1, 2, −1),   K_T = K + 3 c diag(u²).
///
/// The state is in two slots, with the load factor. It has no mass: StaticSprings models the
/// capabilities of a static analysis and no other.
class StaticSprings {
protected:
    double k_;                         ///< stiffness of each spring [F/L]
    double c_;                         ///< cubic hardening [F/L³]
    std::array<double, 3> accepted_{}; ///< accepted unknowns [L]
    std::array<double, 3> trial_{};    ///< trial unknowns [L]
    double load_factor_{0.0};          ///< accepted load factor [-]
    double trial_factor_{0.0};         ///< trial load factor [-]

public:
    /// What a checkpoint of the problem keeps. It has no default constructor, which no analysis
    /// asks for.
    struct Kept {
        std::array<double, 3> unknowns; ///< accepted unknowns [L]
        double load_factor;             ///< accepted load factor [-]

        /// The state with these values.
        Kept(const std::array<double, 3>& u, double lambda) : unknowns{u}, load_factor{lambda} {}
    };
    /// Type of the checkpoint, as solve::StateCheckpointing asks.
    using checkpoint_type = Kept;

    /// A chain with stiffness k and hardening c.
    StaticSprings(double k, double c) : k_{k}, c_{c} {}

    [[nodiscard]] petsc::OwnedUnknowns make_vector() const { return make_values(); }
    [[nodiscard]] petsc::OwnedMat make_matrix() const { return make_dense(); }

    void assemble_residual(petsc::Unknowns u, petsc::Unknowns r)
    {
        set_trial(u);
        const auto& x = trial_;
        const std::array<double, 3> force{k_ * (2.0 * x[0] - x[1]) + c_ * x[0] * x[0] * x[0],
                                          k_ * (2.0 * x[1] - x[0] - x[2]) + c_ * x[1] * x[1] * x[1],
                                          k_ * (2.0 * x[2] - x[1]) + c_ * x[2] * x[2] * x[2] -
                                              trial_factor_ * 1.0};
        const std::array<PetscInt, 3> rows{0, 1, 2};
        REQUIRE(VecSetValues(r, size, rows.data(), force.data(), INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyBegin(r) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyEnd(r) == PETSC_SUCCESS);
    }

    void assemble_K_T(petsc::Unknowns u, Mat K)
    {
        set_trial(u);
        fill(K, 3.0 * c_);
    }

    void assemble_K(Mat K)
    {
        trial_ = accepted_;
        fill(K, 0.0);
    }

    void set_trial(petsc::Unknowns u) { trial_ = values(u); }
    void commit(petsc::Unknowns u)
    {
        accepted_ = values(u);
        trial_ = accepted_;
        load_factor_ = trial_factor_;
    }
    void revert()
    {
        trial_ = accepted_;
        trial_factor_ = load_factor_;
    }
    void unknowns(petsc::Unknowns u) const
    {
        const std::array<PetscInt, 3> rows{0, 1, 2};
        REQUIRE(VecSetValues(u, size, rows.data(), accepted_.data(), INSERT_VALUES) ==
                PETSC_SUCCESS);
        REQUIRE(VecAssemblyBegin(u) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyEnd(u) == PETSC_SUCCESS);
    }

    [[nodiscard]] checkpoint_type checkpoint() const { return {accepted_, load_factor_}; }
    void restore(const checkpoint_type& kept)
    {
        accepted_ = kept.unknowns;
        trial_ = kept.unknowns;
        load_factor_ = kept.load_factor;
        trial_factor_ = kept.load_factor;
    }

    void set_load_factor(double lambda) { trial_factor_ = lambda; }
    [[nodiscard]] double load_factor() const { return load_factor_; }
    [[nodiscard]] double trial_load_factor() const { return trial_factor_; }
    void reference_force(petsc::Unknowns f) const
    {
        REQUIRE(VecSet(f, 0.0) == PETSC_SUCCESS);
        REQUIRE(VecSetValue(f, 2, 1.0, INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyBegin(f) == PETSC_SUCCESS);
        REQUIRE(VecAssemblyEnd(f) == PETSC_SUCCESS);
    }

    /// The accepted unknowns, for the checks.
    [[nodiscard]] const std::array<double, 3>& accepted() const { return accepted_; }

private:
    /// Writes K + cubic diag(trial²) into A.
    void fill(Mat A, double cubic)
    {
        const auto& x = trial_;
        const std::array<double, 9> entries{2.0 * k_ + cubic * x[0] * x[0], -k_, 0.0, -k_,
                                            2.0 * k_ + cubic * x[1] * x[1], -k_, 0.0, -k_,
                                            2.0 * k_ + cubic * x[2] * x[2]};
        const std::array<PetscInt, 3> rows{0, 1, 2};
        REQUIRE(MatZeroEntries(A) == PETSC_SUCCESS);
        REQUIRE(MatSetValues(A, size, rows.data(), size, rows.data(), entries.data(),
                             INSERT_VALUES) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    }
};

/// The chain with a mass m on each unknown and a time for its actions: the capabilities of a
/// dynamic analysis too.
class Springs : public StaticSprings {
    double mass_;      ///< mass of each unknown [M]
    double time_{0.0}; ///< trial time of the actions [T]

public:
    /// A chain with stiffness k, hardening c and mass m per unknown.
    Springs(double k, double c, double m) : StaticSprings{k, c}, mass_{m} {}

    void assemble_M(Mat M)
    {
        REQUIRE(MatZeroEntries(M) == PETSC_SUCCESS);
        for (PetscInt i = 0; i < size; ++i) {
            REQUIRE(MatSetValue(M, i, i, mass_, INSERT_VALUES) == PETSC_SUCCESS);
        }
        REQUIRE(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
        REQUIRE(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY) == PETSC_SUCCESS);
    }
    void set_time(double t) { time_ = t; }
    /// The trial time, for the checks.
    [[nodiscard]] double trial_time() const { return time_; }
};

// What each type models, in both senses.
static_assert(solve::TangentAssembling<StaticSprings>);
static_assert(solve::StiffnessAssembling<StaticSprings>);
static_assert(solve::HistoryCommitting<StaticSprings>);
static_assert(solve::StateCheckpointing<StaticSprings>);
static_assert(!std::default_initializable<StaticSprings::checkpoint_type>);
static_assert(solve::LoadScalable<StaticSprings>);
static_assert(!solve::MassAssembling<StaticSprings>);
static_assert(!solve::TimeDependent<StaticSprings>);
static_assert(!solve::StateInitializing<StaticSprings>);
static_assert(solve::MassAssembling<Springs>);
static_assert(solve::TimeDependent<Springs>);
static_assert(!solve::detail::Preparable<Springs>);
static_assert(!solve::detail::DMHosted<Springs>);
static_assert(!solve::detail::Damped<Springs>);
static_assert(!solve::detail::CapabilityReporting<Springs>);
static_assert(!solve::detail::CaseLoaded<Springs>);

// The handle models every capability, and reports the optional ones at run time.
static_assert(solve::TangentAssembling<solve::Problem>);
static_assert(solve::StiffnessAssembling<solve::Problem>);
static_assert(solve::MassAssembling<solve::Problem>);
static_assert(solve::MassLumping<solve::Problem>);
static_assert(solve::OperatorDamped<solve::Problem>);
static_assert(solve::MassExcited<solve::Problem>);
static_assert(solve::GeometricAssembling<solve::Problem>);
static_assert(solve::HistoryCommitting<solve::Problem>);
static_assert(solve::StateCheckpointing<solve::Problem>);
static_assert(solve::LoadScalable<solve::Problem>);
static_assert(solve::TimeDependent<solve::Problem>);
static_assert(solve::StateInitializing<solve::Problem>);
static_assert(solve::detail::Preparable<solve::Problem>);
static_assert(solve::detail::DMHosted<solve::Problem>);
static_assert(solve::detail::Damped<solve::Problem>);
static_assert(solve::detail::DampingReporting<solve::Problem>);
static_assert(solve::detail::CapabilityReporting<solve::Problem>);
static_assert(solve::detail::CaseLoaded<solve::Problem>);
static_assert(solve::detail::LoadReporting<solve::Problem>);
static_assert(!solve::detail::LoadReporting<Springs>);

// The handle borrows: it is built from a problem with a name and not from a temporary.
static_assert(std::constructible_from<solve::Problem, Springs&>);
static_assert(!std::constructible_from<solve::Problem, Springs>);
static_assert(!std::constructible_from<solve::Problem, Springs&&>);

using Solid = fall_n::elem::Continuum<fall_n::mat::Solid3D, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;

static_assert(solve::detail::Preparable<SolidModel>);
static_assert(solve::detail::DMHosted<SolidModel>);
static_assert(solve::detail::Damped<SolidModel>);
static_assert(solve::detail::DampingReporting<SolidModel>);
static_assert(solve::StateInitializing<SolidModel>);
static_assert(solve::detail::LoadReporting<SolidModel>);
static_assert(!solve::detail::CapabilityReporting<SolidModel>);

/// A clamped elastic bar of two cells with a pull on one top node.
struct Bar {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the bar
    SolidModel model;

    Bar()
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 2.0,
                                                            .num_cells_x = 1,
                                                            .num_cells_y = 1,
                                                            .num_cells_z = 2})},
          model{mesh.first, fall_n::mat::LinearElastic3D{200.0, 0.3}}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        model.setup();
        model.add_load(static_cast<std::size_t>(mesh.second.node_id(1, 1, 2)), 0.3, 0.0, 2.0);
    }
};

/// True when two vectors hold the same values, bit by bit.
bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

} // namespace

TEST_CASE("the three analyses solve a problem that has no mesh")
{
    constexpr double k = 100.0;

    // Linear: K u = f with f = (0, 0, 1) gives u = (1/4, 1/2, 3/4) / k.
    Springs linear_chain{k, 0.0, 2.0};
    fall_n::LinearAnalysis linear{linear_chain};
    REQUIRE(linear.solve());
    CHECK(linear_chain.accepted()[0] == doctest::Approx(0.25 / k).epsilon(1.0e-12));
    CHECK(linear_chain.accepted()[1] == doctest::Approx(0.50 / k).epsilon(1.0e-12));
    CHECK(linear_chain.accepted()[2] == doctest::Approx(0.75 / k).epsilon(1.0e-12));
    CHECK(linear_chain.load_factor() == 1.0);

    // Nonlinear, with the hardening: the accepted state balances the whole load.
    Springs hard{k, 4.0e5, 2.0};
    fall_n::NonlinearAnalysis newton{hard};
    newton.set_log(solve::Trace::off);
    REQUIRE(newton.solve_incremental({.count = 4}));
    CHECK(hard.load_factor() == 1.0);
    const petsc::OwnedUnknowns u = hard.make_vector();
    const petsc::OwnedUnknowns r = hard.make_vector();
    std::as_const(hard).unknowns(u);
    hard.assemble_residual(u, r);
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(r, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    CHECK(norm <= 1.0e-8);
    CHECK(hard.accepted()[2] < 0.75 / k); // stiffer than the linear chain
    CHECK(hard.accepted()[2] > 0.0);

    // Dynamic: started at the static equilibrium under its load, the chain stays there.
    fall_n::DynamicAnalysis dynamics{hard};
    dynamics.set_initial_displacement(u);
    REQUIRE(dynamics.solve(solve::TimeSpan{.end = 0.05, .dt = 0.01}));
    const std::array<double, 3> start = values(u);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(hard.accepted()[i] == doctest::Approx(start[i]).epsilon(1.0e-9));
    }
    CHECK(hard.trial_time() == doctest::Approx(0.05));
}

TEST_CASE("a problem behind the handle gives the numbers of the problem")
{
    Springs typed{100.0, 4.0e5, 2.0};
    fall_n::NonlinearAnalysis direct{typed};
    direct.set_log(solve::Trace::off);
    REQUIRE(direct.solve_incremental({.count = 4}));

    Springs behind{100.0, 4.0e5, 2.0};
    solve::Problem problem{behind};
    fall_n::NonlinearAnalysis<solve::Problem> erased{problem};
    erased.set_log(solve::Trace::off);
    REQUIRE(erased.solve_incremental({.count = 4}));

    CHECK(behind.accepted() == typed.accepted());
    CHECK(problem.load_factor() == 1.0);

    // A copy of the handle is another handle of the same problem.
    const solve::Problem copy{problem};
    const petsc::OwnedUnknowns u = copy.make_vector();
    copy.unknowns(u);
    CHECK(values(u) == typed.accepted());
}

TEST_CASE("an arc-length analysis solves a problem that has no mesh")
{
    // The chain softens, with c < 0, and its path has a limit point. The analysis goes past it.
    StaticSprings typed{100.0, -4.0e5};
    solve::ArcLength direct{typed};
    direct.set_arc_length(1.0e-3);

    StaticSprings behind{100.0, -4.0e5};
    solve::Problem problem{behind};
    solve::ArcLength<solve::Problem> erased{problem};
    erased.set_arc_length(1.0e-3);

    const petsc::OwnedUnknowns u = typed.make_vector();
    const petsc::OwnedUnknowns r = typed.make_vector();
    double highest = 0.0;
    for (int i = 0; i < 20; ++i) {
        REQUIRE(direct.step());
        std::as_const(typed).unknowns(u);
        typed.assemble_residual(u, r);
        PetscReal norm = 0.0;
        REQUIRE(VecNorm(r, NORM_INFINITY, &norm) == PETSC_SUCCESS);
        CHECK(norm <= 1.0e-8);
        CHECK(typed.load_factor() == direct.load_factor());
        highest = std::max(highest, direct.load_factor());

        // Behind the handle it is the same path, bit by bit.
        REQUIRE(erased.step());
        CHECK(behind.accepted() == typed.accepted());
        CHECK(erased.load_factor() == direct.load_factor());
        CHECK(problem.load_factor("") == direct.load_factor());
    }
    CHECK(direct.load_factor() < 0.9 * highest);

    // The problem has one load, without a name.
    direct.set_combination({{"wind", 1.0}});
    CHECK_THROWS_AS(direct.step(), fall_n::Error);
    CHECK_THROWS_AS(static_cast<void>(problem.load_factor("wind")), fall_n::Error);
}

TEST_CASE("a model behind the handle gives the numbers of the model")
{
    Bar typed;
    fall_n::LinearAnalysis direct{typed.model};
    REQUIRE(direct.solve());

    Bar behind;
    solve::Problem problem{behind.model};
    fall_n::LinearAnalysis<solve::Problem> erased{problem};
    REQUIRE(erased.solve());

    CHECK(same(typed.model.displacement(), behind.model.displacement()));
    CHECK(problem.dm() == behind.model.dm());
    CHECK(problem.offers(solve::Capability::stiffness));
    CHECK(problem.offers(solve::Capability::mass));
    CHECK(problem.offers(solve::Capability::checkpoint));
    CHECK(problem.offers(solve::Capability::load));
    CHECK(problem.offers(solve::Capability::time));
    CHECK(problem.offers(solve::Capability::lumped_mass));
    CHECK(problem.offers(solve::Capability::geometric));

    // The damping is of the state of the model: offered once one is set.
    CHECK_FALSE(problem.offers(solve::Capability::damping));
    CHECK_FALSE(problem.has_damping());
}

TEST_CASE("a model says when its load cases are its only action")
{
    // Loads alone: the linear analysis takes the external force and skips the elements.
    Bar plain;
    CHECK(plain.model.load_driven());
    solve::Problem problem{plain.model};
    CHECK(problem.load_driven());

    // A force in time is another action: the model says so, and the linear analysis solves
    // with the whole residual, the force of the pattern included.
    Bar forced;
    const auto node = static_cast<std::size_t>(forced.mesh.second.node_id(0, 1, 2));
    fall_n::bc::Pattern<3> pattern;
    fall_n::bc::NodalLoad<3> push{.node_id = node, .components = {}};
    push.components[1] = fall_n::bc::constant(0.7);
    pattern.add_load(push);
    forced.model.set_pattern(pattern);
    CHECK_FALSE(forced.model.load_driven());
    fall_n::LinearAnalysis with_pattern{forced.model};
    REQUIRE(with_pattern.solve());

    // The same force as a load of the model gives the same displacement.
    Bar loaded;
    loaded.model.add_load(node, 0.0, 0.7, 0.0);
    CHECK(loaded.model.load_driven());
    fall_n::LinearAnalysis with_load{loaded.model};
    REQUIRE(with_load.solve());

    const petsc::OwnedDofField gap = petsc::duplicate(loaded.model.displacement());
    REQUIRE(VecWAXPY(gap, -1.0, loaded.model.displacement(), forced.model.displacement()) ==
            PETSC_SUCCESS);
    PetscReal apart = 0.0;
    PetscReal scale = 0.0;
    REQUIRE(VecNorm(gap, NORM_INFINITY, &apart) == PETSC_SUCCESS);
    REQUIRE(VecNorm(loaded.model.displacement(), NORM_INFINITY, &scale) == PETSC_SUCCESS);
    CHECK(scale > 0.0);
    CHECK(apart <= 1.0e-12 * scale);

    // And it differs from the solution without that force.
    fall_n::LinearAnalysis without{plain.model};
    REQUIRE(without.solve());
    CHECK_FALSE(same(plain.model.displacement(), forced.model.displacement()));
}

TEST_CASE("the handle answers for the capabilities that its problem does not offer")
{
    StaticSprings chain{100.0, 0.0};
    solve::Problem problem{chain};

    CHECK(problem.offers(solve::Capability::stiffness));
    CHECK(problem.offers(solve::Capability::checkpoint));
    CHECK(problem.offers(solve::Capability::load));
    CHECK_FALSE(problem.offers(solve::Capability::mass));
    CHECK_FALSE(problem.offers(solve::Capability::time));
    CHECK_FALSE(problem.offers(solve::Capability::damping));
    CHECK(problem.dm() == nullptr);
    CHECK(problem.load_cases().empty());
    CHECK_FALSE(problem.load_driven());

    // An operation of a capability that is not there is a usage error that names it.
    const petsc::OwnedMat M = problem.make_matrix();
    try {
        problem.assemble_M(M);
        FAIL("assemble_M of a problem without a mass must throw");
    } catch (const fall_n::Error& error) {
        CHECK(error.kind() == fall_n::ErrorKind::usage);
        CHECK(std::string{error.what()}.find("'mass'") != std::string::npos);
    }

    // An analysis over the handle compiles, and asks in its setup before it solves anything.
    fall_n::DynamicAnalysis<solve::Problem> dynamics{problem};
    try {
        dynamics.setup();
        FAIL("the setup of a dynamic analysis of a problem without a mass must throw");
    } catch (const fall_n::Error& error) {
        CHECK(error.kind() == fall_n::ErrorKind::usage);
        CHECK(std::string{error.what()}.find("DynamicAnalysis") != std::string::npos);
        CHECK(std::string{error.what()}.find("'mass'") != std::string::npos);
    }

    // The static analyses do run.
    fall_n::LinearAnalysis<solve::Problem> linear{problem};
    REQUIRE(linear.solve());
    CHECK(chain.accepted()[2] == doctest::Approx(0.75 / 100.0).epsilon(1.0e-12));

    // A load case with a name is not of this problem; the empty name is its default case.
    CHECK_THROWS_AS(problem.set_load_factor("wind", 1.0), fall_n::Error);
    problem.set_load_factor("", 0.5);
    CHECK(problem.trial_load_factor() == 0.5);
    problem.revert();
    CHECK(problem.trial_load_factor() == 1.0);
}

TEST_CASE("a checkpoint goes through the handle and back")
{
    Springs chain{100.0, 4.0e5, 2.0};
    solve::Problem problem{chain};
    fall_n::NonlinearAnalysis<solve::Problem> analysis{problem};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = 4});
    REQUIRE(analysis.step());
    const std::array<double, 3> first = chain.accepted();
    const solve::Problem::Checkpoint kept = problem.checkpoint();

    REQUIRE(analysis.step());
    CHECK(chain.accepted() != first);
    problem.restore(kept);
    CHECK(chain.accepted() == first);
    CHECK(problem.load_factor() == 0.25);

    // An empty checkpoint, and one of a problem of another type, are refused.
    CHECK_THROWS_AS(problem.restore(solve::Problem::Checkpoint{}), fall_n::Error);
    Bar bar;
    const solve::Problem other{bar.model};
    const solve::Problem::Checkpoint foreign = other.checkpoint();
    CHECK_THROWS_AS(problem.restore(foreign), fall_n::Error);
}
