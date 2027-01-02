// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that a program extends both sides of a model without touching the library, with the code
// that the guides docs/guides/add-term.md and docs/guides/add-analysis.md show. The term is a stop
// that a bar meets when it closes a gap, and that crushes above a force. The analysis finds the
// equilibrium with the initial stiffness in every iteration. A bar that is pulled against the stop,
// released and pulled again has a closed form for each state. The analysis also solves the problem
// behind its type-erased handle, and rejects a type that is not a problem.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Problem.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/capabilities.hh>

namespace {

namespace elem = fall_n::elem;
namespace mat = fall_n::mat;
namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

/// Dimensions of a stop.
struct StopSpec {
    double gap;   ///< displacement that closes it [L]
    double k;     ///< stiffness in contact [F/L]
    double crush; ///< largest force, above which it crushes [F]
};

/// A stop in the way of a node along the global x axis. It has no force while the gap is open.
class Stop {
    std::size_t node_;
    StopSpec spec_;
    PetscInt dof_{-1};    ///< entry of the displacement in the local vector
    double crushed_{0.0}; ///< accepted loss of length [L]

    /// Force of the elastic stop at the local vector u; negative while the gap is open.
    [[nodiscard]] double elastic_force(petsc::DofField u) const
    {
        PetscScalar value = 0.0;
        FALL_N_PETSC_CHECK(VecGetValues(u, 1, &dof_, &value));
        return spec_.k * (value - spec_.gap - crushed_);
    }

public:
    Stop(std::size_t node, const StopSpec& spec) : node_{node}, spec_{spec} {}

    // The unknowns of the term, once the model has numbered them.
    void index_dofs(const fall_n::DofMap& map) { dof_ = map.dofs<elem::Displacement<3>>(node_)[0]; }
    [[nodiscard]] std::size_t num_couplings() const { return 1; }
    [[nodiscard]] std::vector<PetscInt> dofs(std::size_t /*i*/) const { return {dof_}; }

    // The gap is open at u = 0, so the stop adds nothing to the linear stiffness.
    void add_K(Mat /*K*/) const {}

    void add_internal_force(petsc::DofField u, petsc::DofField f) const
    {
        const double force = std::clamp(elastic_force(u), 0.0, spec_.crush);
        FALL_N_PETSC_CHECK(VecSetValue(f, dof_, force, ADD_VALUES));
    }

    void add_K_T(petsc::DofField u, Mat K) const
    {
        const double force = elastic_force(u);
        const PetscScalar k = force > 0.0 && force < spec_.crush ? spec_.k : 0.0;
        FALL_N_PETSC_CHECK(MatSetValuesLocal(K, 1, &dof_, 1, &dof_, &k, ADD_VALUES));
    }

    // Accepts u: what the force exceeds the crushing force by becomes a loss of length.
    void commit(petsc::DofField u)
    {
        crushed_ += std::max(elastic_force(u) - spec_.crush, 0.0) / spec_.k;
    }

    // Nothing to discard: the force is a function of u and of the accepted loss alone.
    void revert() const {}

    // The history of the term, for the file of a run that is resumed.
    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(crushed_);
    }
};
static_assert(elem::ResidualTerm<Stop> && elem::StateListing<Stop>);
static_assert(elem::DofIndexing<Stop> && elem::DofCoupling<Stop>);

/// What InitialStiffness asks of its problem.
///
/// \tparam P  problem type
template <typename P>
concept InitialSolvable = solve::ResidualAssembling<P> && solve::StiffnessAssembling<P> &&
                          solve::HistoryCommitting<P> && solve::LoadScalable<P>;

/// Static analysis with the initial stiffness in every iteration. It factorizes one matrix in the
/// whole run, and asks for no tangent.
///
/// \tparam Problem  problem type
template <InitialSolvable Problem>
class InitialStiffness {
    Problem* problem_; ///< not owned, never null
    petsc::OwnedUnknowns u_, r_, du_;
    petsc::OwnedMat K_;
    petsc::OwnedKSP solver_;
    double force_{0.0}; ///< norm of the reference force, the scale of the residual [F]
    double tolerance_{1.0e-10};
    int max_iter_{200};

public:
    explicit InitialStiffness(Problem& problem)
        : problem_{std::addressof(problem)},
          u_{problem.make_vector()},
          r_{problem.make_vector()},
          du_{problem.make_vector()},
          K_{problem.make_matrix()}
    {
        problem.assemble_K(K_.get());
        problem.reference_force(r_);
        FALL_N_PETSC_CHECK(VecNorm(r_, NORM_2, &force_));

        PC factorization = nullptr;
        FALL_N_PETSC_CHECK(
            KSPCreate(PetscObjectComm(reinterpret_cast<PetscObject>(K_.get())), solver_.ptr()));
        FALL_N_PETSC_CHECK(KSPSetOperators(solver_.get(), K_.get(), K_.get()));
        FALL_N_PETSC_CHECK(KSPSetType(solver_.get(), KSPPREONLY));
        FALL_N_PETSC_CHECK(KSPGetPC(solver_.get(), &factorization));
        FALL_N_PETSC_CHECK(PCSetType(factorization, PCLU));
    }

    /// Goes from the accepted state to the equilibrium at the load factor lambda.
    ///
    /// \return false when it is not reached; the problem stays at its accepted state
    [[nodiscard]] bool step(double lambda)
    {
        problem_->set_load_factor(lambda);
        problem_->unknowns(u_);
        for (int i = 0; i < max_iter_; ++i) {
            problem_->assemble_residual(u_, r_);
            PetscReal norm = 0.0;
            FALL_N_PETSC_CHECK(VecNorm(r_, NORM_2, &norm));
            if (norm <= tolerance_ * force_) {
                problem_->commit(u_);
                return true;
            }
            FALL_N_PETSC_CHECK(KSPSolve(solver_.get(), r_, du_));
            FALL_N_PETSC_CHECK(VecAXPY(u_, -1.0, du_));
        }
        problem_->revert();
        return false;
    }

    void set_max_iter(int n) { max_iter_ = n; }
};

// The class exists for a problem and not for any other type.
template <typename P>
concept Solvable = requires { typename InitialStiffness<P>; };

using Bar = elem::Truss<3>;
using BarModel = fall_n::Model<Bar>;
static_assert(Solvable<BarModel>);
static_assert(Solvable<solve::Problem>);
static_assert(!Solvable<Bar>);

constexpr double axial = 1000.0; // stiffness of the bar, E A / L [F/L]
constexpr double pull = 10.0;    // force at its free end [F]
constexpr StopSpec stop{.gap = 4.0e-3, .k = 500.0, .crush = 1.5};

/// A bar clamped at one end and pulled at the other, against a stop.
struct Fixture {
    fall_n::Domain<3> domain;
    std::unique_ptr<BarModel> model;

    Fixture()
    {
        domain.add_node(0, 0.0, 0.0, 0.0);
        domain.add_node(1, 2.0, 0.0, 0.0);
        std::array<PetscInt, 2> nodes{0, 1};
        domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<1>{}, 0,
                                                      nodes.data());
        domain.build();
        std::vector<Bar> bars;
        bars.emplace_back(&domain.cell(0),
                          fall_n::Material<mat::Uniaxial>{mat::LinearElastic1D{2.0 * axial}}, 1.0);
        model = std::make_unique<BarModel>(domain, std::move(bars));
        model->fix(0);
        model->prescribe(1, 1);
        model->prescribe(1, 2);
        model->setup();
        model->add_load(1, pull, 0.0, 0.0);
        model->add_term(Stop{1, stop});
    }

    /// Accepted displacement of the free end [L].
    [[nodiscard]] double tip() const
    {
        const PetscInt dof = model->node(1).dof(0);
        PetscScalar value = 0.0;
        REQUIRE(VecGetValues(model->displacement(), 1, &dof, &value) == PETSC_SUCCESS);
        return value;
    }
};

/// Displacement of the free end against an elastic stop that is open up to the displacement gap.
double in_contact(double force, double gap)
{
    return (force + stop.k * gap) / (axial + stop.k);
}

/// Pulls the bar with an analysis over a problem, releases it and pulls it again. Each state
/// has a closed form.
template <typename Analysis>
void check_cycle(Analysis& analysis, const Fixture& f)
{
    const auto approx = [](double u) { return doctest::Approx(u).epsilon(1.0e-8); };

    // The gap is open.
    REQUIRE(analysis.step(0.3));
    CHECK(f.tip() == approx(0.3 * pull / axial));

    // The stop is in contact and elastic.
    REQUIRE(analysis.step(0.6));
    CHECK(f.tip() == approx(in_contact(0.6 * pull, stop.gap)));

    // The stop crushes at its constant force.
    REQUIRE(analysis.step(1.0));
    const double end = (pull - stop.crush) / axial;
    CHECK(f.tip() == approx(end));

    // Released, the bar goes back to its length, and the stop does not.
    REQUIRE(analysis.step(0.0));
    CHECK(std::abs(f.tip()) < 1.0e-10);
    REQUIRE(analysis.step(0.5));
    CHECK(f.tip() == approx(0.5 * pull / axial));
    REQUIRE(analysis.step(0.8));
    CHECK(f.tip() == approx(in_contact(0.8 * pull, end - stop.crush / stop.k)));
}

} // namespace

TEST_CASE("an analysis of a program takes a term of a program along a cycle of load")
{
    const Fixture f;
    InitialStiffness analysis{*f.model};
    check_cycle(analysis, f);
}

TEST_CASE("the same analysis solves a problem behind its handle")
{
    const Fixture f;
    solve::Problem problem{*f.model};
    REQUIRE(problem.offers(solve::Capability::stiffness));
    REQUIRE(problem.offers(solve::Capability::load));
    InitialStiffness analysis{problem};
    check_cycle(analysis, f);
}

TEST_CASE("a step that fails leaves the model at its accepted state")
{
    const Fixture f;
    InitialStiffness analysis{*f.model};
    REQUIRE(analysis.step(0.3));
    const double before = f.tip();

    analysis.set_max_iter(2);
    CHECK_FALSE(analysis.step(0.6));
    CHECK(f.tip() == before);
    CHECK(f.model->load_factor() == 0.3);

    analysis.set_max_iter(200);
    CHECK(analysis.step(0.6));
}

TEST_CASE("the analyses of the library take the term, with its tangent")
{
    const Fixture f;
    fall_n::NonlinearAnalysis analysis{*f.model};
    analysis.set_log(solve::Trace::off);
    REQUIRE(analysis.solve_incremental({.count = 10}));
    CHECK(f.tip() == doctest::Approx((pull - stop.crush) / axial).epsilon(1.0e-8));
}
