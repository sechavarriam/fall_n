// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the contract of the state of a model under a nonlinear analysis, with a law that has a
// history. A step that the analysis rejects leaves no trace in the model: its displacement and
// its history are the accepted ones. The same increment taken twice from a checkpoint gives the
// same state. A restore brings back the displacement and the history across several accepted
// steps. A rejected step under displacement control leaves the imposed values of the last
// accepted one.
//
// The body is a block of J2 plasticity under a traction that takes it past yield. The checks
// compare vectors entry by entry, bit for bit, wherever the contract says "the same state".

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Steppable.hh>
#include <fall_n/solve/Steps.hh>

namespace {

namespace petsc = fall_n::petsc;
namespace solve = fall_n::solve;

using Space = fall_n::mat::Solid3D;
using Solid = fall_n::elem::Continuum<Space, fall_n::kin::SmallStrain>;
using SolidModel = fall_n::Model<Solid>;
using Analysis = fall_n::NonlinearAnalysis<SolidModel>;

constexpr double yield = 0.25;
constexpr double traction = 0.50; // twice the yield stress at p = 1

/// A term without force that throws a DomainError from its force while it is armed, which
/// makes the analysis reject the step.
struct Tripwire {
    const bool* armed{nullptr};

    void add_K(Mat /*K*/) const {}
    void add_internal_force(petsc::DofField /*u*/, petsc::DofField /*f*/) const
    {
        if (*armed)
            throw fall_n::DomainError{"tripwire: the test rejects this evaluation"};
    }
    void add_K_T(petsc::DofField /*u*/, Mat /*K*/) const {}
    void commit(petsc::DofField /*u*/) const {}
    void revert() const {}
};
static_assert(fall_n::elem::ResidualTerm<Tripwire>);

/// A term without a force that records the largest load factor that its model committed.
template <typename ModelType>
struct Reached {
    double* furthest; ///< the record, of the test
    ModelType* model; ///< the model of the term
    void add_K(Mat /*K*/) const {}
    void add_internal_force(petsc::DofField /*u*/, petsc::DofField /*f*/) const {}
    void add_K_T(petsc::DofField /*u*/, Mat /*K*/) const {}
    void commit(petsc::DofField /*u*/) const
    {
        *furthest = std::max(*furthest, model->trial_load_factor());
    }
    void revert() const {}
};
template <typename ModelType>
Reached(double*, ModelType*) -> Reached<ModelType>;

/// A unit block of 2 × 2 × 2 cells of J2 plasticity, clamped at z = 0 and pulled along z on its
/// top face.
struct Block {
    std::pair<fall_n::Domain<3>, fall_n::mesh::BoxGrid> mesh; ///< domain and grid of the block
    SolidModel model;
    bool armed{false}; ///< while true, an evaluation of the model throws

    /// \param grip  the displacement of the top face along z is prescribed, at zero, in place
    ///              of the traction
    explicit Block(bool grip = false)
        : mesh{fall_n::mesh::make_box(fall_n::mesh::BoxSpec{.width = 1.0,
                                                            .height = 1.0,
                                                            .length = 1.0,
                                                            .num_cells_x = 2,
                                                            .num_cells_y = 2,
                                                            .num_cells_z = 2})},
          model{mesh.first, fall_n::mat::J2Plasticity<Space>{
                                {.E = 200.0, .nu = 0.3, .sigma_y = yield, .H = 10.0}}}
    {
        model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
        if (grip) {
            model.prescribe(fall_n::bc::OnPlane{.axis = 2, .at = 1.0}, 2, 0.0);
        }
        model.setup();
        if (!grip) {
            mesh.first.add_plane_faces("top", 2, 1.0);
            model.apply_surface_traction("top", 0.0, 0.0, traction);
        }
        model.add_term(Tripwire{&armed});
    }

    /// Internal force of the model at the unknowns u, with the history it holds. The trial
    /// state that the evaluation leaves is discarded.
    [[nodiscard]] petsc::OwnedUnknowns internal_force(petsc::Unknowns u)
    {
        petsc::OwnedUnknowns f = model.make_vector();
        model.add_internal_force(u, f);
        model.revert();
        return f;
    }
};

/// A copy of a field of the model.
petsc::OwnedDofField copy_of(petsc::DofField field)
{
    petsc::OwnedDofField out = petsc::duplicate(field);
    REQUIRE(VecCopy(field, out) == PETSC_SUCCESS);
    return out;
}

/// True when the two vectors hold the same values, entry by entry.
bool same(Vec a, Vec b)
{
    PetscBool equal = PETSC_FALSE;
    REQUIRE(VecEqual(a, b, &equal) == PETSC_SUCCESS);
    return equal == PETSC_TRUE;
}

double largest(Vec v)
{
    PetscReal norm = 0.0;
    REQUIRE(VecNorm(v, NORM_INFINITY, &norm) == PETSC_SUCCESS);
    return static_cast<double>(norm);
}

/// Largest difference between two vectors of unknowns.
double apart(petsc::Unknowns a, petsc::Unknowns b)
{
    const petsc::OwnedUnknowns gap = petsc::duplicate(a);
    REQUIRE(VecWAXPY(gap, -1.0, a, b) == PETSC_SUCCESS);
    return largest(gap);
}

} // namespace

TEST_CASE("a step that the analysis rejects leaves no trace in the model")
{
    Block block;
    auto& model = block.model;
    Analysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = 4});

    REQUIRE(analysis.step());
    REQUIRE(analysis.step());
    REQUIRE(analysis.step()); // p = 0.75, past yield

    const double p_kept = analysis.time();
    const PetscInt steps_kept = analysis.num_steps();
    const petsc::OwnedUnknowns u_kept = analysis.copy_solution();
    const petsc::OwnedDofField field_kept = copy_of(model.displacement());
    const petsc::OwnedUnknowns force_kept = block.internal_force(analysis.solution());

    block.armed = true;
    CHECK_FALSE(analysis.step());
    block.armed = false;

    // The parameter, the unknowns and the accepted displacement are those of the last
    // accepted step.
    CHECK(analysis.time() == p_kept);
    CHECK(analysis.num_steps() == steps_kept);
    // The load factor of the model is the accepted one, that of load control at p.
    CHECK(model.load_factor() == p_kept);
    CHECK(model.trial_load_factor() == p_kept);
    CHECK(same(analysis.solution(), u_kept));
    CHECK(same(model.displacement(), field_kept));

    // The history is the accepted one: the internal force at the accepted unknowns is the same.
    const petsc::OwnedUnknowns force_again = block.internal_force(analysis.solution());
    CHECK(same(force_again, force_kept));

    // The analysis goes on from there to the state that a run without the rejected step reaches.
    analysis.set_time_step(0.25);
    REQUIRE(analysis.step());
    CHECK(analysis.time() == doctest::Approx(1.0));

    Block clean;
    Analysis reference{clean.model};
    reference.set_log(solve::Trace::off);
    reference.begin_incremental({.count = 4});
    for (int i = 0; i < 4; ++i)
        REQUIRE(reference.step());
    const double scale = largest(reference.solution());
    CHECK(scale > 0.0);
    CHECK(apart(analysis.solution(), reference.solution()) <= 1.0e-9 * scale);
}

TEST_CASE("a requested step that fails after accepted sub-increments is undone as a whole")
{
    // The evaluation throws for p > 0.6: of the second step, from 0.5 to 1, the bisection
    // accepts a first part and then fails.
    Block block;
    auto& model = block.model;
    Analysis analysis{model};
    analysis.set_log(solve::Trace::off);
    double furthest = 0.0;
    model.add_term(Reached{&furthest, &model});
    const auto law = solve::make_control([&block](double p, auto* m) {
        m->set_load_factor(p);
        block.armed = p > 0.6;
    });
    CHECK_FALSE(analysis.solve_incremental({.count = 2, .max_bisections = 4}, law));
    block.armed = false;
    CHECK(furthest > 0.5); // a sub-increment past the first step was accepted

    // The position, the load factor and the state are together those of the first step.
    CHECK(analysis.time() == 0.5);
    CHECK(analysis.num_steps() == 1);
    CHECK(model.load_factor() == 0.5);

    Block clean;
    Analysis reference{clean.model};
    reference.set_log(solve::Trace::off);
    reference.begin_incremental({.count = 2});
    REQUIRE(reference.step());
    CHECK(same(model.displacement(), clean.model.displacement()));
    CHECK(same(block.internal_force(analysis.solution()),
               clean.internal_force(reference.solution())));
}

TEST_CASE("a rejected step of displacement control leaves the accepted imposed values")
{
    constexpr double pull = 0.01; // of the top face at p = 1, past yield
    Block block{true};
    auto& model = block.model;
    std::vector<solve::DisplacementControl::Target> targets;
    for (const auto& node : block.mesh.first.vertices()) {
        if (fall_n::bc::OnPlane{.axis = 2, .at = 1.0}(node)) {
            targets.push_back({.node = node.id(), .dof = 2, .value = pull});
        }
    }
    REQUIRE(targets.size() == 9);
    const std::size_t held = targets.front().node;

    Analysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = 4}, solve::DisplacementControl{targets});
    REQUIRE(analysis.step());
    REQUIRE(analysis.step());
    const petsc::OwnedDofField imposed = copy_of(model.prescribed());
    CHECK(largest(imposed) == doctest::Approx(0.5 * pull));

    block.armed = true;
    CHECK_FALSE(analysis.step());
    block.armed = false;
    CHECK(same(model.prescribed(), imposed));

    // A value that the program sets is data, and a revert does not take it back.
    model.set_prescribed(held, 2, 0.25 * pull);
    const petsc::OwnedDofField edited = copy_of(model.prescribed());
    CHECK_FALSE(same(edited, imposed));
    model.revert();
    CHECK(same(model.prescribed(), edited));

    // The control writes its values again, and the run goes on to its end.
    analysis.set_time_step(0.25);
    REQUIRE(analysis.step());
    REQUIRE(analysis.step());
    CHECK(largest(model.prescribed()) == doctest::Approx(pull));
}

TEST_CASE("the same increment taken twice from a checkpoint gives the same state")
{
    Block block;
    auto& model = block.model;
    Analysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = 4});

    REQUIRE(analysis.step());
    REQUIRE(analysis.step()); // p = 0.5, at yield
    const auto kept = analysis.checkpoint();

    REQUIRE(analysis.step()); // p = 0.75, plastic
    const petsc::OwnedUnknowns u_first = analysis.copy_solution();
    const petsc::OwnedDofField field_first = copy_of(model.displacement());
    const petsc::OwnedUnknowns force_first = block.internal_force(analysis.solution());

    analysis.restore(kept);
    CHECK(analysis.time() == doctest::Approx(0.5));
    REQUIRE(analysis.step());

    CHECK(same(analysis.solution(), u_first));
    CHECK(same(model.displacement(), field_first));
    const petsc::OwnedUnknowns force_second = block.internal_force(analysis.solution());
    CHECK(same(force_second, force_first));
}

TEST_CASE("a restore brings back the displacement and the history across several steps")
{
    Block block;
    auto& model = block.model;
    Analysis analysis{model};
    analysis.set_log(solve::Trace::off);
    analysis.begin_incremental({.count = 4});

    REQUIRE(analysis.step()); // p = 0.25, elastic
    const auto kept = analysis.checkpoint();
    const petsc::OwnedUnknowns u_kept = analysis.copy_solution();
    const petsc::OwnedDofField field_kept = copy_of(model.displacement());
    const petsc::OwnedUnknowns force_kept = block.internal_force(u_kept);

    REQUIRE(analysis.step());
    REQUIRE(analysis.step());
    REQUIRE(analysis.step()); // p = 1, plastic

    // With the plastic history the internal force at the kept unknowns is another one, so the
    // comparison below does tell the two histories apart.
    const petsc::OwnedUnknowns force_plastic = block.internal_force(u_kept);
    CHECK_FALSE(same(force_plastic, force_kept));

    analysis.restore(kept);
    CHECK(analysis.time() == doctest::Approx(0.25));
    CHECK(model.load_factor() == doctest::Approx(0.25));
    CHECK(same(analysis.solution(), u_kept));
    CHECK(same(model.displacement(), field_kept));
    // No trial state survives the restore.
    CHECK(model.trial_displacement().get() == model.displacement().get());
    const petsc::OwnedUnknowns force_again = block.internal_force(u_kept);
    CHECK(same(force_again, force_kept));
}
