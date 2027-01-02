// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the contract of a constitutive law and the points that evaluate it: what each concept
// accepts and rejects, the trial and commit discipline of PointBlock under both storages, the
// context that a law reads from its host, laws built from a lambda and laws that wrap another.
// Doubles are compared with ==, because every route has to give the same bits.

#include <cmath>
#include <cstddef>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#include "check.hh"
#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/State.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/mat/spaces.hh>

namespace {

using namespace fall_n;
using mat::LawStatus;
using Strain1 = mat::Strain<1>;
using Stress1 = mat::Stress<1>;
using Tangent1 = mat::SpaceTangent<mat::Uniaxial>;

/// Internal variables of Bilinear: plastic strain and its accumulated value.
struct PlasticVariables {
    double eps_p{0.0};
    double alpha{0.0};
    bool operator==(const PlasticVariables&) const = default;
};

/// Which branch a trial of Bilinear took.
struct PlasticBranch {
    bool plastic{false};
};

/// Uniaxial plasticity with linear isotropic hardening. It counts its evaluations outside itself.
struct Bilinear {
    using space_type = mat::Uniaxial;
    using variables_type = PlasticVariables;
    using trial_data_type = PlasticBranch;

    double E{200.0};
    double fy{1.0};
    double H{10.0};
    std::shared_ptr<int> num_responses{std::make_shared<int>(0)};

    LawStatus respond(const mat::LawInput<Bilinear>& in, mat::LawOutput<Bilinear>& out) const
    {
        ++*num_responses;
        const double sigma_trial = E * (in.strain[0] - in.variables.eps_p);
        const double f = std::abs(sigma_trial) - (fy + H * in.variables.alpha);
        out.variables = in.variables;
        out.trial_data.plastic = f > 0.0;
        const double dgamma = f > 0.0 ? f / (E + H) : 0.0;
        out.variables.eps_p += std::copysign(dgamma, sigma_trial);
        out.variables.alpha += dgamma;
        out.stress.set_components(sigma_trial - std::copysign(E * dgamma, sigma_trial));
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = f > 0.0 ? E * H / (E + H) : E;
        }
        return LawStatus::solved;
    }

    void linearize(const mat::LawInput<Bilinear>&,
                   const mat::LawTrial<Bilinear>& trial,
                   Tangent1& tangent) const
    {
        tangent(0, 0) = trial.trial_data.plastic ? E * H / (E + H) : E;
    }
};

/// Length that a softening law reads from its host.
struct BandLength {
    double value{0.0};
    bool operator==(const BandLength&) const = default;
};

/// Linear softening whose slope follows the energy G_f and the length of the host.
struct Softening {
    using space_type = mat::Uniaxial;
    using host_context_type = BandLength;

    double E{100.0};
    double ft{1.0};
    double Gf{0.05};

    LawStatus respond(const mat::LawInput<Softening>& in, mat::LawOutput<Softening>& out) const
    {
        const double eps = in.strain[0];
        const double eps_t = ft / E;
        const double eps_u = 2.0 * Gf / (ft * in.host_context.value);
        const bool elastic = eps <= eps_t;
        const double slope = -ft / (eps_u - eps_t);
        out.stress.set_components(elastic ? E * eps : std::max(0.0, ft + slope * (eps - eps_t)));
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = elastic ? E : slope;
        }
        return eps_u > eps_t ? LawStatus::solved : LawStatus::no_solution;
    }

    [[nodiscard]] BandLength neutral_host_context() const { return {1.0}; }
};

/// Replaces the tangent of a law by a forward difference. Its other parts are those of the law.
template <mat::ConstitutiveLaw InnerLaw>
struct Differenced {
    using space_type = typename InnerLaw::space_type;
    using variables_type = mat::VariablesOf<InnerLaw>;
    using trial_data_type = mat::TrialDataOf<InnerLaw>;

    InnerLaw law;
    double h{1.0e-8};

    LawStatus respond(const mat::LawInput<Differenced>& in, mat::LawOutput<Differenced>& out) const
    {
        const mat::LawInput<InnerLaw> inner_in{in};
        mat::LawOutput<InnerLaw> inner_out{out};
        inner_out.tangent = nullptr;
        const LawStatus status = law.respond(inner_in, inner_out);
        if (out.tangent != nullptr) {
            Strain1 k;
            k.set_components(in.strain[0] + h);
            const mat::LawCause<mat::Uniaxial> moved{k};
            variables_type variables{};
            trial_data_type trial_data{};
            Stress1 stress;
            mat::LawOutput<InnerLaw> moved_out{stress, variables, trial_data, nullptr};
            (void)law.respond({moved, in.variables, mat::Absent{}}, moved_out);
            (*out.tangent)(0, 0) = (stress[0] - out.stress[0]) / h;
        }
        return status;
    }
};

/// Passes every call on to the law that it wraps, linearize included: the form of a decorator
/// of a law that gives its tangent from a solved trial.
template <mat::LinearizableLaw InnerLaw>
struct Passed {
    using space_type = typename InnerLaw::space_type;
    using variables_type = mat::VariablesOf<InnerLaw>;
    using trial_data_type = mat::TrialDataOf<InnerLaw>;

    InnerLaw law;

    LawStatus respond(const mat::LawInput<Passed>& in, mat::LawOutput<Passed>& out) const
    {
        const mat::LawInput<InnerLaw> inner_in{in};
        mat::LawOutput<InnerLaw> inner_out{out};
        return law.respond(inner_in, inner_out);
    }

    void linearize(const mat::LawInput<Passed>& in,
                   const mat::LawTrial<Passed>& trial,
                   mat::SpaceTangent<space_type>& tangent) const
    {
        law.linearize(mat::LawInput<InnerLaw>{in}, mat::LawTrial<InnerLaw>{trial}, tangent);
    }
};

/// Reads the carrier when it has one and the strain otherwise.
struct CarrierLaw {
    using space_type = mat::Solid3D;
    using measures_type = kin::Measures<3>;
    using variables_type = PlasticVariables;

    LawStatus respond(const mat::LawInput<CarrierLaw>& in, mat::LawOutput<CarrierLaw>& out) const
    {
        const double scale = in.measures != nullptr ? in.measures->detF : 1.0;
        out.stress.set_components(scale * in.strain.vector());
        out.variables = {.eps_p = scale, .alpha = in.variables.alpha + 1.0};
        if (out.tangent != nullptr) {
            out.tangent->setIdentity();
            *out.tangent *= scale;
        }
        return LawStatus::solved;
    }
};

struct NoRespond {
    using space_type = mat::Uniaxial;
};
struct MutatingLaw {
    using space_type = mat::Uniaxial;
    LawStatus respond(const mat::LawInput<MutatingLaw>&, mat::LawOutput<MutatingLaw>&);
};
struct NoNeutralContext {
    using space_type = mat::Uniaxial;
    using host_context_type = BandLength;
    LawStatus respond(const mat::LawInput<NoNeutralContext>&,
                      mat::LawOutput<NoNeutralContext>&) const;
};

/// Linear spring, a law without internal variables or host context.
struct Spring {
    using space_type = mat::Uniaxial;

    LawStatus respond(const mat::LawInput<Spring>& in, mat::LawOutput<Spring>& out) const
    {
        out.stress.set_components(200.0 * in.strain[0]);
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = 200.0;
        }
        return LawStatus::solved;
    }
};

// The points of a host do not show a strain: the host gives it.
template <class Points>
concept StrainByIndex = requires(const Points& points) { points.strain(0); };
template <class Point>
concept OwnStrain = requires(const Point& point) { point.strain(); };
static_assert(!StrainByIndex<mat::PointBlock<Bilinear>>);
static_assert(!StrainByIndex<mat::Block<mat::Uniaxial>>);
static_assert(OwnStrain<mat::MaterialPoint<mat::Uniaxial>>);

static_assert(mat::ConstitutiveSpace<mat::Uniaxial> && mat::ConstitutiveSpace<mat::Solid3D>);
static_assert(mat::ConstitutiveSpace<mat::Timoshenko3D> && mat::ConstitutiveSpace<mat::Shell3D>);
static_assert(!mat::ConstitutiveSpace<double>);
static_assert(mat::ConstitutiveLaw<Bilinear> && mat::LinearizableLaw<Bilinear>);
static_assert(mat::ConstitutiveLaw<Softening> && !mat::LinearizableLaw<Softening>);
static_assert(mat::ConstitutiveLaw<Differenced<Bilinear>> && mat::ConstitutiveLaw<CarrierLaw>);
static_assert(mat::LinearizableLaw<Passed<Bilinear>>);
static_assert(!mat::ConstitutiveLaw<NoRespond>);
static_assert(!mat::ConstitutiveLaw<MutatingLaw>);
static_assert(!mat::ConstitutiveLaw<NoNeutralContext>);
static_assert(std::same_as<mat::MemoryOf<Bilinear>, mat::Markov>);
static_assert(std::same_as<mat::MemoryOf<Softening>, mat::Memoryless>);
static_assert(std::same_as<mat::DefaultStorage<Softening>, mat::NoSlots<Softening>>);
static_assert(mat::StateStorage<mat::TwoSlots<Bilinear>, Bilinear>);
static_assert(mat::StateStorage<mat::OneSlot<Bilinear>, Bilinear>);
static_assert(mat::StateStorage<mat::NoSlots<Softening>, Softening>);
static_assert(!mat::StateStorage<PlasticVariables, Bilinear>);
// A law that reads a context has points without a source of it: they get its neutral context.
static_assert(std::constructible_from<mat::PointBlock<Softening>, Softening, std::size_t>);

static_assert(mat::MaterialPoints<mat::PointBlock<Bilinear>, mat::Uniaxial>);
static_assert(mat::MaterialPoints<mat::PointBlock<CarrierLaw>, mat::Solid3D>);
static_assert(!mat::MaterialPoints<mat::PointBlock<Bilinear>, mat::Solid3D>);
static_assert(std::constructible_from<Material<mat::Uniaxial>, Bilinear>);
// A law that reads a context makes a material with a source of that context or with none, and a
// law that reads none takes no source.
static_assert(std::constructible_from<Material<mat::Uniaxial>, Softening>);
static_assert(std::constructible_from<mat::LawMaterial<Softening>, Softening>);
static_assert(mat::detail::LawSource<mat::Absent, Softening>);
static_assert(mat::detail::LawSource<BandLength (*)(const mat::HostPoint&), Softening>);
static_assert(!mat::detail::LawSource<double (*)(const mat::HostPoint&), Softening>);
static_assert(!mat::detail::LawSource<int, Softening>);
static_assert(mat::detail::LawSource<mat::Absent, Bilinear>);
static_assert(!mat::detail::LawSource<BandLength (*)(const mat::HostPoint&), Bilinear>);

/// Strain reversals that a point has gone through and the damage they left.
struct Reversals {
    double strain{0.0};
    double turn{0.0};
    double damage{0.0};
    bool operator==(const Reversals&) const = default;
};

/// Adds the damage of a half cycle at each reversal, a power law of its amplitude.
struct Fatigue {
    using space_type = mat::Uniaxial;
    using variables_type = Reversals;

    double limit{0.05};

    void advance(const mat::CriterionInput<Fatigue>& in, mat::CriterionOutput<Fatigue>& out) const
    {
        out.variables = in.variables;
        const double eps = in.strain[0];
        if ((eps - in.variables.strain) * (in.variables.strain - in.variables.turn) < 0.0) {
            const double amplitude = 0.5 * std::abs(in.variables.strain - in.variables.turn);
            out.variables.damage += std::pow(amplitude / limit, 2.0);
            out.variables.turn = in.variables.strain;
        }
        out.variables.strain = eps;
        out.demand = out.variables.damage;
    }
};

/// Stress and hardening of the accepted increment, without memory.
struct Strength {
    using space_type = mat::Uniaxial;

    void advance(const mat::CriterionInput<Strength>& in, mat::CriterionOutput<Strength>& out) const
    {
        const auto* alpha = in.law_variables.find<PlasticVariables>();
        out.demand = std::abs(in.stress[0]) / 2.0 + (alpha != nullptr ? alpha->alpha : 0.0);
    }
};

static_assert(mat::PointCriterion<Fatigue> && mat::PointCriterion<Strength>);
static_assert(!mat::PointCriterion<Bilinear> && !mat::PointCriterion<PlasticVariables>);
static_assert(mat::MaterialPoints<mat::Block<mat::Uniaxial>, mat::Uniaxial>);

static_assert(mat::TypedMaterial<mat::LawMaterial<Bilinear>>);
static_assert(mat::TypedMaterial<Material<mat::Uniaxial>>);
static_assert(!mat::TypedMaterial<Bilinear> && !mat::TypedMaterial<mat::PointBlock<Bilinear>>);
static_assert(std::same_as<mat::PointsOf<mat::LawMaterial<Bilinear>>, mat::PointBlock<Bilinear>>);
static_assert(std::same_as<mat::PointsOf<mat::LawMaterial<Bilinear, mat::Absent, mat::OneSlot>>,
                           mat::PointBlock<Bilinear, mat::OneSlot>>);
static_assert(std::same_as<mat::PointsOf<Material<mat::Uniaxial>>, mat::Block<mat::Uniaxial>>);
static_assert(
    std::same_as<mat::PointsOf<mat::CriterionMaterial<mat::LawMaterial<Bilinear>, Fatigue>>,
                 mat::CriterionPoints<mat::PointBlock<Bilinear>, Fatigue>>);

/// A host that knows its size, and one that does not.
struct Brick {
    double height{0.0};
};
struct Joint {};

Strain1 strain(double eps)
{
    Strain1 k;
    k.set_components(eps);
    return k;
}

/// Strain path that yields in both directions, with a repeated value and a return to zero.
const std::vector<double> path{0.0, 0.004, 0.012, 0.012, 0.002, -0.015, -0.015, 0.0, 0.03, 0.01};

} // namespace

TEST_CASE("a commit gives the same state whatever was evaluated before it")
{
    Bilinear law;
    mat::PointBlock direct{law, 1};
    mat::PointBlock wandering{law, 1};
    mat::PointBlock<Bilinear, mat::OneSlot> single{law, 1};
    for (const double eps : path) {
        Stress1 stress;
        // The trial is the accepted strain: the commit takes it.
        (void)direct.respond(0, strain(eps), stress);
        const int before = *law.num_responses;
        CHECK(direct.commit(0, strain(eps)) == LawStatus::solved);
        CHECK(*law.num_responses == before);
        // The last trial is another strain: the commit evaluates.
        (void)wandering.respond(0, strain(eps), stress);
        (void)wandering.respond(0, strain(-3.0 * eps + 0.001), stress);
        (void)wandering.commit(0, strain(eps));
        // Nothing was evaluated.
        (void)single.commit(0, strain(eps));
        CHECK(direct.variables(0) == wandering.variables(0));
        CHECK(direct.variables(0) == single.variables(0));
    }
    CHECK(direct.variables(0).alpha > 0.0);
}

TEST_CASE("a discarded trial and a const evaluation leave no trace")
{
    Bilinear law;
    mat::PointBlock points{law, 2};
    (void)points.commit(0, strain(0.012));
    const auto committed = points.variables(0);
    Stress1 a1;
    Stress1 b;
    Stress1 a2;
    (void)points.respond(0, strain(0.02), a1);
    (void)points.respond(0, strain(-0.05), b);
    (void)points.respond(0, strain(0.02), a2);
    CHECK(a1[0] == a2[0]);
    CHECK(points.variables(0) == committed);

    // A const evaluation between the trial and its commit does not spoil the trial.
    (void)points.stress(0, strain(0.7));
    (void)points.initial_tangent();
    const int before = *law.num_responses;
    (void)points.commit(0, strain(0.02));
    CHECK(*law.num_responses == before);

    // After revert the same strain is evaluated again and gives the same state.
    auto copy = points;
    Stress1 s;
    (void)points.respond(0, strain(0.04), s);
    points.revert();
    const int reverted = *law.num_responses;
    (void)points.commit(0, strain(0.04));
    CHECK(*law.num_responses == reverted + 1);
    (void)copy.commit(0, strain(0.04));
    CHECK(points.variables(0) == copy.variables(0));
    // The other point of the block saw none of it.
    CHECK(points.variables(1) == PlasticVariables{});
}

TEST_CASE("a repeated commit is a step from the present state")
{
    Bilinear law;
    mat::PointBlock points{law, 1};
    mat::PointBlock<Bilinear, mat::OneSlot> single{law, 1};
    Stress1 s;
    (void)points.respond(0, strain(0.012), s);
    (void)points.commit(0, strain(0.012));
    (void)single.commit(0, strain(0.012));
    // The slot that the commit left behind holds the virgin state. Taking it for a trial of the
    // same strain would undo the commit, so the law has to run.
    const int before = *law.num_responses;
    (void)points.commit(0, strain(0.012));
    CHECK(*law.num_responses == before + 1);
    (void)single.commit(0, strain(0.012));
    CHECK(points.variables(0) == single.variables(0));
    CHECK(points.variables(0).alpha > 0.0);
}

TEST_CASE("linearize gives the tangent of respond without evaluating again")
{
    Bilinear law;
    mat::PointBlock points{law, 1};
    for (const double eps : path) {
        Stress1 s;
        Tangent1 with_response;
        Tangent1 linearized;
        (void)points.respond(0, strain(eps), s, &with_response);
        const int before = *law.num_responses;
        CHECK(points.linearize(0, strain(eps), linearized) == LawStatus::solved);
        CHECK(*law.num_responses == before);
        CHECK(linearized(0, 0) == with_response(0, 0));
        // At another strain it has to evaluate.
        (void)points.linearize(0, strain(eps + 0.001), linearized);
        CHECK(*law.num_responses == before + 1);
        (void)points.commit(0, strain(eps));
    }
    CHECK(points.initial_tangent()(0, 0) == law.E);
}

TEST_CASE("a copy is an independent point and restores any number of commits")
{
    mat::PointBlock points{Bilinear{}, 1};
    (void)points.commit(0, strain(0.012));
    const auto saved = points;
    (void)points.commit(0, strain(-0.02));
    (void)points.commit(0, strain(0.03));
    const auto first = points.variables(0);
    points = saved;
    CHECK(points.variables(0) == saved.variables(0));
    (void)points.commit(0, strain(-0.02));
    (void)points.commit(0, strain(0.03));
    CHECK(points.variables(0) == first);

    points.set_variables(0, {.eps_p = 0.5, .alpha = 0.25});
    CHECK(points.variables(0).eps_p == 0.5);
    // The state of a point is the pair of the strain that its host gives and its variables.
    const auto state = points.state(0, strain(0.03));
    CHECK(state.strain[0] == 0.03);
    CHECK(state.variables == points.variables(0));
}

TEST_CASE("the points of a host keep no strain, and a point on its own keeps it")
{
    // Nothing per point for a law without variables or context, and only the context otherwise.
    static_assert(mat::PointBlock<Spring>::bytes_per_point() == 0);
    static_assert(mat::PointBlock<Softening>::bytes_per_point() == sizeof(BandLength));
    // A point with memory takes what its storage takes and nothing else.
    static_assert(mat::PointBlock<Bilinear>::bytes_per_point() == sizeof(mat::TwoSlots<Bilinear>));
    static_assert(mat::PointBlock<Bilinear, mat::OneSlot>::bytes_per_point() ==
                  sizeof(PlasticVariables));
    static_assert(sizeof(mat::PointBlock<Spring>) <= 4 * sizeof(void*));

    mat::PointBlock springs{Spring{}, 1000};
    CHECK(springs.num_points() == 1000);
    Stress1 s;
    (void)springs.respond(999, strain(0.01), s);
    (void)springs.commit(999, strain(0.01));
    CHECK(s[0] == 2.0);
    CHECK(springs.stress(0, strain(0.02))[0] == 4.0);
    springs.revert();

    // A point on its own has no host, so it keeps the strain of its last commit or set_strain.
    auto point = Material{Spring{}}.point();
    CHECK(point.strain()[0] == 0.0);
    (void)point.respond(strain(0.3), s);
    CHECK(point.strain()[0] == 0.0);
    (void)point.commit(strain(0.02));
    CHECK(point.strain()[0] == 0.02);
    point.revert();
    CHECK(point.strain()[0] == 0.02);
    const auto copy = point;
    point.set_strain(strain(0.5));
    CHECK(point.strain()[0] == 0.5);
    CHECK(copy.strain()[0] == 0.02);
}

TEST_CASE("a host accepts the trials of its points without evaluating the law again")
{
    Bilinear law;
    mat::PointBlock points{law, 3};
    mat::PointBlock reference{law, 3};
    Stress1 s;

    // No trial yet, and then a trial in some points only: nothing is accepted.
    CHECK(!points.promote());
    (void)points.respond(0, strain(0.02), s);
    (void)points.respond(1, strain(-0.01), s);
    CHECK(!points.promote());
    CHECK(points.variables(0) == PlasticVariables{});

    // Every point evaluated: the trials become the committed variables, with no evaluation.
    (void)points.respond(2, strain(0.03), s);
    const int before = *law.num_responses;
    CHECK(points.promote());
    CHECK(*law.num_responses == before);
    (void)reference.commit(0, strain(0.02));
    (void)reference.commit(1, strain(-0.01));
    (void)reference.commit(2, strain(0.03));
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(points.variables(i) == reference.variables(i));
    }

    // Accepted trials are spent, and a revert or new variables discard the pending ones.
    CHECK(!points.promote());
    for (std::size_t i = 0; i < 3; ++i) {
        (void)points.respond(i, strain(0.04), s);
    }
    points.revert();
    CHECK(!points.promote());
    for (std::size_t i = 0; i < 3; ++i) {
        (void)points.respond(i, strain(0.04), s);
    }
    points.set_variables(1, PlasticVariables{});
    CHECK(!points.promote());

    // It also serves a law that reads the kinematic carrier, whose trial a strain does not
    // identify: the host knows that it evaluated every point at the kinematics it commits.
    mat::PointBlock carried{CarrierLaw{}, 1};
    kin::Measures<3> kinematics;
    kinematics.strain(0) = 0.01;
    kinematics.detF = 2.0;
    mat::Stress<6> t6;
    (void)carried.respond(0, kinematics, t6);
    CHECK(carried.promote());
    CHECK(carried.variables(0).eps_p == 2.0);

    // Without memory there is nothing to accept, and a storage without a trial cannot.
    mat::PointBlock springs{Spring{}, 4};
    CHECK(springs.promote());
    CHECK(!mat::PointBlock<Spring>::has_memory());
    CHECK(mat::PointBlock<Bilinear>::has_memory());
    mat::PointBlock<Bilinear, mat::OneSlot> compact{law, 1};
    (void)compact.respond(0, strain(0.02), s);
    CHECK(!compact.promote());

    // The same through the points without the type of their law.
    auto erased = Material{law}.points(2);
    CHECK(erased.has_memory());
    CHECK(!erased.promote());
    (void)erased.respond(0, strain(0.02), s);
    (void)erased.respond(1, strain(0.02), s);
    CHECK(erased.promote());
    CHECK(erased.variables_ref(1).as<PlasticVariables>() == reference.variables(0));
    CHECK(!Material{Spring{}}.points(2).has_memory());
}

TEST_CASE("one law serves points whose host gives different contexts")
{
    const std::vector<BandLength> lengths{{1.0}, {4.0}};
    mat::PointBlock points{Softening{}, 2,
                           [&](const mat::HostPoint& at) { return lengths[at.index()]; }};
    const double eps_t = 0.01;
    for (std::size_t i = 0; i < 2; ++i) {
        // Area under the curve times the length is the energy that the law was given.
        const double eps_u = 2.0 * 0.05 / lengths[i].value;
        CHECK(points.stress(i, strain(eps_t))[0] == doctest::Approx(1.0));
        CHECK(points.stress(i, strain(eps_u))[0] == doctest::Approx(0.0).epsilon(1e-12));
        CHECK(0.5 * eps_u * lengths[i].value == doctest::Approx(0.05));
    }
    CHECK(points.initial_tangent()(0, 0) == 100.0);
    // A length that asks for snap-back has no solution.
    points.set_host_context(1, {1000.0});
    CHECK_THROWS_AS((void)points.stress(1, strain(0.02)), DomainError);
    Stress1 s;
    CHECK(points.respond(1, strain(0.02), s) == LawStatus::no_solution);
}

TEST_CASE("a law can be a lambda, with and without memory")
{
    const auto elastic = mat::make_law<mat::Uniaxial>([](const auto& in, auto& out) {
        out.stress.set_components(3.0 * in.strain[0]);
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = 3.0;
        }
    });
    mat::PointBlock spring{elastic, 1};
    CHECK(spring.stress(0, strain(2.0))[0] == 6.0);

    const auto counter =
        mat::make_law<mat::Uniaxial, PlasticVariables>([](const auto& in, auto& out) {
            out.variables = in.variables;
            out.variables.alpha += 1.0;
            out.stress.set_components(out.variables.alpha);
        });
    mat::PointBlock counting{counter, 1};
    (void)counting.commit(0, strain(0.0));
    (void)counting.commit(0, strain(0.0));
    CHECK(counting.variables(0).alpha == 2.0);
}

TEST_CASE("a law that wraps another gives its response")
{
    mat::PointBlock wrapped{Differenced<Bilinear>{Bilinear{}}, 1};
    mat::PointBlock plain{Bilinear{}, 1};
    for (const double eps : path) {
        Stress1 a;
        Stress1 b;
        Tangent1 D;
        (void)wrapped.respond(0, strain(eps), a, &D);
        (void)plain.respond(0, strain(eps), b);
        CHECK(a[0] == b[0]);
        (void)wrapped.commit(0, strain(eps));
        (void)plain.commit(0, strain(eps));
        CHECK(wrapped.variables(0) == plain.variables(0));
    }
    CHECK(wrapped.tangent(0, strain(0.5))(0, 0) ==
          doctest::Approx(200.0 * 10.0 / 210.0).epsilon(1e-6));
}

TEST_CASE("a law that wraps another passes its trial on to the linearize of that law")
{
    const Bilinear inner;
    mat::PointBlock wrapped{Passed<Bilinear>{inner}, 1};
    mat::PointBlock plain{Bilinear{}, 1};
    for (const double eps : path) {
        Stress1 a;
        Stress1 b;
        Tangent1 tangent_wrapped;
        Tangent1 tangent_plain;
        (void)wrapped.respond(0, strain(eps), a);
        (void)plain.respond(0, strain(eps), b);
        // The tangent comes from the trial that respond solved, without another evaluation of
        // the wrapped law.
        const int before = *inner.num_responses;
        CHECK(wrapped.linearize(0, strain(eps), tangent_wrapped) == LawStatus::solved);
        CHECK(*inner.num_responses == before);
        (void)plain.linearize(0, strain(eps), tangent_plain);
        CHECK(a[0] == b[0]);
        CHECK(tangent_wrapped(0, 0) == tangent_plain(0, 0));
        (void)wrapped.commit(0, strain(eps));
        (void)plain.commit(0, strain(eps));
        CHECK(wrapped.variables(0) == plain.variables(0));
    }
}

TEST_CASE("a law that reads the kinematic carrier is evaluated again at the commit")
{
    mat::PointBlock points{CarrierLaw{}, 1};
    kin::Measures<3> kinematics;
    kinematics.strain(0) = 0.01;
    kinematics.detF = 1.5;
    mat::Stress<6> s;
    (void)points.respond(0, kinematics, s);
    CHECK(s[0] == 1.5 * 0.01);
    // The same strain with another deformation gradient is another evaluation.
    kinematics.detF = 2.0;
    (void)points.commit(0, kinematics);
    CHECK(points.variables(0).eps_p == 2.0);
    CHECK(points.variables(0).alpha == 1.0);
    // Evaluated at a strain alone, the law sees no carrier.
    const auto alone = mat::LawCause<mat::Solid3D>{kinematics}.strain;
    CHECK(points.stress(0, alone)[0] == 0.01);
}

TEST_CASE("points of one law evaluated from several threads give the serial result")
{
    constexpr std::size_t num_points = 64;
    const auto law = mat::make_law<mat::Uniaxial, PlasticVariables>([](const auto& in, auto& out) {
        out.variables = {.eps_p = std::sin(in.strain[0]) + in.variables.eps_p,
                         .alpha = in.variables.alpha + in.strain[0]};
        out.stress.set_components(std::exp(out.variables.eps_p));
    });
    mat::PointBlock serial{law, num_points};
    mat::PointBlock parallel{law, num_points};
    const auto run = [](auto& points, std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) {
            for (int step = 0; step < 50; ++step) {
                const Strain1 k = strain(0.01 * step + 0.001 * static_cast<double>(i));
                Stress1 s;
                (void)points.respond(i, k, s);
                (void)points.commit(i, k);
            }
        }
    };
    run(serial, 0, num_points);
    {
        std::vector<std::jthread> workers;
        for (std::size_t w = 0; w < 4; ++w) {
            workers.emplace_back([&, w] { run(parallel, 16 * w, 16 * (w + 1)); });
        }
    }
    for (std::size_t i = 0; i < num_points; ++i) {
        CHECK(serial.variables(i) == parallel.variables(i));
    }
}

TEST_CASE("a point without the type of its law gives the bits of the typed one")
{
    Bilinear law;
    mat::PointBlock typed{law, 1};
    const Material steel{law};
    const auto compact = Material<mat::Uniaxial>::with_storage<mat::OneSlot>(law);
    std::vector<mat::MaterialPoint<mat::Uniaxial>> points{steel.point(), compact.point()};
    for (const double eps : path) {
        Stress1 a;
        Tangent1 A;
        (void)typed.respond(0, strain(eps), a, &A);
        for (auto& point : points) {
            Stress1 b;
            Tangent1 B;
            Tangent1 L;
            (void)point.respond(strain(eps), b, &B);
            (void)point.linearize(strain(eps), L);
            (void)point.commit(strain(eps));
            CHECK(a[0] == b[0]);
            CHECK(A(0, 0) == B(0, 0));
            CHECK(A(0, 0) == L(0, 0));
        }
        (void)typed.commit(0, strain(eps));
        CHECK(points[0].variables().as<PlasticVariables>() == typed.variables(0));
        CHECK(points[1].variables().as<PlasticVariables>() == typed.variables(0));
        CHECK(points[0].stress(strain(eps))[0] == typed.stress(0, strain(eps))[0]);
        CHECK(points[0].strain()[0] == eps);
    }
    // The material has no state: a new point of it is virgin.
    CHECK(steel.point().variables().as<PlasticVariables>() == PlasticVariables{});
    CHECK(steel.initial_tangent()(0, 0) == law.E);

    // A copy of a point is a history of its own.
    const auto saved = points[0];
    (void)points[0].commit(strain(0.5));
    points[0] = saved;
    CHECK(points[0].variables().as<PlasticVariables>() == typed.variables(0));

    const Joint other;
    CHECK_THROWS_KIND(points[0].set_variables(mat::AnyRef::from(other)), fall_n::ErrorKind::usage);
    CHECK_THROWS_KIND(points[0].set_variables(mat::AnyRef{}), fall_n::ErrorKind::usage);
    // A law without internal variables has nothing to replace: that is not a wrong argument.
    mat::PointBlock unit{Softening{}, 1, [](const mat::HostPoint&) { return BandLength{1.0}; }};
    CHECK_THROWS_KIND(unit.set_variables(0, mat::AnyRef::from(other)),
                      fall_n::ErrorKind::unsupported);
    const PlasticVariables alpha{.eps_p = 0.1, .alpha = 0.2};
    points[0].set_variables(mat::AnyRef::from(alpha));
    CHECK(points[0].variables().as<PlasticVariables>() == alpha);
}

TEST_CASE("materials with different laws serve the points of one container")
{
    std::vector<Material<mat::Uniaxial>> materials;
    materials.emplace_back(Bilinear{});
    materials.emplace_back(mat::make_law<mat::Uniaxial>(
        [](const auto& in, auto& out) { out.stress.set_components(3.0 * in.strain[0]); }));
    const Joint host;
    std::vector<mat::Block<mat::Uniaxial>> blocks;
    for (const auto& material : materials) {
        blocks.push_back(material.points(4, host));
    }
    CHECK(blocks[0].num_points() == 4);
    CHECK(blocks[1].stress(3, strain(2.0))[0] == 6.0);
    CHECK(!blocks[1].variables_ref(0));
    CHECK_THROWS_AS((void)mat::MaterialPoint{blocks[0]}, Error);
}

TEST_CASE("a material makes the points of each host with the context of that host")
{
    const Material concrete{Softening{}, [](const mat::HostPoint& at) {
                                return BandLength{at.host<Brick>().height *
                                                  static_cast<double>(1 + at.index())};
                            }};
    // Without a host the point has the neutral context of the law, a length of one.
    mat::PointBlock unit{Softening{}, 1, [](const mat::HostPoint&) { return BandLength{1.0}; }};
    CHECK(concrete.point().stress(strain(0.05))[0] == unit.stress(0, strain(0.05))[0]);

    const auto points = concrete.points(2, Brick{.height = 2.0});
    CHECK(points.num_points() == 2);
    unit.set_host_context(0, {2.0});
    CHECK(points.stress(0, strain(0.02))[0] == unit.stress(0, strain(0.02))[0]);
    unit.set_host_context(0, {4.0});
    CHECK(points.stress(1, strain(0.02))[0] == unit.stress(0, strain(0.02))[0]);

    // The source expects a brick.
    CHECK_THROWS_AS((void)concrete.points(1, Joint{}), Error);
    CHECK(Material{Bilinear{}}.points(3, Joint{}).num_points() == 3);
}

TEST_CASE("a material with the type of its law makes typed points, and erasing it moves no bit")
{
    const Bilinear law;
    const mat::LawMaterial steel{law};
    auto typed = steel.points(2, mat::AnyRef{});
    auto erased = Material{steel}.points(2);
    auto followed = steel.with(Fatigue{}).points(2);
    static_assert(std::same_as<decltype(typed), mat::PointBlock<Bilinear>>);
    static_assert(std::same_as<decltype(erased), mat::Block<mat::Uniaxial>>);
    for (const double eps : path) {
        Stress1 a;
        Stress1 b;
        Stress1 c;
        Tangent1 A;
        Tangent1 B;
        Tangent1 C;
        (void)typed.respond(1, strain(eps), a, &A);
        (void)erased.respond(1, strain(eps), b, &B);
        (void)followed.respond(1, strain(eps), c, &C);
        (void)typed.commit(1, strain(eps));
        (void)erased.commit(1, strain(eps));
        (void)followed.commit(1, strain(eps));
        CHECK(a[0] == b[0]);
        CHECK(a[0] == c[0]);
        CHECK(A(0, 0) == B(0, 0));
        CHECK(A(0, 0) == C(0, 0));
    }
    CHECK(erased.variables_ref(1).as<PlasticVariables>() == typed.variables(1));
    CHECK(erased.variables_ref(0).as<PlasticVariables>() == PlasticVariables{});
    CHECK(followed.demand(1) > 0.0);
    CHECK(followed.demand(0) == 0.0);
    CHECK(steel.initial_tangent()(0, 0) == law.E);
    // The points of one material share its law.
    CHECK(&steel.points(1).law() == &steel.law());

    // A law that reads a host context goes with its source.
    const mat::LawMaterial concrete{
        Softening{}, [](const mat::HostPoint& at) { return BandLength{at.host<Brick>().height}; }};
    const Brick brick{.height = 2.0};
    const auto bricks = concrete.points(1, mat::AnyRef::from(brick));
    CHECK(bricks.host_context(0) == BandLength{2.0});
    CHECK(concrete.points(1).host_context(0) == Softening{}.neutral_host_context());
    CHECK(Material{concrete}.points(1, brick).stress(0, strain(0.02))[0] ==
          bricks.stress(0, strain(0.02))[0]);
    CHECK_THROWS_AS((void)concrete.points(1, mat::AnyRef{}), Error);

    // Without a source, every point reads the neutral context of the law, in any host.
    const BandLength neutral = Softening{}.neutral_host_context();
    const mat::LawMaterial uniform{Softening{}};
    const auto plain = uniform.points(2, mat::AnyRef::from(brick));
    CHECK(plain.host_context(0) == neutral);
    CHECK(plain.host_context(1) == neutral);
    CHECK(uniform.points(1).host_context(0) == neutral);
    CHECK((mat::PointBlock<Softening>{Softening{}, 3}.host_context(2) == neutral));
    CHECK(plain.create(2).host_context(1) == neutral);
    CHECK(Material{Softening{}}.points(1, brick).stress(0, strain(0.02))[0] ==
          uniform.points(1).stress(0, strain(0.02))[0]);
    CHECK(plain.stress(0, strain(0.02))[0] != bricks.stress(0, strain(0.02))[0]);
}

TEST_CASE("a criterion follows the accepted increments and leaves the response alone")
{
    const Material steel{Bilinear{}};
    auto plain = steel.point();
    auto tracked = steel.with(Fatigue{}).point();
    Reversals reference;
    for (const double eps : path) {
        Stress1 a;
        Stress1 b;
        Tangent1 A;
        Tangent1 B;
        const double before = tracked.demand();
        (void)tracked.respond(strain(5.0 * eps + 0.3), b);
        (void)tracked.respond(strain(eps), b, &B);
        (void)plain.respond(strain(eps), a, &A);
        CHECK(a[0] == b[0]);
        CHECK(A(0, 0) == B(0, 0));
        CHECK(tracked.demand() == before); // a trial does not advance the criterion
        (void)tracked.commit(strain(eps));
        (void)plain.commit(strain(eps));
        CHECK(tracked.variables().as<PlasticVariables>() ==
              plain.variables().as<PlasticVariables>());

        Reversals next;
        double demand = 0.0;
        mat::CriterionOutput<Fatigue> out{demand, next};
        const Strain1 k = strain(eps);
        Fatigue{}.advance({k, b, mat::AnyRef{}, reference}, out);
        reference = next;
        CHECK(tracked.demand() == reference.damage);
    }
    CHECK(tracked.demand() > 0.0);
    CHECK(plain.demand() == 0.0);
}

TEST_CASE("restoring a point brings back the variables of its criterion")
{
    auto point = Material{Bilinear{}}.with(Fatigue{}).point();
    (void)point.commit(strain(0.02));
    (void)point.commit(strain(-0.02));
    const auto saved = point;
    const double at_save = point.demand();
    const auto finish = [&] {
        (void)point.commit(strain(0.03));
        (void)point.commit(strain(-0.01));
        return point.demand();
    };
    const double first = finish();
    CHECK(first > at_save);
    point = saved;
    CHECK(point.demand() == at_save);
    CHECK(finish() == first);
}

TEST_CASE("a criterion reads the stress of the increment, whatever was evaluated last")
{
    const auto steel = Material{Bilinear{}}.with(Strength{});
    auto direct = steel.point();
    auto wandering = steel.point();
    for (const double eps : path) {
        Stress1 s;
        (void)direct.respond(strain(eps), s);
        (void)direct.commit(strain(eps));
        const double alpha = direct.variables().as<PlasticVariables>().alpha;
        CHECK(direct.demand() == std::abs(s[0]) / 2.0 + alpha);
        Tangent1 D;
        (void)wandering.respond(strain(eps), s);
        (void)wandering.linearize(strain(0.4), D);
        (void)wandering.commit(strain(eps));
        CHECK(wandering.demand() == direct.demand());
    }
    // Several criteria: the point gives the largest demand.
    auto both = steel.with(Fatigue{.limit = 1.0e-3}).point();
    (void)both.commit(strain(0.02));
    (void)both.commit(strain(-0.02));
    (void)both.commit(strain(0.0));
    CHECK(both.demand() > 10.0);
}
