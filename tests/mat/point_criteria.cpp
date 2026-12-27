// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the failure criteria of a point that the library gives, mat::StrainLimit and
// mat::Envelope, and the name that a criterion declares: its demand, its memory across commits,
// reverts and copies, and the name that the points report with the demand.

#include <concepts>
#include <limits>
#include <string_view>

#include "doctest.h"

#include <fall_n/Material.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/StrainLimit.hh>
#include <fall_n/mat/spaces.hh>

namespace {

namespace mat = fall_n::mat;
using fall_n::Material;

/// A criterion without a name and without memory: the stress over a strength.
struct StressLimit {
    using space_type = mat::Uniaxial;
    double strength{1.0};
    void advance(const mat::CriterionInput<StressLimit>& in,
                 mat::CriterionOutput<StressLimit>& out) const
    {
        out.demand = in.stress[0] / strength;
    }
};

/// A criterion with memory of its own, the number of accepted increments over a life.
struct Count {
    int accepted{0};
    bool operator==(const Count&) const = default;
};
struct Life {
    using space_type = mat::Uniaxial;
    using variables_type = Count;
    double cycles{10.0};
    [[nodiscard]] std::string_view name() const { return "life"; }
    void advance(const mat::CriterionInput<Life>& in, mat::CriterionOutput<Life>& out) const
    {
        out.variables.accepted = in.variables.accepted + 1;
        out.demand = out.variables.accepted / cycles;
    }
};

static_assert(mat::PointCriterion<mat::StrainLimit>);
static_assert(mat::PointCriterion<mat::Envelope<mat::StrainLimit>>);
static_assert(mat::PointCriterion<mat::Envelope<Life>> && mat::PointCriterion<StressLimit>);
// The envelope has memory, and it keeps the variables of the criterion that it follows.
static_assert(std::same_as<mat::VariablesOf<mat::StrainLimit>, mat::Absent>);
static_assert(std::same_as<mat::VariablesOf<mat::Envelope<mat::StrainLimit>>,
                           mat::EnvelopeVariables<mat::Absent>>);
static_assert(std::same_as<mat::VariablesOf<mat::Envelope<Life>>, mat::EnvelopeVariables<Count>>);
static_assert(sizeof(mat::EnvelopeVariables<mat::Absent>) == sizeof(double));
// A criterion declares its name as a member `name`, data or function, or declares none.
static_assert(mat::detail::NamedCriterion<mat::StrainLimit>);
static_assert(mat::detail::NamedCriterion<Life>);
static_assert(mat::detail::NamedCriterion<mat::Envelope<StressLimit>>);
static_assert(!mat::detail::NamedCriterion<StressLimit>);
static_assert(!mat::detail::NamedCriterion<int>);
// Points with a criterion give the demand and its name, and plain points give neither.
static_assert(mat::DemandPoints<
              mat::CriterionPoints<mat::PointBlock<mat::MenegottoPinto>, mat::StrainLimit>>);
static_assert(mat::DemandPoints<mat::Block<mat::Uniaxial>>);
static_assert(!mat::DemandPoints<mat::PointBlock<mat::MenegottoPinto>>);

mat::Strain<1> strain(double value)
{
    return mat::Strain<1>{value};
}

const mat::MenegottoPinto steel{{.E = 200000.0, .fy = 420.0, .b = 0.01}};

} // namespace

TEST_CASE("a strain limit measures the strain against the limit of its sign")
{
    const mat::StrainLimit limit{.tension = 2.0e-3, .compression = 4.0e-3, .name = "yield"};
    auto point = mat::LawMaterial{steel}.with(limit).point();

    CHECK(point.demand() == 0.0);
    (void)point.commit(strain(1.0e-3));
    CHECK(point.demand() == 1.0e-3 / 2.0e-3);
    (void)point.commit(strain(-1.0e-3));
    CHECK(point.demand() == 1.0e-3 / 4.0e-3);
    (void)point.commit(strain(3.0e-3));
    CHECK(point.demand() == 3.0e-3 / 2.0e-3);
    // It has no memory: the demand is the one of the last accepted strain.
    (void)point.commit(strain(0.0));
    CHECK(point.demand() == 0.0);
    CHECK(point.demand_name() == "yield");

    // A side without a limit gives no demand.
    auto one_sided = mat::LawMaterial{steel}.with(mat::StrainLimit{.tension = 2.0e-3}).point();
    (void)one_sided.commit(strain(-5.0e-3));
    CHECK(one_sided.demand() == 0.0);
    CHECK(one_sided.demand_name().empty());
    CHECK(mat::StrainLimit{}.compression == std::numeric_limits<double>::infinity());
}

TEST_CASE("the envelope keeps the largest demand over the accepted increments")
{
    const mat::Envelope envelope{mat::StrainLimit{.tension = 2.0e-3, .compression = 2.0e-3}};
    auto point = mat::LawMaterial{steel}.with(envelope).point();

    (void)point.commit(strain(1.0e-3));
    CHECK(point.demand() == 0.5);
    (void)point.commit(strain(3.0e-3));
    CHECK(point.demand() == 1.5);
    // Unloading and a smaller reversal do not lower it.
    (void)point.commit(strain(0.0));
    CHECK(point.demand() == 1.5);
    (void)point.commit(strain(-2.0e-3));
    CHECK(point.demand() == 1.5);
    (void)point.commit(strain(-4.0e-3));
    CHECK(point.demand() == 2.0);

    // A trial that is not accepted does not reach the envelope.
    (void)point.stress(strain(1.0e-2));
    point.revert();
    CHECK(point.demand() == 2.0);

    // A copy is a checkpoint: it keeps the envelope of its own history.
    const auto kept = point;
    (void)point.commit(strain(1.0e-2));
    CHECK(point.demand() == 5.0);
    CHECK(kept.demand() == 2.0);
    point = kept;
    CHECK(point.demand() == 2.0);
}

TEST_CASE("the envelope advances the variables of the criterion that it follows")
{
    auto point = mat::LawMaterial{steel}.with(mat::Envelope{Life{.cycles = 4.0}}).point();
    for (int i = 1; i <= 3; ++i) {
        (void)point.commit(strain(1.0e-4 * i));
        CHECK(point.demand() == i / 4.0);
    }
    CHECK(point.demand_name() == "life");
}

TEST_CASE("the points report the name of the criterion that gives their demand")
{
    const mat::StrainLimit strain_limit{.tension = 1.0e-3, .compression = 1.0e-3, .name = "strain"};

    // Typed points, with one criterion and with two: the larger demand names its criterion.
    auto typed = mat::LawMaterial{steel}.with(strain_limit).with(Life{.cycles = 2.0}).points(1);
    (void)typed.commit(0, strain(2.0e-4));
    CHECK(typed.demand(0) == 0.5);
    CHECK(typed.demand_name(0) == "life");
    (void)typed.commit(0, strain(3.0e-3));
    CHECK(typed.demand(0) == 3.0);
    CHECK(typed.demand_name(0) == "strain");

    // The type-erased material gives the same, and a criterion without a name gives no text.
    auto erased = Material{steel}.with(strain_limit).points(1);
    (void)erased.commit(0, strain(5.0e-4));
    CHECK(erased.demand(0) == 0.5);
    CHECK(erased.demand_name(0) == "strain");
    auto unnamed = Material{steel}.with(StressLimit{.strength = 100.0}).points(1);
    (void)unnamed.commit(0, strain(5.0e-4));
    CHECK(unnamed.demand(0) == doctest::Approx(1.0));
    CHECK(unnamed.demand_name(0).empty());
    CHECK(mat::criterion_name(StressLimit{}).empty());
    CHECK(mat::criterion_name(mat::Envelope{strain_limit}) == "strain");

    // A material without a criterion has no demand and no name.
    auto plain = Material{steel}.points(1);
    (void)plain.commit(0, strain(5.0e-4));
    CHECK(plain.demand(0) == 0.0);
    CHECK(plain.demand_name(0).empty());
}
