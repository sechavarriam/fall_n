// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the open sink of exported fields: a law outside the library publishes a field by writing
// it, the laws of the library keep the names of the output files, every kind of point gives its
// fields, with and without the type of its law, and the named record is read back from a sink.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "doctest.h"

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>

namespace {

using namespace fall_n;

/// Variables of a law that the library does not know, with a field that no record names.
struct WetVariables {
    double damage{0.0};
    double moisture{0.0};
    Eigen::Vector3d fiber_axis = Eigen::Vector3d::UnitX();
};

void fields(const WetVariables& a, mat::FieldSink& out)
{
    out.scalar("damage", a.damage);
    out.scalar("moisture", a.moisture);
    if (a.damage > 0.0) {
        out.vector("fiber_axis", a.fiber_axis);
    }
}

/// Elastic law whose variables follow the largest strain.
struct WetLaw {
    using space_type = mat::Uniaxial;
    using variables_type = WetVariables;

    mat::LawStatus respond(const mat::LawInput<WetLaw>& in, mat::LawOutput<WetLaw>& out) const
    {
        out.stress.set_components(10.0 * in.strain[0]);
        out.variables = in.variables;
        out.variables.damage = std::max(in.variables.damage, in.strain[0]);
        out.variables.moisture = 0.25;
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = 10.0;
        }
        return mat::LawStatus::solved;
    }
};

/// Criterion whose variables export a field of their own.
struct Count {
    int num_commits{0};
};
void fields(const Count& c, mat::FieldSink& out)
{
    out.scalar("num_commits", static_cast<double>(c.num_commits));
}
struct Counter {
    using space_type = mat::Uniaxial;
    using variables_type = Count;

    void advance(const mat::CriterionInput<Counter>& in, mat::CriterionOutput<Counter>& out) const
    {
        out.variables.num_commits = in.variables.num_commits + 1;
        out.demand = 0.0;
    }
};

static_assert(mat::FieldWriter<WetVariables> && mat::FieldWriter<Count>);
static_assert(mat::FieldWriter<mat::FieldSnapshot>);
static_assert(!mat::FieldWriter<double> && !mat::FieldWriter<mat::Absent>);
static_assert(mat::FieldSource<mat::KentParkState> && !mat::FieldWriter<mat::KentParkState>);
static_assert(!mat::FieldSource<WetVariables>);

mat::Strain<1> strain(double eps)
{
    mat::Strain<1> k;
    k.set_components(eps);
    return k;
}

std::vector<std::string> names(const mat::FieldSink& sink)
{
    std::vector<std::string> out;
    for (std::size_t i = 0; i < sink.num_fields(); ++i) {
        out.emplace_back(sink.field(i).name);
    }
    return out;
}

/// Whether two named records hold the same fields with the same bits.
bool same_record(const mat::FieldSnapshot& a, const mat::FieldSnapshot& b)
{
    const auto same_strain = [](const auto& x, const auto& y) {
        return x.has_value() == y.has_value() &&
               (!x || std::ranges::equal(std::span{x->data(), x->size()},
                                         std::span{y->data(), y->size()}));
    };
    bool equal = same_strain(a.plastic_strain, b.plastic_strain) && a.eps_bar_p == b.eps_bar_p &&
                 a.damage == b.damage && a.num_cracks == b.num_cracks &&
                 a.peak_normal == b.peak_normal && a.peak_shear == b.peak_shear &&
                 a.peak_measure == b.peak_measure && a.solution_mode == b.solution_mode &&
                 a.trial_sigma_o == b.trial_sigma_o && a.trial_tau_o == b.trial_tau_o &&
                 a.kent_park_branch == b.kent_park_branch;
    for (std::size_t i = 0; i < a.cracks.size(); ++i) {
        equal = equal && a.cracks[i].normal == b.cracks[i].normal &&
                a.cracks[i].strain == b.cracks[i].strain &&
                a.cracks[i].max_strain == b.cracks[i].max_strain &&
                a.cracks[i].closed == b.cracks[i].closed;
    }
    const auto& u = a.uniaxial;
    const auto& v = b.uniaxial;
    return equal && u.min_strain == v.min_strain && u.min_stress == v.min_stress &&
           u.closure_strain == v.closure_strain && u.max_tensile_strain == v.max_tensile_strain &&
           u.max_tensile_stress == v.max_tensile_stress &&
           u.committed_strain == v.committed_strain && u.committed_stress == v.committed_stress &&
           u.cracked == v.cracked;
}

/// The named record that a block gives for point 0 and the one read back from its sink.
template <class Points>
bool reads_back(const Points& points)
{
    mat::FieldSink sink;
    points.fields(0, sink);
    for (std::size_t i = 0; i < sink.num_fields(); ++i) {
        if (!mat::is_named_field(sink.field(i).name)) {
            return false;
        }
    }
    return same_record(points.named_fields(0), mat::named_record(sink));
}

} // namespace

TEST_CASE("a sink keeps the fields of one point in the order of writing")
{
    mat::FieldSink sink;
    const std::vector<double> axis{0.0, 1.0, 0.0};
    sink.scalar("damage", 0.5);
    sink.vector("axis", axis);
    sink.vector("pair", Eigen::Vector2d{3.0, 4.0});
    CHECK(sink.num_fields() == 3);
    CHECK(names(sink) == std::vector<std::string>{"damage", "axis", "pair"});
    CHECK(sink.field(1).values.size() == 3);
    CHECK(sink.field(1).values[1] == 1.0);
    CHECK((*sink.find("pair"))[1] == 4.0);
    CHECK((*sink.find("damage"))[0] == 0.5);
    CHECK(!sink.find("moisture"));
    CHECK_THROWS_AS(sink.scalar("damage", 1.0), Error);

    // The next point starts from nothing and may write other fields.
    sink.clear();
    CHECK(sink.num_fields() == 0);
    CHECK(!sink.find("damage"));
    sink.scalar("moisture", 0.1);
    CHECK(names(sink) == std::vector<std::string>{"moisture"});
}

TEST_CASE("a law outside the library exports a field by writing it")
{
    const mat::LawMaterial wet{WetLaw{}};
    auto typed = wet.points(2);
    auto erased = mat::Prototype{wet}.points(2);
    auto point = mat::Prototype{wet}.point();
    (void)typed.commit(1, strain(0.3));
    (void)erased.commit(1, strain(0.3));
    (void)point.commit(strain(0.3));

    mat::FieldSink sink;
    typed.fields(1, sink);
    CHECK(names(sink) == std::vector<std::string>{"damage", "moisture", "fiber_axis"});
    CHECK((*sink.find("damage"))[0] == 0.3);
    CHECK(sink.find("fiber_axis")->size() == 3);

    // A point leaves out what it does not have.
    sink.clear();
    typed.fields(0, sink);
    CHECK(names(sink) == std::vector<std::string>{"damage", "moisture"});

    // The same fields without the type of the law.
    for (const bool single : {false, true}) {
        sink.clear();
        if (single) {
            point.fields(sink);
        } else {
            erased.fields(1, sink);
        }
        CHECK(names(sink) == std::vector<std::string>{"damage", "moisture", "fiber_axis"});
        CHECK((*sink.find("moisture"))[0] == 0.25);
    }

    // The variables of a criterion follow those of the law.
    auto counted = wet.with(Counter{}).points(1);
    (void)counted.commit(0, strain(0.1));
    (void)counted.commit(0, strain(0.2));
    sink.clear();
    counted.fields(0, sink);
    CHECK(names(sink) ==
          std::vector<std::string>{"damage", "moisture", "fiber_axis", "num_commits"});
    CHECK((*sink.find("num_commits"))[0] == 2.0);
}

TEST_CASE("the laws of the library export under the names of the output files")
{
    mat::FieldSink sink;

    auto steel = mat::Prototype{mat::J2Plasticity<mat::Solid3D>{
                                    {.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 2000.0}}}
                     .point();
    mat::Strain<6> pull;
    pull.set_components(Eigen::Vector<double, 6>{0.01, 0.0, 0.0, 0.0, 0.0, 0.0});
    (void)steel.commit(pull);
    steel.fields(sink);
    CHECK(names(sink) ==
          std::vector<std::string>{"plastic_strain_voigt", "equivalent_plastic_strain"});
    CHECK(sink.find("plastic_strain_voigt")->size() == 6);
    CHECK((*sink.find("equivalent_plastic_strain"))[0] > 0.0);

    auto concrete =
        mat::Prototype{
            mat::FixedCrackBand3D{{.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06}}}
            .point();
    pull.set_components(Eigen::Vector<double, 6>{0.001, 0.0, 0.0, 0.0, 0.0, 0.0});
    (void)concrete.commit(pull);
    sink.clear();
    concrete.fields(sink);
    REQUIRE(sink.find("num_cracks"));
    CHECK((*sink.find("num_cracks"))[0] == 1.0);
    CHECK(sink.find("crack_normal_1")->size() == 3);
    CHECK(std::abs((*sink.find("crack_normal_1"))[0]) == doctest::Approx(1.0));
    CHECK((*sink.find("damage"))[0] > 0.0);
    CHECK((*sink.find("crack_closed_1"))[0] == 0.0);
    CHECK(sink.find("max_principal_peak"));
    CHECK(!sink.find("sigma_o_peak"));
    CHECK(!sink.find("crack_normal_2"));

    // A law without variables exports nothing.
    sink.clear();
    mat::Prototype{mat::LinearElastic1D{200000.0}}.point().fields(sink);
    CHECK(sink.num_fields() == 0);
}

TEST_CASE("a section gives the fields of each of its fibers")
{
    const mat::Prototype cover{mat::KentPark{{.fc = 30.0}}};
    const mat::Prototype wet{WetLaw{}};
    const std::vector<mat::SectionFiber<mat::AxialFibers>> fibers{
        {.place = {.y = -0.1, .area = 0.01}, .material = cover},
        {.place = {.y = 0.1, .area = 0.01}, .material = wet},
    };
    const mat::SectionLayout<mat::EulerBernoulli2D, mat::ShearTorsion, mat::AxialFibers> layout{
        mat::ShearTorsion{}, fibers};
    auto sections = layout.points(2, mat::AnyRef{});
    mat::BeamStrain<2, 2> bend;
    bend.set_components(Eigen::Vector2d{0.0, 0.01});
    (void)sections.commit(1, bend);

    mat::FieldSink sink;
    sections.fields(1, sink);
    CHECK(sink.num_fields() == 0);
    sections.fiber_fields(1, 0, sink);
    REQUIRE(sink.find("min_strain"));
    CHECK((*sink.find("min_strain"))[0] == doctest::Approx(-0.001));
    CHECK(sink.find("kent_park_branch"));
    sink.clear();
    sections.fiber_fields(1, 1, sink);
    CHECK((*sink.find("damage"))[0] == doctest::Approx(0.001));
    sink.clear();
    sections.fiber_fields(0, 1, sink);
    CHECK((*sink.find("damage"))[0] == 0.0);
}

TEST_CASE("the named record of every law of the library is read back from its sink")
{
    mat::Strain<6> pull;
    pull.set_components(Eigen::Vector<double, 6>{0.01, 0.0, 0.0, 0.0, 0.0, 0.0});
    mat::Strain<6> crush;
    crush.set_components(Eigen::Vector<double, 6>{-0.002, 0.0002, 0.0002, 0.0, 0.0, 0.0003});

    auto steel = mat::Prototype{mat::J2Plasticity<mat::Solid3D>{
                                    {.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 2000.0}}}
                     .points(1);
    (void)steel.commit(0, pull);
    REQUIRE(steel.named_fields(0).has_plastic_strain());
    CHECK(steel.named_fields(0).plastic_strain->size() == 6);
    CHECK(reads_back(steel));

    auto band = mat::Prototype{mat::FixedCrackBand3D{
                                   {.fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06}}}
                    .points(1);
    pull.set_components(Eigen::Vector<double, 6>{0.001, 0.0, 0.0, 0.0, 0.0, 0.0});
    (void)band.commit(0, pull);
    REQUIRE(band.named_fields(0).has_cracks());
    CHECK(band.named_fields(0).peak_measure == mat::PeakMeasure::principal_peak);
    CHECK(reads_back(band));

    for (const auto& k : {crush, pull}) {
        auto concrete = mat::Prototype{mat::KoBathe3D{30.0}}.points(1);
        (void)concrete.commit(0, k);
        REQUIRE(concrete.named_fields(0).has_fracture_history());
        CHECK(concrete.named_fields(0).peak_measure == mat::PeakMeasure::octahedral_peak);
        CHECK(concrete.named_fields(0).solution_mode.has_value());
        CHECK(reads_back(concrete));
    }

    auto cover = mat::Prototype{mat::KentPark{{.fc = 30.0}}}.points(1);
    CHECK(reads_back(cover));
    (void)cover.commit(0, strain(-0.003));
    (void)cover.commit(0, strain(-0.001));
    REQUIRE(cover.named_fields(0).has_uniaxial());
    CHECK(reads_back(cover));

    // A law without variables has an empty record either way.
    CHECK(reads_back(mat::Prototype{mat::LinearElastic1D{200000.0}}.points(1)));
}

TEST_CASE("a field written under a name of the named record is that field")
{
    static_assert(mat::is_named_field("damage") && mat::is_named_field("crack_normal_3"));
    static_assert(mat::is_named_field("crack_strain_max_1") && mat::is_named_field("cracked"));
    static_assert(!mat::is_named_field("moisture") && !mat::is_named_field("crack_normal_4"));
    static_assert(!mat::is_named_field("crack_normal_") && !mat::is_named_field("qp_damage"));

    // The law writes only into a sink, and its damage reaches the named record of every kind
    // of point.
    const mat::LawMaterial wet{WetLaw{}};
    auto typed = wet.points(1);
    auto erased = mat::Prototype{wet}.points(1);
    auto point = mat::Prototype{wet}.point();
    auto counted = wet.with(Counter{}).points(1);
    (void)typed.commit(0, strain(0.3));
    (void)erased.commit(0, strain(0.3));
    (void)point.commit(strain(0.3));
    (void)counted.commit(0, strain(0.3));
    CHECK(typed.named_fields(0).damage == 0.3);
    CHECK(erased.named_fields(0).damage == 0.3);
    CHECK(point.named_fields().damage == 0.3);
    CHECK(counted.named_fields(0).damage == 0.3);
    CHECK(!typed.named_fields(0).has_plastic_strain());

    // The other fields are the ones that the record does not have.
    mat::FieldSink all;
    mat::FieldSink extra;
    counted.fields(0, all);
    mat::extra_fields(all, extra);
    CHECK(names(extra) == std::vector<std::string>{"moisture", "fiber_axis", "num_commits"});
    CHECK(extra.find("fiber_axis")->size() == 3);
}

TEST_CASE("a field of a name of the named record must have the shape of its member")
{
    const auto read = [](std::string_view name, std::span<const double> values) {
        mat::FieldSink sink;
        sink.vector(name, values);
        return mat::named_record(sink);
    };
    const std::vector<double> seven(7, 0.0);
    const std::vector<double> three{0.0, 1.0, 0.0};

    CHECK(read("crack_normal_2", three).cracks[1].normal == std::array{0.0, 1.0, 0.0});
    CHECK(read("num_cracks", std::vector{3.0}).num_cracks == 3);
    CHECK(read("kent_park_branch", std::vector{3.0}).kent_park_branch ==
          mat::KentParkBranch::tension);
    CHECK(read("cracked", std::vector{1.0}).uniaxial.cracked == true);
    CHECK(read("plastic_strain_voigt", three).plastic_strain->size() == 3);

    CHECK_THROWS_AS((void)read("damage", three), Error);
    CHECK_THROWS_AS((void)read("crack_normal_1", std::vector{1.0}), Error);
    CHECK_THROWS_AS((void)read("num_cracks", std::vector{2.5}), Error);
    CHECK_THROWS_AS((void)read("num_cracks", std::vector{4.0}), Error);
    CHECK_THROWS_AS((void)read("solution_mode", std::vector{-1.0}), Error);
    CHECK_THROWS_AS((void)read("kent_park_branch", std::vector{4.0}), Error);
    CHECK_THROWS_AS((void)read("plastic_strain_voigt", seven), Error);

    // The fracture peaks are of one measure.
    mat::FieldSink peaks;
    peaks.scalar("sigma_o_peak", -1.0);
    peaks.scalar("tau_o_peak", 2.0);
    CHECK(mat::named_record(peaks).peak_measure == mat::PeakMeasure::octahedral_peak);
    peaks.scalar("max_shear_peak", 3.0);
    CHECK_THROWS_AS((void)mat::named_record(peaks), Error);

    // A name outside the record is left out, whatever its shape.
    CHECK(same_record(read("moisture", seven), mat::FieldSnapshot{}));
}

TEST_CASE("the components of a strain are held by value, up to six")
{
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
    mat::VoigtComponents held{values};
    CHECK(held.size() == 4);
    CHECK(held[3] == 4.0);
    CHECK(std::ranges::equal(held, values));
    CHECK(held.data() != values.data());
    CHECK(mat::VoigtComponents{}.size() == 0);
    CHECK_THROWS_AS(mat::VoigtComponents{std::vector<double>(7, 0.0)}, Error);

    // A snapshot keeps the plastic strain after its source is gone.
    mat::FieldSnapshot snapshot;
    {
        const Eigen::Vector<double, 6> eps_p{0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
        mat::set_plastic_strain(snapshot, eps_p);
    }
    REQUIRE(snapshot.has_plastic_strain());
    CHECK((*snapshot.plastic_strain)[5] == 0.6);
}
