// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mat::History, the accepted history of a set of points as a value. A set that takes it keeps
// its own law and the parameters of its criteria, a history of other points is refused without a
// change, a value is filled again without new memory, and a run resumed from the bytes of a history
// gives the bits of the run that did not stop.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/Envelope.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/History.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/StrainLimit.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/util/bytes.hh>

namespace {

namespace mat = fall_n::mat;
namespace util = fall_n::util;
using fall_n::Error;
using fall_n::ErrorKind;
using fall_n::Material;
using mat::LawStatus;

/// Largest and smallest strain so far, in a matrix, without a list of fields.
struct Extremes {
    Eigen::Vector2d strain = Eigen::Vector2d::Zero();
    bool operator==(const Extremes&) const = default;
};

/// The same with the list.
struct ListedExtremes {
    Eigen::Vector2d strain = Eigen::Vector2d::Zero();
    bool operator==(const ListedExtremes&) const = default;

    template <class Visitor>
    void each_variable(Visitor&& visit)
    {
        visit(strain);
    }
};

/// Elasticity that softens with the range of strain that the point has seen.
template <class Variables>
struct Softening {
    using space_type = mat::Uniaxial;
    using variables_type = Variables;
    double E{100.0};

    LawStatus respond(const mat::LawInput<Softening>& in, mat::LawOutput<Softening>& out) const
    {
        const double k = in.strain[0];
        out.variables.strain[0] = std::max(in.variables.strain[0], k);
        out.variables.strain[1] = std::min(in.variables.strain[1], k);
        const double modulus = E / (1.0 + out.variables.strain[0] - out.variables.strain[1]);
        out.stress.set_components(modulus * k);
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = modulus;
        }
        return LawStatus::solved;
    }
};

/// A criterion with memory, the number of accepted increments over a life.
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

/// A set of points written outside the library, with the verbs that a block asks for and no more.
class ForeignPoints {
public:
    using space_type = mat::Uniaxial;
    using Stress = mat::Uniaxial::stress_type;
    using Tangent = mat::SpaceTangent<mat::Uniaxial>;
    using Cause = mat::LawCause<mat::Uniaxial>;

    explicit ForeignPoints(mat::PointBlock<mat::MenegottoPinto> points) : points_{std::move(points)}
    {
    }
    [[nodiscard]] std::size_t num_points() const { return points_.num_points(); }
    LawStatus respond(std::size_t i, const Cause& k, Stress& stress, Tangent* tangent)
    {
        return points_.respond(i, k, stress, tangent);
    }
    LawStatus linearize(std::size_t i, const Cause& k, Tangent& tangent)
    {
        return points_.linearize(i, k, tangent);
    }
    LawStatus commit(std::size_t i, const Cause& k) { return points_.commit(i, k); }
    void revert() { points_.revert(); }
    [[nodiscard]] Stress stress(std::size_t i, const Cause& k) const
    {
        return points_.stress(i, k);
    }
    [[nodiscard]] Tangent tangent(std::size_t i, const Cause& k) const
    {
        return points_.tangent(i, k);
    }
    [[nodiscard]] Tangent initial_tangent() const { return points_.initial_tangent(); }
    [[nodiscard]] mat::AnyRef variables_ref(std::size_t i) const
    {
        return points_.variables_ref(i);
    }
    void set_variables(std::size_t i, mat::AnyRef alpha) { points_.set_variables(i, alpha); }
    void fields(std::size_t i, mat::FieldSink& out) const { points_.fields(i, out); }

private:
    mat::PointBlock<mat::MenegottoPinto> points_;
};

// What has a form as bytes, and what does not.
static_assert(mat::Archivable<double> && mat::Archivable<mat::Absent>);
static_assert(mat::Archivable<mat::KentParkVariables>);
static_assert(mat::Archivable<mat::MenegottoPintoVariables>);
static_assert(mat::Archivable<mat::KoBatheVariables3D> && mat::Archivable<mat::KoBatheVariables>);
static_assert(mat::Archivable<mat::CyclicCrackBandVariables>);
static_assert(mat::Archivable<mat::FixedCrackBandVariables>);
static_assert(mat::Archivable<mat::VariablesOf<mat::J2Plasticity<mat::Solid3D>>>);
static_assert(mat::Archivable<mat::EnvelopeVariables<ListedExtremes>>);
static_assert(mat::Archivable<std::array<Eigen::Vector3d, 3>>);
static_assert(!mat::Archivable<Extremes>);
static_assert(!mat::Archivable<mat::EnvelopeVariables<Extremes>>);
static_assert(!mat::Archivable<Eigen::VectorXd> && !mat::Archivable<double*>);

// A point on its own gives a history when its set does.
static_assert(mat::detail::HistoryKeeping<mat::MaterialPoint<mat::Uniaxial>>);
static_assert(!mat::detail::HistoryKeeping<mat::MaterialPoint<mat::Uniaxial, ForeignPoints>>);

mat::Strain<1> strain(double value)
{
    return mat::Strain<1>{value};
}

/// A cyclic path of growing amplitude along one direction of the strain.
template <class Space>
std::vector<typename Space::strain_type> cyclic_path(double low, double high, std::size_t steps)
{
    using Strain = typename Space::strain_type;
    constexpr auto n = static_cast<int>(Strain::num_components);
    std::vector<Strain> path(steps);
    for (std::size_t s = 0; s < steps; ++s) {
        const double t = static_cast<double>(s + 1) / static_cast<double>(steps);
        const double wave = std::sin(20.0 * t) * t;
        const double factor = wave > 0.0 ? wave * high : -wave * low;
        if constexpr (n == 1) {
            path[s].set_components(factor);
        } else {
            Eigen::Vector<double, n> k;
            for (int i = 0; i < n; ++i) {
                k[i] = factor * (i == 0 ? 1.0 : (i % 2 == 0 ? 0.3 : -0.3) / i);
            }
            path[s].set_components(k);
        }
    }
    return path;
}

template <class Measure>
bool same_bits(const Measure& a, const Measure& b)
{
    for (std::size_t i = 0; i < Measure::num_components; ++i) {
        if (std::bit_cast<std::uint64_t>(double{a[i]}) !=
            std::bit_cast<std::uint64_t>(double{b[i]})) {
            return false;
        }
    }
    return true;
}

/// Steps after the middle of a path where points that took the bytes of the history at the middle
/// differ from the points that went on.
template <class Space>
std::size_t count_differences(const Material<Space>& material,
                              const std::vector<typename Space::strain_type>& path)
{
    auto points = material.points(2);
    const std::size_t middle = path.size() / 2;
    for (std::size_t s = 0; s < middle; ++s) {
        (void)points.commit(0, path[s]);
        (void)points.commit(1, path[s / 2]);
    }
    util::ByteWriter out;
    const mat::History accepted = points.history();
    CHECK(accepted.unwritable_law().empty());
    accepted.write(out);

    // Another run makes its points, reads the bytes into the form of their history and takes it.
    auto resumed = material.points(2);
    mat::History read = resumed.history();
    util::ByteReader in{out.bytes()};
    read.read(in);
    CHECK(in.remaining() == 0);
    REQUIRE(resumed.take_history(read));

    std::size_t num_different = 0;
    for (std::size_t s = middle; s < path.size(); ++s) {
        for (std::size_t i = 0; i < 2; ++i) {
            typename Space::stress_type a;
            typename Space::stress_type b;
            mat::SpaceTangent<Space> D_a;
            mat::SpaceTangent<Space> D_b;
            const auto& k = path[i == 0 ? s : s / 2];
            (void)points.respond(i, k, a, &D_a);
            (void)resumed.respond(i, k, b, &D_b);
            (void)points.commit(i, k);
            (void)resumed.commit(i, k);
            const bool equal =
                same_bits(a, b) && D_a == D_b && points.demand(i) == resumed.demand(i);
            num_different += equal ? 0U : 1U;
        }
    }
    return num_different;
}

/// Kind of the error that a call throws and its text.
template <class Call>
std::pair<ErrorKind, std::string> error_of(Call&& call)
{
    try {
        call();
    } catch (const Error& error) {
        return {error.kind(), error.what()};
    }
    return {ErrorKind::domain, ""};
}

const mat::MenegottoPinto weak{{.E = 200000.0, .fy = 420.0, .b = 0.01}};
const mat::MenegottoPinto strong{{.E = 200000.0, .fy = 550.0, .b = 0.02}};

} // namespace

TEST_CASE("points that take a history keep their law and the parameters of their criteria")
{
    auto from = mat::LawMaterial{weak}
                    .with(mat::Envelope{mat::StrainLimit{.tension = 2.0e-3, .compression = 2.0e-3}})
                    .with(Life{.cycles = 100.0})
                    .points(2);
    for (const double k : {1.0e-3, 6.0e-3, -4.0e-3, 1.0e-3}) {
        (void)from.commit(0, strain(k));
        (void)from.commit(1, strain(-0.5 * k));
    }

    auto to = mat::LawMaterial{strong}
                  .with(mat::Envelope{mat::StrainLimit{.tension = 1.0e-3, .compression = 1.0e-3}})
                  .with(Life{.cycles = 5.0})
                  .points(2);
    REQUIRE(to.take_history(from.history()));

    // The variables of the law and of every criterion are those of the source, point by point.
    auto expected = mat::LawMaterial{strong}.points(2);
    for (std::size_t i = 0; i < 2; ++i) {
        const auto alpha = from.variables_ref(i);
        CHECK(to.variables_ref(i).as<mat::MenegottoPintoVariables>() ==
              alpha.as<mat::MenegottoPintoVariables>());
        CHECK(to.criterion_variables(i) == Count{4});
        CHECK(to.demand(i) == from.demand(i));
        // The law that answers is the one of the points that took the history.
        expected.set_variables(i, alpha);
        CHECK(same_bits(to.stress(i, strain(2.0e-3)), expected.stress(i, strain(2.0e-3))));
        CHECK_FALSE(same_bits(to.stress(i, strain(2.0e-3)), from.stress(i, strain(2.0e-3))));
    }
    CHECK(from.demand(0) == 6.0e-3 / 2.0e-3);

    // The criteria go on from what they took, with their own limit and their own life.
    (void)to.commit(0, strain(5.0e-3));
    CHECK(to.criterion_variables(0) == Count{5});
    CHECK(to.demand(0) == 5.0e-3 / 1.0e-3);
}

TEST_CASE("a history of other points is refused and nothing changes")
{
    const mat::StrainLimit limit{.tension = 2.0e-3, .compression = 2.0e-3};
    auto points = Material{weak}.with(mat::Envelope{limit}).points(2);
    (void)points.commit(0, strain(3.0e-3));
    const auto before = points.variables_ref(0).as<mat::MenegottoPintoVariables>();

    const auto refused = [&](const mat::History& history) {
        CHECK_FALSE(points.can_take_history(history));
        CHECK_FALSE(points.take_history(history));
        CHECK(points.variables_ref(0).as<mat::MenegottoPintoVariables>() == before);
        CHECK(points.demand(0) == 1.5);
    };
    refused(mat::History{});
    refused(Material{weak}.with(mat::Envelope{limit}).points(3).history());
    refused(Material{weak}.points(2).history());
    refused(Material{weak}.with(limit).points(2).history());
    refused(Material{weak}.with(mat::Envelope{Life{}}).points(2).history());
    refused(Material{mat::KentPark{{.fc = 30.0}}}.with(mat::Envelope{limit}).points(2).history());

    // Points of the same types take each other's, and a trial that was pending is discarded.
    auto others = Material{strong}.with(mat::Envelope{limit}).points(2);
    mat::Uniaxial::stress_type stress;
    (void)others.respond(0, strain(1.0e-2), stress);
    CHECK(others.can_take_history(points.history()));
    REQUIRE(others.take_history(points.history()));
    CHECK(others.demand(0) == 1.5);
    auto plain = Material{strong}.points(1);
    (void)plain.respond(0, strain(1.0e-2), stress);
    CHECK(plain.can_promote());
    REQUIRE(plain.take_history(Material{weak}.points(1).history()));
    CHECK_FALSE(plain.can_promote());
}

TEST_CASE("taking back an accepted history gives the bits of a copy of the points")
{
    const mat::CrackBandParameters band{
        .fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 100.0};
    const auto path = cyclic_path<mat::Solid3D>(-0.0015, 0.0004, 60);
    // Laws that soften, whose next step depends on every variable that they keep.
    for (const auto& material :
         {Material{mat::KoBathe3D{30.0}}, Material{mat::CyclicCrackBand3D{band}},
          Material{mat::FixedCrackBand3D{band}}}) {
        auto points = material.points(1);
        for (std::size_t s = 0; s < 30; ++s) {
            (void)points.commit(0, path[s]);
        }
        const mat::History accepted = points.history();
        auto copy = points;

        // The points go on, leave a trial behind and come back.
        mat::Solid3D::stress_type a;
        mat::Solid3D::stress_type b;
        mat::SpaceTangent<mat::Solid3D> D_a;
        mat::SpaceTangent<mat::Solid3D> D_b;
        for (std::size_t s = 30; s < 45; ++s) {
            (void)points.commit(0, path[s]);
        }
        (void)points.respond(0, path[50], a, &D_a);
        REQUIRE(points.take_history(accepted));

        std::size_t num_different = 0;
        for (std::size_t s = 30; s < path.size(); ++s) {
            (void)points.respond(0, path[s], a, &D_a);
            (void)copy.respond(0, path[s], b, &D_b);
            num_different += same_bits(a, b) && D_a == D_b ? 0U : 1U;
            (void)points.commit(0, path[s]);
            (void)copy.commit(0, path[s]);
        }
        CHECK(num_different == 0);
    }
}

TEST_CASE("the history of a section is that of its fibers")
{
    const Material<mat::Uniaxial> steel = Material{weak}.with(
        mat::Envelope{mat::StrainLimit{.tension = 2.1e-3, .compression = 2.1e-3}});
    const Material<mat::Uniaxial> concrete{mat::KentPark{{.fc = 30.0}}};
    const Material<mat::Uniaxial> elastic{mat::LinearElastic1D{30000.0}};
    std::vector<mat::SectionFiber<mat::AxialFibers>> fibers;
    for (int i = 0; i < 10; ++i) {
        const double y = 0.02 * i - 0.09;
        fibers.push_back({.place = {.y = y, .z = 0.0, .area = 4.0e-3},
                          .material = i % 5 == 0 ? steel : (i == 4 ? elastic : concrete)});
    }
    using Layout = mat::SectionLayout<mat::EulerBernoulli2D, mat::ShearTorsion, mat::AxialFibers>;
    const Layout layout{mat::ShearTorsion{.G = 12500.0, .J = 5.0e-4}, fibers};
    const Material section{layout};

    const auto path = cyclic_path<mat::EulerBernoulli2D>(-0.002, 0.03, 80);
    CHECK(count_differences(section, path) == 0);

    auto points = section.points(2);
    for (const auto& e : path) {
        (void)points.commit(0, e);
        (void)points.commit(1, e);
    }
    CHECK(points.demand(0) > 0.0);
    const mat::History history = points.history();
    CHECK(history.num_points() == 2);
    auto fresh = section.points(2);
    REQUIRE(fresh.take_history(history));
    CHECK(fresh.demand(0) == points.demand(0));
    CHECK(same_bits(fresh.stress(1, path[7]), points.stress(1, path[7])));

    // Sections with another number of fibers of a material do not take it.
    fibers.pop_back();
    auto fewer = Material{Layout{mat::ShearTorsion{.G = 12500.0, .J = 5.0e-4}, fibers}}.points(2);
    CHECK_FALSE(fewer.take_history(history));
    CHECK(fewer.demand(0) == 0.0);
}

TEST_CASE("points of different materials give one history")
{
    const std::vector<Material<mat::Uniaxial>> materials{
        Material{weak}, Material{mat::KentPark{{.fc = 30.0}}},
        Material{Softening<ListedExtremes>{}}.with(Life{.cycles = 4.0})};
    auto points = fall_n::mixed_points(materials);
    for (std::size_t i = 0; i < 3; ++i) {
        (void)points.commit(i, strain(-1.0e-3));
        (void)points.commit(i, strain(5.0e-4));
    }
    util::ByteWriter out;
    points.history().write(out);

    auto resumed = fall_n::mixed_points(materials);
    mat::History history = resumed.history();
    util::ByteReader in{out.bytes()};
    history.read(in);
    REQUIRE(resumed.take_history(history));
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(same_bits(resumed.stress(i, strain(-2.0e-4)), points.stress(i, strain(-2.0e-4))));
    }
    CHECK(resumed.demand(2) == 0.5);
}

TEST_CASE("a history is filled again in the memory that it has")
{
    auto points = mat::PointBlock<mat::MenegottoPinto>{weak, 8};
    auto history = points.history();
    const auto* const memory = history.variables.data();
    (void)points.commit(3, strain(4.0e-3));
    points.history(history);
    CHECK(history.variables.data() == memory);
    CHECK(history.variables[3] == points.variables(3));

    // Behind the erased type the values stay where they were, also in an assignment.
    using Kept = mat::PointBlock<mat::MenegottoPinto>::history_type;
    mat::Block<mat::Uniaxial> block{points};
    mat::History erased = block.history();
    const auto* const place = erased.find<Kept>();
    REQUIRE(place != nullptr);
    const auto* const values = place->variables.data();
    (void)block.commit(5, strain(-4.0e-3));
    block.history(erased);
    CHECK(erased.find<Kept>() == place);
    CHECK(erased.find<Kept>()->variables.data() == values);
    const mat::History other = block.history();
    erased = other;
    CHECK(erased.find<Kept>()->variables.data() == values);

    // A copy is independent.
    const mat::History copy = erased;
    (void)block.commit(5, strain(0.0));
    block.history(erased);
    CHECK(copy.find<Kept>()->variables[5] == other.find<Kept>()->variables[5]);
    CHECK_FALSE(copy.find<Kept>()->variables[5] == erased.find<Kept>()->variables[5]);
}

TEST_CASE("a run resumed from the bytes gives the bits of the run that did not stop")
{
    const mat::Envelope yield{mat::StrainLimit{.tension = 2.1e-3, .compression = 2.1e-3}};
    const auto uniaxial = cyclic_path<mat::Uniaxial>(-0.01, 0.02, 120);
    CHECK(count_differences(Material{weak}.with(yield).with(Life{}), uniaxial) == 0);
    CHECK(count_differences(Material{mat::KentPark{{.fc = 30.0, .ft = 3.0}}},
                            cyclic_path<mat::Uniaxial>(-0.01, 0.0006, 120)) == 0);
    CHECK(count_differences(Material{Softening<ListedExtremes>{}}, uniaxial) == 0);
    CHECK(count_differences(Material{mat::LinearElastic1D{200000.0}}, uniaxial) == 0);

    const auto solid = cyclic_path<mat::Solid3D>(-0.0015, 0.0004, 80);
    const mat::PlasticityParameters metal{.E = 200000.0, .nu = 0.3, .sigma_y = 50.0, .H = 2000.0};
    const mat::CrackBandParameters band{
        .fc = 30.0, .E = 30000.0, .nu = 0.20, .ft = 2.0, .Gf = 0.06, .band_width = 100.0};
    CHECK(count_differences(Material{mat::J2Plasticity<mat::Solid3D>{metal}}, solid) == 0);
    CHECK(count_differences(Material{mat::KoBathe3D{30.0}}, solid) == 0);
    CHECK(count_differences(Material{mat::CyclicCrackBand3D{band}}, solid) == 0);
    CHECK(count_differences(Material{mat::FixedCrackBand3D{band}}, solid) == 0);
    CHECK(count_differences(
              Material{mat::KoBathePlaneStress{30.0}},
              cyclic_path<mat::KoBathePlaneStress::space_type>(-0.0015, 0.0003, 30)) == 0);
}

TEST_CASE("a law without a list of its fields works in memory and names itself for the bytes")
{
    auto points = Material{Softening<Extremes>{}}.with(Life{}).points(2);
    (void)points.commit(0, strain(0.2));
    const mat::History history = points.history();
    auto others = Material{Softening<Extremes>{.E = 50.0}}.with(Life{}).points(2);
    REQUIRE(others.take_history(history));
    CHECK(others.variables_ref(0).as<Extremes>().strain[0] == 0.2);

    // The question is answered before anything is written, and the error names the law.
    CHECK(history.unwritable_law().find("Softening") != std::string_view::npos);
    util::ByteWriter out;
    const auto [kind, text] = error_of([&] { history.write(out); });
    CHECK(kind == ErrorKind::usage);
    CHECK(text.find("Softening") != std::string::npos);
    CHECK(text.find("each_variable") != std::string::npos);
    CHECK(out.bytes().empty());
}

TEST_CASE("bytes of other points are refused")
{
    auto points = Material{weak}.points(2);
    util::ByteWriter out;
    points.history().write(out);

    const auto read_as = [&](mat::History form, std::span<const std::byte> bytes) {
        return error_of([&] {
                   util::ByteReader in{bytes};
                   form.read(in);
               })
            .first;
    };
    CHECK(read_as(Material{weak}.points(3).history(), out.bytes()) == ErrorKind::io);
    CHECK(read_as(Material{mat::KentPark{{.fc = 30.0}}}.points(2).history(), out.bytes()) ==
          ErrorKind::io);
    CHECK(read_as(points.history(), out.bytes().first(out.bytes().size() - 1)) == ErrorKind::io);
    CHECK(read_as(mat::History{}, out.bytes()) == ErrorKind::usage);
    // The right points read them: no error, which error_of reports as a kind that nothing throws.
    CHECK(read_as(points.history(), out.bytes()) == ErrorKind::domain);
}

TEST_CASE("a point on its own gives the history of a set of one point")
{
    const mat::Envelope yield{mat::StrainLimit{.tension = 2.0e-3, .compression = 2.0e-3}};
    const auto path = cyclic_path<mat::Uniaxial>(-0.01, 0.02, 40);
    const Material material = Material{weak}.with(yield).with(Life{.cycles = 100.0});
    auto point = material.point();
    for (std::size_t s = 0; s < 20; ++s) {
        (void)point.commit(path[s]);
    }
    util::ByteWriter out;
    point.history().write(out);

    // The bytes resume another point, which keeps its strain until it is given one.
    auto resumed = material.point();
    mat::History read = resumed.history();
    util::ByteReader in{out.bytes()};
    read.read(in);
    REQUIRE(resumed.can_take_history(read));
    REQUIRE(resumed.take_history(read));
    CHECK(resumed.demand() == point.demand());
    CHECK(same_bits(resumed.strain(), strain(0.0)));
    resumed.set_strain(point.strain());
    for (std::size_t s = 20; s < path.size(); ++s) {
        (void)point.commit(path[s]);
        (void)resumed.commit(path[s]);
        CHECK(same_bits(resumed.stress(path[s]), point.stress(path[s])));
        CHECK(resumed.demand() == point.demand());
    }

    // A set of one point takes it, and a set of two does not.
    auto one = material.points(1);
    REQUIRE(one.take_history(point.history()));
    CHECK(one.demand(0) == point.demand());
    CHECK_FALSE(point.take_history(material.points(2).history()));
    CHECK_FALSE(point.take_history(Material{weak}.point().history()));

    // With the law in the type, the history has the variables by their type.
    auto typed = mat::LawMaterial{weak}.point();
    (void)typed.commit(strain(6.0e-3));
    auto other = mat::LawMaterial{strong}.point();
    REQUIRE(other.take_history(typed.history()));
    CHECK(other.variables() == typed.variables());
    CHECK(typed.history().variables.front() == typed.variables());
}

TEST_CASE("a set of points without a history gives an empty one")
{
    mat::Block<mat::Uniaxial> block{ForeignPoints{mat::PointBlock<mat::MenegottoPinto>{weak, 2}}};
    CHECK_FALSE(static_cast<bool>(block.history()));
    CHECK(block.history().num_points() == 0);
    CHECK_FALSE(block.take_history(block.history()));

    // A criterion over such points does not hide that a part is missing.
    mat::Block<mat::Uniaxial> followed{mat::CriterionPoints{block, Life{}}};
    (void)followed.commit(0, strain(1.0e-3));
    CHECK_FALSE(static_cast<bool>(followed.history()));
    CHECK_FALSE(followed.take_history(followed.history()));
    CHECK(followed.demand(0) == 0.1);
}
