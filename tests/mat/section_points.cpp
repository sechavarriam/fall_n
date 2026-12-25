// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the fiber section as a material of a beam space. Its response has the bits of
// mat::FiberSection for the same fibers along a cyclic path, its fibers are evaluated once per
// trial, and its sections have the value semantics of any material point.

#include <cmath>
#include <concepts>
#include <cstddef>
#include <memory>
#include <vector>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>

namespace {

using namespace fall_n;

const mat::KentPark cover{{.fc = 30.0}};
const mat::KentPark core{
    {.fc = 30.0, .rho_s = 0.015, .fy_hoop = 420.0, .h_core = 0.19, .s_hoop = 0.08}};
const mat::MenegottoPinto bar{{.E = 200000.0, .fy = 420.0, .b = 0.01}};
const mat::ShearTorsion closure{.G = 12500.0, .J = 5.0e-4};

static_assert(mat::TypedMaterial<mat::SectionLayout<mat::Timoshenko3D>>);
static_assert(std::same_as<mat::PointsOf<mat::SectionLayout<mat::Timoshenko3D>>,
                           mat::SectionPoints<mat::Timoshenko3D>>);

/// Fibers of a square column in an order that mixes the materials.
template <class AddFiber>
void place_fibers(AddFiber add)
{
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            const mat::FiberPosition at{.y = 0.03125 * i - 0.109375, .z = 0.03125 * j - 0.109375};
            const bool inside = i > 0 && i < 7 && j > 0 && j < 7;
            add(at, 0.03125 * 0.03125, inside ? 1 : 0);
            if ((i == 1 || i == 6) && (j == 1 || j == 6)) {
                add(at, 2.01e-4, 2);
            }
        }
    }
}

template <class Space>
std::vector<typename Space::strain_type> cyclic_path()
{
    constexpr auto n = static_cast<int>(Space::strain_type::num_components);
    std::vector<typename Space::strain_type> path(1);
    for (int step = 1; step <= 160; ++step) {
        const double t = 0.05 * step;
        Eigen::Vector<double, n> e = Eigen::Vector<double, n>::Zero();
        e[0] = -2.0e-4 + 5.0e-5 * std::sin(3.0 * t);
        e[1] = 0.012 * t * std::sin(2.0 * t);
        if constexpr (n > 2) {
            e[2] = 0.006 * t * std::cos(1.3 * t);
        }
        if constexpr (n == 6) {
            e[3] = 1.0e-4 * t;
            e[4] = -2.0e-4 * std::sin(t);
            e[5] = 1.0e-3 * std::cos(t);
        }
        path.emplace_back().set_components(e);
    }
    return path;
}

template <class Space>
struct Pair {
    mat::FiberSection<Space> section{closure};
    std::vector<mat::SectionFiber> fibers;

    Pair()
    {
        const std::vector<mat::Prototype<mat::Uniaxial>> materials{
            mat::Prototype{cover}, mat::Prototype{core}, mat::Prototype{bar}};
        const std::vector<Material<mat::Uniaxial>> handles{Material<mat::Uniaxial>{cover},
                                                           Material<mat::Uniaxial>{core},
                                                           Material<mat::Uniaxial>{bar}};
        place_fibers([&](mat::FiberPosition at, double area, std::size_t m) {
            section.add_fiber({at, area, handles[m]});
            fibers.push_back({.position = at, .area = area, .material = materials[m]});
        });
    }
};

/// Whether two strains or resultants are equal, component by component.
template <class Measure>
bool same(const Measure& a, const Measure& b)
{
    for (std::size_t i = 0; i < Measure::num_components; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

template <class Space>
void compare_sections()
{
    Pair<Space> pair;
    const mat::SectionLayout<Space> layout{closure, pair.fibers};
    CHECK(layout.num_materials() == 3);
    CHECK(layout.area() == pair.section.area());
    const mat::Prototype column{layout};
    auto point = column.point();
    CHECK(column.initial_tangent() == pair.section.initial_tangent());

    std::size_t num_different = 0;
    const auto path = cyclic_path<Space>();
    for (std::size_t step = 0; step < path.size(); ++step) {
        const auto& e = path[step];
        const auto s = pair.section.stress(e);
        const auto D = pair.section.tangent(e);
        typename Space::stress_type trial;
        mat::SpaceTangent<Space> with_response;
        mat::SpaceTangent<Space> linearized;
        (void)point.respond(path[path.size() - 1 - step], trial);
        (void)point.respond(e, trial, &with_response);
        (void)point.linearize(e, linearized);
        const bool equal = same(trial, s) && with_response == D && linearized == D &&
                           same(point.stress(e), s) && point.tangent(e) == D;
        num_different += equal ? 0U : 1U;
        pair.section.commit(e);
        (void)point.commit(e);
    }
    CHECK(num_different == 0);
    CHECK(same(point.strain(), path.back()));
}

/// Elastic fiber that counts its evaluations outside itself.
struct CountedSpring {
    using space_type = mat::Uniaxial;
    using variables_type = double;
    using trial_data_type = double;
    std::shared_ptr<int> num_responses{std::make_shared<int>(0)};

    mat::LawStatus respond(const mat::LawInput<CountedSpring>& in,
                           mat::LawOutput<CountedSpring>& out) const
    {
        ++*num_responses;
        out.stress.set_components(100.0 * in.strain[0]);
        out.variables = in.variables + 1.0;
        out.trial_data = 100.0;
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = 100.0;
        }
        return mat::LawStatus::solved;
    }
    void linearize(const mat::LawInput<CountedSpring>&,
                   const mat::LawTrial<CountedSpring>& trial,
                   mat::SpaceTangent<mat::Uniaxial>& tangent) const
    {
        tangent(0, 0) = trial.trial_data;
    }
};

/// Modulus that a fiber takes from its place in the section.
struct Modulus {
    double value{1.0};
    bool operator==(const Modulus&) const = default;
};
struct GradedSpring {
    using space_type = mat::Uniaxial;
    using host_context_type = Modulus;

    mat::LawStatus respond(const mat::LawInput<GradedSpring>& in,
                           mat::LawOutput<GradedSpring>& out) const
    {
        out.stress.set_components(in.host_context.value * in.strain[0]);
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = in.host_context.value;
        }
        return mat::LawStatus::solved;
    }
    [[nodiscard]] Modulus neutral_host_context() const { return {}; }
};

struct Beam {
    double length{0.0};
};

mat::BeamStrain<2, 2> plane_strain(double axial, double curvature)
{
    mat::BeamStrain<2, 2> e;
    e.set_components(Eigen::Vector2d{axial, curvature});
    return e;
}

} // namespace

TEST_CASE("the section has the bits of FiberSection in every beam space")
{
    compare_sections<mat::Timoshenko3D>();
    compare_sections<mat::Timoshenko2D>();
    compare_sections<mat::EulerBernoulli2D>();
}

TEST_CASE("each fiber is evaluated once in a trial with its tangent and its commit")
{
    const CountedSpring spring;
    const mat::Prototype material{spring};
    std::vector<mat::SectionFiber> fibers;
    for (int i = 0; i < 10; ++i) {
        fibers.push_back({.position = {.y = 0.1 * i}, .area = 1.0, .material = material});
    }
    const mat::Prototype section{mat::SectionLayout<mat::EulerBernoulli2D>{closure, fibers}};
    auto point = section.point();
    const auto e = plane_strain(1.0e-3, 2.0e-2);
    mat::BeamResultants<2> s;
    mat::SpaceTangent<mat::EulerBernoulli2D> D;
    const int before = *spring.num_responses;
    (void)point.respond(e, s);
    (void)point.linearize(e, D);
    (void)point.commit(e);
    CHECK(*spring.num_responses == before + 10);
}

TEST_CASE("the sections of a host are independent and restore as values")
{
    const Pair<mat::EulerBernoulli2D> pair;
    const mat::SectionLayout<mat::EulerBernoulli2D> layout{closure, pair.fibers};
    auto sections = layout.points(3, mat::AnyRef{});
    const auto e = plane_strain(-1.0e-3, 0.05);
    (void)sections.commit(1, e);
    CHECK(sections.strain(1)[1] == 0.05);
    CHECK(sections.strain(0)[1] == 0.0);
    const auto virgin = layout.points(1, mat::AnyRef{});
    CHECK(same(sections.stress(0, e), virgin.stress(0, e)));
    CHECK(same(sections.stress(2, e), virgin.stress(0, e)));

    const auto saved = sections;
    const auto next = plane_strain(-1.0e-3, -0.04);
    (void)sections.commit(1, next);
    const auto after = sections.stress(1, e);
    sections = saved;
    (void)sections.commit(1, next);
    CHECK(same(sections.stress(1, e), after));

    // The variables of one fiber can be read and replaced.
    const auto& alpha = sections.fiber_variables(1, 0).as<mat::KentParkState>();
    CHECK(alpha.eps_committed != 0.0);
    sections.set_fiber_variables(1, 0, mat::AnyRef::from(mat::KentParkState{}));
    CHECK(sections.fiber_variables(1, 0).as<mat::KentParkState>() == mat::KentParkState{});
    CHECK_THROWS_AS(sections.set_variables(0, mat::AnyRef{}), Error);
}

TEST_CASE("the context of a fiber can come from its place and from the host of the section")
{
    const mat::Prototype graded{GradedSpring{}, [](const mat::HostPoint& at) {
                                    const auto& host = at.host<mat::FiberHost>();
                                    const double length = host.section_host.as<Beam>().length;
                                    return Modulus{host.fiber(at).position.y * length +
                                                   static_cast<double>(host.station(at))};
                                }};
    const mat::Prototype rigid{CountedSpring{}};
    std::vector<mat::SectionFiber> fibers{
        {.position = {.y = 1.0}, .area = 1.0, .material = rigid},
        {.position = {.y = 2.0}, .area = 1.0, .material = graded},
        {.position = {.y = 5.0}, .area = 1.0, .material = graded},
    };
    const mat::SectionLayout<mat::EulerBernoulli2D> layout{closure, fibers};
    const Beam beam{.length = 10.0};
    const auto sections = layout.points(2, mat::AnyRef::from(beam));
    const auto e = plane_strain(1.0, 0.0);
    CHECK(sections.stress(0, e)[0] == 100.0 + 20.0 + 50.0);
    CHECK(sections.stress(1, e)[0] == 100.0 + 21.0 + 51.0);
}
