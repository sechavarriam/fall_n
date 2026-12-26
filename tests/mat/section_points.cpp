// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests the fiber section as a material of the space of its resultants. With axial fibers and
// the closure of shear and torsion, the fibers that share a material are evaluated together and
// the response has the bits of the same fibers evaluated one by one along a cyclic path, its
// fibers are evaluated once per trial, and its sections have the value semantics of any material
// point. A section takes several families of fibers, each with
// its map and the space of its fibers, and a layered shell with smeared bars is written here as
// user code writes it.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <memory>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/SectionPoints.hh>

namespace {

using namespace fall_n;

const mat::KentPark cover{{.fc = 30.0}};
const mat::KentPark core{
    {.fc = 30.0, .rho_s = 0.015, .fy_hoop = 420.0, .h_core = 0.19, .s_hoop = 0.08}};
const mat::MenegottoPinto bar{{.E = 200000.0, .fy = 420.0, .b = 0.01}};
const mat::ShearTorsion closure{.G = 12500.0, .J = 5.0e-4};

/// The fiber section of a beam: one family of axial fibers and the closure of shear and torsion.
template <class Space>
using BeamSection = mat::SectionLayout<Space, mat::ShearTorsion, mat::AxialFibers>;
using AxialFiber = mat::SectionFiber<mat::AxialFibers>;

static_assert(mat::TypedMaterial<BeamSection<mat::Timoshenko3D>>);
static_assert(
    std::same_as<mat::PointsOf<BeamSection<mat::Timoshenko3D>>,
                 mat::SectionPoints<mat::Timoshenko3D, mat::ShearTorsion, mat::AxialFibers>>);

// The map and the closure of a beam serve its three spaces and no other.
static_assert(mat::FiberMap<mat::AxialFibers, mat::Timoshenko3D>);
static_assert(mat::FiberMap<mat::AxialFibers, mat::Timoshenko2D>);
static_assert(mat::FiberMap<mat::AxialFibers, mat::EulerBernoulli2D>);
static_assert(!mat::FiberMap<mat::AxialFibers, mat::Shell3D>);
static_assert(!mat::FiberMap<mat::ShearTorsion, mat::Timoshenko3D>);
static_assert(mat::SectionClosure<mat::ShearTorsion, mat::Timoshenko3D>);
static_assert(mat::SectionClosure<mat::ShearTorsion, mat::EulerBernoulli2D>);
static_assert(!mat::SectionClosure<mat::ShearTorsion, mat::Shell3D>);
static_assert(mat::SectionClosure<mat::NoClosure, mat::Shell3D>);
static_assert(!mat::SectionClosure<mat::AxialFibers, mat::Timoshenko3D>);

/// Fibers of a square column in an order that mixes the materials.
template <class AddFiber>
void place_fibers(AddFiber add)
{
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            const double y = 0.03125 * i - 0.109375;
            const double z = 0.03125 * j - 0.109375;
            const bool inside = i > 0 && i < 7 && j > 0 && j < 7;
            add(mat::AxialPlace{.y = y, .z = z, .area = 0.03125 * 0.03125}, inside ? 1 : 0);
            if ((i == 1 || i == 6) && (j == 1 || j == 6)) {
                add(mat::AxialPlace{.y = y, .z = z, .area = 2.01e-4}, 2);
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

/// The fibers of the column sharing three materials, and the same fibers each with a material
/// of its own, which a section evaluates one by one.
struct ColumnFibers {
    std::vector<AxialFiber> fibers;
    std::vector<AxialFiber> apart;

    ColumnFibers()
    {
        const std::vector<Material<mat::Uniaxial>> materials{Material{cover}, Material{core},
                                                             Material{bar}};
        place_fibers([&](mat::AxialPlace at, std::size_t m) {
            fibers.push_back({.place = at, .material = materials[m]});
            apart.push_back({.place = at,
                             .material = m == 0   ? Material<mat::Uniaxial>{cover}
                                         : m == 1 ? Material<mat::Uniaxial>{core}
                                                  : Material<mat::Uniaxial>{bar}});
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

/// Compares the section that evaluates its fibers by materials with the one that evaluates them
/// one by one, bit by bit along a cyclic path.
template <class Space>
void compare_sections()
{
    const ColumnFibers column;
    const BeamSection<Space> layout{closure, column.fibers};
    const BeamSection<Space> one_by_one{closure, column.apart};
    CHECK(layout.num_materials() == 3);
    CHECK(one_by_one.num_materials() == column.apart.size());
    CHECK(layout.measure() == one_by_one.measure());
    CHECK(layout.initial_tangent() == one_by_one.initial_tangent());
    auto point = Material{layout}.point();
    auto reference = one_by_one.points(1, mat::AnyRef{});

    std::size_t num_different = 0;
    const auto path = cyclic_path<Space>();
    for (std::size_t step = 0; step < path.size(); ++step) {
        const auto& e = path[step];
        const auto s = reference.stress(0, e);
        const auto D = reference.tangent(0, e);
        typename Space::stress_type trial;
        mat::SpaceTangent<Space> with_response;
        mat::SpaceTangent<Space> linearized;
        (void)point.respond(path[path.size() - 1 - step], trial);
        (void)point.respond(e, trial, &with_response);
        (void)point.linearize(e, linearized);
        const bool equal = same(trial, s) && with_response == D && linearized == D &&
                           same(point.stress(e), s) && point.tangent(e) == D;
        num_different += equal ? 0U : 1U;
        (void)reference.commit(0, e);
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

// A layered shell, as user code writes it: a law in plane stress, the map of the layers, the map
// of the bars smeared in a plane and the closure of the transverse shear. None is in the library.

/// Isotropic elastic law in plane stress.
struct PlaneStressElastic {
    using space_type = mat::Plane2D;
    double E{30000.0};
    double nu{0.2};

    [[nodiscard]] mat::SpaceTangent<mat::Plane2D> matrix() const
    {
        const double c = E / (1.0 - nu * nu);
        mat::SpaceTangent<mat::Plane2D> C = mat::SpaceTangent<mat::Plane2D>::Zero();
        C(0, 0) = c;
        C(0, 1) = c * nu;
        C(1, 0) = c * nu;
        C(1, 1) = c;
        C(2, 2) = c * (1.0 - nu) / 2.0;
        return C;
    }

    mat::LawStatus respond(const mat::LawInput<PlaneStressElastic>& in,
                           mat::LawOutput<PlaneStressElastic>& out) const
    {
        const auto C = matrix();
        const Eigen::Vector3d k{in.strain[0], in.strain[1], in.strain[2]};
        const Eigen::Vector3d stress = C * k;
        out.stress.set_components(stress);
        if (out.tangent != nullptr) {
            *out.tangent = C;
        }
        return mat::LawStatus::solved;
    }
};

/// Strain of the plane at the height z of a shell, ε_m + z κ.
Eigen::Vector3d plane_at(const mat::ShellStrain<8, 3>& e, double z)
{
    return {e[0] + z * e[3], e[1] + z * e[4], e[2] + z * e[5]};
}

/// Adds a 3 × 3 tangent at the height z to the membrane and bending blocks of a shell.
void add_plane_tangent(const Eigen::Matrix3d& C, double z, mat::SpaceTangent<mat::Shell3D>& D)
{
    D.block<3, 3>(0, 0) += C;
    D.block<3, 3>(0, 3) += z * C;
    D.block<3, 3>(3, 0) += z * C;
    D.block<3, 3>(3, 3) += z * z * C;
}

struct LayerPlace {
    double z{0.0};
    double thickness{0.0};
};

/// Layers through the thickness of a shell, each in plane stress.
struct Layers {
    using fiber_space_type = mat::Plane2D;
    using place_type = LayerPlace;

    [[nodiscard]] mat::Strain<3> strain(const LayerPlace& at, const mat::ShellStrain<8, 3>& e) const
    {
        mat::Strain<3> k;
        k.set_components(plane_at(e, at.z));
        return k;
    }
    [[nodiscard]] double measure(const LayerPlace& at) const noexcept { return at.thickness; }
    void add_stress(const LayerPlace& at,
                    const mat::Stress<3>& stress,
                    Eigen::Vector<double, 8>& s) const
    {
        const Eigen::Vector3d force =
            at.thickness * Eigen::Vector3d{stress[0], stress[1], stress[2]};
        s.head<3>() += force;
        s.segment<3>(3) += at.z * force;
    }
    void add_tangent(const LayerPlace& at,
                     const mat::SpaceTangent<mat::Plane2D>& C,
                     mat::SpaceTangent<mat::Shell3D>& D) const
    {
        add_plane_tangent(at.thickness * C, at.z, D);
    }
};

struct BarLayer {
    double z{0.0};
    double area{0.0}; ///< area of steel per unit width
    double angle{0.0};
};

/// Bars smeared in a plane of a shell, in uniaxial stress along their direction:
/// ε_s = nᵀ (ε_m + z κ) with n = (c², s², c s).
struct SmearedBars {
    using fiber_space_type = mat::Uniaxial;
    using place_type = BarLayer;

    [[nodiscard]] static Eigen::Vector3d direction(const BarLayer& at)
    {
        const double c = std::cos(at.angle);
        const double s = std::sin(at.angle);
        return {c * c, s * s, c * s};
    }
    [[nodiscard]] mat::Strain<1> strain(const BarLayer& at, const mat::ShellStrain<8, 3>& e) const
    {
        mat::Strain<1> k;
        k.set_components(direction(at).dot(plane_at(e, at.z)));
        return k;
    }
    /// A bar adds nothing to the thickness that the closure reads.
    [[nodiscard]] double measure(const BarLayer&) const noexcept { return 0.0; }
    void
    add_stress(const BarLayer& at, const mat::Stress<1>& stress, Eigen::Vector<double, 8>& s) const
    {
        const Eigen::Vector3d force = at.area * stress.components() * direction(at);
        s.head<3>() += force;
        s.segment<3>(3) += at.z * force;
    }
    void add_tangent(const BarLayer& at,
                     const mat::SpaceTangent<mat::Uniaxial>& Et,
                     mat::SpaceTangent<mat::Shell3D>& D) const
    {
        const Eigen::Vector3d n = direction(at);
        add_plane_tangent(at.area * Et(0, 0) * n * n.transpose(), at.z, D);
    }
};

/// Elastic transverse shear of a shell, k G t.
struct TransverseShear {
    double G{0.0};
    double k{5.0 / 6.0};

    void complete_stress(const mat::ShellStrain<8, 3>& e,
                         double thickness,
                         Eigen::Vector<double, 8>& s) const
    {
        s[6] = k * G * thickness * e[6];
        s[7] = k * G * thickness * e[7];
    }
    void complete_tangent(double thickness, mat::SpaceTangent<mat::Shell3D>& D) const
    {
        D(6, 6) = k * G * thickness;
        D(7, 7) = k * G * thickness;
    }
};

/// Whether two named records of fields export the same fields with the same values.
bool same_fields(const mat::FieldSnapshot& a, const mat::FieldSnapshot& b)
{
    mat::FieldSink in_a;
    mat::FieldSink in_b;
    mat::fields(a, in_a);
    mat::fields(b, in_b);
    if (in_a.num_fields() != in_b.num_fields()) {
        return false;
    }
    for (std::size_t i = 0; i < in_a.num_fields(); ++i) {
        const auto field_a = in_a.field(i);
        const auto field_b = in_b.field(i);
        if (field_a.name != field_b.name || !std::ranges::equal(field_a.values, field_b.values)) {
            return false;
        }
    }
    return true;
}

/// Whether two section snapshots have the same beam properties and the same fiber samples.
bool same_snapshot(const mat::SectionSnapshot& a, const mat::SectionSnapshot& b)
{
    if (a.has_beam() != b.has_beam() || a.has_shell() != b.has_shell() ||
        a.fibers.size() != b.fibers.size()) {
        return false;
    }
    if (a.has_beam()) {
        const auto& p = *a.beam;
        const auto& q = *b.beam;
        if (p.young_modulus != q.young_modulus || p.shear_modulus != q.shear_modulus ||
            p.area != q.area || p.inertia_y != q.inertia_y || p.inertia_z != q.inertia_z ||
            p.torsion_constant != q.torsion_constant || p.shear_factor_y != q.shear_factor_y ||
            p.shear_factor_z != q.shear_factor_z) {
            return false;
        }
    }
    for (std::size_t f = 0; f < a.fibers.size(); ++f) {
        const auto& p = a.fibers[f];
        const auto& q = b.fibers[f];
        if (p.fiber_index != q.fiber_index || p.y != q.y || p.z != q.z || p.area != q.area ||
            p.role != q.role || p.strain_xx != q.strain_xx || p.stress_xx != q.stress_xx ||
            p.tangent_xx != q.tangent_xx || !same_fields(p.fields, q.fields)) {
            return false;
        }
    }
    return true;
}

static_assert(mat::FiberMap<Layers, mat::Shell3D>);
static_assert(mat::FiberMap<SmearedBars, mat::Shell3D>);
static_assert(!mat::FiberMap<Layers, mat::Timoshenko3D>);
static_assert(mat::SectionClosure<TransverseShear, mat::Shell3D>);
static_assert(!mat::SectionClosure<TransverseShear, mat::Timoshenko3D>);

} // namespace

TEST_CASE("fibers evaluated by materials give the bits of fibers evaluated one by one")
{
    compare_sections<mat::Timoshenko3D>();
    compare_sections<mat::Timoshenko2D>();
    compare_sections<mat::EulerBernoulli2D>();
}

TEST_CASE("each fiber is evaluated once in a trial with its tangent and its commit")
{
    const CountedSpring spring;
    const Material material{spring};
    std::vector<AxialFiber> fibers;
    for (int i = 0; i < 10; ++i) {
        fibers.push_back({.place = {.y = 0.1 * i, .area = 1.0}, .material = material});
    }
    const Material section{BeamSection<mat::EulerBernoulli2D>{closure, fibers}};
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
    const ColumnFibers column;
    const BeamSection<mat::EulerBernoulli2D> layout{closure, column.fibers};
    auto sections = layout.points(3, mat::AnyRef{});
    const auto e = plane_strain(-1.0e-3, 0.05);
    (void)sections.commit(1, e);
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
    const auto& alpha = sections.fiber_variables(1, 0).as<mat::KentParkVariables>();
    CHECK(alpha.eps_committed != 0.0);
    sections.set_fiber_variables(1, 0, mat::AnyRef::from(mat::KentParkVariables{}));
    CHECK(sections.fiber_variables(1, 0).as<mat::KentParkVariables>() == mat::KentParkVariables{});
    CHECK_THROWS_AS(sections.set_variables(0, mat::AnyRef{}), Error);
}

TEST_CASE("the context of a fiber can come from its place and from the host of the section")
{
    const Material graded{GradedSpring{}, [](const mat::HostPoint& at) {
                              const auto& host = at.host<mat::FiberHost<mat::AxialFibers>>();
                              const double length = host.section_host.as<Beam>().length;
                              return Modulus{host.fiber(at).place.y * length +
                                             static_cast<double>(host.station(at))};
                          }};
    const Material rigid{CountedSpring{}};
    std::vector<AxialFiber> fibers{
        {.place = {.y = 1.0, .area = 1.0}, .material = rigid},
        {.place = {.y = 2.0, .area = 1.0}, .material = graded},
        {.place = {.y = 5.0, .area = 1.0}, .material = graded},
    };
    const BeamSection<mat::EulerBernoulli2D> layout{closure, fibers};
    const Beam beam{.length = 10.0};
    const auto sections = layout.points(2, mat::AnyRef::from(beam));
    const auto e = plane_strain(1.0, 0.0);
    CHECK(sections.stress(0, e)[0] == 100.0 + 20.0 + 50.0);
    CHECK(sections.stress(1, e)[0] == 100.0 + 21.0 + 51.0);
}

TEST_CASE("two families give the bits of one when the sums keep their order")
{
    using Space = mat::Timoshenko3D;
    const Material concrete{core};
    const Material steel{bar};
    std::vector<AxialFiber> concrete_fibers;
    std::vector<AxialFiber> bars;
    place_fibers([&](mat::AxialPlace place, std::size_t m) {
        if (m == 2) {
            bars.push_back({.place = place, .material = steel, .role = mat::FiberRole::steel});
        } else {
            concrete_fibers.push_back({.place = place, .material = concrete});
        }
    });
    std::vector<AxialFiber> all = concrete_fibers;
    all.insert(all.end(), bars.begin(), bars.end());

    const BeamSection<Space> one{closure, all};
    const mat::SectionLayout<Space, mat::ShearTorsion, mat::AxialFibers, mat::AxialFibers> two{
        closure, concrete_fibers, bars};
    // The factory takes the closure and the maps from its arguments.
    static_assert(
        std::same_as<decltype(mat::make_section<Space>(closure, all)), BeamSection<Space>>);
    static_assert(std::same_as<decltype(mat::make_section<Space>(closure, concrete_fibers, bars)),
                               std::remove_const_t<decltype(two)>>);
    CHECK(mat::make_section<Space>(closure, concrete_fibers, bars).num_materials() == 2);
    CHECK(two.num_fibers() == one.num_fibers());
    CHECK(two.num_materials() == 2);
    CHECK(two.fibers<0>().size() == concrete_fibers.size());
    CHECK(two.fibers<1>().size() == bars.size());
    CHECK(two.measure() == one.measure());
    CHECK(two.initial_tangent() == one.initial_tangent());

    auto single = one.points(1, mat::AnyRef{});
    auto split = two.points(1, mat::AnyRef{});
    std::size_t num_different = 0;
    for (const auto& e : cyclic_path<Space>()) {
        Space::stress_type s_single;
        Space::stress_type s_split;
        mat::SpaceTangent<Space> D_single;
        mat::SpaceTangent<Space> D_split;
        mat::SpaceTangent<Space> L_single;
        mat::SpaceTangent<Space> L_split;
        (void)single.respond(0, e, s_single, &D_single);
        (void)split.respond(0, e, s_split, &D_split);
        (void)single.linearize(0, e, L_single);
        (void)split.linearize(0, e, L_split);
        const bool equal = same(s_single, s_split) && D_single == D_split && L_single == L_split &&
                           same(single.stress(0, e), split.stress(0, e)) &&
                           single.tangent(0, e) == split.tangent(0, e);
        num_different += equal ? 0U : 1U;
        (void)single.commit(0, e);
        (void)split.commit(0, e);
    }
    CHECK(num_different == 0);

    // A fiber keeps its index in the section across the families.
    const std::size_t first_bar = concrete_fibers.size();
    const auto& in_single = single.fiber_variables(0, first_bar).as<mat::MenegottoPintoVariables>();
    const auto& in_split = split.fiber_variables(0, first_bar).as<mat::MenegottoPintoVariables>();
    CHECK(in_single == in_split);
    CHECK(in_split.yielded);
    CHECK(split.fiber_variables(0, first_bar - 1).find<mat::KentParkVariables>() != nullptr);
}

TEST_CASE("a layered shell with smeared bars is a section written outside the library")
{
    const double E = 30000.0;
    const double nu = 0.2;
    const double t = 0.2;
    const int num_layers = 20;
    const Material concrete{PlaneStressElastic{.E = E, .nu = nu}};
    std::vector<mat::SectionFiber<Layers>> layers;
    for (int i = 0; i < num_layers; ++i) {
        layers.push_back(
            {.place = {.z = -0.5 * t + (i + 0.5) * t / num_layers, .thickness = t / num_layers},
             .material = concrete});
    }
    const mat::ElasticShellSection reference{{.E = E, .nu = nu, .t = t}};
    const TransverseShear shear{.G = reference.shear_modulus(), .k = reference.shear_factor()};

    // The layers alone give the elastic shell section, with the bending of the midpoint rule.
    const mat::SectionLayout<mat::Shell3D, TransverseShear, Layers> plain{shear, layers};
    CHECK(plain.measure() == doctest::Approx(t).epsilon(1.0e-13));
    const auto D = plain.initial_tangent();
    const double Dm = reference.membrane_stiffness();
    const double Db = reference.bending_stiffness() * (1.0 - 1.0 / (num_layers * num_layers));
    const double Ds = reference.shear_stiffness();
    CHECK(D(0, 0) == doctest::Approx(Dm).epsilon(1.0e-12));
    CHECK(D(0, 1) == doctest::Approx(Dm * nu).epsilon(1.0e-12));
    CHECK(D(2, 2) == doctest::Approx(Dm * (1.0 - nu) / 2.0).epsilon(1.0e-12));
    CHECK(D(3, 3) == doctest::Approx(Db).epsilon(1.0e-12));
    CHECK(D(4, 3) == doctest::Approx(Db * nu).epsilon(1.0e-12));
    CHECK(D(5, 5) == doctest::Approx(Db * (1.0 - nu) / 2.0).epsilon(1.0e-12));
    CHECK(D(6, 6) == doctest::Approx(Ds).epsilon(1.0e-12));
    CHECK(D(7, 7) == doctest::Approx(Ds).epsilon(1.0e-12));
    CHECK(std::abs(D(0, 3)) < 1.0e-12 * Dm * t);

    // A second family, of bars in uniaxial stress, lives in the same section.
    const Material steel{bar};
    const double z_bar = 0.07;
    const double area = 1.0e-3;
    const std::vector<mat::SectionFiber<SmearedBars>> bars{
        {.place = {.z = z_bar, .area = area}, .material = steel, .role = mat::FiberRole::steel}};
    const mat::SectionLayout<mat::Shell3D, TransverseShear, Layers, SmearedBars> slab{shear, layers,
                                                                                      bars};
    CHECK(slab.num_fibers() == layers.size() + 1);
    CHECK(slab.num_materials() == 2);
    CHECK(slab.measure() == plain.measure());
    const auto D_slab = slab.initial_tangent();
    const double EsA = 200000.0 * area;
    CHECK(D_slab(0, 0) - D(0, 0) == doctest::Approx(EsA).epsilon(1.0e-10));
    CHECK(D_slab(0, 3) - D(0, 3) == doctest::Approx(EsA * z_bar).epsilon(1.0e-10));
    CHECK(D_slab(3, 3) - D(3, 3) == doctest::Approx(EsA * z_bar * z_bar).epsilon(1.0e-10));
    CHECK(D_slab(1, 1) == D(1, 1));

    // It is a material like any other: a point with a trial, its tangent and a commit.
    const Material material{slab};
    auto point = material.point();
    Eigen::Vector<double, 8> components = Eigen::Vector<double, 8>::Zero();
    components[0] = 0.01;
    components[3] = 0.02;
    components[6] = 1.0e-3;
    mat::ShellStrain<8, 3> e;
    e.set_components(components);
    mat::ShellResultants<8> s;
    mat::SpaceTangent<mat::Shell3D> with_response;
    mat::SpaceTangent<mat::Shell3D> linearized;
    CHECK(point.respond(e, s, &with_response) == mat::LawStatus::solved);
    (void)point.linearize(e, linearized);
    CHECK(linearized == with_response);
    CHECK(same(point.stress(e), s));
    CHECK(s[6] == doctest::Approx(Ds * 1.0e-3).epsilon(1.0e-12));
    (void)point.commit(e);
    CHECK(point.tangent(e)(0, 0) < D_slab(0, 0));

    // The history of the bar is read by the index of the fiber in the section.
    auto sections = slab.points(1, mat::AnyRef{});
    (void)sections.commit(0, e);
    CHECK(sections.fiber_variables(0, layers.size()).as<mat::MenegottoPintoVariables>().yielded);
    CHECK(!sections.fiber_variables(0, 0));
}

TEST_CASE("a section behind the type-erased material answers as its typed sections")
{
    using Space = mat::Timoshenko3D;
    const ColumnFibers column;
    const BeamSection<Space> layout{closure, column.fibers};
    const Material erased{layout};
    static_assert(std::same_as<decltype(erased), const Material<Space>>);
    CHECK(erased.initial_tangent() == layout.initial_tangent());

    auto typed = layout.points(1, mat::AnyRef{});
    auto point = erased.point();
    auto loose = layout.point();
    static_assert(std::same_as<decltype(loose),
                               mat::MaterialPoint<Space, mat::PointsOf<BeamSection<Space>>>>);
    auto hosted = erased.points(3);
    const auto path = cyclic_path<Space>();
    CHECK(same(hosted.stress(2, path[40]), typed.stress(0, path[40])));
    CHECK(same_snapshot(hosted.section_snapshot(1, path[40]), typed.section_snapshot(0, path[40])));

    std::size_t num_different = 0;
    for (const auto& e : path) {
        const bool trial =
            same(point.stress(e), typed.stress(0, e)) && point.tangent(e) == typed.tangent(0, e);
        const bool loose_trial =
            same(loose.stress(e), typed.stress(0, e)) && loose.tangent(e) == typed.tangent(0, e);
        (void)typed.commit(0, e);
        (void)point.commit(e);
        (void)loose.commit(e);
        (void)hosted.commit(1, e);
        const bool committed =
            same(point.strain(), e) && same(loose.strain(), e) &&
            same_snapshot(hosted.section_snapshot(1, e), typed.section_snapshot(0, e)) &&
            same_snapshot(loose.section_snapshot(), point.section_snapshot());
        num_different += trial && loose_trial && committed ? 0U : 1U;
    }
    CHECK(num_different == 0);
    CHECK(hosted.section_snapshot(1, path.back()).fibers.size() == column.fibers.size());

    // The state of a section is that of its fibers: the section has none of its own to give
    // or to take.
    CHECK(!point.variables());
    CHECK(!loose.variables());
    CHECK(!loose.takes_variables());
    CHECK(!hosted.takes_variables(1));

    // A copy is an independent section.
    auto copy = point;
    (void)copy.commit(path[3]);
    CHECK(same(point.strain(), path.back()));
    CHECK(same(point.stress(path[7]), typed.stress(0, path[7])));
    CHECK(same(hosted.stress(1, path[7]), typed.stress(0, path[7])));
    CHECK(same(hosted.stress(0, path[7]), layout.points(1, mat::AnyRef{}).stress(0, path[7])));
}

TEST_CASE("a host accepts the trials of all its sections at once, or of none")
{
    const CountedSpring spring;
    const Material material{spring};
    std::vector<AxialFiber> fibers;
    for (int i = 0; i < 10; ++i) {
        fibers.push_back({.place = {.y = 0.1 * i, .area = 1.0}, .material = material});
    }
    const BeamSection<mat::EulerBernoulli2D> layout{closure, fibers};
    auto sections = layout.points(2, mat::AnyRef{});
    CHECK(sections.has_memory());
    const auto e = plane_strain(1.0e-3, 2.0e-2);
    mat::BeamResultants<2> s;

    // One section without a trial: nothing is accepted and nothing changes.
    (void)sections.respond(0, e, s);
    CHECK(!sections.can_promote());
    CHECK(!sections.promote());
    CHECK(sections.fiber_variables(0, 3).as<double>() == 0.0);

    // Both evaluated: accepting them costs no response of a fiber.
    (void)sections.respond(1, e, s);
    const int before = *spring.num_responses;
    CHECK(sections.promote());
    CHECK(*spring.num_responses == before);
    CHECK(sections.fiber_variables(0, 3).as<double>() == 1.0);
    CHECK(sections.fiber_variables(1, 9).as<double>() == 1.0);
    CHECK(!sections.can_promote());

    // The erased block of a host does the same.
    mat::Block<mat::EulerBernoulli2D> block{layout.points(1, mat::AnyRef{})};
    CHECK(block.has_memory());
    CHECK(!block.promote());
    (void)block.respond(0, e, s);
    CHECK(block.can_promote());
    CHECK(block.promote());
    CHECK(*spring.num_responses == before + 10);
}

TEST_CASE("the points of an elastic section law give its properties")
{
    const mat::ElasticSection3D law{{.E = 30000.0,
                                     .G = 12500.0,
                                     .A = 0.16,
                                     .Iy = 2.1e-3,
                                     .Iz = 1.7e-3,
                                     .J = 3.6e-3,
                                     .ky = 5.0 / 6.0,
                                     .kz = 0.8}};
    const auto points = Material{law}.points(2);
    const auto snapshot = points.section_snapshot(1, mat::BeamStrain<6, 3>{});
    REQUIRE(snapshot.has_beam());
    CHECK(snapshot.beam->inertia_y == 2.1e-3);
    CHECK(snapshot.beam->shear_factor_z == 0.8);
    CHECK(same_snapshot(snapshot, points.section_snapshot(0, mat::BeamStrain<6, 3>{})));
    CHECK(!points.has_memory());
}
