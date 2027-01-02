// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests mat::BandLength as the host context of the laws with a crack band, and the sources of
// <fall_n/mat/band_sources.hh> that compute it from the cell of a point. A law hosted with the band b
// answers, to the bits, as the same law with b in its parameters, and a material without a source
// gives every point the band of the parameters.

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Error.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat/BandLength.hh>
#include <fall_n/mat/band_sources.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/CrackBandParameters.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBatheParameters.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

namespace elem = fall_n::elem;
namespace geom = fall_n::geom;
namespace kin = fall_n::kin;
namespace mat = fall_n::mat;
namespace mesh = fall_n::mesh;
using fall_n::Material;

// The four laws with a crack band read a mat::BandLength from their host, and every band source
// of the library serves them.
template <class Law>
concept BandReader =
    mat::ConstitutiveLaw<Law> && std::same_as<mat::HostContextOf<Law>, mat::BandLength> &&
    mat::HostContextSource<mat::LargestSideBand, Law> &&
    mat::HostContextSource<mat::EquivalentSideBand, Law> &&
    mat::HostContextSource<mat::AxisBand, Law>;
static_assert(BandReader<mat::KoBathe3D> && BandReader<mat::KoBathePlaneStress>);
static_assert(BandReader<mat::CyclicCrackBand3D> && BandReader<mat::FixedCrackBand3D>);
// A band source says in which unit the mesh is: none is built without the factor.
static_assert(!std::default_initializable<mat::LargestSideBand>);
static_assert(!std::default_initializable<mat::EquivalentSideBand>);
static_assert(!std::default_initializable<mat::AxisBand>);
static_assert(!std::constructible_from<mat::AxisBand, std::array<double, 3>>);
static_assert(std::constructible_from<mat::LargestSideBand, double>);

/// Whether two matrices or vectors have the same bits.
template <class A, class B>
bool same_bits(const A& a, const B& b)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    for (Eigen::Index j = 0; j < a.cols(); ++j) {
        for (Eigen::Index i = 0; i < a.rows(); ++i) {
            if (std::bit_cast<std::uint64_t>(double{a(i, j)}) !=
                std::bit_cast<std::uint64_t>(double{b(i, j)})) {
                return false;
            }
        }
    }
    return true;
}

/// A strain path that cracks the point in tension, unloads it, compresses it and pulls again,
/// with some shear.
template <std::size_t N>
std::vector<mat::Strain<N>> cyclic_path()
{
    std::vector<mat::Strain<N>> path;
    const auto add = [&path](double axial) {
        Eigen::Vector<double, static_cast<int>(N)> e =
            Eigen::Vector<double, static_cast<int>(N)>::Zero();
        e[0] = axial;
        e[1] = -0.15 * axial;
        e[static_cast<int>(N) - 1] = 0.2 * axial;
        mat::Strain<N> strain;
        strain.set_components(e);
        path.push_back(strain);
    };
    for (int i = 1; i <= 30; ++i) {
        add(2.0e-5 * i);
    }
    for (int i = 29; i >= -20; --i) {
        add(2.0e-5 * i);
    }
    for (int i = -19; i <= 45; ++i) {
        add(2.0e-5 * i);
    }
    return path;
}

/// What the comparison of two hosted laws found along a path.
struct Comparison {
    bool equal{true};    ///< same stress and tangent at every step, to the bits
    bool differs{false}; ///< a third point, with another band, departed from them at some step
};

/// Follows the path with three points: `hosted` with the band given by its host, `owned` with
/// that band in its parameters and no source, and `other`, the hosted law with its own band.
template <mat::ConstitutiveLaw Law>
Comparison compare(const Law& hosted_law, const Law& owned_law, double band)
{
    using Space = typename Law::space_type;
    using Stress = typename Space::stress_type;
    using Tangent = mat::SpaceTangent<Space>;
    constexpr std::size_t n = Space::strain_type::num_components;

    mat::PointBlock<Law> hosted{hosted_law, 1};
    hosted.set_host_context(0, {band});
    mat::PointBlock<Law> owned{owned_law, 1};
    mat::PointBlock<Law> other{hosted_law, 1};
    REQUIRE(owned.host_context(0) == mat::BandLength{band});
    REQUIRE(other.host_context(0) != mat::BandLength{band});

    Comparison found;
    for (const auto& strain : cyclic_path<n>()) {
        Stress s_hosted{};
        Stress s_owned{};
        Stress s_other{};
        Tangent d_hosted = Tangent::Zero();
        Tangent d_owned = Tangent::Zero();
        const auto status_hosted = hosted.respond(0, strain, s_hosted, &d_hosted);
        const auto status_owned = owned.respond(0, strain, s_owned, &d_owned);
        (void)other.respond(0, strain, s_other);
        found.equal = found.equal && status_hosted == status_owned &&
                      same_bits(s_hosted.components(), s_owned.components()) &&
                      same_bits(d_hosted, d_owned);
        // The tangent that the block gives again, from the kept trial where the law reuses it.
        Tangent again_hosted = Tangent::Zero();
        Tangent again_owned = Tangent::Zero();
        (void)hosted.linearize(0, strain, again_hosted);
        (void)owned.linearize(0, strain, again_owned);
        found.equal = found.equal && same_bits(again_hosted, again_owned);
        found.differs = found.differs || !same_bits(s_hosted.components(), s_other.components());
        (void)hosted.commit(0, strain);
        (void)owned.commit(0, strain);
        (void)other.commit(0, strain);
    }
    return found;
}

mat::CrackBandParameters crack_band(double band_width)
{
    return {.fc = 30.0, .E = 30000.0, .nu = 0.2, .ft = 2.0, .Gf = 0.06, .band_width = band_width};
}

mat::KoBatheParameters ko_bathe(double lb_mm)
{
    return mat::KoBatheParameters({.fc_MPa = 30.0, .lb_mm = lb_mm});
}

/// A brick of sides (a, b, c) along the axes, with its nodes.
class Brick {
public:
    Brick(double a, double b, double c)
        : nodes_{corner(0, a, b, c), corner(1, a, b, c), corner(2, a, b, c), corner(3, a, b, c),
                 corner(4, a, b, c), corner(5, a, b, c), corner(6, a, b, c), corner(7, a, b, c)},
          cell_{mesh::Lagrange<3, 2, 2, 2>{std::array<const geom::Vertex<3>*, 8>{
                    &nodes_[0], &nodes_[1], &nodes_[2], &nodes_[3], &nodes_[4], &nodes_[5],
                    &nodes_[6], &nodes_[7]}},
                fall_n::gauss::Legendre<2, 2, 2>{}}
    {
    }
    Brick(const Brick&) = delete;
    Brick& operator=(const Brick&) = delete;

    [[nodiscard]] const mesh::Cell<3>& cell() const noexcept { return cell_; }

private:
    static geom::Vertex<3> corner(std::size_t n, double a, double b, double c)
    {
        return geom::Vertex<3>{n, a * static_cast<double>(n & 1U),
                               b * static_cast<double>((n >> 1U) & 1U),
                               c * static_cast<double>((n >> 2U) & 1U)};
    }

    std::array<geom::Vertex<3>, 8> nodes_;
    mesh::Cell<3> cell_;
};

} // namespace

TEST_CASE("a band source measures the cell of the point in the length unit of the law")
{
    // A brick in metres for laws in millimetres.
    const Brick brick{0.02, 0.03, 0.05};
    const mat::HostPoint at{mat::AnyRef::from(brick.cell()), 3};

    CHECK(mat::LargestSideBand{1.0e3}(at).value == doctest::Approx(50.0).epsilon(1.0e-13));
    CHECK(mat::EquivalentSideBand{1.0e3}(at).value ==
          doctest::Approx(1.0e3 * std::cbrt(0.02 * 0.03 * 0.05)).epsilon(1.0e-13));
    CHECK(mat::AxisBand{{1.0, 0.0, 0.0}, 1.0e3}(at).value ==
          doctest::Approx(20.0).epsilon(1.0e-13));
    CHECK(mat::AxisBand{{0.0, 2.0, 0.0}, 1.0}(at).value == doctest::Approx(0.03).epsilon(1.0e-13));

    // The factor is the length of a mesh unit in the unit of the law: positive and finite.
    CHECK_THROWS_AS(mat::LargestSideBand{0.0}, fall_n::Error);
    CHECK_THROWS_AS(mat::EquivalentSideBand{-1.0}, fall_n::Error);
    CHECK_THROWS_AS((mat::AxisBand{{0.0, 0.0, 1.0}, std::nan("")}), fall_n::Error);
    // A point whose host is no mesh cell has no band from a cell source.
    const double not_a_cell = 1.0;
    CHECK_THROWS_AS(
        (void)mat::LargestSideBand{1.0}(mat::HostPoint{mat::AnyRef::from(not_a_cell), 0}),
        fall_n::Error);
    CHECK_THROWS_AS((void)mat::EquivalentSideBand{1.0}(mat::HostPoint{mat::AnyRef{}, 0}),
                    fall_n::Error);
}

TEST_CASE("a band source on a plane cell reads the first two components of its axis")
{
    geom::Vertex<2> n1{0, 0.0, 0.0};
    geom::Vertex<2> n2{1, 2.0, 0.0};
    geom::Vertex<2> n3{2, 0.0, 3.0};
    geom::Vertex<2> n4{3, 2.0, 3.0};
    const mesh::Cell<2> cell{
        mesh::Lagrange<2, 2, 2>{std::array<const geom::Vertex<2>*, 4>{&n1, &n2, &n3, &n4}},
        fall_n::gauss::Legendre<2, 2>{}};
    const mat::HostPoint at{mat::AnyRef::from(cell), 0};

    CHECK(mat::LargestSideBand{1.0}(at).value == doctest::Approx(3.0).epsilon(1.0e-14));
    CHECK(mat::EquivalentSideBand{1.0}(at).value ==
          doctest::Approx(std::sqrt(6.0)).epsilon(1.0e-14));
    CHECK(mat::AxisBand{{0.0, 1.0, 7.0}, 10.0}(at).value == doctest::Approx(30.0).epsilon(1.0e-14));
    // An axis with no component in the plane of the cell gives no band.
    const mat::AxisBand out_of_plane{{0.0, 0.0, 1.0}, 1.0};
    CHECK_THROWS_AS((void)out_of_plane(at), fall_n::Error);
}

TEST_CASE("a law without a source reads the band of its parameters")
{
    CHECK(mat::KoBathe3D{ko_bathe(150.0)}.neutral_host_context() == mat::BandLength{150.0});
    CHECK(mat::KoBathePlaneStress{ko_bathe(150.0)}.neutral_host_context() ==
          mat::BandLength{150.0});
    CHECK(mat::CyclicCrackBand3D{crack_band(60.0)}.neutral_host_context() == mat::BandLength{60.0});
    CHECK(mat::FixedCrackBand3D{crack_band(60.0)}.neutral_host_context() == mat::BandLength{60.0});

    // In a material without a source every point has it, with a host or without one.
    const Brick brick{20.0, 30.0, 50.0};
    const Material concrete{mat::CyclicCrackBand3D{crack_band(60.0)}};
    const mat::LawMaterial typed{mat::KoBathe3D{ko_bathe(150.0)}};
    CHECK(typed.points(2, mat::AnyRef::from(brick.cell())).host_context(1) ==
          mat::BandLength{150.0});
    CHECK(typed.points(1).host_context(0) == mat::BandLength{150.0});
    CHECK(concrete.points(3, brick.cell()).num_points() == 3);
}

TEST_CASE("the band of the host takes the place of the band of the parameters, to the bits")
{
    SUBCASE("cyclic crack band")
    {
        const auto found = compare(mat::CyclicCrackBand3D{crack_band(100.0)},
                                   mat::CyclicCrackBand3D{crack_band(40.0)}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
    SUBCASE("cyclic crack band, tangent by central differences")
    {
        const mat::CrackBandOptions options{.tangent = mat::CrackBandTangent::central_fd};
        const auto found = compare(mat::CyclicCrackBand3D{crack_band(100.0), options},
                                   mat::CyclicCrackBand3D{crack_band(40.0), options}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
    SUBCASE("fixed crack band")
    {
        const auto found = compare(mat::FixedCrackBand3D{crack_band(100.0)},
                                   mat::FixedCrackBand3D{crack_band(40.0)}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
    SUBCASE("Ko-Bathe, consistent tangent")
    {
        const mat::KoBathe3DOptions options{.tangent = mat::Tangent::consistent};
        const auto found = compare(mat::KoBathe3D{ko_bathe(100.0), options},
                                   mat::KoBathe3D{ko_bathe(40.0), options}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
    SUBCASE("Ko-Bathe, tangent by central differences")
    {
        const mat::KoBathe3DOptions options{.tangent = mat::Tangent::central_fd};
        const auto found = compare(mat::KoBathe3D{ko_bathe(100.0), options},
                                   mat::KoBathe3D{ko_bathe(40.0), options}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
    SUBCASE("Ko-Bathe, tangent by forward differences")
    {
        const mat::KoBathe3DOptions options{.tangent = mat::Tangent::forward_fd};
        const auto found = compare(mat::KoBathe3D{ko_bathe(100.0), options},
                                   mat::KoBathe3D{ko_bathe(40.0), options}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
    SUBCASE("Ko-Bathe in plane stress")
    {
        const auto found = compare(mat::KoBathePlaneStress{ko_bathe(100.0)},
                                   mat::KoBathePlaneStress{ko_bathe(40.0)}, 40.0);
        CHECK(found.equal);
        CHECK(found.differs);
    }
}

TEST_CASE("in a model each point takes the band of its own cell")
{
    // Two bricks side by side along x, 40 and 80 mm long, 30 by 20 mm in section.
    constexpr std::array<double, 3> stations{0.0, 40.0, 120.0};
    const auto node_id = [](std::size_t i, std::size_t j, std::size_t k) {
        return (k * 2 + j) * 3 + i;
    };
    const auto build = [&](fall_n::Domain<3>& domain) {
        for (std::size_t k = 0; k < 2; ++k) {
            for (std::size_t j = 0; j < 2; ++j) {
                for (std::size_t i = 0; i < stations.size(); ++i) {
                    domain.add_node(node_id(i, j, k), stations[i], 30.0 * static_cast<double>(j),
                                    20.0 * static_cast<double>(k));
                }
            }
        }
        for (std::size_t c = 0; c < 2; ++c) {
            std::array<PetscInt, 8> nodes{};
            for (std::size_t n = 0; n < 8; ++n) {
                nodes[n] =
                    static_cast<PetscInt>(node_id(c + (n & 1U), (n >> 1U) & 1U, (n >> 2U) & 1U));
            }
            domain.add_cell<mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, c,
                                                        nodes.data());
        }
        domain.build();
    };

    const mat::CyclicCrackBand3D law{crack_band(100.0)};

    // Typed points, with the largest side of each cell.
    const mat::LawMaterial sized{law, mat::LargestSideBand{1.0}};
    using SizedElement =
        elem::Continuum<mat::Solid3D, kin::SmallStrain, mat::PointsOf<decltype(sized)>>;
    fall_n::Domain<3> sized_domain;
    build(sized_domain);
    fall_n::Model<SizedElement> sized_model{sized_domain, sized};
    REQUIRE(sized_model.elements().size() == 2);
    for (std::size_t g = 0; g < sized_model.elements()[0].num_points(); ++g) {
        CAPTURE(g);
        CHECK(sized_model.elements()[0].points().host_context(g).value ==
              doctest::Approx(40.0).epsilon(1.0e-13));
        CHECK(sized_model.elements()[1].points().host_context(g).value ==
              doctest::Approx(80.0).epsilon(1.0e-13));
    }

    // The band across the thickness, the same in both cells.
    const mat::LawMaterial through{law, mat::AxisBand{{0.0, 0.0, 1.0}, 1.0}};
    using ThroughElement =
        elem::Continuum<mat::Solid3D, kin::SmallStrain, mat::PointsOf<decltype(through)>>;
    fall_n::Domain<3> through_domain;
    build(through_domain);
    fall_n::Model<ThroughElement> through_model{through_domain, through};
    CHECK(through_model.elements()[0].points().host_context(0).value ==
          doctest::Approx(20.0).epsilon(1.0e-13));
    CHECK(through_model.elements()[1].points().host_context(5).value ==
          doctest::Approx(20.0).epsilon(1.0e-13));

    // Without a source, the model deduced from the law gives every point the band of the law.
    fall_n::Domain<3> plain_domain;
    build(plain_domain);
    fall_n::Model plain_model{plain_domain, law};
    CHECK(plain_model.elements()[0].points().host_context(0) == mat::BandLength{100.0});
    CHECK(plain_model.elements()[1].points().host_context(7) == mat::BandLength{100.0});

    // The type-erased material takes the same source.
    fall_n::Domain<3> erased_domain;
    build(erased_domain);
    fall_n::Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>> erased_model{
        erased_domain, Material{law, mat::LargestSideBand{1.0}}};
    CHECK(erased_model.elements().size() == 2);
}
