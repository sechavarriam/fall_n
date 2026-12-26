// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Verifies the elastic stiffness and the first-yield moment of the reinforced-concrete column
// fiber section of RCSectionBuilder.hh against hand calculations on the transformed section.
//
// Section: b = 0.30 m along local y, h = 0.50 m along local z, bar centres 40 mm from each
// face, eight 20 mm bars (four corners, four mid-sides), f'c = 30 MPa, Es = 200 GPa,
// fy = 420 MPa. Units MN and m, so stresses are in MPa.
//
// Generalized strain (e0, ky, kz, ...): fiber strain e0 - z ky + y kz, with
// M_y = -sum(sigma z A) and M_z = sum(sigma y A) (SectionPoints.hh).
//
// The builder covers the whole b x h rectangle with concrete fibers and adds the bars on top,
// without removing the concrete they displace. Every hand value below uses that same
// idealization: a bar enters the transformed section with n A, n = Es / Ec, where the
// classical transformed section of a bar embedded in uncracked concrete uses (n - 1) A.
//
// (a) Elastic stiffness: tangent of rc::make_section at zero strain, which integrates
//     the initial moduli of its laws: Ec = 2 f'c / 0.002 = 30 000 MPa for the unconfined
//     Kent-Park concrete and 2 K f'c / (0.002 K), the same value, for the confined one;
//     Es for the Menegotto-Pinto steel. With A_b = pi 0.02^2 / 4, z_s = 0.21, y_s = 0.11:
//       EA   = Ec b h + 8 Es A_b                     = 5002.65 MN
//       EI_y = Ec b h^3 / 12 + 6 Es A_b z_s^2         = 110.375 MN m2
//       EI_z = Ec h b^3 / 12 + 6 Es A_b y_s^2         = 38.312 MN m2
//     Each concrete patch is a midpoint rule over its fiber rows, so EA is exact on every
//     mesh and EI_y falls short by exactly Ec sum_p A_p t_p^2 / 12 (A_p patch area, t_p
//     fiber depth in patch p; EI_z likewise with the fiber widths): the error is second
//     order in the fiber size.
//
// (b) Moment at first yield of the extreme bars, reached when their strain is
//     eps_y = fy / Es = 0.0021. Both cases use linear elastic steel: the Menegotto-Pinto
//     virgin branch is already curved at eps_y (stress 0.966 fy there, mat/MenegottoPinto.hh)
//     and the transformed section assumes a linear law.
//     Uncracked (rc::make_elastic_section, every fiber linear elastic):
//       kappa = eps_y / z_s,  M = Ec I_tr kappa = fy I_tr / (n z_s),
//       I_tr = b h^3 / 12 + n sum A_i z_i^2,
//       M_y = 110.375 * 0.0021 / 0.21 = 1.10375 MN m,  M_z = 38.312 * 0.0021 / 0.11
//           = 0.73140 MN m.
//     Cracked (concrete linear in compression and free of stress in tension, steel linear,
//     the fiber layout of the builder), bending about y with the compression face at
//     z = +h/2 and bar rows of 3, 2 and 3 bars at depths d_i = 0.04, 0.25 and 0.46:
//       neutral-axis depth c:  b c^2 / 2 + n sum A_i (c - d_i) = 0,
//         c = (-n A_s + sqrt((n A_s)^2 + 2 b n sum A_i d_i)) / b = 0.120344 m,
//         A_s = sum A_i = 8 A_b,  sum A_i d_i = 2 A_b;
//       I_cr = b c^3 / 3 + n sum A_i (d_i - c)^2 = 1.01013e-3 m4;
//       kappa = eps_y / (d - c) = 6.18273e-3 1/m,  d = 0.46;
//       M_y = Ec I_cr kappa = fy I_cr / (n (d - c)) = 0.187361 MN m.
//     This is the first-yield moment of the cracked elastic section of Park and Paulay (1975,
//     ch. 6), written for three bar rows instead of two.
//
// References: Park, R. and Paulay, T. (1975), Reinforced Concrete Structures, Wiley;
// Kent, D. C. and Park, R. (1971), J. Struct. Div. ASCE 97(ST7), for the initial modulus.
//
// (c) St-Venant torsion constant of a rectangle, rc::torsion_constant, against the exact
//     coefficients and against geom::Rectangle, which uses the same formula.

#include "doctest.h"

#include "check.hh"
#include "record.hh"

#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/rc/sections.hh>
#include <fall_n/rc/ColumnSpec.hh>
#include <fall_n/rc/SectionProperties.hh>
#include <fall_n/geom/SectionShape.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>

// Passes when |a - b| <= tol, with both operands in the message.
#define CHECK_WITHIN(a, b, tol)                                                                    \
    do {                                                                                           \
        const double within_a_ = (a);                                                              \
        const double within_b_ = (b);                                                              \
        INFO(#a " = " << within_a_ << ", " #b " = " << within_b_ << ", tol = " << (tol));          \
        CHECK(std::abs(within_a_ - within_b_) <= (tol));                                           \
    } while (false)

namespace {

constexpr double width = 0.30; // b, along local y
constexpr double depth = 0.50; // h, along local z
constexpr double cover = 0.04; // face to bar centre
constexpr double bar_diameter = 0.020;
constexpr double fpc = 30.0;
constexpr double steel_modulus = 200000.0;
constexpr double yield_stress = 420.0;

constexpr double concrete_modulus = 2.0 * fpc / 0.002; // Kent-Park initial slope
constexpr double ratio = steel_modulus / concrete_modulus;
constexpr double bar_area = std::numbers::pi * bar_diameter * bar_diameter / 4.0;
constexpr double yield_strain = yield_stress / steel_modulus;
constexpr double y_bar = 0.5 * width - cover;
constexpr double z_bar = 0.5 * depth - cover;

// EA is exact on every mesh: only the rounding of at most a thousand fiber areas remains.
constexpr double exact_rtol = 1.0e-12;
// Hand-value tolerance on the finest mesh preset.
constexpr double hand_rtol = 0.01;
// The EI error is exactly C / m^2 on meshes refined m times, so the observed order is 2 up
// to the rounding of an error that is still 1e-3 of EI on the finest preset.
constexpr double order_tol = 1.0e-6;

using SectionStrain = fall_n::mat::BeamStrain<6, 3>;

// Checks |observed - reference| <= tol and writes the verification record.
void verify(const std::string& quantity,
            double observed,
            double reference,
            double tol,
            std::string_view source)
{
    INFO(quantity << ": observed " << observed << ", reference " << reference << ", tol " << tol);
    CHECK(fall_n::test::record({.test = "rc.section",
                                .quantity = quantity,
                                .observed = observed,
                                .reference = reference,
                                .tol = tol,
                                .source = source}));
}

SectionStrain section_strain(double axial, double curvature_y, double curvature_z)
{
    Eigen::Vector<double, 6> v;
    v << axial, curvature_y, curvature_z, 0.0, 0.0, 0.0;
    SectionStrain e;
    e.set_components(v);
    return e;
}

fall_n::rc::ColumnSpec column_spec(const fall_n::rc::FiberGrid& mesh)
{
    return {.b = width,
            .h = depth,
            .cover = cover,
            .bar_diameter = bar_diameter,
            .num_bars = 8,
            .tie_spacing = 0.10,
            .fpc = fpc,
            .nu = 0.20,
            .steel = {.E = steel_modulus, .fy = yield_stress, .b = 0.01},
            .tie_fy = 420.0,
            .rho_s = 0.015,
            .grid = mesh};
}

// True when every patch count of `mesh` is m times that of the coarse preset.
bool proportional(const fall_n::rc::FiberGrid& mesh, int m)
{
    const auto c = fall_n::rc::FiberGrid::coarse();
    return mesh.top_cover.ny == m * c.top_cover.ny && mesh.top_cover.nz == m * c.top_cover.nz &&
           mesh.side_cover.ny == m * c.side_cover.ny && mesh.side_cover.nz == m * c.side_cover.nz &&
           mesh.core.ny == m * c.core.ny && mesh.core.nz == m * c.core.nz;
}

// ── Hand values (formulas and numbers in the header comment) ────────────────────────

// Eight bars: six at |z| = z_bar (three per face) and two at z = 0; by symmetry six at
// |y| = y_bar and two at y = 0.
constexpr double axial_stiffness =
    concrete_modulus * width * depth + steel_modulus * 8.0 * bar_area;
constexpr double stiffness_y = concrete_modulus * width * depth * depth * depth / 12.0 +
                               steel_modulus * 6.0 * bar_area * z_bar * z_bar;
constexpr double stiffness_z = concrete_modulus * depth * width * width * width / 12.0 +
                               steel_modulus * 6.0 * bar_area * y_bar * y_bar;

// Uncracked: M = Ec I_tr eps_y / z_s, Ec I_tr being the EI above.
constexpr double uncracked_moment_y = stiffness_y * yield_strain / z_bar;
constexpr double uncracked_moment_z = stiffness_z * yield_strain / y_bar;

struct CrackedSection {
    double axis_depth; // c, from the compression face
    double moment;     // M_y at first yield
};

// Cracked, bending about y, compression face at z = +h/2.
CrackedSection cracked_first_yield()
{
    // (depth from the compression face, number of bars) of each bar row.
    constexpr std::array<std::pair<double, double>, 3> rows{
        {{cover, 3.0}, {0.5 * depth, 2.0}, {depth - cover, 3.0}}};
    double steel = 0.0; // A_s
    double first = 0.0; // sum A_i d_i
    for (const auto& [d, count] : rows) {
        steel += count * bar_area;
        first += count * bar_area * d;
    }
    const double nA = ratio * steel;
    const double c = (-nA + std::sqrt(nA * nA + 2.0 * width * ratio * first)) / width;
    double inertia = width * c * c * c / 3.0;
    for (const auto& [d, count] : rows)
        inertia += ratio * count * bar_area * (d - c) * (d - c);
    const double curvature = yield_strain / (depth - cover - c);
    return {c, concrete_modulus * inertia * curvature};
}

// ── Cracked-section concrete ────────────────────────────────────────────────────────

// Linear elastic in compression, no stress in tension: the concrete the cracked transformed
// section assumes. The library has no such law, and Kent-Park is curved from the origin.
struct NoTensionConcrete {
    using space_type = fall_n::mat::Uniaxial;

    double modulus;

    fall_n::mat::LawStatus respond(const fall_n::mat::LawInput<NoTensionConcrete>& in,
                                   fall_n::mat::LawOutput<NoTensionConcrete>& out) const
    {
        const double strain = in.strain.components();
        out.stress.set_components(modulus * std::min(strain, 0.0));
        if (out.tangent != nullptr) {
            (*out.tangent)(0, 0) = strain < 0.0 ? modulus : 0.0;
        }
        return fall_n::mat::LawStatus::solved;
    }
};

using CrackedSectionLayout = fall_n::mat::
    SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion, fall_n::mat::AxialFibers>;

// The fiber layout of rc::make_section with no-tension concrete and elastic steel.
CrackedSectionLayout cracked_section(const fall_n::rc::ColumnSpec& spec)
{
    const fall_n::Material concrete{NoTensionConcrete{concrete_modulus}};
    const fall_n::Material steel{fall_n::mat::LinearElastic1D{steel_modulus}};
    return CrackedSectionLayout{{.G = fall_n::mat::shear_modulus(concrete_modulus, spec.nu),
                                 .ky = spec.ky,
                                 .kz = spec.kz,
                                 .J = fall_n::rc::torsion_constant(width, depth)},
                                fall_n::rc::make_fibers(spec, concrete, concrete, steel)};
}

struct YieldState {
    double axial;     // e0
    double curvature; // ky
    double moment;    // M_y
};

// Pure bending about y with the bottom bar row (z = -z_bar) at eps_y: e0 = eps_y - z_bar ky,
// and ky solves N(ky) = 0 by Newton with dN/dky = -z_bar D00 + D01 from the section tangent.
// N is piecewise linear in ky, so Newton stops after a few steps.
YieldState solve_first_yield(const CrackedSectionLayout& layout)
{
    const auto section = layout.points(1, fall_n::mat::AnyRef{});
    const double force_scale = steel_modulus * 8.0 * bar_area * yield_strain;
    double curvature = yield_strain / (0.5 * depth);
    for (int it = 0; it < 50; ++it) {
        const auto e = section_strain(yield_strain - z_bar * curvature, curvature, 0.0);
        const auto response = section.stress(0, e);
        const Eigen::Vector<double, 6> forces = response.components();
        if (std::abs(forces[0]) <= 1.0e-12 * force_scale) {
            return {yield_strain - z_bar * curvature, curvature, forces[1]};
        }
        const auto D = section.tangent(0, e);
        curvature -= forces[0] / (-z_bar * D(0, 0) + D(0, 1));
    }
    FAIL("Newton on N(ky) = 0 did not converge in 50 iterations");
    return {};
}

} // namespace

TEST_CASE("RC column section: elastic EA and EI converge to the transformed-section values")
{
    struct Preset {
        std::string_view name;
        fall_n::rc::FiberGrid mesh;
        int m; // refinement of the coarse preset
    };
    const std::array<Preset, 4> presets{{
        {"coarse", fall_n::rc::FiberGrid::coarse(), 1},
        {"default", fall_n::rc::FiberGrid{}, 2},
        {"fine", fall_n::rc::FiberGrid::fine(), 4},
        {"ultra-fine", fall_n::rc::FiberGrid::ultra_fine(), 6},
    }};

    const auto zero = section_strain(0.0, 0.0, 0.0);
    std::array<double, 4> error_y{}; // EI_y hand value minus fiber value
    std::array<double, 4> error_z{};
    Eigen::Matrix<double, 6, 6> finest = Eigen::Matrix<double, 6, 6>::Zero();
    for (std::size_t i = 0; i < presets.size(); ++i) {
        const Preset& p = presets[i];
        INFO("mesh preset " << p.name);
        // The second-order statement needs every patch refined by the same factor.
        REQUIRE(proportional(p.mesh, p.m));

        const auto section = fall_n::rc::make_section(column_spec(p.mesh)).point();
        const Eigen::Matrix<double, 6, 6> D = section.tangent(zero);
        CHECK_NEAR(D(0, 0), axial_stiffness, exact_rtol);
        // A layout symmetric about both axes couples neither N with M nor M_y with M_z.
        CHECK(std::abs(D(0, 1)) <= exact_rtol * std::sqrt(D(0, 0) * D(1, 1)));
        CHECK(std::abs(D(0, 2)) <= exact_rtol * std::sqrt(D(0, 0) * D(2, 2)));
        CHECK(std::abs(D(1, 2)) <= exact_rtol * std::sqrt(D(1, 1) * D(2, 2)));
        error_y[i] = stiffness_y - D(1, 1);
        error_z[i] = stiffness_z - D(2, 2);
        finest = D;
    }

    for (std::size_t i = 1; i < presets.size(); ++i) {
        const double refinement = static_cast<double>(presets[i].m) / presets[i - 1].m;
        const double order_y = fall_n::test::observed_order(error_y[i - 1], error_y[i], refinement);
        const double order_z = fall_n::test::observed_order(error_z[i - 1], error_z[i], refinement);
        INFO(presets[i - 1].name << " to " << presets[i].name << ": order " << order_y
                                 << " for EI_y, " << order_z << " for EI_z");
        CHECK(std::abs(order_y - 2.0) <= order_tol);
        CHECK(std::abs(order_z - 2.0) <= order_tol);
        if (i + 1 == presets.size()) {
            verify("EI_y observed order, fine to ultra-fine preset", order_y, 2.0, order_tol,
                   "midpoint rule, error Ec sum A_p t_p^2 / 12");
            verify("EI_z observed order, fine to ultra-fine preset", order_z, 2.0, order_tol,
                   "midpoint rule, error Ec sum A_p t_p^2 / 12");
        }
    }

    // Ultra-fine preset, 764 fibers.
    verify("EA, ultra-fine preset [MN]", finest(0, 0), axial_stiffness,
           exact_rtol * axial_stiffness, "transformed section, bars with n A");
    verify("EI_y, ultra-fine preset [MN m2]", finest(1, 1), stiffness_y, hand_rtol * stiffness_y,
           "transformed section, bars with n A");
    verify("EI_z, ultra-fine preset [MN m2]", finest(2, 2), stiffness_z, hand_rtol * stiffness_z,
           "transformed section, bars with n A");

    // The elasticized builder replaces every law by its initial modulus over the same
    // layout, so its tangent must equal the zero-strain tangent of the nonlinear section.
    const auto spec = column_spec(fall_n::rc::FiberGrid::ultra_fine());
    const Eigen::Matrix<double, 6, 6> elastic =
        fall_n::rc::make_elastic_section(spec).point().tangent(zero);
    verify("elasticized section tangent against the zero-strain tangent, largest relative gap",
           (elastic - finest).cwiseAbs().maxCoeff() / finest.cwiseAbs().maxCoeff(), 0.0, exact_rtol,
           "exact");
}

TEST_CASE("RC column section: moment at first yield of the extreme bars")
{
    // Ultra-fine preset, 764 fibers. In the cracked section the fiber rows integrate a stress
    // profile with a kink at the neutral axis, so the error stops falling as a clean power of
    // the fiber size; on this mesh it is 0.05 % for the moment and 0.3 % for the
    // neutral-axis depth.
    const auto spec = column_spec(fall_n::rc::FiberGrid::ultra_fine());

    SUBCASE("uncracked section, every fiber linear elastic")
    {
        const auto section = fall_n::rc::make_elastic_section(spec).point();
        const auto about_y = section.stress(section_strain(0.0, yield_strain / z_bar, 0.0));
        const auto about_z = section.stress(section_strain(0.0, 0.0, yield_strain / y_bar));
        verify("uncracked first-yield moment M_y [MN m]", about_y.components()[1],
               uncracked_moment_y, hand_rtol * uncracked_moment_y,
               "transformed section, fy I_tr / (n z_s)");
        verify("uncracked first-yield moment M_z [MN m]", about_z.components()[2],
               uncracked_moment_z, hand_rtol * uncracked_moment_z,
               "transformed section, fy I_tr / (n y_s)");
    }

    SUBCASE("cracked section, concrete without tension")
    {
        const CrackedSection hand = cracked_first_yield();
        const YieldState state = solve_first_yield(cracked_section(spec));
        // Zero strain at z = e0 / ky; depth measured from the compression face z = +h/2.
        const double axis_depth = 0.5 * depth - state.axial / state.curvature;
        verify("cracked neutral-axis depth at first yield [m]", axis_depth, hand.axis_depth,
               hand_rtol * hand.axis_depth, "cracked transformed section, Park and Paulay (1975)");
        verify("cracked first-yield moment M_y [MN m]", state.moment, hand.moment,
               hand_rtol * hand.moment, "cracked transformed section, Park and Paulay (1975)");
    }
}

TEST_CASE("RC column section: a tension ratio of zero leaves the concrete without tension")
{
    // Below the cracking strain of f_t = 0.10 f'c the concrete of the default ratio would carry
    // E_c A_c ε. With f_t = 0 only the eight bars carry the axial tension, elastic at this
    // strain, far below yield.
    auto spec = column_spec(fall_n::rc::FiberGrid::coarse());
    spec.tension.ft_ratio = 0.0;
    const double strain = 1.0e-5;
    const auto section = fall_n::rc::make_section(spec).point();
    const auto response = section.stress(section_strain(strain, 0.0, 0.0));
    const double axial = response.components()[0];
    CHECK_WITHIN(axial, steel_modulus * 8.0 * bar_area * strain,
                 1.0e-9 * steel_modulus * 8.0 * bar_area * strain);

    spec.tension.ft_ratio = -0.05;
    CHECK_THROWS_KIND((void)fall_n::rc::make_section(spec), fall_n::ErrorKind::input);
}

TEST_CASE("rectangular torsion constant follows St-Venant")
{
    // Exact St-Venant coefficients in J = beta a b^3, a >= b: 0.1406 for a
    // square and 0.2287 for a/b = 2 (Timoshenko and Goodier, sec. 109).
    CHECK_WITHIN(fall_n::rc::torsion_constant(1.0, 1.0), 0.1406, 5e-4);
    CHECK_WITHIN(fall_n::rc::torsion_constant(1.0, 2.0) / 2.0, 0.2287, 5e-4);

    // The free function and the section class use one formula.
    fall_n::geom::Rectangle rect(0.3, 0.5);
    CHECK(fall_n::rc::torsion_constant(0.3, 0.5) == rect.torsion_constant());
    CHECK(fall_n::rc::torsion_constant(0.5, 0.3) == rect.torsion_constant());
}
