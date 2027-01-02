// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Compares the tangent of each constitutive law of mat with a central difference of
// the law's own stress response.
//
// A state is a committed history, replayed with commit(), plus a trial
// strain. The perturbed evaluations use the const response at that history,
// so nothing is committed between them, and the trial strain is never
// committed.
//
// Every law carries one declared class:
//   exact        consistent tangent; relative Frobenius gap <= 1e-6 with a
//                step of 1e-7 times the strain scale of the law;
//   approximate  a stated bound, justified at the test case;
//   secant       secant on purpose; checked for symmetry, positive
//                definiteness and C * strain == stress, and against the
//                difference only on branches where the secant is also the
//                derivative.
//
// Trial strains sit away from every kink of a law (sign changes, crack
// onset, knees, the committed strain that starts a reversal), so no central
// difference straddles two branches.

#include <algorithm>
#include <cmath>
#include <format>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "check.hh"
#include "doctest.h"
#include "law_point.hh"
#include "record.hh"

#include <fall_n/Material.hh>
#include <fall_n/mat/detail/LinearElastic.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/Hyperelastic.hh>

namespace {

template <int N>
using VecN = Eigen::Matrix<double, N, 1>;

template <int N>
using MatN = Eigen::Matrix<double, N, N>;

// Central-difference step relative to the strain scale of each law.
constexpr double relative_step = 1.0e-7;

// Relative Frobenius gap accepted from an exact (consistent) tangent.
constexpr double exact_tolerance = 1.0e-6;

// Relative asymmetry accepted from a tangent built to be symmetric.
constexpr double symmetry_tolerance = 1.0e-10;

[[nodiscard]] VecN<6> voigt6(double a, double b, double c, double d, double e, double f)
{
    VecN<6> v;
    v << a, b, c, d, e, f;
    return v;
}

[[nodiscard]] VecN<3> voigt3(double a, double b, double c)
{
    VecN<3> v;
    v << a, b, c;
    return v;
}

[[nodiscard]] fall_n::mat::Strain<1> strain1(double eps)
{
    fall_n::mat::Strain<1> s;
    s.set_components(eps);
    return s;
}

template <typename K>
[[nodiscard]] K kinematic(const VecN<static_cast<int>(K::num_components)>& v)
{
    K k;
    k.set_components(v);
    return k;
}

template <typename Law>
constexpr int dof = static_cast<int>(Law::strain_type::num_components);

// Central-difference Jacobian of x -> response(x).
template <int N, typename ResponseFn>
[[nodiscard]] MatN<N> central_difference(const ResponseFn& response, const VecN<N>& x, double h)
{
    MatN<N> jacobian;
    for (int j = 0; j < N; ++j) {
        VecN<N> plus = x;
        VecN<N> minus = x;
        plus(j) += h;
        minus(j) -= h;
        jacobian.col(j) = (response(plus) - response(minus)) / (2.0 * h);
    }
    return jacobian;
}

// Gap between a value and its reference, relative to the reference size, or
// to a floor when the reference is near zero.
template <typename A, typename B>
[[nodiscard]] double
relative_gap(const Eigen::MatrixBase<A>& value, const Eigen::MatrixBase<B>& reference, double floor)
{
    return (value - reference).norm() / std::max(reference.norm(), floor);
}

[[nodiscard]] double relative_gap(double value, double reference, double floor)
{
    return std::abs(value - reference) / std::max(std::abs(reference), floor);
}

template <typename D>
[[nodiscard]] double asymmetry(const Eigen::MatrixBase<D>& C)
{
    return (C - C.transpose()).norm() / std::max(C.norm(), 1.0e-300);
}

template <typename D>
[[nodiscard]] bool positive_definite(const Eigen::MatrixBase<D>& C)
{
    using M = typename D::PlainObject;
    const M symmetric_part = 0.5 * (C + C.transpose());
    const Eigen::SelfAdjointEigenSolver<M> solver(symmetric_part, Eigen::EigenvaluesOnly);
    return solver.eigenvalues().minCoeff() > 0.0;
}

// Writes the verification record of a gap checked against tol. The quantity names the test
// case, which names the law, and then what was measured.
void record_gap(std::string_view what, double gap, double tol, std::string_view source)
{
    const std::string quantity =
        std::format("{}: {}", doctest::getContextOptions()->currentTest->m_name, what);
    fall_n::test::record({"mat.tangents", quantity, gap, 0.0, tol, source});
}

// ---------------------------------------------------------------------------
//  Uniaxial laws
// ---------------------------------------------------------------------------

struct UniaxialPath {
    const char* name;
    std::vector<double> history; // strains committed in order
    double trial;                // evaluation strain, never committed
};

template <typename Law>
[[nodiscard]] typename Law::variables_type replay_uniaxial(const Law& law,
                                                           const std::vector<double>& history)
{
    typename Law::variables_type state{};
    for (const double eps : history) {
        fall_n::test::commit(law, state, strain1(eps));
    }
    return state;
}

template <typename Law>
[[nodiscard]] double
uniaxial_difference(const Law& law, const typename Law::variables_type& state, double eps, double h)
{
    const double plus = fall_n::test::stress(law, strain1(eps + h), state).components();
    const double minus = fall_n::test::stress(law, strain1(eps - h), state).components();
    return (plus - minus) / (2.0 * h);
}

template <typename Law>
void check_uniaxial_exact(const Law& law,
                          const std::vector<UniaxialPath>& probes,
                          double h,
                          double floor)
{
    for (const auto& probe : probes) {
        const auto state = replay_uniaxial(law, probe.history);
        const double C = fall_n::test::tangent(law, strain1(probe.trial), state)(0, 0);
        const double fd = uniaxial_difference(law, state, probe.trial, h);
        const double gap = relative_gap(C, fd, floor);
        INFO(probe.name << ": tangent " << C << ", difference " << fd << ", relative gap " << gap);
        CHECK(gap <= exact_tolerance);
        record_gap(std::format("{}, relative gap", probe.name), gap, exact_tolerance,
                   "central difference of the stress");
    }
}

// ---------------------------------------------------------------------------
//  Path-independent laws
// ---------------------------------------------------------------------------

template <typename Law>
struct StrainPoint {
    const char* name;
    VecN<dof<Law>> strain;
};

template <typename Law>
void check_stateless_exact(const Law& law,
                           const std::vector<StrainPoint<Law>>& points,
                           double h,
                           double floor)
{
    using K = typename Law::strain_type;
    for (const auto& point : points) {
        const auto C = law.tangent(kinematic<K>(point.strain));
        const MatN<dof<Law>> C_fd = central_difference<dof<Law>>(
            [&law](const VecN<dof<Law>>& x) {
                const auto s = law.stress(kinematic<K>(x));
                const VecN<dof<Law>> out = s.components();
                return out;
            },
            point.strain, h);
        const double gap = relative_gap(C, C_fd, floor);
        INFO(point.name << ": relative gap " << gap);
        CHECK(gap <= exact_tolerance);
        record_gap(std::format("{}, relative gap", point.name), gap, exact_tolerance,
                   "central difference of the stress");
    }
}

// ---------------------------------------------------------------------------
//  Laws driven by an explicit state
// ---------------------------------------------------------------------------

template <typename Law>
struct StrainPath {
    const char* name;
    std::vector<VecN<dof<Law>>> history; // strains committed in order
    VecN<dof<Law>> trial;                // evaluation strain, never committed
};

template <typename Law>
[[nodiscard]] typename Law::variables_type replay(const Law& law,
                                                  const std::vector<VecN<dof<Law>>>& history)
{
    typename Law::variables_type alpha{};
    for (const auto& eps : history) {
        fall_n::test::commit(law, alpha, kinematic<typename Law::strain_type>(eps));
    }
    return alpha;
}

// Difference of the const response at a fixed history.
template <typename Law>
[[nodiscard]] MatN<dof<Law>> frozen_difference(const Law& law,
                                               const typename Law::variables_type& alpha,
                                               const VecN<dof<Law>>& x,
                                               double h)
{
    return central_difference<dof<Law>>(
        [&law, &alpha](const VecN<dof<Law>>& y) {
            const auto s =
                fall_n::test::stress(law, kinematic<typename Law::strain_type>(y), alpha);
            const VecN<dof<Law>> out = s.components();
            return out;
        },
        x, h);
}

template <typename Law>
void check_exact(const Law& law,
                 const std::vector<StrainPath<Law>>& probes,
                 double h,
                 double floor,
                 double tolerance = exact_tolerance)
{
    for (const auto& probe : probes) {
        const auto alpha = replay(law, probe.history);
        const auto C =
            fall_n::test::tangent(law, kinematic<typename Law::strain_type>(probe.trial), alpha);
        const auto C_fd = frozen_difference(law, alpha, probe.trial, h);
        const double gap = relative_gap(C, C_fd, floor);
        INFO(probe.name << ": relative gap " << gap);
        CHECK(gap <= tolerance);
        record_gap(std::format("{}, relative gap", probe.name), gap, tolerance,
                   "central difference of the stress");
    }
}

// A secant operator maps the evaluation strain onto the stress; the laws
// that return one build it symmetric and positive definite.
template <typename Law>
void check_secant(const Law& law, const std::vector<StrainPath<Law>>& probes)
{
    using K = typename Law::strain_type;
    for (const auto& probe : probes) {
        const auto alpha = replay(law, probe.history);
        const K k = kinematic<K>(probe.trial);
        const auto C = fall_n::test::tangent(law, k, alpha);
        const auto s = fall_n::test::stress(law, k, alpha);
        const VecN<dof<Law>> sigma = s.components();
        const double secant_gap = relative_gap(C * probe.trial, sigma, 1.0e-12);
        INFO(probe.name);
        CHECK(asymmetry(C) <= symmetry_tolerance);
        CHECK(positive_definite(C));
        CHECK(secant_gap <= 1.0e-10);
        record_gap(std::format("{}, asymmetry", probe.name), asymmetry(C), symmetry_tolerance,
                   "a symmetric secant");
        record_gap(std::format("{}, relative gap of D eps to sigma", probe.name), secant_gap,
                   1.0e-10, "the stress of the law");
    }
}

// The same states serve the radial return and the Newton return.
template <typename Law>
[[nodiscard]] std::vector<StrainPath<Law>> j2_probes()
{
    // Equivalent trial stress 823 MPa against a 250 MPa yield stress.
    const VecN<6> P = voigt6(4.0e-3, -1.5e-3, -1.0e-3, 1.0e-3, 0.0, 5.0e-4);
    return {{"elastic", {}, voigt6(4.0e-4, -1.0e-4, -1.0e-4, 1.0e-4, 0.0, 5.0e-5)},
            {"plastic loading from the virgin state", {}, P},
            {"plastic loading after a committed plastic step", {0.5 * P}, P},
            {"elastic unloading", {P}, 0.85 * P},
            {"reversed plastic loading", {P}, -P},
            {"plastic reloading past the previous peak", {P, 0.5 * P}, 1.2 * P}};
}

// Uniaxial-stress states for the radial return and the Newton return.
[[nodiscard]] std::vector<UniaxialPath> j2_uniaxial_probes(double eps_y)
{
    return {{"elastic", {}, 0.5 * eps_y},
            {"plastic tension from the virgin state", {}, 3.0 * eps_y},
            {"plastic compression from the virgin state", {}, -3.0 * eps_y},
            {"plastic loading after a committed plastic step", {2.0 * eps_y}, 3.0 * eps_y},
            {"elastic unloading", {3.0 * eps_y}, 2.0 * eps_y},
            {"reversed plastic loading", {3.0 * eps_y}, -3.0 * eps_y},
            {"plastic reloading past the previous peak", {3.0 * eps_y, 1.5 * eps_y}, 3.6 * eps_y}};
}

// 0.30 m x 0.50 m section: 4 x 6 Kent-Park fibers and four 20 mm bars.
// Units MN and m, so stresses are in MPa.
using BeamSection = fall_n::mat::
    SectionLayout<fall_n::mat::Timoshenko3D, fall_n::mat::ShearTorsion, fall_n::mat::AxialFibers>;

[[nodiscard]] BeamSection rc_section()
{
    constexpr double width = 0.30;
    constexpr double depth = 0.50;
    constexpr int ny = 4;
    constexpr int nz = 6;
    // Linear tension softening that ends at zero stress with a zero slope.
    const fall_n::Material concrete{
        fall_n::mat::KentPark{{.fc = 30.0, .ft = 3.0, .softening = 10.0, .residual_tangent = 0.0}}};
    const fall_n::Material steel{
        fall_n::mat::MenegottoPinto{{.E = 200000.0, .fy = 420.0, .b = 0.01}}};

    std::vector<fall_n::mat::SectionFiber<fall_n::mat::AxialFibers>> fibers;
    for (int iy = 0; iy < ny; ++iy) {
        for (int iz = 0; iz < nz; ++iz) {
            const double y = -0.5 * width + (iy + 0.5) * width / ny;
            const double z = -0.5 * depth + (iz + 0.5) * depth / nz;
            fibers.push_back({.place = {.y = y, .z = z, .area = width * depth / (ny * nz)},
                              .material = concrete});
        }
    }
    for (const double y : {-0.11, 0.11}) {
        for (const double z : {-0.21, 0.21}) {
            fibers.push_back({.place = {.y = y, .z = z, .area = 3.1416e-4}, .material = steel});
        }
    }
    return BeamSection{{.G = 30000.0 / 2.4, .ky = 5.0 / 6.0, .kz = 5.0 / 6.0, .J = 2.8e-3}, fibers};
}

// A strain path of a section: the strains committed in order and the evaluation strain.
struct SectionPath {
    const char* name;
    std::vector<VecN<6>> history;
    VecN<6> trial;
};

} // namespace

// ===========================================================================
//  Linear and path-independent laws (class: exact)
// ===========================================================================

TEST_CASE("uniaxial linear elastic tangent is exact")
{
    constexpr double E = 200000.0;
    const fall_n::mat::detail::LinearElastic<fall_n::mat::Uniaxial> law{E};
    const double h = relative_step * 2.0e-3;
    for (const double eps : {-1.5e-3, 0.0, 2.5e-3}) {
        const double C = law.tangent(strain1(eps))(0, 0);
        const double fd = (law.stress(strain1(eps + h)).components() -
                           law.stress(strain1(eps - h)).components()) /
                          (2.0 * h);
        const double gap = relative_gap(C, fd, 1.0e-3 * E);
        INFO("strain " << eps);
        CHECK(gap <= exact_tolerance);
        record_gap(std::format("strain {}, relative gap", eps), gap, exact_tolerance,
                   "central difference of the stress");
    }
}

TEST_CASE("isotropic linear elastic tangent is exact")
{
    using Law = fall_n::mat::LinearElastic3D;
    const Law law{30000.0, 0.2};
    const std::vector<StrainPoint<Law>> points{
        {"triaxial with shear", voigt6(1.0e-4, -2.0e-4, 3.0e-4, 1.0e-4, -5.0e-5, 2.0e-4)},
        {"pure shear", voigt6(0.0, 0.0, 0.0, 4.0e-4, 0.0, 0.0)}};
    check_stateless_exact(law, points, relative_step * 1.0e-3, 30.0);
}

TEST_CASE("isotropic linear elastic law rejects a Poisson ratio outside (-1, 1/2)")
{
    using Law = fall_n::mat::LinearElastic3D;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const double nu : {0.5, 0.7, -1.0, -1.5, nan}) {
        INFO("nu " << nu);
        CHECK_THROWS_KIND((Law{30000.0, nu}), fall_n::ErrorKind::input);

        Law law{30000.0, 0.2};
        CHECK_THROWS_KIND(law.build_tangent(30000.0, nu), fall_n::ErrorKind::input);

        law.set_v(nu);
        CHECK_THROWS_KIND(law.build_tangent(), fall_n::ErrorKind::input);
    }
    CHECK_NOTHROW((Law{30000.0, 0.499}));
    CHECK_NOTHROW((Law{30000.0, -0.999}));
    CHECK_NOTHROW(Law{});
}

TEST_CASE("Timoshenko 3D beam section tangent is exact")
{
    using Law = fall_n::mat::ElasticSection3D;
    const Law law{
        {.E = 30000.0, .G = 12500.0, .A = 0.15, .Iy = 3.125e-3, .Iz = 1.125e-3, .J = 2.8e-3}};
    const std::vector<StrainPoint<Law>> points{
        {"axial, bending, shear and twist",
         voigt6(-2.0e-4, 3.0e-3, -1.0e-3, 1.0e-4, -5.0e-5, 2.0e-4)}};
    check_stateless_exact(law, points, relative_step * 1.0e-3, 1.0);
}

TEST_CASE("Timoshenko 2D beam section tangent is exact")
{
    using Law = fall_n::mat::ElasticSection2D;
    const Law law{{.E = 30000.0, .G = 12500.0, .A = 0.15, .I = 3.125e-3}};
    const std::vector<StrainPoint<Law>> points{
        {"axial, bending and shear", voigt3(-2.0e-4, 3.0e-3, 1.0e-4)}};
    check_stateless_exact(law, points, relative_step * 1.0e-3, 1.0);
}

TEST_CASE("Mindlin shell section tangent is exact")
{
    using Law = fall_n::mat::ElasticShellSection;
    const Law law{{.E = 30000.0, .nu = 0.2, .t = 0.2}};
    VecN<8> strain;
    strain << 2.0e-4, -1.0e-4, 5.0e-5, 1.0e-3, -2.0e-3, 5.0e-4, 1.0e-4, -2.0e-4;
    const std::vector<StrainPoint<Law>> points{{"membrane, bending and transverse shear", strain}};
    check_stateless_exact(law, points, relative_step * 1.0e-3, 1.0);
}

TEST_CASE("Saint Venant-Kirchhoff tangent is exact")
{
    using Law = fall_n::mat::SvkElastic<3>;
    constexpr double E = 200.0;
    constexpr double nu = 0.3;
    const Law law{E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))};
    // Green-Lagrange strain, engineering shear.
    const std::vector<StrainPoint<Law>> points{
        {"moderate stretch and shear", voigt6(0.05, -0.02, 0.01, 0.03, -0.01, 0.02)},
        {"large stretch", voigt6(0.2, 0.1, -0.05, 0.08, 0.04, -0.06)}};
    check_stateless_exact(law, points, relative_step * 0.1, 0.1);
}

TEST_CASE("compressible neo-Hookean tangent is exact")
{
    using Law = fall_n::mat::NeoHookeanElastic<3>;
    constexpr double E = 200.0;
    constexpr double nu = 0.3;
    const Law law{E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))};
    // Green-Lagrange strain, engineering shear; C = 2E + I stays positive.
    const std::vector<StrainPoint<Law>> points{
        {"moderate stretch and shear", voigt6(0.05, -0.02, 0.01, 0.03, -0.01, 0.02)},
        {"large stretch", voigt6(0.2, 0.1, -0.05, 0.08, 0.04, -0.06)},
        {"compression", voigt6(-0.1, -0.05, -0.08, 0.02, 0.01, 0.0)}};
    check_stateless_exact(law, points, relative_step * 0.1, 0.1);
}

// ===========================================================================
//  Uniaxial path-dependent laws (class: exact)
// ===========================================================================

TEST_CASE("Menegotto-Pinto tangent is exact on every branch")
{
    // The tangent is the derivative of the Menegotto-Pinto curve on the
    // branch chosen from the committed reversal point.
    constexpr double E0 = 200000.0;
    constexpr double fy = 420.0;
    const fall_n::mat::MenegottoPinto steel{{.E = E0, .fy = fy, .b = 0.01}};
    const double ey = fy / E0;
    const std::vector<UniaxialPath> probes{
        {"virgin branch below yield", {}, 0.5 * ey},
        {"virgin branch past yield", {}, 3.0 * ey},
        {"virgin branch in compression", {}, -1.5 * ey},
        {"loading after a committed step", {3.0 * ey}, 4.0 * ey},
        {"unloading after yield", {3.0 * ey}, 2.0 * ey},
        {"reversal into compressive yield", {3.0 * ey}, -2.0 * ey},
        {"reloading after a reversal", {3.0 * ey, -2.0 * ey}, 0.5 * ey}};
    check_uniaxial_exact(steel, probes, relative_step * ey, 1.0e-3 * E0);
}

TEST_CASE("Kent-Park tangent is exact on its smooth branches")
{
    const fall_n::mat::KentPark concrete{
        {.fc = 30.0, .ft = 3.0, .softening = 10.0, .transition = 0.25}};
    const double Ec = concrete.initial_modulus();
    const double h = relative_step * 2.0e-3;

    // Ec = 30000 MPa; crack onset 1e-4, rounded peak on [8.9e-5, 1.14e-4],
    // zero tensile stress at 1.1e-3. After a committed -2.5e-3 the plastic
    // strain is -1.67e-3.
    const std::vector<UniaxialPath> smooth{
        {"compression ascending branch", {}, -1.0e-3},
        {"compression descending branch", {}, -2.5e-3},
        {"tension before cracking", {}, 5.0e-5},
        {"tension rounded peak", {}, 1.0e-4},
        {"tension softening", {}, 6.0e-4},
        {"compression unloading", {-2.5e-3}, -2.0e-3},
        {"compression reloading", {-2.5e-3, -1.8e-3}, -2.2e-3},
        {"tension unloading after cracking", {6.0e-4}, 3.0e-4},
        {"tension reloading after compression", {-2.5e-3, 6.0e-4}, 3.0e-4}};
    check_uniaxial_exact(concrete, smooth, h, 1.0e-3 * Ec);

    // The constant-stress branches report 1e-6 Ec instead of zero so the
    // global matrix stays regular.
    const std::vector<UniaxialPath> regularized{
        {"closed gap after compression", {-2.5e-3}, -1.0e-3},
        {"open gap after compression and tension", {-2.5e-3, 6.0e-4}, -5.0e-4},
        {"fully open crack", {2.0e-3}, 5.0e-4},
        {"residual compressive plateau", {}, -1.0e-2}};
    for (const auto& probe : regularized) {
        const auto state = replay_uniaxial(concrete, probe.history);
        const double C = fall_n::test::tangent(concrete, strain1(probe.trial), state)(0, 0);
        const double fd = uniaxial_difference(concrete, state, probe.trial, h);
        INFO(probe.name << ": tangent " << C << ", difference " << fd);
        CHECK(C == doctest::Approx(1.0e-6 * Ec).epsilon(1.0e-12));
        CHECK(std::abs(fd) <= 1.0e-9 * Ec);
        record_gap(std::format("{}, tangent over 1e-6 Ec minus 1", probe.name),
                   C / (1.0e-6 * Ec) - 1.0, 1.0e-12, "1e-6 Ec on a constant-stress branch");
    }
}

// ===========================================================================
//  J2 plasticity (class: exact)
// ===========================================================================

TEST_CASE("J2 radial return tangent is consistent")
{
    using Law = fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>;
    const Law law{{.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 1000.0}};
    check_exact(law, j2_probes<Law>(), relative_step * 1.25e-3, 200.0);
}

TEST_CASE("J2 Newton consistency return keeps the consistent tangent")
{
    using Law =
        fall_n::mat::Plasticity<fall_n::mat::Solid3D, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, fall_n::mat::NewtonReturn<>>;
    const Law law{{.E = 200000.0, .nu = 0.3, .sigma_y = 250.0, .H = 1000.0}};
    check_exact(law, j2_probes<Law>(), relative_step * 1.25e-3, 200.0);
}

// Uniaxial stress. The plastic slope E H / (E + H) is E / 11, large enough
// that the rounding of a trial stress near 1e3 MPa stays far below the gate
// at this step.
TEST_CASE("J2 uniaxial-stress radial return tangent is consistent")
{
    using Law = fall_n::mat::J2Plasticity<fall_n::mat::Uniaxial>;
    constexpr double E = 200000.0;
    const Law law{{.E = E, .nu = 0.3, .sigma_y = 250.0, .H = 20000.0}};
    check_uniaxial_exact(law, j2_uniaxial_probes(250.0 / E), relative_step * 1.25e-3, 1.0e-3 * E);
}

TEST_CASE("J2 uniaxial-stress Newton consistency return keeps the consistent tangent")
{
    using Law =
        fall_n::mat::Plasticity<fall_n::mat::Uniaxial, fall_n::mat::VonMises,
                                fall_n::mat::LinearIsotropicHardening, fall_n::mat::AssociatedFlow,
                                fall_n::mat::EquivalentYield, fall_n::mat::NewtonReturn<>>;
    constexpr double E = 200000.0;
    const Law law{{.E = E, .nu = 0.3, .sigma_y = 250.0, .H = 20000.0}};
    check_uniaxial_exact(law, j2_uniaxial_probes(250.0 / E), relative_step * 1.25e-3, 1.0e-3 * E);
}

// ===========================================================================
//  3D concrete laws
// ===========================================================================

TEST_CASE("cyclic crack-band concrete returns a secant tangent by default")
{
    using Law = fall_n::mat::CyclicCrackBand3D;
    const fall_n::mat::CrackBandParameters concrete{
        .fc = 30.0, .E = 30000.0, .nu = 0.2, .ft = 3.0, .Gf = 0.1, .band_width = 100.0};
    const Law law{concrete};
    const double h = relative_step * 1.0e-3;

    // Crack onset 1e-4, softening scale 3.3e-4, crack closure strain
    // 3.06e-4 after the opening below.
    const VecN<6> opened = voigt6(4.0e-4, 5.0e-5, 5.0e-5, 0.0, 0.0, 2.0e-5);
    const std::vector<StrainPath<Law>> frozen{
        {"tension below the damage threshold",
         {},
         voigt6(5.0e-5, 3.0e-5, 4.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"compression on the ascending branch",
         {},
         voigt6(-1.0e-3, -4.0e-4, -6.0e-4, 1.0e-4, 0.0, -5.0e-5)},
        {"tension unloading at frozen damage", {opened}, 0.5 * opened},
        {"crack reclosure in compression",
         {opened},
         voigt6(-1.0e-4, -5.0e-5, -5.0e-5, 0.0, 0.0, 1.0e-5)}};
    check_exact(law, frozen, h, 30.0);

    const std::vector<StrainPath<Law>> loading{
        {"tension softening from the virgin state", {}, opened},
        {"tension softening after a committed step", {0.5 * opened}, opened}};
    check_secant(law, loading);

    // CrackBandTangent::central_fd returns a central difference of the same response with
    // a step of 0.5e-4 times the strain scale; its truncation error is of
    // order (step / softening scale)^2, about 1e-8.
    const Law numerical{concrete, {.tangent = fall_n::mat::CrackBandTangent::central_fd}};
    check_exact(numerical, loading, h, 30.0, 1.0e-5);
}

TEST_CASE("fixed crack-band concrete returns a secant tangent")
{
    using Law = fall_n::mat::FixedCrackBand3D;
    const Law law{{.fc = 30.0, .E = 30000.0, .nu = 0.2, .ft = 3.0, .Gf = 0.1, .band_width = 100.0}};
    const double h = relative_step * 1.0e-3;

    // The opening forms one crack close to x; on unloading every local
    // normal strain stays positive and the damage stays frozen.
    const VecN<6> opened = voigt6(4.0e-4, 5.0e-5, 4.0e-5, 1.0e-5, 2.0e-5, 3.0e-5);
    const std::vector<StrainPath<Law>> frozen{
        {"uncracked tension", {}, voigt6(5.0e-5, 3.0e-5, 4.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"tension unloading after cracking", {opened}, 0.5 * opened}};
    check_exact(law, frozen, h, 30.0);

    const std::vector<StrainPath<Law>> secant{
        {"cracked tension loading", {opened}, 1.5 * opened},
        {"uncracked compression", {}, voigt6(-1.0e-3, -4.0e-4, -6.0e-4, 1.0e-4, 0.0, -5.0e-5)}};
    check_secant(law, secant);
}

TEST_CASE("Ko-Bathe tangents: consistent without cracks, secant with them")
{
    const fall_n::mat::KoBathe3D model{30.0};
    const double h = relative_step * 1.0e-3;
    const double floor = 1.0e-3 * model.young_modulus();

    // The crushed point flows on the three surfaces; the stretched one opens one crack normal to x
    // (8.3 MPa without it against f_t = 2.9).
    const VecN<6> crushed = voigt6(-6.0e-4, -1.5e-4, -1.5e-4, 0.0, 0.0, 5.0e-5);
    const VecN<6> stretched = voigt6(3.0e-4, 2.0e-5, 2.0e-5, 0.0, 0.0, 0.0);

    const std::vector<StrainPath<fall_n::mat::KoBathe3D>> uncracked{
        {"uncracked tension from the virgin state",
         {},
         voigt6(4.0e-5, 1.0e-5, 1.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {"compression from the virgin state", {}, crushed},
        {"compression past a committed step", {0.5 * crushed}, crushed},
        {"compression past the peak", {5.0 * crushed}, 6.0 * crushed},
        {"compression unloading", {crushed}, 0.5 * crushed},
        {"compression reloading below the previous peak", {crushed, 0.4 * crushed}, 0.8 * crushed}};
    check_exact(fall_n::test::with_tangent(model, fall_n::mat::Tangent::consistent), uncracked, h,
                floor);

    // Below both octahedral peaks and without flow the secant matrix is the derivative. It stays
    // symmetric and positive definite where the point flows, where it is not. It is the
    // tangent of a law built without options.
    REQUIRE(model.tangent_mode() == fall_n::mat::Tangent::secant);
    check_exact(model, {uncracked[4], uncracked[5]}, h, floor);
    const fall_n::mat::KoBatheVariables3D virgin{};
    const auto C_flow =
        fall_n::test::tangent(model, kinematic<fall_n::mat::Strain<6>>(crushed), virgin);
    CHECK(asymmetry(C_flow) <= symmetry_tolerance);
    CHECK(positive_definite(C_flow));
    record_gap("secant at a flowing point, asymmetry", asymmetry(C_flow), symmetry_tolerance,
               "a symmetric secant");

    // Cracked point: the tangent is the secant of the elastic strain, stress = C (strain - plastic
    // strain), while the crack does not open further.
    const auto cracked = replay(model, {stretched});
    REQUIRE(cracked.num_cracks >= 1);
    const VecN<6> trial = 0.25 * stretched;
    const auto k = kinematic<fall_n::mat::Strain<6>>(trial);
    auto stepped = cracked;
    fall_n::test::commit(model, stepped, k);
    REQUIRE(stepped.num_cracks == cracked.num_cracks);
    const auto C = fall_n::test::tangent(model, k, cracked);
    const auto s = fall_n::test::stress(model, k, cracked);
    const VecN<6> sigma = s.components();
    const VecN<6> elastic_strain = trial - stepped.eps_plastic;
    const double secant_gap = relative_gap(C * elastic_strain, sigma, 1.0e-12);
    CHECK(asymmetry(C) <= symmetry_tolerance);
    CHECK(secant_gap <= 1.0e-10);
    record_gap("cracked point, asymmetry", asymmetry(C), symmetry_tolerance, "a symmetric secant");
    record_gap("cracked point, relative gap of D eps_e to sigma", secant_gap, 1.0e-10,
               "the stress of the law");
}

TEST_CASE("Ko-Bathe plane-stress tangent condenses the one of the 3D law")
{
    const fall_n::mat::KoBathePlaneStress model{21.0};
    const double h = 1.0e-8;
    const std::vector<StrainPath<fall_n::mat::KoBathePlaneStress>> probes{
        {"tension before the crack", {}, voigt3(5.0e-5, 1.5e-5, 1.0e-5)},
        {"biaxial compression", {}, voigt3(-3.0e-4, -0.9e-4, 2.0e-5)},
        {"biaxial compression past the peak", {}, voigt3(-4.0e-3, -1.2e-3, 2.0e-4)},
        {"biaxial compression unloading",
         {voigt3(-3.0e-4, -0.9e-4, 0.0)},
         voigt3(-1.5e-4, -0.45e-4, 0.0)}};
    check_exact(fall_n::test::with_tangent(model, fall_n::mat::Tangent::consistent), probes, h,
                1.0e-3 * model.young_modulus());
}

// ===========================================================================
//  Finite-strain damage (class: exact)
// ===========================================================================

TEST_CASE("finite-strain damage tangent is consistent with its local update")
{
    using Law = fall_n::mat::NeoHookeanDamage<3>;
    using State = Law::variables_type;
    const Law law{fall_n::mat::NeoHookean<3>::from_E_nu(30000.0, 0.2)};
    const double h = relative_step * 2.0e-3;

    // The const response degrades with the damage it is given. The stepped
    // response first applies the local update to a copy of the committed
    // history, as every evaluation of the law does; the committed history
    // itself never changes.
    const auto stepped_stress = [&law](const State& committed, const VecN<6>& x) {
        State trial_state = committed;
        const auto k = kinematic<fall_n::mat::Strain<6>>(x);
        fall_n::test::commit(law, trial_state, k);
        const auto s = fall_n::test::stress(law, k, trial_state);
        const VecN<6> out = s.components();
        return out;
    };

    // Damage threshold 1e-4, softening scale 5e-3; the driving force is the
    // norm of the positive principal Green-Lagrange strains.
    const VecN<6> loaded = voigt6(2.0e-3, -8.0e-4, -6.0e-4, 2.0e-4, 1.0e-4, 4.0e-4);
    const std::vector<StrainPath<Law>> probes{
        {"below the damage threshold", {}, voigt6(5.0e-5, -2.0e-5, -1.0e-5, 2.0e-5, 0.0, 1.0e-5)},
        {"damage loading from the virgin state", {}, loaded},
        {"damage loading after a committed step", {0.5 * loaded}, loaded},
        {"unloading at frozen damage", {loaded}, 0.5 * loaded},
        {"reversed strain at frozen damage", {loaded}, -0.5 * loaded},
        {"reloading past the previous maximum", {loaded, 0.5 * loaded}, 1.3 * loaded}};

    for (const auto& probe : probes) {
        const State committed = replay(law, probe.history);
        State trial_state = committed;
        const auto k = kinematic<fall_n::mat::Strain<6>>(probe.trial);
        fall_n::test::commit(law, trial_state, k);
        const auto C = fall_n::test::tangent(law, k, trial_state);
        const MatN<6> C_fd =
            central_difference<6>([&stepped_stress, &committed](
                                      const VecN<6>& x) { return stepped_stress(committed, x); },
                                  probe.trial, h);
        const double gap = relative_gap(C, C_fd, 30.0);
        INFO(probe.name << ": relative gap " << gap);
        CHECK(gap <= exact_tolerance);
        record_gap(std::format("{}, relative gap", probe.name), gap, exact_tolerance,
                   "central difference of the stepped stress");
    }
}

// ===========================================================================
//  Fiber section (class: exact, inherited from its fibers)
// ===========================================================================

TEST_CASE("fiber section tangent is exact")
{
    using SectionStrain = fall_n::mat::BeamStrain<6, 3>;
    const double h = relative_step * 1.0e-3;

    // Generalized strain: axial strain, curvatures about y and z, shear
    // strains, twist; fiber strain = e0 - z ky + y kz. Under `bent` the
    // concrete rows sit at 7.5e-4, 2.5e-4, -2.5e-4, -7.5e-4, -1.25e-3 and
    // -1.75e-3 and the bars below yield, clear of every Kent-Park kink; no
    // fiber reaches the closed gap or the residual plateau.
    const VecN<6> bent = voigt6(-5.0e-4, 6.0e-3, 0.0, 1.0e-4, -5.0e-5, 2.0e-4);
    const std::vector<SectionPath> probes{
        {"elastic from the virgin state", {}, voigt6(-1.0e-4, 2.0e-4, 1.0e-4, 1.0e-4, 0.0, 1.0e-4)},
        {"loading past cracking", {0.6 * bent}, bent},
        {"unloading", {bent}, 0.7 * bent},
        {"reloading", {bent, 0.4 * bent}, 0.8 * bent},
        {"reversed bending", {bent}, -0.5 * bent}};

    for (const auto& probe : probes) {
        auto section = rc_section().points(1, fall_n::mat::AnyRef{});
        for (const auto& e : probe.history) {
            REQUIRE(section.commit(0, kinematic<SectionStrain>(e)) ==
                    fall_n::mat::LawStatus::solved);
        }
        const auto D = section.tangent(0, kinematic<SectionStrain>(probe.trial));
        const MatN<6> D_fd = central_difference<6>(
            [&section](const VecN<6>& x) {
                const auto forces = section.stress(0, kinematic<SectionStrain>(x));
                const VecN<6> out = forces.components();
                return out;
            },
            probe.trial, h);
        const double gap = relative_gap(D, D_fd, 1.0);
        INFO(probe.name << ": relative gap " << gap);
        CHECK(gap <= exact_tolerance);
        record_gap(std::format("{}, relative gap", probe.name), gap, exact_tolerance,
                   "central difference of the stress");
    }
}
