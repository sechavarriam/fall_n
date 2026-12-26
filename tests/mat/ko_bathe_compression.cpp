// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Compression and load reversal of the 3D Ko–Bathe law at one point: the uniaxial curves and the
// biaxial strength against the figures of its source [Ko-Bathe2026_NewConcreteMaterialModel], the
// response in tension after compression and in compression after cracking, the continuity of the
// stress, the work of closed cycles and the consistent tangent.

#include <fall_n/mat/KoBathe3D.hh>

#include <Eigen/Dense>

#include "doctest.h"
#include "law_point.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

using fall_n::mat::KoBathe3D;
using fall_n::mat::Strain;
using fall_n::mat::Tangent;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Mat6 = Eigen::Matrix<double, 6, 6>;

Strain<6> solid_strain(const Vec6& eps)
{
    Strain<6> strain;
    strain.set_components(eps);
    return strain;
}

Vec6 stress_at(const fall_n::test::LawPoint<KoBathe3D>& law,
               const Vec6& eps,
               const fall_n::mat::KoBatheVariables3D& state)
{
    const auto stress = law.stress(solid_strain(eps), state);
    return stress.components();
}

// A point under an axial strain with stress-free transverse faces: y and z free in uniaxial
// loading, only y in equal biaxial loading along x and z. The free strain follows its root by
// continuity from the last step.
class FreePoint {
public:
    enum class Loading { uniaxial, biaxial };

    explicit FreePoint(double fc, Loading loading = Loading::uniaxial)
        : law_{KoBathe3D{fc}}, loading_{loading}
    {
    }

    // Axial stress at an axial strain, after committing it.
    double advance(double axial)
    {
        double width = 0.5 * std::abs(axial - axial_) + 1.0e-7;
        double lo = transverse_;
        double hi = transverse_;
        while (transverse_stress(axial, lo) > 0.0)
            lo -= (width *= 1.5);
        width = 0.5 * std::abs(axial - axial_) + 1.0e-7;
        while (transverse_stress(axial, hi) < 0.0)
            hi += (width *= 1.5);
        for (int i = 0; i < 60; ++i) {
            const double mid = 0.5 * (lo + hi);
            (transverse_stress(axial, mid) > 0.0 ? hi : lo) = mid;
        }
        transverse_ = 0.5 * (lo + hi);
        axial_ = axial;
        const Vec6 eps = strain(axial, transverse_);
        const double stress = stress_at(law_, eps, state_)[0];
        law_.commit(state_, solid_strain(eps));
        return stress;
    }

    // Walks to an axial strain in steps of at most `step`; returns the final stress.
    double walk(double axial, double step)
    {
        const double start = axial_;
        const int n = std::max(1, static_cast<int>(std::ceil(std::abs(axial - start) / step)));
        double stress = 0.0;
        for (int i = 1; i <= n; ++i) {
            stress = advance(start + (axial - start) * i / n);
            largest = std::max(largest, stress);
            smallest = std::min(smallest, stress);
        }
        return stress;
    }

    [[nodiscard]] const fall_n::mat::KoBatheVariables3D& variables() const { return state_; }
    [[nodiscard]] double ft() const
    {
        return law_.law().parameters().tp * law_.law().parameters().fc;
    }

    double largest{0.0};  // largest axial stress walked through
    double smallest{0.0}; // most compressive one

private:
    [[nodiscard]] Vec6 strain(double axial, double transverse) const
    {
        Vec6 eps = Vec6::Zero();
        eps[0] = axial;
        eps[1] = transverse;
        eps[2] = loading_ == Loading::uniaxial ? transverse : axial;
        return eps;
    }
    [[nodiscard]] double transverse_stress(double axial, double transverse) const
    {
        return stress_at(law_, strain(axial, transverse), state_)[1];
    }

    fall_n::test::LawPoint<KoBathe3D> law_;
    Loading loading_;
    fall_n::mat::KoBatheVariables3D state_{};
    double axial_{0.0};
    double transverse_{0.0};
};

// Committed states that visit tension, cracks, flow, the descending branch and unloading, with
// the strain each one was committed at.
std::vector<std::pair<Vec6, fall_n::mat::KoBatheVariables3D>>
visited_states(const fall_n::test::LawPoint<KoBathe3D>& law)
{
    const auto voigt = [](double xx, double yy, double zz, double yz, double xz, double xy) {
        Vec6 eps;
        eps << xx, yy, zz, yz, xz, xy;
        return eps;
    };
    const std::vector<std::vector<Vec6>> paths{
        {voigt(6.0e-5, -1.0e-5, -1.0e-5, 1.0e-5, 0.0, 2.0e-5)},
        {voigt(4.0e-4, -5.0e-5, -5.0e-5, 5.0e-5, 0.0, 1.0e-4)},
        {voigt(-1.0e-3, 2.0e-4, 1.5e-4, 1.0e-4, 0.0, 2.0e-4)},
        {voigt(-5.0e-3, 1.0e-3, 8.0e-4, 2.0e-4, 1.0e-4, 5.0e-4)},
        {voigt(-2.0e-3, 4.0e-4, 3.0e-4, 1.0e-4, 0.0, 2.0e-4),
         voigt(-1.5e-3, 3.0e-4, 2.5e-4, 1.0e-4, 0.0, 1.0e-4)},
        {voigt(1.0e-3, 0.0, 0.0, 0.0, 0.0, 2.0e-4),
         voigt(-1.0e-3, 2.0e-4, 1.0e-4, 0.0, 0.0, 1.0e-4)}};
    std::vector<std::pair<Vec6, fall_n::mat::KoBatheVariables3D>> visited;
    for (const auto& path : paths) {
        fall_n::mat::KoBatheVariables3D state{};
        Vec6 from = Vec6::Zero();
        for (const Vec6& to : path) {
            constexpr int n = 40;
            for (int i = 1; i <= n; ++i) {
                law.commit(state, solid_strain(from + (to - from) * i / n));
            }
            from = to;
        }
        visited.emplace_back(from, state);
    }
    return visited;
}

} // namespace

TEST_CASE("uniaxial compression reaches f'c and descends")
{
    // Points read from the curves «Present» of Fig. 9 of the source, strain and stress in MPa. The
    // printed equations give a stiffer ascending branch than the figure, up to 18 %.
    struct Curve {
        double fc;
        std::vector<std::pair<double, double>> points;
    };
    const std::vector<Curve> figure{
        {21.0, {{5.0e-4, 8.4}, {1.2e-3, 14.4}, {1.7e-3, 16.4}, {2.5e-3, 18.4}, {4.2e-3, 20.4}}},
        {30.0, {{6.0e-4, 13.6}, {1.2e-3, 20.0}, {1.6e-3, 23.2}, {2.4e-3, 26.4}, {4.7e-3, 29.6}}},
        {35.0, {{6.0e-4, 15.2}, {1.0e-3, 20.0}, {1.5e-3, 24.8}, {2.3e-3, 29.6}, {4.4e-3, 34.4}}}};
    for (const auto& curve : figure) {
        FreePoint point{curve.fc};
        for (const auto& [strain, stress] : curve.points) {
            const double computed = -point.walk(-strain, 2.0e-5);
            INFO("f'c = " << curve.fc << " MPa, strain " << strain << ": " << computed
                          << " against " << stress << " MPa");
            CHECK(computed == doctest::Approx(stress).epsilon(0.20));
        }
        const double last = -point.walk(-1.0e-2, 2.0e-5);
        const double strength = -point.smallest;
        INFO("f'c = " << curve.fc << " MPa, strength " << strength << ", at 0.010 " << last);
        CHECK(strength == doctest::Approx(curve.fc).epsilon(0.10));
        CHECK(last < 0.8 * strength);
    }
}

TEST_CASE("equal biaxial compression is stronger than uniaxial compression")
{
    // Tests give 1.16·f'c (Kupfer, Hilsdorf and Rüsch); the surfaces of the law give about 1.35.
    FreePoint uniaxial{32.0};
    FreePoint biaxial{32.0, FreePoint::Loading::biaxial};
    uniaxial.walk(-6.0e-3, 2.0e-5);
    biaxial.walk(-6.0e-3, 2.0e-5);
    const double ratio = biaxial.smallest / uniaxial.smallest;
    INFO("ratio of strengths " << ratio);
    CHECK(ratio > 1.10);
    CHECK(ratio < 1.40);
}

TEST_CASE("the compression curve does not depend on the step")
{
    FreePoint coarse{30.0};
    FreePoint fine{30.0};
    for (const double strain : {5.0e-4, 1.0e-3, 2.0e-3, 4.0e-3}) {
        const double a = coarse.walk(-strain, 1.0e-4);
        const double b = fine.walk(-strain, 5.0e-6);
        INFO("strain " << strain << ": " << a << " and " << b << " MPa");
        CHECK(a == doctest::Approx(b).epsilon(0.01));
    }
}

TEST_CASE("compression does not raise the tensile strength")
{
    for (const double compression : {0.0, 5.0e-4, 1.0e-3, 2.0e-3, 4.0e-3}) {
        FreePoint point{30.0};
        point.walk(-compression, 2.0e-5);
        const double from = -compression;
        point.largest = 0.0;
        point.walk(from + 6.0e-3, 2.0e-6);
        INFO("after compression to " << from << ": largest tension " << point.largest / point.ft()
                                     << " f_t");
        CHECK(point.variables().num_cracks == 1);
        CHECK(point.largest <= 1.01 * point.ft());
        CHECK(point.largest >= 0.90 * point.ft());
    }
}

TEST_CASE("a crack that closes leaves the compression curve unchanged")
{
    FreePoint intact{30.0};
    std::vector<double> reference;
    const std::vector<double> strains{-1.0e-3, -2.0e-3, -3.0e-3, -5.0e-3};
    for (const double strain : strains) {
        reference.push_back(intact.walk(strain, 2.0e-5));
    }
    for (const double opening : {5.0e-4, 2.0e-3, 5.0e-3}) {
        FreePoint point{30.0};
        point.walk(opening, 1.0e-5);
        REQUIRE(point.variables().num_cracks == 1);
        for (std::size_t i = 0; i < strains.size(); ++i) {
            const double stress = point.walk(strains[i], 1.0e-5);
            INFO("opening " << opening << ", strain " << strains[i]);
            CHECK(stress == doctest::Approx(reference[i]).epsilon(0.02));
        }
    }
}

TEST_CASE("a committed strain returns the committed stress")
{
    // Up to the part of a surface that the return at a fixed Lode angle leaves, of second order in
    // the step.
    for (const auto& policy :
         {fall_n::mat::KoBathe3DOptions{}, fall_n::mat::KoBathe3DOptions::paper()}) {
        const fall_n::test::LawPoint law{KoBathe3D{30.0, policy}};
        for (const auto& [eps, state] : visited_states(law)) {
            // The stress just committed, seen from the state before, is the one of this state.
            const Vec6 step = 1.0e-5 * eps.normalized();
            fall_n::mat::KoBatheVariables3D next = state;
            const Vec6 before = stress_at(law, eps + step, state);
            law.commit(next, solid_strain(eps + step));
            const Vec6 after = stress_at(law, eps + step, next);
            INFO("strain " << eps.transpose() << ", cracks " << state.num_cracks << " then "
                           << next.num_cracks);
            CHECK((after - before).norm() <= 1.0e-6 * 30.0);
        }
    }
}

TEST_CASE("the stress is a continuous function of the trial strain")
{
    // From each committed state the trial strain moves along random directions. The change of the
    // stress over one sample stays below a multiple of the initial stiffness. The preset of the
    // source closes its cracks abruptly, which jumps the shear, so it runs with the closure ramp.
    std::mt19937 generator{20261215};
    auto source = fall_n::mat::KoBathe3DOptions::paper();
    source.stabilization.smooth_closure = true;
    source.stabilization.closure_strain = 1.0e-5;
    for (const auto& policy : {fall_n::mat::KoBathe3DOptions{}, source}) {
        const fall_n::test::LawPoint law{KoBathe3D{30.0, policy}};
        const double stiffness = law.law().parameters().Ke + 4.0 / 3.0 * law.law().parameters().Ge;
        double worst = 0.0;
        for (const auto& [eps, state] : visited_states(law)) {
            for (int k = 0; k < 12; ++k) {
                Vec6 direction;
                for (int i = 0; i < 6; ++i) {
                    direction[i] = static_cast<double>(generator()) / 4294967296.0 - 0.5;
                }
                direction.normalize();
                constexpr int n = 2000;
                constexpr double h = 4.0e-4 / n;
                Vec6 previous = stress_at(law, eps, state);
                for (int i = 1; i <= n; ++i) {
                    const Vec6 sigma = stress_at(law, eps + i * h * direction, state);
                    worst = std::max(worst, (sigma - previous).norm() / (stiffness * h));
                    previous = sigma;
                }
            }
        }
        INFO("eta_N " << policy.stabilization.eta_N << ", largest |dσ|/(E_0·|dε|) " << worst);
        CHECK(worst < 10.0);
    }
}

TEST_CASE("the stress is continuous where the confinement of the failure curves starts")
{
    // Compression along z with a lateral strain and a shear in proportion, committed in steps of
    // 10⁻⁴. In the step in which the hydrostatic plastic strain passes 0.45/K_e the trial strain
    // crosses the start of the fits of the source for the shape of fp₂
    // [Ko-Bathe2026_NewConcreteMaterialModel, Eq. (C.1)], whose slope is unbounded there. Over
    // 1/4000 of that step the stress stays below a multiple of the initial stiffness. With the
    // shape taken at the hydrostatic plastic strain that the same evaluation returns it moved 100
    // to 300 times that stiffness. Each path runs from a virgin point and from a point with a
    // closed crack normal to x, whose return repeats and must settle.
    const fall_n::test::LawPoint law{KoBathe3D{37.3}};
    const double stiffness = law.law().parameters().Ke + 4.0 / 3.0 * law.law().parameters().Ge;
    const double onset = 0.45 / law.law().parameters().Ke;
    struct Path {
        double lateral, shear;
    };
    for (const Path path : {Path{0.04, 0.7}, Path{0.0, 0.0}, Path{-0.2, 0.3}}) {
        for (const bool cracked : {false, true}) {
            Vec6 direction;
            direction << path.lateral, path.lateral, -1.0, -path.shear, -0.5 * path.shear, 0.0;
            constexpr double step = 1.0e-4;
            constexpr int n = 4000;
            fall_n::mat::KoBatheVariables3D state{};
            if (cracked) {
                // Tension along x past the end of the band and back to zero.
                const double opened =
                    1.5 * 2.0 * law.law().parameters().Gf /
                    (law.law().parameters().tension_softening().ft * law.law().parameters().lb);
                for (int i = 1; i <= 100; ++i) {
                    Vec6 eps = Vec6::Zero();
                    eps[0] = opened * (i <= 50 ? i : 100 - i) / 50.0;
                    law.commit(state, solid_strain(eps));
                }
                REQUIRE(state.num_cracks == 1);
            }
            bool crossed = false;
            for (int i = 1; i <= 80 && !crossed; ++i) {
                const Vec6 from = (i - 1) * step * direction;
                const Vec6 to = i * step * direction;
                fall_n::mat::KoBatheVariables3D next = state;
                law.commit(next, solid_strain(to));
                if (next.ep1 >= onset) {
                    crossed = true;
                    REQUIRE(state.ep1 < onset);
                    double worst = 0.0;
                    Vec6 previous = stress_at(law, from, state);
                    for (int k = 1; k <= n; ++k) {
                        const Vec6 sigma = stress_at(
                            law, from + (static_cast<double>(k) / n) * (to - from), state);
                        worst = std::max(worst, (sigma - previous).norm());
                        previous = sigma;
                    }
                    const double elastic = stiffness * (to - from).norm() / n;
                    INFO("lateral " << path.lateral << ", shear " << path.shear << ", cracked "
                                    << cracked << ", step " << i << ", largest |dσ|/(E_0·|dε|) "
                                    << worst / elastic);
                    CHECK(worst < 3.0 * elastic);
                }
                state = next;
            }
            CHECK(crossed);
        }
    }
}

TEST_CASE("closed strain cycles take work")
{
    std::mt19937 generator{7};
    const fall_n::test::LawPoint law{KoBathe3D{30.0}};
    double least = std::numeric_limits<double>::infinity();
    for (int cycle = 0; cycle < 40; ++cycle) {
        fall_n::mat::KoBatheVariables3D state{};
        Vec6 eps = Vec6::Zero();
        Vec6 sigma = Vec6::Zero();
        double work = 0.0;
        const auto walk = [&](const Vec6& to) {
            const Vec6 from = eps;
            constexpr int n = 200;
            for (int i = 1; i <= n; ++i) {
                const Vec6 next = from + (to - from) * i / n;
                const Vec6 stress = stress_at(law, next, state);
                work += 0.5 * (sigma + stress).dot(next - eps);
                law.commit(state, solid_strain(next));
                eps = next;
                sigma = stress;
            }
        };
        for (int corner = 0; corner < 4; ++corner) {
            Vec6 to;
            for (int i = 0; i < 6; ++i) {
                const double u = static_cast<double>(generator()) / 4294967296.0;
                to[i] = i < 3 ? -2.0e-3 + 2.6e-3 * u : 1.0e-3 * (u - 0.5);
            }
            walk(to);
        }
        walk(Vec6::Zero());
        least = std::min(least, work);
    }
    INFO("least work of a cycle " << least << " MPa");
    CHECK(least > 0.0);
}

TEST_CASE("the consistent tangent is the derivative of the stress")
{
    fall_n::test::LawPoint law{fall_n::test::with_tangent(KoBathe3D{30.0}, Tangent::consistent)};
    const double scale = law.law().young_modulus();
    for (const auto& [eps, state] : visited_states(law)) {
        for (const double factor : {1.02, 1.2, 0.9}) {
            const Vec6 trial = factor * eps;
            fall_n::mat::KoBatheVariables3D next = state;
            law.commit(next, solid_strain(trial));
            if (next.num_cracks > 0) {
                continue; // the secant matrix of a cracked point is not the derivative
            }
            const Mat6 D = law.tangent(solid_strain(trial), state);
            Mat6 difference;
            constexpr double h = 1.0e-8;
            for (int j = 0; j < 6; ++j) {
                Vec6 plus = trial;
                Vec6 minus = trial;
                plus[j] += h;
                minus[j] -= h;
                difference.col(j) =
                    (stress_at(law, plus, state) - stress_at(law, minus, state)) / (2.0 * h);
            }
            INFO("strain " << trial.transpose() << "\nflow " << (next.ep2 > state.ep2)
                           << ", relative difference " << (D - difference).norm() / scale);
            CHECK((D - difference).norm() <= 1.0e-4 * scale);
        }
    }
}
