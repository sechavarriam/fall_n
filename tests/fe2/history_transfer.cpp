// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Unit tests for the transfer of uniaxial material history from a macro fiber to a local rebar.

#include <cmath>
#include <format>
#include <vector>

#include "doctest.h"
#include "law_point.hh"

#include <fall_n/fe2/history/Sample.hh>
#include <fall_n/mat/MenegottoPinto.hh>

using namespace fall_n;

namespace {

constexpr double E = 200000.0;
constexpr double fy = 420.0;
constexpr double b = 0.01;
constexpr std::string_view tag = "fall_n::MenegottoPintoVariables:v1";

[[nodiscard]] mat::Strain<1> strain(double eps)
{
    mat::Strain<1> e;
    e.set_components(eps);
    return e;
}

[[nodiscard]] fe2::history::Key macro_site_key()
{
    fe2::history::Key key{};
    key.site.element_id = 7;
    key.site.section_point = 2;
    key.role = fe2::history::Role::fiber;
    key.material_index = 3;
    key.y = 0.085;
    key.z = -0.085;
    return key;
}

// Drives a macro steel fiber along a cyclic strain path and records its history.
struct MacroFiberHistory {
    mat::MenegottoPinto steel{{.E = E, .fy = fy, .b = b}};
    mat::MenegottoPintoVariables state{};
    fe2::history::Key key = macro_site_key();
    std::vector<fe2::history::Sample> history;

    MacroFiberHistory()
    {
        const std::vector<double> eps_path{0.0, 0.0010, 0.0026, 0.0014, -0.0010, -0.0024, 0.0008};

        for (std::size_t i = 0; i < eps_path.size(); ++i) {
            const auto e = strain(eps_path[i]);
            const double sigma = fall_n::test::stress(steel, e, state).components();
            fall_n::test::commit(steel, state, e);
            history.push_back(fe2::history::make_uniaxial(key, eps_path[i], sigma, state, tag,
                                                          static_cast<double>(i),
                                                          static_cast<double>(i)));
        }
    }

    [[nodiscard]] fe2::history::Ledger packet() const
    {
        fe2::history::Ledger p{};
        p.direction = fe2::history::Direction::down;
        p.seeding = fe2::history::Seeding::last_accepted;
        p.source = "macro_fiber";
        p.target = "local_embedded_rebar";
        p.samples = history;
        return p;
    }
};

} // namespace

TEST_CASE("last committed sample restores the macro steel state")
{
    MacroFiberHistory macro;
    const auto packet = macro.packet();

    const auto* last = packet.last_committed();
    REQUIRE(last != nullptr);
    REQUIRE(!last->state.empty());

    mat::MenegottoPintoVariables restored{};
    const bool restored_ok = fe2::history::restore(last->state, restored, tag);
    REQUIRE(restored_ok);
    CHECK(restored.yielded == macro.state.yielded);
    CHECK(std::abs(restored.eps_committed - macro.state.eps_committed) < 1e-14);
    CHECK(std::abs(restored.sigma_committed - macro.state.sigma_committed) < 1e-8);

    // The seeded local rebar continues the same hysteretic branch; a virgin
    // state would not remember the same reversal point.
    const auto next = strain(-0.0018);
    auto macro_continued = macro.state;
    auto local_seeded = restored;
    mat::MenegottoPintoVariables virgin{};
    const double sigma_macro =
        fall_n::test::stress(macro.steel, next, macro_continued).components();
    const double sigma_local = fall_n::test::stress(macro.steel, next, local_seeded).components();
    const double sigma_virgin = fall_n::test::stress(macro.steel, next, virgin).components();
    CHECK(std::abs(sigma_macro - sigma_local) < 1e-10);
    CHECK(std::abs(sigma_macro - sigma_virgin) > 1.0);
}

TEST_CASE("seeded and virgin rebar at the first reversal after the transfer")
{
    // The strain -0.0018 follows the seven-point path. The seeded rebar returns the macro
    // stress exactly; a virgin rebar at the same strain is on its first loading branch, far
    // from the reversal branch of the macro fiber: -299.867195 MPa against -359.202519 MPa, a
    // gap of 59.335323 MPa or 19.7872 % of the macro stress. The stresses are checked to their
    // printed 1e-6 MPa, the gap to 1e-6 MPa and the ratio to 1e-4 %.
    constexpr double expected_macro = -299.867195;  // MPa
    constexpr double expected_virgin = -359.202519; // MPa
    constexpr double expected_gap = 59.335323;      // MPa
    constexpr double expected_percent = 19.7872;    // per cent of |macro|

    MacroFiberHistory macro;
    const auto packet = macro.packet();
    const auto* last = packet.last_committed();
    REQUIRE(last != nullptr);
    mat::MenegottoPintoVariables seeded{};
    REQUIRE(fe2::history::restore(last->state, seeded, tag));

    const auto next = strain(-0.0018);
    auto macro_continued = macro.state;
    mat::MenegottoPintoVariables virgin{};
    const double sigma_macro =
        fall_n::test::stress(macro.steel, next, macro_continued).components();
    const double sigma_seeded = fall_n::test::stress(macro.steel, next, seeded).components();
    const double sigma_virgin = fall_n::test::stress(macro.steel, next, virgin).components();
    const double gap = std::abs(sigma_virgin - sigma_macro);
    const double percent = 100.0 * gap / std::abs(sigma_macro);

    MESSAGE(std::format("macro {:.6f} MPa, seeded {:.6f} MPa (difference {:.3e}), virgin "
                        "{:.6f} MPa, gap {:.7f} MPa, {:.5f} %",
                        sigma_macro, sigma_seeded, sigma_seeded - sigma_macro, sigma_virgin, gap,
                        percent));
    CHECK(sigma_seeded == sigma_macro);
    CHECK(std::abs(sigma_macro - expected_macro) <= 5.0e-7);
    CHECK(std::abs(sigma_virgin - expected_virgin) <= 5.0e-7);
    CHECK(std::abs(gap - expected_gap) <= 1.0e-6);
    CHECK(std::abs(percent - expected_percent) <= 5.0e-5);
}
