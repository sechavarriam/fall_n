// Unit tests for the transfer of uniaxial material history from a macro fiber to a local rebar.

#include <cmath>
#include <vector>

#include "doctest.h"

#include "src/analysis/MultiscaleMaterialHistoryTransfer.hh"
#include <fall_n/mat/MenegottoPinto.hh>

using namespace fall_n;

namespace {

constexpr double E = 200000.0;
constexpr double fy = 420.0;
constexpr double b = 0.01;
constexpr std::string_view tag = "fall_n::MenegottoPintoState:v1";

[[nodiscard]] mat::Strain<1> strain(double eps)
{
    mat::Strain<1> e;
    e.set_components(eps);
    return e;
}

[[nodiscard]] fe2::history::MaterialHistorySiteKey macro_site_key()
{
    fe2::history::MaterialHistorySiteKey key{};
    key.site.macro_element_id = 7;
    key.site.section_gp = 2;
    key.role = fe2::history::MaterialHistorySiteRole::StructuralFiber;
    key.material_index = 3;
    key.y = 0.085;
    key.z = -0.085;
    return key;
}

// Drives a macro steel fiber along a cyclic strain path and records its history.
struct MacroFiberHistory {
    mat::MenegottoPinto steel{E, fy, b};
    MenegottoPintoState state{};
    fe2::history::MaterialHistorySiteKey key = macro_site_key();
    std::vector<fe2::history::MaterialHistorySample> history;

    MacroFiberHistory()
    {
        const std::vector<double> eps_path{
            0.0, 0.0010, 0.0026, 0.0014, -0.0010, -0.0024, 0.0008};

        for (std::size_t i = 0; i < eps_path.size(); ++i) {
            const auto e = strain(eps_path[i]);
            const double sigma = steel.stress(e, state).components();
            steel.commit(state, e);
            history.push_back(fe2::history::make_uniaxial_material_history_sample(
                key, eps_path[i], sigma, state, tag,
                static_cast<double>(i), static_cast<double>(i)));
        }
    }

    [[nodiscard]] fe2::history::MaterialHistoryTransferPacket packet() const
    {
        fe2::history::MaterialHistoryTransferPacket p{};
        p.direction = fe2::history::MaterialHistoryTransferDirection::MacroToLocal;
        p.seed_policy = fe2::history::MaterialHistorySeedPolicy::SeedLastAcceptedState;
        p.source_label = "macro_fiber";
        p.target_label = "local_embedded_rebar";
        p.samples = history;
        return p;
    }
};

} // namespace

TEST_CASE("last committed sample restores the macro steel state") {
    MacroFiberHistory macro;
    const auto packet = macro.packet();

    const auto* last = packet.last_committed_sample();
    REQUIRE(last != nullptr);
    REQUIRE(!last->state.empty());

    MenegottoPintoState restored{};
    const bool restored_ok =
        fe2::history::restore_material_history_state_blob(last->state, restored, tag);
    REQUIRE(restored_ok);
    CHECK(restored.yielded == macro.state.yielded);
    CHECK(std::abs(restored.eps_committed - macro.state.eps_committed) < 1e-14);
    CHECK(std::abs(restored.sigma_committed - macro.state.sigma_committed) < 1e-8);

    // The seeded local rebar continues the same hysteretic branch; a virgin
    // state would not remember the same reversal point.
    const auto next = strain(-0.0018);
    auto macro_continued = macro.state;
    auto local_seeded = restored;
    MenegottoPintoState virgin{};
    const double sigma_macro =
        macro.steel.stress(next, macro_continued).components();
    const double sigma_local =
        macro.steel.stress(next, local_seeded).components();
    const double sigma_virgin =
        macro.steel.stress(next, virgin).components();
    CHECK(std::abs(sigma_macro - sigma_local) < 1e-10);
    CHECK(std::abs(sigma_macro - sigma_virgin) > 1.0);
}

TEST_CASE("history audit accepts a relabeled copy and flags a perturbed one") {
    MacroFiberHistory macro;
    const auto& key = macro.key;
    const auto& macro_history = macro.history;

    // Relabeling the role and local index keeps the physical site only.
    std::vector<fe2::history::MaterialHistorySample> local_history = macro_history;
    for (auto& sample : local_history) {
        CHECK(sample.site_key.same_discrete_site(key));
        sample.site_key.role = fe2::history::MaterialHistorySiteRole::EmbeddedRebar;
        sample.site_key.local_site_index = 11;
        CHECK(sample.site_key.same_physical_site(key));
        CHECK(!sample.site_key.same_discrete_site(key));
    }
    const auto perfect_audit = fe2::history::audit_material_history_transfer(
        std::span<const fe2::history::MaterialHistorySample>(macro_history.data(),
                                               macro_history.size()),
        std::span<const fe2::history::MaterialHistorySample>(local_history.data(),
                                               local_history.size()));
    CHECK(perfect_audit.compatible);
    CHECK(perfect_audit.site_mapping_compatible);
    CHECK(perfect_audit.state_available);
    CHECK(perfect_audit.relative_work_gap < 1e-14);
    CHECK(perfect_audit.max_kinematic_gap < 1e-14);

    local_history.back().conjugate[0] *= 0.90;
    const auto perturbed_audit = fe2::history::audit_material_history_transfer(
        std::span<const fe2::history::MaterialHistorySample>(macro_history.data(),
                                               macro_history.size()),
        std::span<const fe2::history::MaterialHistorySample>(local_history.data(),
                                               local_history.size()));
    CHECK(perturbed_audit.relative_work_gap > 1e-4);
}
