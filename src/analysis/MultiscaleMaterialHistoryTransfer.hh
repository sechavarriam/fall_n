#ifndef FALL_N_SRC_ANALYSIS_MULTISCALE_MATERIAL_HISTORY_TRANSFER_HH
#define FALL_N_SRC_ANALYSIS_MULTISCALE_MATERIAL_HISTORY_TRANSFER_HH

// =============================================================================
//  MultiscaleMaterialHistoryTransfer.hh
// =============================================================================
//
//  FE2 coupling cannot be reduced to passing the current macro strain (or a
//  displacement field) to an independent local model.  Path-dependent materials
//  such as Menegotto-Pinto steel and cracking concrete carry memory: reversal
//  points, maxima, closure states, plastic excursions and damage variables.
//
//  This header defines a small, allocation-light contract for transporting that
//  memory across scales without forcing macro fibers, embedded rebars and
//  continuum material points to share one concrete C++ type.  The carrier stores
//  three things:
//
//    1. the physical location/role of the material site;
//    2. the work-conjugate kinematic and force-like measures;
//    3. an optional byte snapshot of a trivially serializable internal state.
//
//  The initial use is audit + seed transfer.  A later promotion can wire these
//  packets directly into Material::inject_internal_state() where the target
//  material advertises state injection support.
//
// =============================================================================

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/mat/serialize.hh>
#include "MultiscaleTypes.hh"
#include <fall_n/util/Label.hh>

namespace fall_n::fe2::history {

enum class Direction {
    down,
    up,
    both
};

enum class Role {
    unknown,
    fiber,
    embedded_rebar,
    truss_rebar,
    continuum_point,
    cohesive_bridge,
    section
};

enum class Measure {
    unknown,
    uniaxial,
    section,
    voigt,
    crack_opening
};

enum class Seeding {
    none,
    last_accepted,
    full_replay,
    seed_replay
};

[[nodiscard]] constexpr std::array<fall_n::util::Label<Direction>, 3> labels(Direction) noexcept
{
    using enum Direction;
    return {{{down, "macro_to_local"},
             {up, "local_to_macro"},
             {both, "bidirectional_audit"}}};
}
static_assert(fall_n::util::is_complete(labels(Direction{})));

[[nodiscard]] constexpr std::string_view to_string(Direction direction) noexcept
{
    return fall_n::util::to_string(direction);
}

[[nodiscard]] constexpr std::array<fall_n::util::Label<Role>, 7> labels(Role) noexcept
{
    using enum Role;
    return {{{unknown, "unknown"},
             {fiber, "structural_fiber"},
             {embedded_rebar, "embedded_rebar"},
             {truss_rebar, "truss_rebar"},
             {continuum_point, "continuum_material_point"},
             {cohesive_bridge, "xfem_cohesive_bridge"},
             {section, "section_resultant"}}};
}
static_assert(fall_n::util::is_complete(labels(Role{})));

[[nodiscard]] constexpr std::string_view to_string(Role role) noexcept
{
    return fall_n::util::to_string(role);
}

[[nodiscard]] constexpr std::array<fall_n::util::Label<Measure>, 5> labels(Measure) noexcept
{
    using enum Measure;
    return {{{unknown, "unknown"},
             {uniaxial, "uniaxial_strain_stress"},
             {section, "section_generalized"},
             {voigt, "continuum_voigt"},
             {crack_opening, "crack_opening_traction"}}};
}
static_assert(fall_n::util::is_complete(labels(Measure{})));

[[nodiscard]] constexpr std::string_view to_string(Measure kind) noexcept
{
    return fall_n::util::to_string(kind);
}

[[nodiscard]] constexpr std::array<fall_n::util::Label<Seeding>, 4> labels(Seeding) noexcept
{
    using enum Seeding;
    return {{{none, "none"},
             {last_accepted, "seed_last_accepted_state"},
             {full_replay, "replay_full_history"},
             {seed_replay, "seed_then_replay_increment"}}};
}
static_assert(fall_n::util::is_complete(labels(Seeding{})));

[[nodiscard]] constexpr std::string_view to_string(Seeding policy) noexcept
{
    return fall_n::util::to_string(policy);
}

[[nodiscard]] constexpr bool is_compatible(
    Role source,
    Role target) noexcept
{
    if (source == target) {
        return true;
    }

    const bool source_is_rebar =
        source == Role::fiber ||
        source == Role::embedded_rebar ||
        source == Role::truss_rebar;
    const bool target_is_rebar =
        target == Role::fiber ||
        target == Role::embedded_rebar ||
        target == Role::truss_rebar;
    if (source_is_rebar && target_is_rebar) {
        return true;
    }

    const bool source_is_concrete =
        source == Role::continuum_point ||
        source == Role::cohesive_bridge;
    const bool target_is_concrete =
        target == Role::continuum_point ||
        target == Role::cohesive_bridge;
    return source_is_concrete && target_is_concrete;
}

struct Key {
    Site site{};
    Role role{Role::unknown};
    std::size_t site_index{0};
    std::size_t material_index{0};
    double xi{0.0};
    double y{0.0};
    double z{0.0};

    [[nodiscard]] bool is_same(
        const Key& other,
        double tolerance = 1.0e-10) const noexcept
    {
        return site.element_id == other.site.element_id &&
               site.section_point == other.site.section_point &&
               role == other.role &&
               site_index == other.site_index &&
               material_index == other.material_index &&
               std::abs(xi - other.xi) <= tolerance &&
               std::abs(y - other.y) <= tolerance &&
               std::abs(z - other.z) <= tolerance;
    }

    [[nodiscard]] bool is_colocated(
        const Key& other,
        double tolerance = 1.0e-10) const noexcept
    {
        return site.element_id == other.site.element_id &&
               site.section_point == other.site.section_point &&
               is_compatible(role, other.role) &&
               std::abs(xi - other.xi) <= tolerance &&
               std::abs(y - other.y) <= tolerance &&
               std::abs(z - other.z) <= tolerance;
    }
};

struct StateBytes {
    std::string tag{};
    std::vector<std::byte> bytes{};

    [[nodiscard]] bool empty() const noexcept { return bytes.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes.size(); }
};

struct Sample {
    Key key{};
    Measure measure{
        Measure::unknown};
    double time{0.0};
    double physical_time{0.0};
    Eigen::VectorXd kinematic{};
    Eigen::VectorXd conjugate{};
    StateBytes state{};
    bool committed{true};

    [[nodiscard]] bool has_measures() const noexcept
    {
        return kinematic.size() > 0 &&
               kinematic.size() == conjugate.size() &&
               kinematic.allFinite() &&
               conjugate.allFinite();
    }

    [[nodiscard]] double instantaneous_power_density() const noexcept
    {
        return has_measures() ? kinematic.dot(conjugate) : 0.0;
    }
};

struct Ledger {
    Direction direction{
        Direction::down};
    Seeding seeding{
        Seeding::last_accepted};
    std::string source{};
    std::string target{};
    std::vector<Sample> samples{};

    [[nodiscard]] bool empty() const noexcept { return samples.empty(); }
    [[nodiscard]] const Sample* last_committed() const noexcept
    {
        for (auto it = samples.rbegin(); it != samples.rend(); ++it) {
            if (it->committed) {
                return std::addressof(*it);
            }
        }
        return nullptr;
    }

    [[nodiscard]] bool has_state_seed() const noexcept
    {
        const auto* last = last_committed();
        return last != nullptr && !last->state.empty();
    }
};

struct Comparison {
    bool compatible{false};
    bool sites_match{false};
    bool has_state{false};
    std::size_t num_samples{0};
    double source_work{0.0};
    double target_work{0.0};
    double work_gap{0.0};
    double max_kinematic_gap{0.0};
    double max_conjugate_gap{0.0};
};

template <typename StateT>
[[nodiscard]] StateBytes pack(
    const StateT& state,
    std::string_view tag)
requires mat::Serializable<StateT>
{
    StateBytes blob;
    blob.tag = std::string(tag);
    blob.bytes.resize(mat::serialized_size<StateT>());
    const auto written = mat::serialize(
        state, std::span<std::byte>(blob.bytes.data(), blob.bytes.size()), tag);
    if (written == 0) {
        blob.bytes.clear();
    }
    return blob;
}

template <typename StateT>
[[nodiscard]] bool restore(
    const StateBytes& blob,
    StateT& state,
    std::string_view expected_tag)
requires mat::Serializable<StateT>
{
    if (blob.tag != expected_tag || blob.bytes.empty()) {
        return false;
    }
    return mat::deserialize(
        std::span<const std::byte>(blob.bytes.data(), blob.bytes.size()),
        state,
        expected_tag);
}

[[nodiscard]] inline Sample make_uniaxial(
    Key key,
    double strain,
    double stress,
    double pseudo_time = 0.0,
    double physical_time = 0.0)
{
    Sample sample;
    sample.key = key;
    sample.measure = Measure::uniaxial;
    sample.time = pseudo_time;
    sample.physical_time = physical_time;
    sample.kinematic = Eigen::VectorXd::Constant(1, strain);
    sample.conjugate = Eigen::VectorXd::Constant(1, stress);
    return sample;
}

[[nodiscard]] inline Sample make_sample(
    Key key,
    Measure kind,
    Eigen::VectorXd kinematic,
    Eigen::VectorXd conjugate,
    double pseudo_time = 0.0,
    double physical_time = 0.0)
{
    Sample sample;
    sample.key = key;
    sample.measure = kind;
    sample.time = pseudo_time;
    sample.physical_time = physical_time;
    sample.kinematic = std::move(kinematic);
    sample.conjugate = std::move(conjugate);
    return sample;
}

[[nodiscard]] inline Sample
make_section(
    Key key,
    Eigen::VectorXd generalized_strain,
    Eigen::VectorXd generalized_resultant,
    double pseudo_time = 0.0,
    double physical_time = 0.0)
{
    return make_sample(
        key,
        Measure::section,
        std::move(generalized_strain),
        std::move(generalized_resultant),
        pseudo_time,
        physical_time);
}

template <typename StateT>
[[nodiscard]] Sample make_uniaxial(
    Key key,
    double strain,
    double stress,
    const StateT& state,
    std::string_view state_tag,
    double pseudo_time = 0.0,
    double physical_time = 0.0)
requires mat::Serializable<StateT>
{
    auto sample = make_uniaxial(
        key, strain, stress, pseudo_time, physical_time);
    sample.state = pack(state, state_tag);
    return sample;
}

[[nodiscard]] inline double integrate_work(
    const Sample& a,
    const Sample& b) noexcept
{
    if (!a.has_measures() || !b.has_measures() ||
        a.kinematic.size() != b.kinematic.size()) {
        return 0.0;
    }
    const Eigen::VectorXd delta = b.kinematic - a.kinematic;
    const Eigen::VectorXd mean_conjugate = 0.5 * (a.conjugate + b.conjugate);
    return mean_conjugate.dot(delta);
}

[[nodiscard]] inline double integrate_work(
    std::span<const Sample> history) noexcept
{
    if (history.size() < 2) {
        return 0.0;
    }
    double work = 0.0;
    for (std::size_t i = 1; i < history.size(); ++i) {
        work += integrate_work(history[i - 1], history[i]);
    }
    return work;
}

[[nodiscard]] inline Comparison compare(
    std::span<const Sample> source,
    std::span<const Sample> target,
    double scale_floor = 1.0e-12) noexcept
{
    Comparison audit;
    audit.num_samples = std::min(source.size(), target.size());
    audit.compatible =
        audit.num_samples > 0 && source.size() == target.size();
    audit.sites_match = audit.compatible;

    for (std::size_t i = 0; i < audit.num_samples; ++i) {
        const auto& s = source[i];
        const auto& t = target[i];
        audit.sites_match =
            audit.sites_match &&
            s.key.is_colocated(t.key);
        const bool ok = s.measure == t.measure &&
                        s.has_measures() &&
                        t.has_measures() &&
                        s.kinematic.size() == t.kinematic.size();
        audit.compatible = audit.compatible && ok;
        if (!ok) {
            continue;
        }
        audit.max_kinematic_gap = std::max(
            audit.max_kinematic_gap,
            (s.kinematic - t.kinematic).lpNorm<Eigen::Infinity>());
        audit.max_conjugate_gap = std::max(
            audit.max_conjugate_gap,
            (s.conjugate - t.conjugate).lpNorm<Eigen::Infinity>());
        audit.has_state = audit.has_state ||
                                (!s.state.empty() && !t.state.empty());
    }

    audit.source_work = integrate_work(source);
    audit.target_work = integrate_work(target);
    const double scale =
        std::max({std::abs(audit.source_work),
                  std::abs(audit.target_work),
                  scale_floor});
    audit.work_gap =
        std::abs(audit.source_work - audit.target_work) / scale;
    return audit;
}

}  // namespace fall_n::fe2::history

#endif // FALL_N_SRC_ANALYSIS_MULTISCALE_MATERIAL_HISTORY_TRANSFER_HH
