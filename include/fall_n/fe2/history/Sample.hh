#pragma once

/// \file
/// Material history carried between the scales of a two-scale (FE²) analysis: the key of a
/// material point fe2::history::Key, the sample fe2::history::Sample (measure, conjugate and an
/// optional serialized state), the ledger fe2::history::Ledger, the comparison of two histories
/// fe2::history::Comparison, and their label tables. Work pairing after
/// [Hill1963_ElasticPropertiesReinforcedSolids]; FE² after [FeyelChaboche2000_FE2].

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
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::fe2::history {

// Path-dependent laws (Menegotto–Pinto steel [MenegottoPinto1973_SteelHysteresis], cracking
// concrete) remember reversal points, maxima, crack closure and damage, so a site cannot be
// rebuilt from its current strain alone. The types below record that memory as samples keyed by
// the physical location of the material point, so that macro fibers, embedded bars and continuum
// points can be compared without sharing a C++ type.

/// Direction in which a ledger carries material history between the scales.
enum class Direction {
    down,  ///< macro to local; label "macro_to_local"
    up,    ///< local to macro; label "local_to_macro"
    both   ///< both directions, for comparing the two scales; label "bidirectional_audit"
};

/// Role of a material point in its model.
enum class Role {
    unknown,          ///< not set; label "unknown"
    fiber,            ///< fiber of a macro fiber section; label "structural_fiber"
    embedded_rebar,   ///< node or point of a bar embedded in a continuum; label "embedded_rebar"
    truss_rebar,      ///< point of a bar modeled by truss cells; label "truss_rebar"
    continuum_point,  ///< integration point of a continuum cell; label "continuum_material_point"
    cohesive_bridge,  ///< point of an XFEM cohesive surface; label "xfem_cohesive_bridge"
    section           ///< whole section, through its resultants; label "section_resultant"
};

/// Pair of measures that a sample records.
enum class Measure {
    unknown,        ///< not set; label "unknown"
    uniaxial,       ///< (ε, σ) of a uniaxial law; label "uniaxial_strain_stress"
    section,        ///< (generalized strain, resultants) of a section; label "section_generalized"
    voigt,          ///< Voigt (strain, stress) of a continuum point; label "continuum_voigt"
    crack_opening   ///< (opening, traction) of a crack; label "crack_opening_traction"
};

/// How the target of a ledger receives the history of the source.
enum class Seeding {
    none,           ///< no history; label "none"
    last_accepted,  ///< the last accepted state; label "seed_last_accepted_state"
    full_replay,    ///< replay of every sample; label "replay_full_history"
    seed_replay     ///< the last accepted state, then the current increment;
                    ///< label "seed_then_replay_increment"
};

/// Label table of Direction, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<fall_n::util::Label<Direction>, 3> labels(Direction) noexcept
{
    using enum Direction;
    return {{{down, "macro_to_local"},
             {up, "local_to_macro"},
             {both, "bidirectional_audit"}}};
}
static_assert(fall_n::util::is_complete(labels(Direction{})));

/// Label of a Direction from labels(Direction).
///
/// \param direction  direction of the ledger
/// \return the label
[[nodiscard]] constexpr std::string_view to_string(Direction direction) noexcept
{
    return fall_n::util::to_string(direction);
}

/// Label table of Role, found by argument-dependent lookup; an output schema.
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

/// Label of a Role from labels(Role).
///
/// \param role  role of the material point
/// \return the label
[[nodiscard]] constexpr std::string_view to_string(Role role) noexcept
{
    return fall_n::util::to_string(role);
}

/// Label table of Measure, found by argument-dependent lookup; an output schema.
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

/// Label of a Measure from labels(Measure).
///
/// \param kind  pair of measures
/// \return the label
[[nodiscard]] constexpr std::string_view to_string(Measure kind) noexcept
{
    return fall_n::util::to_string(kind);
}

/// Label table of Seeding, found by argument-dependent lookup; an output schema.
[[nodiscard]] constexpr std::array<fall_n::util::Label<Seeding>, 4> labels(Seeding) noexcept
{
    using enum Seeding;
    return {{{none, "none"},
             {last_accepted, "seed_last_accepted_state"},
             {full_replay, "replay_full_history"},
             {seed_replay, "seed_then_replay_increment"}}};
}
static_assert(fall_n::util::is_complete(labels(Seeding{})));

/// Label of a Seeding from labels(Seeding).
///
/// \param policy  seeding of the ledger
/// \return the label
[[nodiscard]] constexpr std::string_view to_string(Seeding policy) noexcept
{
    return fall_n::util::to_string(policy);
}

/// Whether a history recorded with the role source may be carried to a point of role target.
///
/// Compatible roles are equal roles, two steel-like roles (fiber, embedded_rebar, truss_rebar)
/// or two concrete-like roles (continuum_point, cohesive_bridge). Role::section pairs only with
/// itself. Known limitation: every structural fiber counts as steel-like, so a concrete fiber
/// pairs with a bar and not with a continuum point.
///
/// \param source  role of the recorded point
/// \param target  role of the receiving point
/// \return true when the roles are compatible; the relation is symmetric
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

    const bool concrete_source =
        source == Role::continuum_point ||
        source == Role::cohesive_bridge;
    const bool concrete_target =
        target == Role::continuum_point ||
        target == Role::cohesive_bridge;
    return concrete_source && concrete_target;
}

/// Location of a material point: its coupling site, role, indices and position.
struct Key {
    /// Coupling site of the point: macro element and section point (fe2::Site).
    Site site{};
    /// Role of the point.
    Role role{Role::unknown};
    /// Index of the point within its site, such as a fiber or integration point index [-].
    std::size_t site_index{0};
    /// Index of the material law of the point [-].
    std::size_t material_index{0};
    /// Natural coordinate ξ of the point along the macro element [-].
    double xi{0.0};
    /// Section coordinate y of the point [L].
    double y{0.0};
    /// Section coordinate z of the point [L].
    double z{0.0};

    /// Whether other names the same discrete point: same element, section point, role and
    /// indices, and the same position within tolerance.
    ///
    /// \param other      key to compare
    /// \param tolerance  absolute tolerance on ξ [-] and on y, z [L]
    /// \return true when every field matches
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

    /// Whether other lies at the same physical place: same element and section point,
    /// compatible roles (is_compatible) and the same position within tolerance.
    ///
    /// The indices may differ, so a macro fiber and a local bar at one position match.
    ///
    /// \param other      key to compare
    /// \param tolerance  absolute tolerance on ξ [-] and on y, z [L]
    /// \return true when the points coincide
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

/// Serialized internal state of a material law with the tag of its type (mat::serialize).
struct StateBytes {
    /// Type tag given to mat::serialize; restore requires the same tag.
    std::string tag{};
    /// Header and bytes of the state; empty when no state was recorded.
    std::vector<std::byte> bytes{};

    /// Whether no state is recorded.
    [[nodiscard]] bool empty() const noexcept { return bytes.empty(); }
    /// Number of bytes [-].
    [[nodiscard]] std::size_t size() const noexcept { return bytes.size(); }
};

/// One recorded state of a material point: a measure, its work conjugate and, optionally, the
/// serialized internal state.
///
/// The pair (kinematic, conjugate) follows measure: (ε, σ) for uniaxial, (generalized strain,
/// resultants) for section, Voigt (strain, stress) for voigt, (opening, traction) for
/// crack_opening, so that conjugateᵀ δkinematic is a work density.
struct Sample {
    /// Location of the point.
    Key key{};
    /// Pair of measures recorded.
    Measure measure{
        Measure::unknown};
    /// Pseudo-time of the analysis at the sample [-].
    double time{0.0};
    /// Physical time at the sample [T]; 0 in a static analysis.
    double physical_time{0.0};
    /// Kinematic measure q (strain, generalized strain or opening).
    Eigen::VectorXd kinematic{};
    /// Work-conjugate measure Q of kinematic (stress, resultants or traction).
    Eigen::VectorXd conjugate{};
    /// Serialized internal state; empty when not recorded.
    StateBytes state{};
    /// True when the sample belongs to an accepted step.
    bool committed{true};

    /// Whether the sample carries a usable pair: nonempty, of equal sizes and finite.
    [[nodiscard]] bool has_measures() const noexcept
    {
        return kinematic.size() > 0 &&
               kinematic.size() == conjugate.size() &&
               kinematic.allFinite() &&
               conjugate.allFinite();
    }

    /// Product qᵀQ of the measure and its conjugate, or 0 without usable measures.
    ///
    /// It is a power density only when kinematic holds a rate. With a strain and a stress it is
    /// the product εσ, twice the strain energy density of a linear law, and not a power.
    [[nodiscard]] double instantaneous_power_density() const noexcept
    {
        return has_measures() ? kinematic.dot(conjugate) : 0.0;
    }
};

/// History of material points carried from a source model to a target model.
struct Ledger {
    /// Direction between the scales.
    Direction direction{
        Direction::down};
    /// How the target receives the history.
    Seeding seeding{
        Seeding::last_accepted};
    /// Label of the source model, free text.
    std::string source{};
    /// Label of the target model, free text.
    std::string target{};
    /// Samples in recording order.
    std::vector<Sample> samples{};

    /// Whether the ledger has no samples.
    [[nodiscard]] bool empty() const noexcept { return samples.empty(); }
    /// Last sample with committed set, or nullptr when there is none.
    ///
    /// \return pointer into samples, invalidated when samples reallocates
    [[nodiscard]] const Sample* last_committed() const noexcept
    {
        for (auto it = samples.rbegin(); it != samples.rend(); ++it) {
            if (it->committed) {
                return std::addressof(*it);
            }
        }
        return nullptr;
    }

    /// Whether the last committed sample carries a serialized state to seed the target with.
    [[nodiscard]] bool has_state_seed() const noexcept
    {
        const auto* last = last_committed();
        return last != nullptr && !last->state.empty();
    }
};

/// Differences between two histories of the same points, as compare returns them.
struct Comparison {
    /// True when both histories have the same positive number of samples and each pair has the
    /// same Measure, usable measures and equal sizes.
    bool compatible{false};
    /// True when both histories have the same positive number of samples and each pair is
    /// colocated (Key::is_colocated).
    bool sites_match{false};
    /// True when at least one pair has a serialized state on both sides.
    bool has_state{false};
    /// Number of pairs compared, the smaller of the two lengths [-].
    std::size_t num_samples{0};
    /// Work W_s of the source history (integrate_work), in units of qᵀQ.
    double source_work{0.0};
    /// Work W_t of the target history (integrate_work), in units of qᵀQ.
    double target_work{0.0};
    /// Relative work gap |W_s − W_t| / max(|W_s|, |W_t|, floor) [-].
    double work_gap{0.0};
    /// Largest ‖q_s − q_t‖_∞ over the compatible pairs, in units of q.
    double max_kinematic_gap{0.0};
    /// Largest ‖Q_s − Q_t‖_∞ over the compatible pairs, in units of Q.
    double max_conjugate_gap{0.0};
};

/// Serializes the internal state of a law with a type tag.
///
/// \tparam StateT  internal-variable type, models mat::Serializable
/// \param state  state to serialize
/// \param tag    type tag stored with the bytes
/// \return the tagged bytes; the bytes are empty when mat::serialize writes nothing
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

/// Restores an internal state from tagged bytes.
///
/// \tparam StateT  internal-variable type, models mat::Serializable
/// \param blob          tagged bytes from pack
/// \param state         state to overwrite; unchanged on failure
/// \param expected_tag  tag that the bytes must carry
/// \return true on success; false when the tag differs, the bytes are empty or
///         mat::deserialize rejects them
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

/// Sample of a uniaxial law, (ε, σ), without internal state.
///
/// \param key            location of the point
/// \param strain         strain ε [-]
/// \param stress         stress σ [F/L²]
/// \param pseudo_time    pseudo-time of the analysis [-]
/// \param physical_time  physical time [T]
/// \return a committed sample with Measure::uniaxial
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

/// Sample of any measure pair, without internal state.
///
/// \param key            location of the point
/// \param kind           pair of measures
/// \param kinematic      kinematic measure q
/// \param conjugate      work conjugate Q of q
/// \param pseudo_time    pseudo-time of the analysis [-]
/// \param physical_time  physical time [T]
/// \return a committed sample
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

/// Sample of a section, (generalized strain, resultants), without internal state.
///
/// \param key                    location of the section
/// \param generalized_strain     [ε₀, κ_y, κ_z, γ_y, γ_z, θ_x′] in the convention of
///                               fe2::SectionKinematics [-, 1/L]
/// \param generalized_resultant  [N, M_y, M_z, V_y, V_z, T] [F, F·L]
/// \param pseudo_time            pseudo-time of the analysis [-]
/// \param physical_time          physical time [T]
/// \return a committed sample with Measure::section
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

/// Sample of a uniaxial law, (ε, σ), with its serialized internal state.
///
/// \tparam StateT  internal-variable type, models mat::Serializable
/// \param key            location of the point
/// \param strain         strain ε [-]
/// \param stress         stress σ [F/L²]
/// \param state          internal state of the law
/// \param state_tag      type tag of the state
/// \param pseudo_time    pseudo-time of the analysis [-]
/// \param physical_time  physical time [T]
/// \return a committed sample with Measure::uniaxial and the packed state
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

/// Work between two samples by the trapezoidal rule.
///
///   ΔW = ½ (Q_a + Q_b)ᵀ (q_b − q_a)
///
/// \param a  earlier sample
/// \param b  later sample
/// \return ΔW in units of qᵀQ; 0 when either sample lacks usable measures or their sizes differ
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

/// Work accumulated along a history, the sum of integrate_work over consecutive samples.
///
/// \param history  samples in time order
/// \return W in units of qᵀQ; 0 for fewer than two samples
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

/// Differences between two histories of the same points, sample by sample.
///
/// Pairs (source[i], target[i]) are compared for i below the shorter length; the gaps of
/// measures use only compatible pairs. The works use each whole history, and
///   work_gap = |W_s − W_t| / max(|W_s|, |W_t|, scale_floor).
/// The result reports metrics; the caller decides on acceptance.
///
/// \param source       history of the source model, in time order
/// \param target       history of the target model, in time order
/// \param scale_floor  smallest denominator of work_gap, in units of qᵀQ
/// \return the comparison
[[nodiscard]] inline Comparison compare(
    std::span<const Sample> source,
    std::span<const Sample> target,
    double scale_floor = 1.0e-12) noexcept
{
    Comparison comparison;
    comparison.num_samples = std::min(source.size(), target.size());
    comparison.compatible =
        comparison.num_samples > 0 && source.size() == target.size();
    comparison.sites_match = comparison.compatible;

    for (std::size_t i = 0; i < comparison.num_samples; ++i) {
        const auto& s = source[i];
        const auto& t = target[i];
        comparison.sites_match =
            comparison.sites_match &&
            s.key.is_colocated(t.key);
        const bool ok = s.measure == t.measure &&
                        s.has_measures() &&
                        t.has_measures() &&
                        s.kinematic.size() == t.kinematic.size();
        comparison.compatible = comparison.compatible && ok;
        if (!ok) {
            continue;
        }
        comparison.max_kinematic_gap = std::max(
            comparison.max_kinematic_gap,
            (s.kinematic - t.kinematic).lpNorm<Eigen::Infinity>());
        comparison.max_conjugate_gap = std::max(
            comparison.max_conjugate_gap,
            (s.conjugate - t.conjugate).lpNorm<Eigen::Infinity>());
        comparison.has_state = comparison.has_state ||
                                (!s.state.empty() && !t.state.empty());
    }

    comparison.source_work = integrate_work(source);
    comparison.target_work = integrate_work(target);
    const double scale =
        std::max({std::abs(comparison.source_work),
                  std::abs(comparison.target_work),
                  scale_floor});
    comparison.work_gap =
        std::abs(comparison.source_work - comparison.target_work) / scale;
    return comparison;
}

}  // namespace fall_n::fe2::history
