// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Runtime services for the local models of an FE² analysis: per-site profiling, checkpoints of
/// the last accepted local state kept as seeds for later solves, and adaptive activation, which
/// skips the local solve of sites whose macro state stays below every trigger. RuntimeOptions
/// configures it, SiteCounters and RuntimeReport report it and detail::Runtime implements it.
/// The runtime keeps no global PETSc state; checkpoint and rollback belong to the local models.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/Error.hh>
#include <fall_n/fe2/SectionResponse.hh>
#include <fall_n/mat/archive.hh>
#include <fall_n/util/bytes.hh>

namespace fall_n::fe2 {

/// Response that the runtime returns for a site it does not solve.
enum class InactiveResponse {
    /// Zero forces and a zero tangent, status degraded: the macro section of the site then
    /// receives neither forces nor stiffness from the response.
    zero_operator,
    /// The last accepted response of the site, re-anchored at the current macro state; the
    /// zero_operator response while the site has none.
    last_accepted
};

/// Cache of the seeds of the sites: checkpoints of the last accepted local state of every site,
/// kept for later solves.
struct SeedCache {
    /// Restores the seed of a site before its solve in a single local pass (one-way, lagged and
    /// hybrid steps), so Newton starts from the last accepted state. True by default.
    bool restore{true};
    /// Largest number of cached seeds [-]; empty, the default, sets no limit. Large multiscale
    /// runs should set it to the number of active sites whose local state fits in memory beside
    /// the macro solve.
    std::optional<std::size_t> capacity{};
    /// When the cache is over capacity, evicts the seeds of inactive sites first. True by
    /// default.
    bool prefer_active{true};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const SeedCache&) const = default;
};

/// Adaptive activation, which skips the local solve of the sites whose activation metric stays
/// below 1.
///
/// The runtime computes for every site the metric
/// m = max(‖ε̄‖ / t_ε, ‖ε̄ − ε̄_acc‖ / (t_Δ max(1, ‖ε̄_acc‖)), ‖s_M‖ / t_s, d / t_d)
/// over the triggers that are set, from the macro strain ε̄ and resultants s_M of the site, the
/// strain ε̄_acc of its last accepted state and the degradation d of its last accepted response
/// (detail::degradation). Norms are Euclidean over the six components, whose units differ; a norm
/// that is not finite counts as infinite. The site is solved when m ≥ 1.
struct ActivationRule {
    /// Hysteresis level [-]: an active site stays active while its metric is at least this value,
    /// clamped to [0, 1]. Empty, the default, keeps an activated site active.
    std::optional<double> release_below{};
    /// Response returned for a site that is not solved; the last accepted one by default.
    InactiveResponse skipped{InactiveResponse::last_accepted};

    /// Thresholds of the activation metric. A trigger that is empty, or not positive, is off.
    /// With every trigger off the runtime solves every site.
    struct Triggers {
        /// Threshold t_ε on the norm of the macro generalized strain.
        std::optional<double> strain{};
        /// Threshold t_Δ on the strain change since the last accepted state, relative to
        /// max(1, ‖ε̄_acc‖) [-]; inactive until the site has an accepted state.
        std::optional<double> increment{};
        /// Threshold t_s on the norm of the macro section resultants.
        std::optional<double> force{};
        /// Threshold t_d on the degradation of the last accepted response [-]; inactive until
        /// the site has an accepted response.
        std::optional<double> degradation{};

        /// Memberwise equality.
        [[nodiscard]] bool operator==(const Triggers&) const = default;
    } triggers{}; ///< thresholds of the activation metric

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const ActivationRule&) const = default;
};

/// Settings of the local-model runtime: profiling, the seed cache and adaptive activation.
struct RuntimeOptions {
    /// Records the solve time of every site. True by default.
    bool timing{true};
    /// Seed cache; on by default. Empty turns seed reuse off and erases the cached seeds.
    std::optional<SeedCache> seeds{SeedCache{}};
    /// Adaptive activation; empty, the default, solves every site at every step.
    std::optional<ActivationRule> activation{};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const RuntimeOptions&) const = default;
};

/// Counters of one site, accumulated since the last detail::Runtime::reset_records().
///
/// The coupling analysis resets them at the start of every two-way step and of every single
/// local pass.
struct SiteCounters {
    /// Index of the site [-].
    std::size_t site_index{0};
    /// The last activation decision of the site was to solve it.
    bool active{false};
    /// Activation metric m of that decision; 1 when adaptive activation is off [-].
    double activation{0.0};
    /// A seed of the site is cached.
    bool has_seed{false};
    /// Solve attempts recorded [-].
    int num_solves{0};
    /// Recorded attempts that failed [-].
    int num_failed{0};
    /// Solves skipped by adaptive activation [-].
    int num_skipped{0};
    /// Seeds restored before a solve [-].
    int num_restores{0};
    /// Seeds dropped, by the cache budget or because seed reuse is off [-].
    int num_evictions{0};
    /// Seeds saved from an accepted state [-].
    int num_saves{0};
    /// Summed solve time of the site [s]; recorded only with RuntimeOptions::timing.
    double total_seconds{0.0};
    /// Time of the last solve of the site [s]; recorded only with RuntimeOptions::timing.
    double last_seconds{0.0};
};

namespace detail {

/// Euclidean norm of `value`, or +∞ when it is not finite.
[[nodiscard]] inline double safe_norm(const Eigen::Vector<double, 6>& value)
{
    const double n = value.norm();
    return std::isfinite(n) ? n : std::numeric_limits<double>::infinity();
}

/// Degradation d of a response for adaptive activation: 0, 0.5 or 1 [-].
///
/// d = 1 when the status is invalid_operator, solve_failed or not_ready, when a correction
/// changed the operator, or when the finite-difference check rejected the condensed tangent;
/// d = 0.5 when the status is degraded; d = 0 otherwise.
[[nodiscard]] inline double degradation(const SectionResponse& response)
{
    double metric = 0.0;
    if (response.status == ResponseStatus::degraded) {
        metric = std::max(metric, 0.5);
    }
    if (response.status == ResponseStatus::invalid_operator ||
        response.status == ResponseStatus::solve_failed ||
        response.status == ResponseStatus::not_ready) {
        metric = std::max(metric, 1.0);
    }
    if (response.regularized || response.condensation.status == CondensationStatus::rejected) {
        metric = std::max(metric, 1.0);
    }
    return metric;
}

} // namespace detail

} // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Per-site state of the local-model runtime: activation, seed cache and counters.
///
/// Sites are addressed by index; the calls that take an index beyond the current size grow the
/// tables, except restore_seed and inactive_response. Seed eviction under the budget picks,
/// among the sites with a seed, an inactive site first when SeedCache::prefer_active is set,
/// then the lowest activation metric, then the least recently saved or restored seed. The
/// restores between two calls of reset_records(), save_accepted() or set_options(), such as
/// those of one local pass, count in the order of the sites, whatever the order of the calls.
///
/// Threads: should_solve, inactive_response, restore_seed and record_solve_attempt may run
/// concurrently for different sites below the size set by resize(), because each writes only
/// the entries of its site. Every other call needs the runtime for itself.
///
/// \tparam Local  local model type that provides checkpoint_type, checkpoint() and
///                      restore(const checkpoint_type&) (Transactional)
template <typename Local>
class Runtime {
public:
    /// Checkpoint of the local model, the type of a cached seed.
    using checkpoint_type = typename std::remove_cvref_t<Local>::checkpoint_type;

private:
    /// Cached state of one site.
    struct SiteCache {
        /// Seed: checkpoint of the last accepted local state; empty when not cached.
        std::optional<checkpoint_type> accepted_checkpoint{};
        /// Last accepted response, anchored at the macro state of that step.
        SectionResponse accepted_response{};
        /// Macro generalized strain ε̄_acc of the last accepted state.
        Eigen::Vector<double, 6> accepted_strain{Eigen::Vector<double, 6>::Zero()};
        /// Value of the seed-use counter at the last save or counted restore of the seed [-].
        std::size_t seed_epoch{0};
        /// The seed was restored and count_restores_ has not given it its seed_epoch yet.
        bool restore_pending{false};
        /// accepted_response holds a response.
        bool has_response{false};
        /// accepted_strain holds a strain.
        bool has_accepted_strain{false};
        /// The site is active; persists across counter resets.
        bool active{false};
    };

    RuntimeOptions options_{};            ///< settings in force
    std::vector<SiteCache> cache_{};      ///< cached state, one entry per site
    std::vector<SiteCounters> records_{}; ///< counters, one entry per site
    std::size_t cached_seed_count_{0};    ///< number of cached seeds [-]
    std::size_t seed_touch_epoch_{0};     ///< seed-use counter, raised by each save or restore

    /// Counts the pending restores in the seed-use counter, in the order of the sites.
    ///
    /// restore_seed runs concurrently for different sites, so it only marks its own site. The
    /// order of the counter, which decides an eviction, then does not depend on the threads.
    void count_restores_()
    {
        for (auto& site : cache_) {
            if (site.restore_pending) {
                site.seed_epoch = ++seed_touch_epoch_;
                site.restore_pending = false;
            }
        }
    }

    /// A threshold that is set and positive.
    [[nodiscard]] static bool is_on_(const std::optional<double>& threshold) noexcept
    {
        return threshold.has_value() && *threshold > 0.0;
    }

    /// Adaptive activation is set and some activation threshold is on.
    [[nodiscard]] bool has_trigger_() const noexcept
    {
        if (!options_.activation) {
            return false;
        }
        const auto& triggers = options_.activation->triggers;
        return is_on_(triggers.strain) || is_on_(triggers.increment) || is_on_(triggers.force) ||
               is_on_(triggers.degradation);
    }

    /// Activation metric m of site i under macro_state (RuntimeOptions); 0 with no trigger.
    [[nodiscard]] double activation_metric_(std::size_t i, const SectionState& macro_state) const
    {
        const auto& site = cache_.at(i);
        double metric = 0.0;
        if (!options_.activation) {
            return metric;
        }
        const auto& triggers = options_.activation->triggers;

        if (is_on_(triggers.strain)) {
            metric = std::max(metric, safe_norm(macro_state.strain) / *triggers.strain);
        }

        if (is_on_(triggers.force)) {
            metric = std::max(metric, safe_norm(macro_state.forces) / *triggers.force);
        }

        if (is_on_(triggers.increment) && site.has_accepted_strain) {
            const double denom = std::max(1.0, safe_norm(site.accepted_strain));
            metric = std::max(metric, safe_norm(macro_state.strain - site.accepted_strain) /
                                          (*triggers.increment * denom));
        }

        if (is_on_(triggers.degradation) && site.has_response) {
            metric = std::max(metric, degradation(site.accepted_response) / *triggers.degradation);
        }

        return metric;
    }

    /// Copies the presence of each seed into SiteCounters::has_seed.
    void sync_seed_flags_()
    {
        for (std::size_t i = 0; i < records_.size(); ++i) {
            records_[i].has_seed = i < cache_.size() && cache_[i].accepted_checkpoint.has_value();
        }
    }

    /// Recounts the cached seeds.
    void recount_seeds_()
    {
        cached_seed_count_ = 0;
        for (const auto& site : cache_) {
            cached_seed_count_ += site.accepted_checkpoint.has_value() ? 1U : 0U;
        }
    }

    /// Drops the seed of site i, if any, and counts an eviction.
    void erase_cached_seed_(std::size_t i)
    {
        if (i >= cache_.size() || !cache_[i].accepted_checkpoint.has_value()) {
            return;
        }
        cache_[i].accepted_checkpoint.reset();
        cache_[i].seed_epoch = 0;
        cache_[i].restore_pending = false;
        if (cached_seed_count_ > 0) {
            --cached_seed_count_;
        }
        if (i < records_.size()) {
            records_[i].has_seed = false;
            ++records_[i].num_evictions;
        }
    }

    /// Site whose seed is evicted next (class order); cache_.size() when no seed is cached.
    [[nodiscard]] std::size_t pick_victim_() const
    {
        std::size_t candidate = cache_.size();
        for (std::size_t i = 0; i < cache_.size(); ++i) {
            if (!cache_[i].accepted_checkpoint.has_value()) {
                continue;
            }
            if (candidate == cache_.size()) {
                candidate = i;
                continue;
            }

            const bool i_inactive = !cache_[i].active;
            const bool c_inactive = !cache_[candidate].active;
            if (options_.seeds && options_.seeds->prefer_active && i_inactive != c_inactive) {
                if (i_inactive) {
                    candidate = i;
                }
                continue;
            }

            const double i_metric = i < records_.size() ? records_[i].activation : 0.0;
            const double c_metric =
                candidate < records_.size() ? records_[candidate].activation : 0.0;
            if (i_metric != c_metric) {
                if (i_metric < c_metric) {
                    candidate = i;
                }
                continue;
            }

            if (cache_[i].seed_epoch < cache_[candidate].seed_epoch) {
                candidate = i;
            }
        }
        return candidate;
    }

    /// Evicts seeds until the cache holds at most SeedCache::capacity; no limit when it is empty.
    void enforce_budget_()
    {
        if (!options_.seeds || !options_.seeds->capacity) {
            sync_seed_flags_();
            return;
        }

        while (cached_seed_count_ > *options_.seeds->capacity) {
            const auto victim = pick_victim_();
            if (victim >= cache_.size()) {
                break;
            }
            erase_cached_seed_(victim);
        }
        sync_seed_flags_();
    }

public:
    /// Sets the number of sites; new sites start empty and inactive, removed sites lose their
    /// seeds.
    ///
    /// \param count  number of sites [-]
    void resize(std::size_t count)
    {
        const auto prior_size = cache_.size();
        cache_.resize(count);
        records_.resize(count);
        for (std::size_t i = prior_size; i < records_.size(); ++i) {
            records_[i].site_index = i;
        }
        recount_seeds_();
        sync_seed_flags_();
    }

    /// Zeroes the counters of every site; keeps the activation state and the seeds.
    void reset_records()
    {
        count_restores_();
        for (std::size_t i = 0; i < records_.size(); ++i) {
            const bool active = records_[i].active;
            const bool has_cached_seed =
                i < cache_.size() && cache_[i].accepted_checkpoint.has_value();
            records_[i] = SiteCounters{};
            records_[i].site_index = i;
            records_[i].active = active;
            records_[i].has_seed = has_cached_seed;
        }
    }

    /// Replaces the settings; erases every seed when seed reuse is off, else applies the budget.
    ///
    /// \param options  options to apply
    void set_options(RuntimeOptions options)
    {
        count_restores_();
        options_ = options;
        if (!options_.seeds) {
            for (std::size_t i = 0; i < cache_.size(); ++i) {
                erase_cached_seed_(i);
            }
            sync_seed_flags_();
            return;
        }
        enforce_budget_();
    }

    /// Settings in force.
    [[nodiscard]] const RuntimeOptions& options() const noexcept { return options_; }

    /// Counters of every site, indexed by site.
    [[nodiscard]] const std::vector<SiteCounters>& counters() const noexcept { return records_; }

    /// Counters of every site, to write those of the sites that other ranks solve.
    [[nodiscard]] std::span<SiteCounters> records() noexcept { return records_; }

    /// Decides whether site i is solved under macro_state and records the decision.
    ///
    /// Without adaptive activation, or with every trigger off, every site is solved with
    /// metric 1. Otherwise an active site stays active without ActivationRule::release_below or
    /// while its metric is at least that level clamped to [0, 1], and any site becomes active
    /// when its metric reaches 1. A skipped site counts in num_skipped.
    ///
    /// \param i            index of the site [-]; the tables grow to include it
    /// \param macro_state  macro strain and resultants of the site
    /// \return true when the site must be solved
    [[nodiscard]] bool should_solve(std::size_t i, const SectionState& macro_state)
    {
        if (i >= cache_.size()) {
            resize(i + 1);
        }
        auto& site = cache_[i];
        auto& record = records_[i];

        if (!has_trigger_()) {
            site.active = true;
            record.active = true;
            record.activation = 1.0;
            return true;
        }

        const double metric = activation_metric_(i, macro_state);
        record.activation = metric;

        const auto& release_below = options_.activation->release_below;
        if (!release_below && site.active) {
            record.active = true;
            return true;
        }

        if (site.active && release_below && metric >= std::clamp(*release_below, 0.0, 1.0)) {
            record.active = true;
            return true;
        }

        if (metric >= 1.0) {
            site.active = true;
            record.active = true;
            return true;
        }

        site.active = false;
        record.active = false;
        ++record.num_skipped;
        return false;
    }

    /// Response of site i when it is not solved (InactiveResponse).
    ///
    /// The returned response carries `site`, the frame of macro_state and strain_ref = the macro
    /// strain, and refreshed spectral diagnostics. Known limitation: a reused response keeps the
    /// forces s_acc and tangent D_acc of its accepted step while strain_ref moves to the current
    /// strain, so the injected law is s(ε̄) = s_acc + D_acc (ε̄ − ε̄_now), a hold of the accepted
    /// forces rather than s_acc + D_acc (ε̄ − ε̄_acc); `consistent` is copied unchanged.
    ///
    /// \param i            index of the site [-]
    /// \param site         site written into the response
    /// \param macro_state  current macro state of the site
    /// \return the response to inject for the site
    [[nodiscard]] SectionResponse
    inactive_response(std::size_t i, Site site, const SectionState& macro_state) const
    {
        SectionResponse response{};
        const InactiveResponse skipped =
            options_.activation ? options_.activation->skipped : InactiveResponse::last_accepted;
        const bool can_reuse = i < cache_.size() && cache_[i].has_response &&
                               skipped == InactiveResponse::last_accepted;

        if (can_reuse) {
            response = cache_[i].accepted_response;
        } else {
            response.status = ResponseStatus::degraded;
            response.homogenization = Homogenization::volume_average;
            response.scheme = TangentScheme::unknown;
            response.requested = TangentMode::condensed;
            response.condensation.status = CondensationStatus::not_attempted;
            response.forces.setZero();
            response.tangent.setZero();
        }

        response.site = site;
        response.strain_ref = macro_state.strain;
        response.site.frame = macro_state.site.frame;
        refresh_spectrum(response);
        return response;
    }

    /// Restores the seed of site i into `model` when seed reuse and restore are on.
    ///
    /// \param i      index of the site [-]
    /// \param model  local model of the site (not owned)
    /// \return true when a seed was restored
    bool restore_seed(std::size_t i, Local& model)
    {
        if (!options_.seeds || !options_.seeds->restore || i >= cache_.size() ||
            !cache_[i].accepted_checkpoint.has_value()) {
            return false;
        }

        model.restore(*cache_[i].accepted_checkpoint);
        cache_[i].restore_pending = true;
        records_[i].has_seed = true;
        ++records_[i].num_restores;
        return true;
    }

    /// Records one solve attempt of site i.
    ///
    /// \param i                index of the site [-]; the tables grow to include it
    /// \param elapsed_seconds  wall-clock time of the solve [s]; stored only with timing on
    /// \param converged        the solve converged
    void record_solve_attempt(std::size_t i, double elapsed_seconds, bool converged)
    {
        if (i >= cache_.size()) {
            resize(i + 1);
        }
        auto& record = records_[i];
        ++record.num_solves;
        if (!converged) {
            ++record.num_failed;
        }
        if (options_.timing) {
            record.last_seconds = elapsed_seconds;
            record.total_seconds += elapsed_seconds;
        }
    }

    /// Stores the accepted state of site i: response, macro strain and, with seed reuse on, a
    /// checkpoint of `model` as seed (subject to the budget); with seed reuse off the seed is
    /// dropped.
    ///
    /// The stored response gets the site and strain_ref of macro_state.
    ///
    /// \param i            index of the site [-]; the tables grow to include it
    /// \param model        local model in its accepted state
    /// \param response     accepted response of the site
    /// \param macro_state  macro state of the accepted step
    void save_accepted(std::size_t i,
                       const Local& model,
                       const SectionResponse& response,
                       const SectionState& macro_state)
    {
        if (i >= cache_.size()) {
            resize(i + 1);
        }
        count_restores_();
        auto& site = cache_[i];
        site.accepted_response = response;
        site.accepted_response.site = macro_state.site;
        site.accepted_response.strain_ref = macro_state.strain;
        site.has_response = true;
        site.accepted_strain = macro_state.strain;
        site.has_accepted_strain = true;
        site.active = site.active || records_[i].active;

        if (options_.seeds) {
            const bool was_empty = !site.accepted_checkpoint.has_value();
            site.accepted_checkpoint = model.checkpoint();
            site.seed_epoch = ++seed_touch_epoch_;
            if (was_empty) {
                ++cached_seed_count_;
            }
            records_[i].has_seed = true;
            ++records_[i].num_saves;
            enforce_budget_();
        } else {
            erase_cached_seed_(i);
        }
    }

    /// Appends the accepted responses, the activation and the counters of every site as bytes. Of a
    /// seed it writes only that there is one: right after an accepted step the seed is the state of
    /// the local model.
    ///
    /// \param out  writer that receives them
    void write(util::ByteWriter& out) const
    {
        out.write(std::uint64_t{cache_.size()});
        out.write(seed_touch_epoch_);
        for (std::size_t i = 0; i < cache_.size(); ++i) {
            const auto& site = cache_[i];
            out.write(site.accepted_checkpoint.has_value());
            mat::detail::write_value(out, site.accepted_response);
            mat::detail::write_value(out, site.accepted_strain);
            out.write(site.seed_epoch);
            out.write(site.restore_pending);
            out.write(site.has_response);
            out.write(site.has_accepted_strain);
            out.write(site.active);
            out.write(records_[i]);
        }
    }

    /// Replaces the state with that of the bytes that write appended. The seeds are dropped, and
    /// take_seed brings back each one of the list that it returns.
    ///
    /// \param in  reader at the first byte of the state
    /// \return whether each site had a seed
    /// \throws fall_n::Error of kind io when the bytes are of another number of sites
    [[nodiscard]] std::vector<bool> read(util::ByteReader& in)
    {
        std::uint64_t num_sites = 0;
        in.read(num_sites);
        if (num_sites != std::uint64_t{cache_.size()}) {
            throw Error{ErrorKind::io,
                        std::format("fall_n::fe2::Analysis: the bytes are of {} sites and the "
                                    "analysis has {}",
                                    num_sites, cache_.size())};
        }
        in.read(seed_touch_epoch_);
        std::vector<bool> has_seed(cache_.size(), false);
        for (std::size_t i = 0; i < cache_.size(); ++i) {
            auto& site = cache_[i];
            bool had_seed = false;
            in.read(had_seed);
            has_seed[i] = had_seed;
            site.accepted_checkpoint.reset();
            mat::detail::read_value(in, site.accepted_response);
            mat::detail::read_value(in, site.accepted_strain);
            in.read(site.seed_epoch);
            in.read(site.restore_pending);
            in.read(site.has_response);
            in.read(site.has_accepted_strain);
            in.read(site.active);
            in.read(records_[i]);
        }
        recount_seeds_();
        return has_seed;
    }

    /// Takes the state of a local model as the seed of its site and keeps the rest of the site.
    ///
    /// \param i      index of the site [-]
    /// \param model  local model of the site, in its accepted state
    void take_seed(std::size_t i, const Local& model)
    {
        cache_.at(i).accepted_checkpoint = model.checkpoint();
        recount_seeds_();
    }

    /// Summary of the counters and of the seed cache.
    [[nodiscard]] RuntimeReport report() const
    {
        RuntimeReport out;
        out.num_sites = records_.size();
        out.capacity = options_.seeds ? options_.seeds->capacity.value_or(0) : 0;
        out.adaptive_activation = options_.activation.has_value();
        out.reuse_seeds = options_.seeds.has_value();
        out.num_seeds = cached_seed_count_;
        for (const auto& record : records_) {
            out.num_active += record.active ? 1 : 0;
            out.num_inactive += record.active ? 0 : 1;
            out.num_solves += record.num_solves;
            out.num_failed += record.num_failed;
            out.num_skipped += record.num_skipped;
            out.num_restores += record.num_restores;
            out.num_evictions += record.num_evictions;
            out.num_saves += record.num_saves;
            out.total_seconds += record.total_seconds;
            out.max_seconds = std::max(out.max_seconds, record.total_seconds);
        }
        const int profiled_sites = std::count_if(records_.begin(), records_.end(),
                                                 [](const auto& r) { return r.num_solves > 0; });
        out.mean_seconds =
            profiled_sites > 0 ? out.total_seconds / static_cast<double>(profiled_sites) : 0.0;
        return out;
    }

    /// Copies report() into report.runtime.
    ///
    /// \param report  coupling report to fill
    void populate_report(CouplingReport& report) const { report.runtime = this->report(); }
};

} // namespace fall_n::fe2::detail
