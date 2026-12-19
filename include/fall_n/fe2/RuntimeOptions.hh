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
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include <fall_n/fe2/SectionResponse.hh>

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

/// Settings of the local-model runtime.
///
/// Adaptive activation computes for every site the metric
/// m = max(‖ε̄‖ / t_ε, ‖ε̄ − ε̄_acc‖ / (t_Δ max(1, ‖ε̄_acc‖)), ‖s_M‖ / t_s, d / t_d)
/// over the triggers with a positive threshold, from the macro strain ε̄ and resultants s_M of the
/// site, the strain ε̄_acc of its last accepted state and the degradation d of its last accepted
/// response (detail::degradation). Norms are Euclidean over the six components, whose units
/// differ; a norm that is not finite counts as infinite. The site is solved when m ≥ 1.
struct RuntimeOptions {
    /// Records the solve time of every site.
    bool timing{true};
    /// Keeps a checkpoint (seed) of the last accepted state of every site; turning it off erases
    /// the cached seeds.
    bool seed_state_reuse_enabled{true};
    /// Restores the seed of a site before its solve in a single local pass (one-way, lagged and
    /// hybrid steps), so Newton starts from the last accepted state.
    bool restore_seed_before_solve{true};
    /// Largest number of cached seeds; 0 sets no limit [-]. Large multiscale runs should set it
    /// to the number of active sites whose local state fits in memory beside the macro solve.
    std::size_t max_cached_seed_states{0};

    /// Solves only the sites whose activation metric reaches 1.
    bool adaptive_activation_enabled{false};
    /// A site that has been activated stays active.
    bool keep_active_once_triggered{true};
    /// Hysteresis when keep_active_once_triggered is false: an active site stays active while its
    /// metric is at least this value, clamped to [0, 1] [-].
    double deactivation_metric_threshold{0.75};
    /// When the seed cache is over budget, evicts the seeds of inactive sites first.
    bool prefer_active_seed_retention{true};
    /// Response returned for a site that is not solved.
    InactiveResponse inactive_response_kind{
        InactiveResponse::last_accepted};

    // A threshold ≤ 0 disables its trigger. With adaptive activation on and every trigger
    // disabled, the runtime solves every site.

    /// Threshold t_ε on the norm of the macro generalized strain.
    double activation_generalized_strain_norm{0.0};
    /// Threshold t_Δ on the strain change since the last accepted state, relative to
    /// max(1, ‖ε̄_acc‖) [-]; inactive until the site has an accepted state.
    double activation_strain_increment_norm{0.0};
    /// Threshold t_s on the norm of the macro section resultants.
    double activation_generalized_force_norm{0.0};
    /// Threshold t_d on the degradation of the last accepted response [-]; inactive until the
    /// site has an accepted response.
    double activation_operator_degradation{0.0};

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

/// Summary of the runtime over all sites (detail::Runtime::report()).
struct RuntimeReport {
    /// Number of sites [-].
    std::size_t num_sites{0};
    /// Sites whose last decision was to solve [-].
    int num_active{0};
    /// The other sites, including those not decided yet [-].
    int num_inactive{0};
    /// Sum of SiteCounters::num_solves [-].
    int num_solves{0};
    /// Sum of SiteCounters::num_failed [-].
    int num_failed{0};
    /// Sum of SiteCounters::num_skipped [-].
    int num_skipped{0};
    /// Sum of SiteCounters::num_restores [-].
    int num_restores{0};
    /// Sum of SiteCounters::num_evictions [-].
    int num_evictions{0};
    /// Sum of SiteCounters::num_saves [-].
    int num_saves{0};
    /// Seeds cached at the time of the report [-].
    std::size_t num_seeds{0};
    /// RuntimeOptions::max_cached_seed_states; 0 for no limit [-].
    std::size_t capacity{0};
    /// The seed cache has a limit (capacity > 0).
    bool seed_cache_capacity_limited{false};
    /// Sum of the per-site solve times [s].
    double total_seconds{0.0};
    /// total_seconds over the number of sites with at least one solve: the mean per-site time,
    /// not the mean time of one solve [s].
    double mean_seconds{0.0};
    /// Largest per-site summed solve time, not the longest single solve [s].
    double max_seconds{0.0};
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
[[nodiscard]] inline double degradation(
    const SectionResponse& response)
{
    double metric = 0.0;
    if (response.status == ResponseStatus::degraded) {
        metric = std::max(metric, 0.5);
    }
    if (response.status == ResponseStatus::invalid_operator ||
        response.status == ResponseStatus::solve_failed ||
        response.status == ResponseStatus::not_ready)
    {
        metric = std::max(metric, 1.0);
    }
    if (response.regularized ||
        response.condensed_tangent_status ==
            CondensationStatus::rejected)
    {
        metric = std::max(metric, 1.0);
    }
    return metric;
}

} // namespace detail

}  // namespace fall_n::fe2

namespace fall_n::fe2::detail {

/// Per-site state of the local-model runtime: activation, seed cache and counters.
///
/// Sites are addressed by index; the calls that take an index beyond the current size grow the
/// tables, except restore_seed and inactive_response. Seed eviction under the budget picks,
/// among the sites with a seed, an inactive site first when prefer_active_seed_retention is set,
/// then the lowest activation metric, then the least recently saved or restored seed.
/// Known limitation: restore_seed and save_accepted update a shared counter of seed use, so
/// concurrent calls for different sites are not safe.
///
/// \tparam LocalModelT  local model type that provides checkpoint_type, checkpoint() and
///                      restore(const checkpoint_type&) (CheckpointableSubscaleModel)
template <typename LocalModelT>
class Runtime {
public:
    /// Checkpoint of the local model, the type of a cached seed.
    using checkpoint_type =
        typename std::remove_cvref_t<LocalModelT>::checkpoint_type;

private:
    /// Cached state of one site.
    struct SiteCache {
        /// Seed: checkpoint of the last accepted local state; empty when not cached.
        std::optional<checkpoint_type> accepted_checkpoint{};
        /// Last accepted response, anchored at the macro state of that step.
        SectionResponse accepted_response{};
        /// Macro generalized strain ε̄_acc of the last accepted state.
        Eigen::Vector<double, 6> accepted_strain{
            Eigen::Vector<double, 6>::Zero()};
        /// Value of the seed-use counter at the last save or restore of the seed [-].
        std::size_t last_seed_touch_epoch{0};
        /// accepted_response holds a response.
        bool has_accepted_response{false};
        /// accepted_strain holds a strain.
        bool has_accepted_strain{false};
        /// The site is active; persists across counter resets.
        bool active{false};
    };

    RuntimeOptions settings_{};               ///< settings in force
    std::vector<SiteCache> cache_{};          ///< cached state, one entry per site
    std::vector<SiteCounters> records_{};     ///< counters, one entry per site
    std::size_t cached_seed_count_{0};        ///< number of cached seeds [-]
    std::size_t seed_touch_epoch_{0};         ///< seed-use counter, raised by each save or restore

    /// Some activation threshold is positive.
    [[nodiscard]] bool any_activation_trigger_enabled_() const noexcept
    {
        return settings_.activation_generalized_strain_norm > 0.0 ||
               settings_.activation_strain_increment_norm > 0.0 ||
               settings_.activation_generalized_force_norm > 0.0 ||
               settings_.activation_operator_degradation > 0.0;
    }

    /// Activation metric m of site i under macro_state (RuntimeOptions); 0 with no trigger.
    [[nodiscard]] double activation_metric_(
        std::size_t i,
        const SectionState& macro_state) const
    {
        const auto& site = cache_.at(i);
        double metric = 0.0;

        if (settings_.activation_generalized_strain_norm > 0.0) {
            metric = std::max(
                metric,
                safe_norm(macro_state.strain) /
                    settings_.activation_generalized_strain_norm);
        }

        if (settings_.activation_generalized_force_norm > 0.0) {
            metric = std::max(
                metric,
                safe_norm(macro_state.forces) /
                    settings_.activation_generalized_force_norm);
        }

        if (settings_.activation_strain_increment_norm > 0.0 &&
            site.has_accepted_strain)
        {
            const double denom = std::max(
                1.0,
                safe_norm(site.accepted_strain));
            metric = std::max(
                metric,
                safe_norm(macro_state.strain - site.accepted_strain) /
                    (settings_.activation_strain_increment_norm * denom));
        }

        if (settings_.activation_operator_degradation > 0.0 &&
            site.has_accepted_response)
        {
            metric = std::max(
                metric,
                degradation(site.accepted_response) /
                    settings_.activation_operator_degradation);
        }

        return metric;
    }

    /// Copies the presence of each seed into SiteCounters::has_seed.
    void refresh_seed_record_flags_()
    {
        for (std::size_t i = 0; i < records_.size(); ++i) {
            records_[i].has_seed =
                i < cache_.size() &&
                cache_[i].accepted_checkpoint.has_value();
        }
    }

    /// Recounts the cached seeds.
    void recount_cached_seed_count_()
    {
        cached_seed_count_ = 0;
        for (const auto& site : cache_) {
            cached_seed_count_ += site.accepted_checkpoint.has_value() ? 1U
                                                                       : 0U;
        }
    }

    /// Drops the seed of site i, if any, and counts an eviction.
    void erase_cached_seed_(std::size_t i)
    {
        if (i >= cache_.size() || !cache_[i].accepted_checkpoint.has_value()) {
            return;
        }
        cache_[i].accepted_checkpoint.reset();
        cache_[i].last_seed_touch_epoch = 0;
        if (cached_seed_count_ > 0) {
            --cached_seed_count_;
        }
        if (i < records_.size()) {
            records_[i].has_seed = false;
            ++records_[i].num_evictions;
        }
    }

    /// Site whose seed is evicted next (class order); cache_.size() when no seed is cached.
    [[nodiscard]] std::size_t select_seed_eviction_candidate_() const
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
            if (settings_.prefer_active_seed_retention &&
                i_inactive != c_inactive)
            {
                if (i_inactive) {
                    candidate = i;
                }
                continue;
            }

            const double i_metric =
                i < records_.size() ? records_[i].activation : 0.0;
            const double c_metric = candidate < records_.size()
                                        ? records_[candidate]
                                              .activation
                                        : 0.0;
            if (i_metric != c_metric) {
                if (i_metric < c_metric) {
                    candidate = i;
                }
                continue;
            }

            if (cache_[i].last_seed_touch_epoch <
                cache_[candidate].last_seed_touch_epoch)
            {
                candidate = i;
            }
        }
        return candidate;
    }

    /// Evicts seeds until the cache holds at most max_cached_seed_states; no limit when it is 0.
    void enforce_seed_cache_budget_()
    {
        if (settings_.max_cached_seed_states == 0) {
            refresh_seed_record_flags_();
            return;
        }

        while (cached_seed_count_ > settings_.max_cached_seed_states) {
            const auto victim = select_seed_eviction_candidate_();
            if (victim >= cache_.size()) {
                break;
            }
            erase_cached_seed_(victim);
        }
        refresh_seed_record_flags_();
    }

public:
    /// Sets the number of sites; new sites start empty and inactive, removed sites lose their
    /// seeds.
    ///
    /// \param count  number of sites [-]
    void resize(std::size_t count)
    {
        const auto old_size = cache_.size();
        cache_.resize(count);
        records_.resize(count);
        for (std::size_t i = old_size; i < records_.size(); ++i) {
            records_[i].site_index = i;
        }
        recount_cached_seed_count_();
        refresh_seed_record_flags_();
    }

    /// Zeroes the counters of every site; keeps the activation state and the seeds.
    void reset_records()
    {
        for (std::size_t i = 0; i < records_.size(); ++i) {
            const bool active = records_[i].active;
            const bool has_cached_seed =
                i < cache_.size() &&
                cache_[i].accepted_checkpoint.has_value();
            records_[i] = SiteCounters{};
            records_[i].site_index = i;
            records_[i].active = active;
            records_[i].has_seed = has_cached_seed;
        }
    }

    /// Replaces the settings; erases every seed when seed reuse is off, else applies the budget.
    ///
    /// \param settings  settings to apply
    void set_options(RuntimeOptions settings)
    {
        settings_ = settings;
        if (!settings_.seed_state_reuse_enabled) {
            for (std::size_t i = 0; i < cache_.size(); ++i) {
                erase_cached_seed_(i);
            }
            refresh_seed_record_flags_();
            return;
        }
        enforce_seed_cache_budget_();
    }

    /// Settings in force.
    [[nodiscard]] const RuntimeOptions& options()
        const noexcept
    {
        return settings_;
    }

    /// Counters of every site, indexed by site.
    [[nodiscard]] const std::vector<SiteCounters>&
    counters() const noexcept
    {
        return records_;
    }

    /// Decides whether site i is solved under macro_state and records the decision.
    ///
    /// Without adaptive activation, or with every trigger disabled, every site is solved with
    /// metric 1. Otherwise an active site stays active when keep_active_once_triggered is set or
    /// its metric is at least the clamped deactivation threshold, and any site becomes active
    /// when its metric reaches 1. A skipped site counts in num_skipped.
    ///
    /// \param i            index of the site [-]; the tables grow to include it
    /// \param macro_state  macro strain and resultants of the site
    /// \return true when the site must be solved
    [[nodiscard]] bool should_solve(
        std::size_t i,
        const SectionState& macro_state)
    {
        if (i >= cache_.size()) {
            resize(i + 1);
        }
        auto& site = cache_[i];
        auto& record = records_[i];

        if (!settings_.adaptive_activation_enabled ||
            !any_activation_trigger_enabled_())
        {
            site.active = true;
            record.active = true;
            record.activation = 1.0;
            return true;
        }

        const double metric = activation_metric_(i, macro_state);
        record.activation = metric;

        if (settings_.keep_active_once_triggered && site.active) {
            record.active = true;
            return true;
        }

        if (site.active &&
            metric >= std::clamp(settings_.deactivation_metric_threshold,
                                 0.0,
                                 1.0))
        {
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
    [[nodiscard]] SectionResponse inactive_response(
        std::size_t i,
        Site site,
        const SectionState& macro_state) const
    {
        SectionResponse response{};
        const bool can_reuse =
            i < cache_.size() &&
            cache_[i].has_accepted_response &&
            settings_.inactive_response_kind ==
                InactiveResponse::last_accepted;

        if (can_reuse) {
            response = cache_[i].accepted_response;
        } else {
            response.status = ResponseStatus::degraded;
            response.homogenization = Homogenization::volume_average;
            response.scheme = TangentScheme::unknown;
            response.requested =
                TangentMode::condensed;
            response.condensed_tangent_status =
                CondensationStatus::not_attempted;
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
    bool restore_seed(std::size_t i, LocalModelT& model)
    {
        if (!settings_.seed_state_reuse_enabled ||
            !settings_.restore_seed_before_solve ||
            i >= cache_.size() ||
            !cache_[i].accepted_checkpoint.has_value())
        {
            return false;
        }

        model.restore(*cache_[i].accepted_checkpoint);
        cache_[i].last_seed_touch_epoch = ++seed_touch_epoch_;
        records_[i].has_seed = true;
        ++records_[i].num_restores;
        return true;
    }

    /// Records one solve attempt of site i.
    ///
    /// \param i                index of the site [-]; the tables grow to include it
    /// \param elapsed_seconds  wall-clock time of the solve [s]; stored only with timing on
    /// \param converged        the solve converged
    void record_solve_attempt(
        std::size_t i,
        double elapsed_seconds,
        bool converged)
    {
        if (i >= cache_.size()) {
            resize(i + 1);
        }
        auto& record = records_[i];
        ++record.num_solves;
        if (!converged) {
            ++record.num_failed;
        }
        if (settings_.timing) {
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
    void save_accepted(
        std::size_t i,
        const LocalModelT& model,
        const SectionResponse& response,
        const SectionState& macro_state)
    {
        if (i >= cache_.size()) {
            resize(i + 1);
        }
        auto& site = cache_[i];
        site.accepted_response = response;
        site.accepted_response.site = macro_state.site;
        site.accepted_response.strain_ref = macro_state.strain;
        site.has_accepted_response = true;
        site.accepted_strain = macro_state.strain;
        site.has_accepted_strain = true;
        site.active = site.active || records_[i].active;

        if (settings_.seed_state_reuse_enabled) {
            const bool was_empty = !site.accepted_checkpoint.has_value();
            site.accepted_checkpoint = model.checkpoint();
            site.last_seed_touch_epoch = ++seed_touch_epoch_;
            if (was_empty) {
                ++cached_seed_count_;
            }
            records_[i].has_seed = true;
            ++records_[i].num_saves;
            enforce_seed_cache_budget_();
        } else {
            erase_cached_seed_(i);
        }
    }

    /// Summary of the counters and of the seed cache.
    [[nodiscard]] RuntimeReport report() const
    {
        RuntimeReport out;
        out.num_sites = records_.size();
        out.capacity = settings_.max_cached_seed_states;
        out.seed_cache_capacity_limited =
            settings_.max_cached_seed_states > 0;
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
            out.max_seconds =
                std::max(out.max_seconds,
                         record.total_seconds);
        }
        const int profiled_sites =
            std::count_if(records_.begin(), records_.end(), [](const auto& r) {
                return r.num_solves > 0;
            });
        out.mean_seconds =
            profiled_sites > 0
                ? out.total_seconds /
                      static_cast<double>(profiled_sites)
                : 0.0;
        return out;
    }

    /// Copies the settings flags and report() into the local_runtime_* fields of `report`.
    ///
    /// \param report  coupling report to fill
    void populate_report(CouplingReport& report) const
    {
        const auto s = this->report();
        report.local_runtime_adaptive_activation_enabled =
            settings_.adaptive_activation_enabled;
        report.local_runtime_seed_reuse_enabled =
            settings_.seed_state_reuse_enabled;
        report.local_runtime_active_sites = s.num_active;
        report.local_runtime_inactive_sites = s.num_inactive;
        report.local_runtime_solve_attempts = s.num_solves;
        report.local_runtime_failed_solve_attempts = s.num_failed;
        report.local_runtime_skipped_by_activation = s.num_skipped;
        report.local_runtime_seed_restores = s.num_restores;
        report.local_runtime_seed_evictions = s.num_evictions;
        report.local_runtime_checkpoint_saves = s.num_saves;
        report.local_runtime_cached_seed_states =
            static_cast<int>(s.num_seeds);
        report.local_runtime_max_cached_seed_states =
            static_cast<int>(s.capacity);
        report.local_runtime_seed_cache_capacity_limited =
            s.seed_cache_capacity_limited;
        report.local_runtime_total_solve_seconds = s.total_seconds;
        report.local_runtime_mean_site_solve_seconds =
            s.mean_seconds;
        report.local_runtime_max_site_solve_seconds =
            s.max_seconds;
    }
};

}  // namespace fall_n::fe2::detail
