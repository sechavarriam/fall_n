// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Wall-clock timers and PETSc log-stage helpers. `TimingRecord` with `ScopedTimer` adds
/// up the time spent in a scope. `Stopwatch` times manual start/stop intervals. `Timer`
/// keeps one stopwatch per named section of an analysis and prints a summary table.
/// `ElementTimer` keeps one time per element. `register_analysis_stages` and `ScopedStage`
/// group the `-log_view` report of PETSc by analysis stage.

#include <chrono>
#include <string>
#include <vector>
#include <map>
#include <iostream>
#include <ostream>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>

#include <petsc.h>

#include <fall_n/Error.hh>

namespace fall_n::util {

/// Accumulated wall-clock time and number of measured intervals of one timed scope.
///
/// `ScopedTimer` fills it. The record does not read any clock itself.
struct TimingRecord {
    double elapsed_s{0.0}; ///< Sum of the measured intervals [s].
    int call_count{0};     ///< Number of measured intervals [-].

    /// Sets the time and the count to zero.
    void reset() noexcept
    {
        elapsed_s = 0.0;
        call_count = 0;
    }

    /// Mean duration of one measured interval [s].
    ///
    /// \return `elapsed_s / call_count`, or 0 when no interval was measured.
    double average_s() const noexcept { return (call_count > 0) ? elapsed_s / call_count : 0.0; }
};

/// RAII timer that adds the lifetime of a scope to a `TimingRecord`.
///
/// The constructor reads the clock and the destructor adds the elapsed time to
/// `TimingRecord::elapsed_s` and counts one interval. The clock is
/// `std::chrono::high_resolution_clock`, which the standard does not require to be steady.
/// \code
/// TimingRecord rec;
/// { ScopedTimer t(rec); expensive_work(); }
/// std::cout << rec.elapsed_s << " s\n";
/// \endcode
class ScopedTimer {
    using clock_type = std::chrono::high_resolution_clock;

    TimingRecord& record_;         ///< Record that receives the interval.
    clock_type::time_point start_; ///< Clock reading at construction.

public:
    /// Starts timing the enclosing scope.
    ///
    /// \param rec Record that receives the interval. Not owned. It must outlive the timer.
    explicit ScopedTimer(TimingRecord& rec) noexcept : record_{rec}, start_{clock_type::now()} {}

    /// Adds the time since construction to the record and counts one interval.
    ~ScopedTimer() noexcept
    {
        auto end = clock_type::now();
        record_.elapsed_s += std::chrono::duration<double>(end - start_).count();
        record_.call_count++;
    }

    /// Not copyable, so each scope is counted once.
    ScopedTimer(const ScopedTimer&) = delete;
    /// Not copy-assignable, so each scope is counted once.
    ScopedTimer& operator=(const ScopedTimer&) = delete;
};

/// Manual start/stop timer that accumulates wall-clock time over closed intervals.
///
/// Each `stop()` after a `start()` closes one interval, adds it to the total and counts
/// it. A `start()` while an interval is open restarts that interval and drops its time so
/// far. The clock is `std::chrono::high_resolution_clock`, which the standard does not
/// require to be steady.
///
/// \post After `stop()` on a running stopwatch, `elapsed()` includes the interval that
///       ended and `num_calls()` counts it.
class Stopwatch {
    using clock_type = std::chrono::high_resolution_clock;

    clock_type::time_point start_{}; ///< Clock reading when the open interval started.
    double accumulated_{0.0};        ///< Sum of the closed intervals [s].
    int count_{0};                   ///< Number of closed intervals [-].
    bool running_{false};            ///< Whether an interval is open.

public:
    /// Opens an interval at the current time, restarting the open one if any.
    ///
    /// \post `is_running()` is true.
    void start() noexcept
    {
        start_ = clock_type::now();
        running_ = true;
    }

    /// Closes the open interval and adds it to the total.
    ///
    /// \return Duration of the interval that ended [s], or 0 when no interval was open.
    /// \post `is_running()` is false.
    double stop() noexcept
    {
        if (!running_)
            return 0.0;
        auto end = clock_type::now();
        double dt = std::chrono::duration<double>(end - start_).count();
        accumulated_ += dt;
        count_++;
        running_ = false;
        return dt;
    }

    /// Clears the total and the count and leaves the stopwatch stopped.
    void reset() noexcept
    {
        accumulated_ = 0.0;
        count_ = 0;
        running_ = false;
    }

    /// Total time of the closed intervals [s]. An open interval is not included.
    double elapsed() const noexcept { return accumulated_; }
    /// Number of closed intervals [-].
    int num_calls() const noexcept { return count_; }
    /// Mean duration of a closed interval [s], or 0 when none was closed.
    double average() const noexcept { return count_ > 0 ? accumulated_ / count_ : 0.0; }
    /// Tells whether an interval is open.
    bool is_running() const noexcept { return running_; }
};

/// Wall-clock timer of the named sections of an analysis, with a printed summary.
///
/// Each section name gets one `Stopwatch`, created at its first `start` and kept in the
/// order of first use. A separate total stopwatch starts with the first `start` after
/// construction or `reset`, and stops at the first `finish`, `total_elapsed` or
/// `print_table`. Linear, nonlinear and dynamic analyses hold one and expose it through
/// `timer()`. No member is synchronized, so concurrent calls need external locking.
/// \code
/// Timer timer;
/// timer.start("assembly");
/// // ...
/// timer.stop("assembly");
/// timer.print_table();                  // table on stdout
/// timer.print_table(PETSC_COMM_WORLD);  // same table, printed by rank 0 only
/// \endcode
class Timer {
    /// Stopwatch of one named section.
    struct Entry {
        std::string name; ///< Section name given to `start`.
        Stopwatch sw;     ///< Time accumulated by the section.
    };

    std::vector<Entry> phases_;                ///< Sections in order of first use.
    std::map<std::string, std::size_t> index_; ///< Position in `phases_` of each name.
    Stopwatch total_;                          ///< Time from the first `start` to `finish`.

    /// Position of a section in `phases_`, appending an entry at its first use.
    std::size_t phase_index(const std::string& name)
    {
        auto it = index_.find(name);
        if (it != index_.end())
            return it->second;
        std::size_t idx = phases_.size();
        phases_.push_back({name, {}});
        index_[name] = idx;
        return idx;
    }

public:
    /// Opens an interval of a section, creating the section at its first use.
    ///
    /// The first call after construction or `reset` also starts the total. A call for a
    /// section whose interval is open restarts that interval.
    ///
    /// \param phase Name of the section.
    /// \post The stopwatch of the section is running.
    void start(const std::string& phase)
    {
        if (phases_.empty())
            total_.start(); // the first section starts the total
        auto idx = phase_index(phase);
        phases_[idx].sw.start();
    }

    /// Closes the open interval of a section. An unknown name is ignored.
    ///
    /// \param phase Name of the section.
    void stop(const std::string& phase)
    {
        auto it = index_.find(phase);
        if (it != index_.end()) {
            phases_[it->second].sw.stop();
        }
    }

    /// Time accumulated by the closed intervals of a section [s].
    ///
    /// \param phase Name of the section.
    /// \return The time, or 0 for an unknown name.
    double elapsed(const std::string& phase) const
    {
        auto it = index_.find(phase);
        if (it != index_.end())
            return phases_[it->second].sw.elapsed();
        return 0.0;
    }

    /// Number of closed intervals of a section [-].
    ///
    /// \param phase Name of the section.
    /// \return The count, or 0 for an unknown name.
    int num_calls(const std::string& phase) const
    {
        auto it = index_.find(phase);
        if (it != index_.end())
            return phases_[it->second].sw.num_calls();
        return 0;
    }

    /// Stops the total stopwatch if it runs. `print_table` calls it first.
    ///
    /// \post The total is stopped. It starts again only after `reset`.
    void finish()
    {
        if (total_.is_running())
            total_.stop();
    }

    /// Stops the total stopwatch if it runs and returns its time.
    ///
    /// \return Time from the first `start` to the first stop of the total [s], or 0 when
    ///         no section was started.
    /// \post The total is stopped. It starts again only after `reset`.
    double total_elapsed()
    {
        if (total_.is_running())
            total_.stop();
        return total_.elapsed();
    }

    /// Removes every section and clears the total.
    void reset()
    {
        phases_.clear();
        index_.clear();
        total_.reset();
    }

    /// Writes a table of the time, interval count and share of the total of each section,
    /// followed by the total. Stops the total first (see `finish`).
    ///
    /// \param os Stream that receives the table, std::cout by default.
    void print_table(std::ostream& os = std::cout)
    {
        finish();
        double total = total_.elapsed();

        os << "\n"
           << "  ╔══════════════════════════════════════════════════════════╗\n"
           << "  ║              Performance Timing Summary                 ║\n"
           << "  ╠════════════════════════╦═══════════╦═══════╦════════════╣\n"
           << "  ║ Phase                  ║   Time(s) ║ Calls ║ % of Total ║\n"
           << "  ╠════════════════════════╬═══════════╬═══════╬════════════╣\n";

        for (const auto& p : phases_) {
            double pct = (total > 0.0) ? 100.0 * p.sw.elapsed() / total : 0.0;
            char buf[128];
            std::snprintf(buf, sizeof(buf), "  ║ %-22s ║ %9.4f ║ %5d ║ %8.1f %% ║\n",
                          p.name.c_str(), p.sw.elapsed(), p.sw.num_calls(), pct);
            os << buf;
        }

        os << "  ╠════════════════════════╬═══════════╬═══════╬════════════╣\n";
        char total_buf[128];
        std::snprintf(total_buf, sizeof(total_buf),
                      "  ║ TOTAL                  ║ %9.4f ║       ║    100.0 %% ║\n", total);
        os << total_buf << "  ╚════════════════════════╩═══════════╩═══════╩════════════╝\n";
    }

    /// Writes the summary table on rank 0 of a communicator only.
    ///
    /// The other ranks write nothing and leave their total running.
    ///
    /// \param comm Communicator whose rank 0 writes.
    /// \param os   Stream that receives the table on rank 0, std::cout by default.
    void print_table(MPI_Comm comm, std::ostream& os = std::cout)
    {
        PetscMPIInt rank;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0)
            print_table(os);
    }
};

/// Per-element wall-clock timer for finding the elements whose computation is slowest.
///
/// Element e accumulates the intervals between `start(e)` and `stop(e)`. The statistics
/// are taken over the accumulated time of each element, not over single intervals. No
/// member checks the element index.
/// \code
/// ElementTimer et(num_elements);
/// for (std::size_t e = 0; e < num_elements; ++e) {
///     et.start(e);
///     K_e = element[e].compute_tangent(u_e);
///     et.stop(e);
/// }
/// et.print_statistics();
/// \endcode
class ElementTimer {
    using clock_type = std::chrono::high_resolution_clock;

    std::vector<double> elapsed_;                ///< Accumulated time of each element [s].
    std::vector<int> count_;                     ///< Closed intervals of each element [-].
    std::vector<clock_type::time_point> starts_; ///< Start of the open interval of each element.
    std::size_t num_elements_;                   ///< Number of elements timed [-].

public:
    /// Timer for a fixed number of elements, all with zero time.
    ///
    /// \param num_elements Number of elements timed [-].
    explicit ElementTimer(std::size_t num_elements)
        : elapsed_(num_elements, 0.0),
          count_(num_elements, 0),
          starts_(num_elements),
          num_elements_{num_elements}
    {
    }

    /// Opens an interval for an element.
    ///
    /// \param e Element index.
    /// \pre `e < num_elements()`. Assumed, not checked.
    void start(std::size_t e) noexcept { starts_[e] = clock_type::now(); }

    /// Closes the interval of an element, adds it to its time and counts it.
    ///
    /// \param e Element index.
    /// \pre `e < num_elements()`. Assumed, not checked.
    /// \pre `start(e)` opened the interval. Assumed. Otherwise the interval runs from the
    ///      last `start(e)` or, when there was none, from the epoch of the clock.
    void stop(std::size_t e) noexcept
    {
        auto end = clock_type::now();
        elapsed_[e] += std::chrono::duration<double>(end - starts_[e]).count();
        count_[e]++;
    }

    /// Sum of the times of all elements [s].
    double total() const noexcept { return std::accumulate(elapsed_.begin(), elapsed_.end(), 0.0); }

    /// Mean time per element [s], the total over the number of elements.
    ///
    /// \return The mean, or 0 when there are no elements.
    double average() const noexcept
    {
        return num_elements_ > 0 ? total() / static_cast<double>(num_elements_) : 0.0;
    }

    /// Smallest time of an element [s].
    ///
    /// \pre `num_elements() > 0`. Assumed, not checked.
    double min_time() const noexcept { return *std::min_element(elapsed_.begin(), elapsed_.end()); }

    /// Largest time of an element [s].
    ///
    /// \pre `num_elements() > 0`. Assumed, not checked.
    double max_time() const noexcept { return *std::max_element(elapsed_.begin(), elapsed_.end()); }

    /// Population standard deviation of the element times [s].
    ///
    /// σ = √(Σₑ (tₑ − t̄)² / n), with t̄ = `average()` and n = `num_elements()`
    ///
    /// \return σ, or NaN when there are no elements.
    double stddev() const noexcept
    {
        double avg = average();
        double sum_sq = 0.0;
        for (double t : elapsed_)
            sum_sq += (t - avg) * (t - avg);
        return std::sqrt(sum_sq / static_cast<double>(num_elements_));
    }

    /// Index of the element with the largest time. Ties go to the lowest index.
    ///
    /// \return The index, or 0 when there are no elements.
    std::size_t slowest_element() const noexcept
    {
        return static_cast<std::size_t>(std::max_element(elapsed_.begin(), elapsed_.end()) -
                                        elapsed_.begin());
    }

    /// Accumulated time of an element [s].
    ///
    /// \param e Element index.
    /// \pre `e < num_elements()`. Assumed, not checked.
    double element_time(std::size_t e) const noexcept { return elapsed_[e]; }

    /// Number of closed intervals of an element [-].
    ///
    /// \param e Element index.
    /// \pre `e < num_elements()`. Assumed, not checked.
    int element_calls(std::size_t e) const noexcept { return count_[e]; }

    /// Number of elements timed [-].
    std::size_t num_elements() const noexcept { return num_elements_; }

    /// Writes the total, mean, smallest and largest time, their ratio, the standard
    /// deviation and the slowest element to a stream.
    ///
    /// The ratio divides by max(smallest time, 1e−15 s), so it stays finite.
    ///
    /// \param os Stream that receives the statistics, std::cout by default.
    /// \pre `num_elements() > 0`. Assumed, not checked.
    void print_statistics(std::ostream& os = std::cout) const
    {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "  Element timing (%zu elements):\n"
                      "    Total:   %.6f s\n"
                      "    Average: %.6e s/elem\n"
                      "    Min:     %.6e s  Max: %.6e s  (ratio: %.1fx)\n"
                      "    StdDev:  %.6e s\n"
                      "    Slowest: element %zu (%.6e s)\n",
                      num_elements_, total(), average(), min_time(), max_time(),
                      max_time() > 0 ? max_time() / std::max(min_time(), 1e-15) : 0.0, stddev(),
                      slowest_element(), max_time());
        os << buf;
    }

    /// Sets the time and the interval count of every element to zero.
    void reset()
    {
        std::fill(elapsed_.begin(), elapsed_.end(), 0.0);
        std::fill(count_.begin(), count_.end(), 0);
    }
};

namespace detail {

/// Throws when a PETSc call of the log-stage helpers returned a nonzero code.
///
/// util is the layer below petsc, so these helpers cannot use FALL_N_PETSC_CHECK.
///
/// \param code  error code that the call returned
/// \param where qualified name of the helper, first in the message
/// \throws fall_n::Error of kind petsc when code is nonzero
inline void check_stage(PetscErrorCode code, const char* where)
{
    if (code != PETSC_SUCCESS) {
        throw Error{ErrorKind::petsc, std::format("{}: PETSc returned the error code {}", where,
                                                  static_cast<int>(code))};
    }
}

} // namespace detail

/// PETSc log stages of the four parts of an analysis, which group the `-log_view` report.
struct AnalysisStages {
    PetscLogStage setup;    ///< Stage "FN_Setup".
    PetscLogStage assembly; ///< Stage "FN_Assembly".
    PetscLogStage solve;    ///< Stage "FN_Solve".
    PetscLogStage post;     ///< Stage "FN_PostProcess", for post-processing.
};

/// Registers the analysis log stages with PETSc at the first call and returns them.
///
/// The first call registers "FN_Setup", "FN_Assembly", "FN_Solve" and "FN_PostProcess"
/// with `PetscLogStageRegister`. Later calls return the same stages without registering
/// again. A function-local static flag records the registration and is not synchronized,
/// so the first call must not race with another. Running the program with `-log_view` then
/// prints time, flops, memory and messages per stage.
/// \code
/// const auto& stages = register_analysis_stages();
/// {
///     ScopedStage stage(stages.assembly);
///     // ... work recorded under "FN_Assembly" ...
/// }
/// \endcode
///
/// \return The registered stages, valid until the program ends.
/// \pre PETSc is initialized. Assumed, not checked.
/// \throws fall_n::Error of kind petsc when PetscLogStageRegister fails; the next call then
///         registers the stages again
inline const AnalysisStages& register_analysis_stages()
{
    static AnalysisStages s{};
    static bool registered = false;
    if (!registered) {
        constexpr const char* where = "fall_n::util::register_analysis_stages";
        detail::check_stage(PetscLogStageRegister("FN_Setup", &s.setup), where);
        detail::check_stage(PetscLogStageRegister("FN_Assembly", &s.assembly), where);
        detail::check_stage(PetscLogStageRegister("FN_Solve", &s.solve), where);
        detail::check_stage(PetscLogStageRegister("FN_PostProcess", &s.post), where);
        registered = true;
    }
    return s;
}

/// RAII guard that makes a PETSc log stage current for the lifetime of a scope.
///
/// The constructor calls `PetscLogStagePush` and the destructor `PetscLogStagePop`. The code
/// of `PetscLogStagePop` is discarded, because a destructor cannot throw.
class ScopedStage {
    bool active_{true}; ///< Whether the destructor pops the stage. No member clears it.
public:
    /// Pushes a log stage.
    ///
    /// \param stage Stage to make current, for example one of `register_analysis_stages()`.
    /// \throws fall_n::Error of kind petsc when PetscLogStagePush fails
    explicit ScopedStage(PetscLogStage stage)
    {
        detail::check_stage(PetscLogStagePush(stage), "fall_n::util::ScopedStage");
    }
    /// Pops the stage that the constructor pushed.
    ~ScopedStage()
    {
        if (active_)
            static_cast<void>(PetscLogStagePop());
    }
    /// Not copyable, so each push has one pop.
    ScopedStage(const ScopedStage&) = delete;
    /// Not copy-assignable, so each push has one pop.
    ScopedStage& operator=(const ScopedStage&) = delete;
};

} // namespace fall_n::util
