// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

/// \file
/// AnalysisDirector, which runs a sequence of named analysis phases on one model, such as a
/// static gravity preload followed by a seismic dynamic run, and passes the solve::Handoff of
/// each phase to the next. Also PhaseStatus, PhaseResult and DirectorResult, the record of a
/// run, and the callables PhaseCallback and PhaseGate.

#pragma once

#include <chrono>
#include <functional>
#include <iostream>
#include <ostream>
#include <string>
#include <vector>
#include <cstdio>

#include <fall_n/solve/Steppable.hh>

namespace fall_n::solve {

/// Status of one phase after AnalysisDirector::run.
enum class PhaseStatus {
    succeeded, ///< the phase returned a Handoff with a displacement vector
    failed,    ///< the phase returned a Handoff whose displacement is null
    skipped    ///< the gate of the phase returned false; also the default of a PhaseResult
};

/// Record of one phase of a run.
struct PhaseResult {
    std::string name;                         ///< name given to add_phase
    PhaseStatus status{PhaseStatus::skipped}; ///< outcome of the phase
    /// Wall-clock time of the phase callback [s]; 0 when skipped.
    double wall_time{0.0};
    /// Handoff returned by the phase; empty when skipped. Its vectors are borrowed from the
    /// engine that made them and are valid only while that engine lives.
    Handoff handoff{};
};

/// Record of a whole run: one PhaseResult per phase that run() reached, in order.
struct DirectorResult {
    /// Results in execution order; phases after an abort are absent.
    std::vector<PhaseResult> phases;

    /// True when at least one phase ran and every recorded phase succeeded.
    bool all_succeeded() const noexcept
    {
        for (const auto& p : phases)
            if (p.status != PhaseStatus::succeeded)
                return false;
        return !phases.empty();
    }

    /// Number of recorded phases that succeeded.
    std::size_t num_succeeded() const noexcept
    {
        std::size_t n = 0;
        for (const auto& p : phases)
            if (p.status == PhaseStatus::succeeded)
                ++n;
        return n;
    }

    /// Number of recorded phases that failed.
    std::size_t num_failed() const noexcept
    {
        std::size_t n = 0;
        for (const auto& p : phases)
            if (p.status == PhaseStatus::failed)
                ++n;
        return n;
    }

    /// Writes a table of the phases (number, name, status, wall time) and a summary line to
    /// a stream.
    ///
    /// \param os  stream that receives the table, std::cout by default
    void print_table(std::ostream& os = std::cout) const
    {
        os << "\nAnalysisDirector — Phase Summary\n";
        os << "┌────┬────────────────────────────────┬───────────┬────────────┐\n";
        os << "│  # │ Phase                          │ Status    │ Time (s)   │\n";
        os << "├────┼────────────────────────────────┼───────────┼────────────┤\n";
        for (std::size_t i = 0; i < phases.size(); ++i) {
            const auto& p = phases[i];
            const char* status_str = (p.status == PhaseStatus::succeeded) ? "OK"
                                     : (p.status == PhaseStatus::failed)  ? "FAILED"
                                                                          : "SKIPPED";
            char buf[128];
            std::snprintf(buf, sizeof(buf), "│ %2zu │ %-30s │ %-9s │ %10.3f │", i + 1,
                          p.name.c_str(), status_str, p.wall_time);
            os << buf << "\n";
        }
        os << "└────┴────────────────────────────────┴───────────┴────────────┘\n";

        if (all_succeeded()) {
            os << "All " << phases.size() << " phases completed successfully.\n";
        } else {
            os << num_succeeded() << "/" << phases.size() << " phases succeeded, " << num_failed()
               << " failed.\n";
        }
    }
};

/// Body of a phase: receives the Handoff of the last phase that succeeded and returns its own.
///
/// The first phase receives an empty Handoff (null vectors, time 0, step 0). A returned
/// Handoff with a null displacement marks the phase as failed. The callback builds and drives
/// its engine; the vectors of the returned Handoff are borrowed from that engine, so an engine
/// whose state a later phase reads must be built outside the callback and outlive the run.
using PhaseCallback = std::function<Handoff(const Handoff&)>;

/// Condition of a phase: evaluated before the phase with the PhaseResult of the phase recorded
/// just before it. Returning false skips the phase, and the run goes on with the next one.
/// The gate of the first phase is not evaluated.
using PhaseGate = std::function<bool(const PhaseResult&)>;

/// What a failed phase does to the run of an AnalysisDirector.
enum class PhaseFailure {
    /// The run stops at the failed phase. The default.
    stop,
    /// The run goes on with the next phase.
    proceed
};

/// Runs registered phases in order on one model and passes the state from phase to phase.
///
/// The director does not own the engines: each phase is a callback that builds, configures and
/// drives its own engine and returns that engine's Handoff. The director times each phase,
/// records its status and, by default, stops at the first failed phase.
///
/// \code
/// fall_n::NonlinearAnalysis gravity{model};
/// fall_n::DynamicAnalysis seismic{model};
/// fall_n::solve::AnalysisDirector director;
/// director.add_phase("gravity", [&](const fall_n::solve::Handoff&) {
///     gravity.solve_incremental({.count = 10});
///     return gravity.handoff();
/// });
/// director.add_phase("seismic", [&](const fall_n::solve::Handoff& prev) {
///     seismic.set_initial_displacement(prev.displacement);
///     seismic.solve({.end = 30.0, .dt = 0.01});
///     return seismic.handoff();
/// });
/// auto result = director.run();
/// \endcode
class AnalysisDirector {
public:
    /// Registers a phase without a gate; phases run in registration order.
    ///
    /// \param name      name of the phase in the result
    /// \param callback  body of the phase
    /// \return this director, for chained calls
    AnalysisDirector& add_phase(std::string name, PhaseCallback callback)
    {
        phases_.push_back({std::move(name), std::move(callback), nullptr});
        return *this;
    }

    /// Registers a phase with a gate, evaluated before the phase; false skips the phase.
    ///
    /// \param name      name of the phase in the result
    /// \param callback  body of the phase
    /// \param gate      condition on the result of the phase recorded before this one
    /// \return this director, for chained calls
    AnalysisDirector& add_phase(std::string name, PhaseCallback callback, PhaseGate gate)
    {
        phases_.push_back({std::move(name), std::move(callback), std::move(gate)});
        return *this;
    }

    /// Chooses whether a failed phase stops the run (PhaseFailure::stop, the default) or the run
    /// goes on with the next phase (PhaseFailure::proceed).
    ///
    /// \param rule  what a failed phase does to the run
    /// \return this director, for chained calls
    AnalysisDirector& set_on_failure(PhaseFailure rule) noexcept
    {
        continue_on_failure_ = (rule == PhaseFailure::proceed);
        return *this;
    }

    /// Runs the phases in registration order and returns their results.
    ///
    /// For each phase: when it has a gate and a phase was recorded before it, the gate
    /// receives that record and false marks the phase skipped. Otherwise the callback receives
    /// the Handoff of the last phase that succeeded (an empty Handoff before the first
    /// success), and its wall time is measured with std::chrono::steady_clock. A non-null
    /// returned displacement marks success and makes the Handoff the input of the next phases;
    /// a null one marks failure, which ends the run unless set_on_failure(PhaseFailure::proceed).
    ///
    /// \return the results of the phases that were reached
    /// \throws whatever a phase callback or gate throws; the results gathered so far are lost
    DirectorResult run()
    {
        DirectorResult report;
        Handoff current_state{}; // empty until a phase succeeds

        for (auto& phase : phases_) {
            PhaseResult phase_result;
            phase_result.name = phase.name;

            // The gate sees the record of the phase before; the first phase has none.
            if (phase.gate && !report.phases.empty()) {
                if (!phase.gate(report.phases.back())) {
                    phase_result.status = PhaseStatus::skipped;
                    report.phases.push_back(std::move(phase_result));
                    continue;
                }
            }

            auto t0 = std::chrono::steady_clock::now();
            Handoff result = phase.callback(current_state);
            auto t1 = std::chrono::steady_clock::now();

            phase_result.wall_time = std::chrono::duration<double>(t1 - t0).count();

            if (result.displacement != nullptr) {
                phase_result.status = PhaseStatus::succeeded;
                phase_result.handoff = result;
                current_state = result;
            } else {
                phase_result.status = PhaseStatus::failed;
                phase_result.handoff = result;
            }

            report.phases.push_back(std::move(phase_result));

            if (report.phases.back().status == PhaseStatus::failed && !continue_on_failure_) {
                break;
            }
        }

        return report;
    }

    /// Number of registered phases.
    std::size_t num_phases() const noexcept { return phases_.size(); }

private:
    /// One registered phase.
    struct Phase {
        std::string name;       ///< name of the phase in the result
        PhaseCallback callback; ///< body of the phase
        PhaseGate gate;         ///< condition before the phase; empty means always run
    };

    std::vector<Phase> phases_;       ///< registered phases, in order
    bool continue_on_failure_{false}; ///< true: a failed phase does not stop run()
};

} // namespace fall_n::solve
