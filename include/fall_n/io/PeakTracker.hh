// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::PeakTracker, an observer that keeps the envelope of the nodal translations over a run:
/// the largest translation norm and the largest magnitude of each translation component, over
/// all nodes and recorded steps, with the time of the x and z peaks.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include <fall_n/solve/Observer.hh>
#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>
#include <fall_n/util/log.hh>

namespace fall_n::io {

/// Observer that keeps the envelope of the nodal translations, sampled every interval steps.
///
/// At each recorded step it evaluates max_translation and max_component for x, y and z over
/// every node of Model::displacement(), and keeps for each the larger of the step value and
/// its running maximum:
///
///     norm = max over steps of max over nodes ‖u‖,  ux = max over steps of max over nodes |u_x|
///
/// and likewise for uy and uz. A step that only equals the running maximum does not move the
/// recorded time, so the time is that of the first step that reached the peak. on_start keeps
/// the default of solve::Observer and does nothing, so a tracker reused for a second run keeps
/// the peaks of the first.
///
/// \tparam ModelType  model type of the analysis with nodes(), node(id) and displacement(), as
///                 fall_n::Model (the requirements of max_component)
template <typename ModelType>
class PeakTracker : public solve::Observer<ModelType> {
public:
    /// Envelope of the nodal translations over the recorded steps; every member starts at 0.
    struct Peaks {
        double norm{0.0};    ///< largest translation norm ‖u‖ over nodes and steps [L]
        double ux{0.0};      ///< largest |u_x| over nodes and steps [L]
        double uy{0.0};      ///< largest |u_y| over nodes and steps [L]; its time is not kept
        double uz{0.0};      ///< largest |u_z| over nodes and steps [L]
        double ux_time{0.0}; ///< time of the first step that reached ux, [T] or [-]
        double uz_time{0.0}; ///< time of the first step that reached uz, [T] or [-]
    };

private:
    Peaks peak_;         ///< envelope recorded so far
    int interval_;       ///< sampling period in steps [-]
    petsc::Scope scope_; ///< whose nodes the envelope covers

public:
    /// Tracker sampled every interval steps.
    ///
    /// \param interval  sampling period in steps [-]
    /// \param scope     the nodes of every rank of the model, or those of this rank
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
    explicit PeakTracker(int interval = 1, petsc::Scope scope = petsc::Scope::all_ranks) noexcept
        : interval_{interval}, scope_{scope}
    {
    }

    /// Updates the envelope when the step number is a multiple of interval. The analyses call
    /// it after every converged step, once the model holds the converged state.
    ///
    /// \param ev     step number and time of the step; the time is the physical time [T] under
    ///               DynamicAnalysis and the load parameter [-] under NonlinearAnalysis
    /// \param model  the model at the converged state, read only
    void on_step(const solve::StepEvent& ev, const ModelType& model) override
    {
        if (ev.step % interval_ != 0)
            return;

        const double u_norm = max_translation(model, scope_);
        const double ux = max_component(model, 0, scope_);
        const double uy = max_component(model, 1, scope_);
        const double uz = max_component(model, 2, scope_);

        if (u_norm > peak_.norm)
            peak_.norm = u_norm;

        if (ux > peak_.ux) {
            peak_.ux = ux;
            peak_.ux_time = ev.time;
        }

        if (uy > peak_.uy)
            peak_.uy = uy;

        if (uz > peak_.uz) {
            peak_.uz = uz;
            peak_.uz_time = ev.time;
        }
    }

    /// Logs the peaks of norm, ux and uz, with the times of the last two, at util::Level::info;
    /// uy is not logged.
    /// The batch entry points of the analyses call it once when the run ends.
    void on_end([[maybe_unused]] const ModelType& model) override
    {
        util::info("io::PeakTracker", "PeakTracker: final report");
        util::info("io::PeakTracker", "Peak |u|  = {:.6e} m", peak_.norm);
        util::info("io::PeakTracker", "Peak |ux| = {:.6e} m  (at t = {:.4f} s)", peak_.ux,
                   peak_.ux_time);
        util::info("io::PeakTracker", "Peak |uz| = {:.6e} m  (at t = {:.4f} s)", peak_.uz,
                   peak_.uz_time);
    }

    /// The envelope recorded so far.
    [[nodiscard]] const Peaks& peaks() const noexcept { return peak_; }
};

} // namespace fall_n::io
