// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::Progress, an observer that prints one line with the step number, the time and the
/// largest nodal translations in x and z every few steps, to a stream that the caller chooses
/// (standard output by default). A concrete observer of the Observer
/// pattern of [Gamma1995_GoFDesignPatterns], on the protocol of solve::Observer.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <ostream>
#include <print>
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

namespace fall_n::io {

/// Observer that prints a progress line to a stream every interval steps.
///
/// The line reads
///
///     [step  120]  t =   0.1200 s   max|ux| = 1.23e-04 m   max|uz| = 5.67e-05 m
///
/// with the step number and time of the solve::StepEvent, and max_component of the model for
/// the x and z components: the largest |u_x| and |u_z| over all nodes [L]. The y component is
/// not printed. Known limitation: the units "s" and "m" are fixed text. The values are in the
/// units of the model, and under NonlinearAnalysis the time is the load parameter [-].
///
/// \tparam ModelType  model type of the analysis with domain().nodes(), domain().node(id) and
///                 displacement(), as fall_n::Model (the requirements of max_component)
template <typename ModelType>
class Progress : public solve::Observer<ModelType> {
    int interval_;     ///< print period in steps [-]
    std::ostream* os_; ///< stream that receives the lines; not owned

public:
    /// Observer that prints at every step whose number is a multiple of interval.
    ///
    /// \param interval  print period in steps [-]
    /// \param os        stream that receives the lines, std::cout by default; not owned, it
    ///                  outlives the observer (not checked)
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
    explicit Progress(int interval = 10, std::ostream& os = std::cout) noexcept
        : interval_{interval}, os_{&os}
    {
    }

    /// Prints a header line with the interval. The batch entry points of the analyses call it
    /// once before the first step.
    void on_start([[maybe_unused]] const ModelType& model) override
    {
        std::println(*os_, "  ── Observer: ConsoleProgress (every {} steps) ──", interval_);
    }

    /// Prints the progress line when the step number is a multiple of interval. The analyses
    /// call it after every converged step, once the model holds the converged state.
    ///
    /// \param ev     step number and time of the step
    /// \param model  the model at the converged state, read only
    void on_step(const solve::StepEvent& ev, const ModelType& model) override
    {
        if (ev.step % interval_ != 0)
            return;

        const double max_ux = max_component(model, 0);
        const double max_uz = max_component(model, 2);

        std::println(*os_,
                     "  [step {:4d}]  t = {:8.4f} s   max|ux| = {:10.4e} m   max|uz| = {:10.4e} m",
                     static_cast<int>(ev.step), ev.time, max_ux, max_uz);
    }

    /// Prints a closing line. The batch entry points of the analyses call it once when the run
    /// ends.
    void on_end([[maybe_unused]] const ModelType& model) override
    {
        std::println(*os_, "  ── ConsoleProgress: analysis finished ──");
    }
};

} // namespace fall_n::io
