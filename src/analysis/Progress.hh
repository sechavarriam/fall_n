#pragma once

/// \file
/// io::Progress, an observer that prints a progress line every few steps.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include <fall_n/solve/Observer.hh>
#include "../post-processing/StateQuery.hh"
#include "../post-processing/VTK/PVDWriter.hh"
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::io {

// ═════════════════════════════════════════════════════════════════════════════
//  1. ConsoleProgressObserver
// ═════════════════════════════════════════════════════════════════════════════
//
//  Prints a concise progress line every `interval` steps:
//    [step  120]  t =   0.1200 s   max|ux| = 1.23e-04 m   max|uz| = 5.67e-05 m

template <typename ModelT>
class Progress : public solve::Observer<ModelT> {
    int interval_;

public:
    explicit Progress(int interval = 10) noexcept
        : interval_{interval} {}

    void on_start([[maybe_unused]] const ModelT& model) override {
        std::println("  ── Observer: ConsoleProgress (every {} steps) ──",
                     interval_);
    }

    void on_step(const solve::StepEvent& ev,
                 const ModelT& model) override
    {
        if (ev.step % interval_ != 0) return;

        const double max_ux = max_component(model, 0);
        const double max_uz = max_component(model, 2);

        std::println("  [step {:4d}]  t = {:8.4f} s   max|ux| = {:10.4e} m   max|uz| = {:10.4e} m",
                     static_cast<int>(ev.step), ev.time, max_ux, max_uz);
    }

    void on_end([[maybe_unused]] const ModelT& model) override {
        std::println("  ── ConsoleProgress: analysis finished ──");
    }
};

}  // namespace fall_n::io
