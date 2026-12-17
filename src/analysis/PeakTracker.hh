#pragma once

/// \file
/// io::PeakTracker, an observer that keeps the envelope of the response.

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
//  6. MaxResponseTracker
// ═════════════════════════════════════════════════════════════════════════════
//
//  Tracks envelope (peak) response quantities across the analysis.
//  Useful for checking drift ratios, peak accelerations, etc.

template <typename ModelT>
class PeakTracker : public solve::Observer<ModelT> {
public:
    struct Peaks {
        double norm{0.0};
        double ux{0.0};
        double uy{0.0};
        double uz{0.0};
        double time_of_max_ux{0.0};
        double time_of_max_uz{0.0};
    };

private:
    Peaks peak_;
    int interval_;

public:
    explicit PeakTracker(int interval = 1) noexcept
        : interval_{interval} {}

    void on_step(const solve::StepEvent& ev,
                 const ModelT& model) override
    {
        if (ev.step % interval_ != 0) return;

        const double u_norm = max_translation(model);
        const double ux = max_component(model, 0);
        const double uy = max_component(model, 1);
        const double uz = max_component(model, 2);

        if (u_norm > peak_.norm)
            peak_.norm = u_norm;

        if (ux > peak_.ux) {
            peak_.ux = ux;
            peak_.time_of_max_ux = ev.time;
        }

        if (uy > peak_.uy)
            peak_.uy = uy;

        if (uz > peak_.uz) {
            peak_.uz = uz;
            peak_.time_of_max_uz = ev.time;
        }
    }

    void on_end([[maybe_unused]] const ModelT& model) override {
        std::println("  ── MaxResponseTracker ──");
        std::println("    Peak |u|  = {:.6e} m", peak_.norm);
        std::println("    Peak |ux| = {:.6e} m  (at t = {:.4f} s)",
                     peak_.ux, peak_.time_of_max_ux);
        std::println("    Peak |uz| = {:.6e} m  (at t = {:.4f} s)",
                     peak_.uz, peak_.time_of_max_uz);
    }

    [[nodiscard]] const Peaks& peaks() const noexcept { return peak_; }
};

}  // namespace fall_n::io
