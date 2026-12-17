#pragma once

/// \file
/// io::EnergyRecorder, an observer that records the kinetic energy and the external work.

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

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/solve/Observer.hh>
#include "../post-processing/StateQuery.hh"
#include "../post-processing/VTK/PVDWriter.hh"
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::io {

// ═════════════════════════════════════════════════════════════════════════════
//  5. EnergyRecorder
// ═════════════════════════════════════════════════════════════════════════════
//
//  Records kinetic energy  Ek = ½ v^T M v
//  and external work increment at each step.
//  Strain energy requires element-level integration (future extension).

template <typename ModelT>
class EnergyRecorder : public solve::Observer<ModelT> {
public:
    struct EnergySample {
        double time;
        double kinetic;          // ½ v^T M v
        double external_work;    // cumulative: Σ f_ext^T Δu
    };

private:
    std::vector<EnergySample> samples_;
    int    interval_;
    Mat    M_{nullptr};         // cached mass matrix (set on start)
    double cumulative_work_{0.0};
    petsc::OwnedVec u_prev_{};  // previous displacement for ΔW = f^T Δu

public:
    explicit EnergyRecorder(int interval = 1) noexcept
        : interval_{interval} {}

    void on_start([[maybe_unused]] const ModelT& model) override {
        std::println("  ── Observer: EnergyRecorder (every {} steps) ──",
                     interval_);
    }

    /// Must be called after solver.setup() to cache mass matrix.
    void set_mass_matrix(Mat M) noexcept { M_ = M; }

    void on_step(const solve::StepEvent& ev,
                 [[maybe_unused]] const ModelT& model) override
    {
        if (ev.step % interval_ != 0) return;

        EnergySample sample{};
        sample.time = ev.time;

        // Kinetic energy: ½ v^T M v
        if (M_ && ev.velocity) {
            petsc::OwnedVec Mv;
            VecDuplicate(ev.velocity, Mv.ptr());
            MatMult(M_, ev.velocity, Mv);

            PetscScalar dot;
            VecDot(ev.velocity, Mv, &dot);
            sample.kinetic = 0.5 * static_cast<double>(dot);
        }

        sample.external_work = cumulative_work_;  // placeholder
        samples_.push_back(sample);
    }

    void on_end([[maybe_unused]] const ModelT& model) override {
        std::println("  ── EnergyRecorder: {} samples ──", samples_.size());
        if (!samples_.empty()) {
            std::println("    Final Ek = {:.6e}", samples_.back().kinetic);
        }
    }

    [[nodiscard]] std::span<const EnergySample> samples() const noexcept { return samples_; }

    void write_csv(const std::string& filename) const {
        std::ofstream ofs(filename);
        if (!ofs) return;

        ofs << "time,kinetic_energy,external_work\n";
        for (const auto& s : samples_)
            ofs << std::format("{:.8e},{:.8e},{:.8e}\n",
                               s.time, s.kinetic, s.external_work);
    }
};

}  // namespace fall_n::io
