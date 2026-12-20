// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::EnergyRecorder, an observer that records the kinetic energy ½ u̇ᵀ M u̇ of a dynamic
/// analysis every few steps and writes it as CSV. Known limitation: the external work it
/// writes is always zero, and it records no strain energy.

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

#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>
#include <fall_n/util/log.hh>

namespace fall_n::io {

/// Observer that records the kinetic energy of a dynamic analysis every interval steps.
///
/// At each recorded step, when a mass matrix has been set and the event carries a velocity,
/// it computes
///
///     T = ½ u̇ᵀ M u̇
///
/// with u̇ the global velocity StepEvent::velocity of DynamicAnalysis and M the matrix given to
/// set_mass_matrix; otherwise the kinetic energy of the sample is 0, as under a static
/// analysis, whose events carry no velocity.
///
/// Known limitation: external_work is always 0, because nothing adds to the accumulated work
/// f_extᵀ Δu that it is meant to hold, and no strain energy is recorded.
///
/// \tparam ModelType  model type of the analysis; the recorder does not read the model
template <typename ModelType>
class EnergyRecorder : public solve::Observer<ModelType> {
public:
    /// Energies of one recorded step.
    struct EnergySample {
        double time;          ///< time of the step [T]; the load parameter [-] when static
        double kinetic;       ///< kinetic energy ½ u̇ᵀ M u̇ [F·L]; 0 without mass matrix or velocity
        double external_work; ///< always 0 (known limitation), meant as Σ f_extᵀ Δu [F·L]
    };

private:
    std::vector<EnergySample> samples_; ///< the samples, in step order
    int interval_;                      ///< recording period in steps [-]
    Mat M_{nullptr};                    ///< mass matrix M, borrowed; null until set_mass_matrix
    double cumulative_work_{0.0};       ///< accumulated external work [F·L]; nothing adds to it
    petsc::OwnedVec u_prev_{}; ///< displacement of the previous sample, meant for Δu; never filled

public:
    /// Recorder sampled every interval steps.
    ///
    /// \param interval  recording period in steps [-]
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
    explicit EnergyRecorder(int interval = 1) noexcept : interval_{interval} {}

    /// Logs a header line with the interval at util::Level::info. The batch entry points of
    /// the analyses call it once before the first step.
    void on_start([[maybe_unused]] const ModelType& model) override
    {
        util::info("io::EnergyRecorder", "Observer: EnergyRecorder (every {} steps)", interval_);
    }

    /// Sets the mass matrix of the kinetic energy.
    ///
    /// \param M  mass matrix M of the analysis, such as DynamicAnalysis::mass_matrix() after
    ///           setup(); borrowed, not owned
    /// \pre M has the layout of StepEvent::velocity and outlives the run (not checked)
    void set_mass_matrix(Mat M) noexcept { M_ = M; }

    /// Records the time and the kinetic energy when the step number is a multiple of interval.
    /// The analyses call it after every converged step.
    ///
    /// \param ev     step number, time and borrowed velocity of the step
    /// \param model  the model at the converged state; not read
    void on_step(const solve::StepEvent& ev, [[maybe_unused]] const ModelType& model) override
    {
        if (ev.step % interval_ != 0)
            return;

        EnergySample sample{};
        sample.time = ev.time;

        // Kinetic energy T = ½ u̇ᵀ M u̇, with a work vector M u̇ freed at the end of the block.
        if (M_ && ev.velocity) {
            petsc::OwnedVec Mv;
            VecDuplicate(ev.velocity, Mv.ptr());
            MatMult(M_, ev.velocity, Mv);

            PetscScalar dot;
            VecDot(ev.velocity, Mv, &dot);
            sample.kinetic = 0.5 * static_cast<double>(dot);
        }

        sample.external_work = cumulative_work_; // always 0, see the class comment
        samples_.push_back(sample);
    }

    /// Logs the number of samples and the kinetic energy of the last one at util::Level::info.
    /// The batch entry points of the analyses call it once when the run ends.
    void on_end([[maybe_unused]] const ModelType& model) override
    {
        util::info("io::EnergyRecorder", "EnergyRecorder: {} samples", samples_.size());
        if (!samples_.empty()) {
            util::info("io::EnergyRecorder", "Final Ek = {:.6e}", samples_.back().kinetic);
        }
    }

    /// The recorded samples, in step order.
    [[nodiscard]] std::span<const EnergySample> samples() const noexcept { return samples_; }

    /// Writes the samples as CSV with the header `time,kinetic_energy,external_work` and one
    /// row per sample in the format {:.8e}. Known limitation: when the file cannot be opened
    /// the function returns without writing and without an error.
    ///
    /// \param filename  path of the file; its directory must exist
    void write_csv(const std::string& filename) const
    {
        std::ofstream ofs(filename);
        if (!ofs)
            return;

        ofs << "time,kinetic_energy,external_work\n";
        for (const auto& s : samples_)
            ofs << std::format("{:.8e},{:.8e},{:.8e}\n", s.time, s.kinetic, s.external_work);
    }
};

} // namespace fall_n::io
