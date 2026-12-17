#pragma once

/// \file
/// io::vtk::Recorder, an observer that writes a VTK snapshot every few steps and a PVD
/// time series, and io::make_vtk_observer, its factory.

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

// ═════════════════════════════════════════════════════════════════════════════
//  2. VTKSnapshotObserver
// ═════════════════════════════════════════════════════════════════════════════
//
//  Writes StructuralVTMExporter snapshots + a PVD time-series file.
//  Template parameters carry the exporter configuration to avoid type erasure.

namespace fall_n::io::vtk {

template <typename ModelT, typename ExporterFactory>
class Recorder : public solve::Observer<ModelT> {
    std::string output_dir_;
    std::string base_name_;
    int         interval_;
    PvdWriter   pvd_;
    ExporterFactory factory_;

public:
    /// @param output_dir   Directory for VTM files (created on start).
    /// @param base_name    Base name for snapshot files and PVD collection.
    /// @param interval     Write every N steps.
    /// @param factory      Callable: factory(model) → exporter with write(filename).
    Recorder(std::string output_dir,
                        std::string base_name,
                        int interval,
                        ExporterFactory factory)
        : output_dir_(std::move(output_dir))
        , base_name_(std::move(base_name))
        , interval_{interval}
        , pvd_(output_dir_ + "/" + base_name_)
        , factory_(std::move(factory))
    {}

    void on_start([[maybe_unused]] const ModelT& model) override {
        std::filesystem::create_directories(output_dir_);
        std::println("  ── Observer: VTKSnapshot → {} (every {} steps) ──",
                     output_dir_, interval_);
    }

    void on_step(const solve::StepEvent& ev,
                 const ModelT& model) override
    {
        if (ev.step % interval_ != 0) return;

        auto filename = std::format("{}/{}_{:06d}.vtm",
                                    output_dir_, base_name_,
                                    static_cast<int>(ev.step));

        auto exporter = factory_(model);
        exporter.write(filename);
        pvd_.add(ev.time, filename);
    }

    void on_end(const ModelT& model) override {
        // Write final snapshot + PVD
        auto filename = std::format("{}/{}_final.vtm",
                                    output_dir_, base_name_);
        auto exporter = factory_(model);
        exporter.write(filename);

        pvd_.write();
        std::println("  ── VTKSnapshot: {} snapshots written, PVD at {}/{}.pvd ──",
                     pvd_.num_steps(), output_dir_, base_name_);
    }

    [[nodiscard]] const PvdWriter& pvd() const noexcept { return pvd_; }
};


}  // namespace fall_n::io::vtk

namespace fall_n::io {

/// Convenience factory for creating VTKSnapshotObserver.
///
/// The ExporterFactory callable must satisfy:   factory(const ModelT&) → exporter
/// where exporter has a void write(const std::string&) method.
///
/// Example (with StructuralVTMExporter — include the VTK header in your TU):
///   auto vtk_obs = fall_n::make_vtk_observer<MyModel>(
///       output_dir, "building", 100,
///       [bp, tp](const auto& model) {
///           return fall_n::vtk::StructuralVTMExporter(model, bp, tp);
///       });
template <typename ModelT, typename ExporterFactory>
auto make_vtk_observer(std::string output_dir,
                       std::string base_name,
                       int interval,
                       ExporterFactory factory) {
    return vtk::Recorder<ModelT, ExporterFactory>(
        std::move(output_dir),
        std::move(base_name),
        interval,
        std::move(factory));
}

}  // namespace fall_n::io
