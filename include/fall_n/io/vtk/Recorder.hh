#pragma once

/// \file
/// io::vtk::Recorder, an observer that writes a VTK snapshot of the model every few steps and
/// at the end of the run, and a PVD collection that lists the snapshots by time; and
/// io::make_vtk_observer, its factory. An exporter such as io::vtk::FrameExporter, chosen by a
/// template argument, writes each snapshot.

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

namespace fall_n::io::vtk {

/// Observer that writes a VTK multiblock snapshot of the model every interval steps and a PVD
/// collection that lists the snapshots by time.
///
/// Each snapshot is written by an exporter that the factory builds from the model at that
/// step; the exporter type is a template argument, so the call involves no type erasure. The
/// files are `<output_dir>/<base_name>_<step>.vtm`, with the step number zero-padded to six
/// digits, `<output_dir>/<base_name>_final.vtm` at the end of the run, and the collection
/// `<output_dir>/<base_name>.pvd`. Known limitation: the final snapshot is not listed in the
/// collection.
///
/// \tparam ModelType           model type of the analysis
/// \tparam ExporterFactory  callable with factory(const ModelType&) returning an exporter that has
///                          write(const std::string&), such as a lambda that returns an
///                          io::vtk::FrameExporter
template <typename ModelType, typename ExporterFactory>
class Recorder : public solve::Observer<ModelType> {
    std::string output_dir_;     ///< directory of the snapshots and of the collection
    std::string base_name_;      ///< prefix of the snapshot files and name of the collection
    int         interval_;       ///< writing period in steps [-]
    PvdWriter   pvd_;            ///< collection of the written snapshots
    ExporterFactory factory_;    ///< builds the exporter of each snapshot

public:
    /// Recorder that writes into output_dir every interval steps.
    ///
    /// \param output_dir  directory of the snapshots and of the collection; on_start creates it
    /// \param base_name   prefix of the snapshot files and name of the collection
    /// \param interval    writing period in steps [-]
    /// \param factory     callable factory(model) returning an exporter with write(filename)
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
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

    /// Creates the output directory and logs a header line at util::Level::info. The batch
    /// entry points of the analyses call it once before the first step.
    ///
    /// \throws std::filesystem::filesystem_error when the directory cannot be created
    void on_start([[maybe_unused]] const ModelType& model) override {
        std::filesystem::create_directories(output_dir_);
        util::info("io::vtk::Recorder", "Observer: VTKSnapshot → {} (every {} steps)",
                   output_dir_, interval_);
    }

    /// When the step number is a multiple of interval, writes the snapshot
    /// `<base_name>_<step>.vtm` and lists it in the collection at the time of the step. The
    /// analyses call it after every converged step, once the model holds the converged state.
    ///
    /// \param ev     step number and time of the step; the time is the physical time [T] under
    ///               DynamicAnalysis and the load parameter [-] under NonlinearAnalysis
    /// \param model  the model at the converged state, read only
    void on_step(const solve::StepEvent& ev,
                 const ModelType& model) override
    {
        if (ev.step % interval_ != 0) return;

        auto filename = std::format("{}/{}_{:06d}.vtm",
                                    output_dir_, base_name_,
                                    static_cast<int>(ev.step));

        auto exporter = factory_(model);
        exporter.write(filename);
        pvd_.add(ev.time, filename);
    }

    /// Writes the final snapshot `<base_name>_final.vtm`, which the collection does not list,
    /// then writes the collection. The batch entry points of the analyses call it once when the
    /// run ends.
    ///
    /// \param model  the model at the final state, read only
    void on_end(const ModelType& model) override {
        // Final snapshot, then the collection of the step snapshots
        auto filename = std::format("{}/{}_final.vtm",
                                    output_dir_, base_name_);
        auto exporter = factory_(model);
        exporter.write(filename);

        pvd_.write();
        util::info("io::vtk::Recorder",
                   "VTKSnapshot: {} snapshots written, PVD at {}/{}.pvd",
                   pvd_.num_steps(), output_dir_, base_name_);
    }

    /// The collection of the snapshots written so far.
    [[nodiscard]] const PvdWriter& pvd() const noexcept { return pvd_; }
};


}  // namespace fall_n::io::vtk

namespace fall_n::io {

/// Builds an io::vtk::Recorder, deducing the type of the factory.
///
/// A factory that returns an io::vtk::FrameExporter, whose header the caller includes, is
/// `[](const Model& m) { return fall_n::io::vtk::FrameExporter(m); }`; it may also pass the
/// beam outline and the shell thickness samples to the exporter.
///
/// \tparam ModelType           model type of the analysis, given explicitly
/// \tparam ExporterFactory  deduced; see io::vtk::Recorder
/// \param output_dir        directory of the snapshots and of the collection
/// \param base_name         prefix of the snapshot files and name of the collection
/// \param interval          writing period in steps [-]
/// \param factory           callable factory(model) returning an exporter with write(filename)
/// \return the recorder, by value
template <typename ModelType, typename ExporterFactory>
auto make_vtk_observer(std::string output_dir,
                       std::string base_name,
                       int interval,
                       ExporterFactory factory) {
    return vtk::Recorder<ModelType, ExporterFactory>(
        std::move(output_dir),
        std::move(base_name),
        interval,
        std::move(factory));
}

}  // namespace fall_n::io
