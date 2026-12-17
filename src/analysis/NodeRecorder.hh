#pragma once

/// \file
/// io::NodeRecorder, an observer that records the time history of chosen nodal degrees
/// of freedom, with the NodalComponent labels and the schema id of its CSV.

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

// Schema id of the NodeRecorder CSV file.
inline constexpr std::string_view recorder_schema{"fall_n.csv.recorder/1"};

// Name of a nodal DOF in the NodeRecorder header: translations, then
// rotations, in the local DOF order of a node.
enum class NodalComponent : std::uint8_t { ux, uy, uz, rx, ry, rz };

[[nodiscard]] constexpr std::array<util::Label<NodalComponent>, 6> labels(NodalComponent) noexcept
{
    using enum NodalComponent;
    return {{{ux, "ux"},
             {uy, "uy"},
             {uz, "uz"},
             {rx, "rx"},
             {ry, "ry"},
             {rz, "rz"}}};
}
static_assert(util::is_complete(labels(NodalComponent{})));

// Column name of one NodeRecorder channel: node_<node>_<component>. A DOF
// past the six translations and rotations keeps its index: node_<node>_dof_<d>.
[[nodiscard]] inline std::string node_recorder_column(std::size_t node_id,
                                                      std::size_t dof)
{
    if (dof < util::label_count<NodalComponent>) {
        return std::format("node_{}_{}", node_id,
                           util::to_string(static_cast<NodalComponent>(dof)));
    }
    return std::format("node_{}_dof_{}", node_id, dof);
}

// ═════════════════════════════════════════════════════════════════════════════
//  3. NodeRecorder
// ═════════════════════════════════════════════════════════════════════════════
//
//  Records time-history of selected DOFs at specified nodes.
//  Data is stored in columnar layout for efficient post-processing.
//
//  Usage:
//    NodeRecorder<MyModel> rec({{42, 0}, {42, 2}, {99, 0}}, 1);
//    → records ux at node 42, uz at node 42, ux at node 99 every step.

template <typename ModelT>
class NodeRecorder : public solve::Observer<ModelT> {
public:
    struct Channel {
        std::size_t node;
        std::size_t dof;       // local DOF index (0=ux, 1=uy, 2=uz, 3=rx, …)
    };

private:
    std::vector<Channel>              channels_;
    std::vector<std::vector<double>>  data_;     // data_[channel_idx][sample]
    std::vector<double>               times_;
    int                               interval_;

public:
    /// Construct with a list of (node_id, dof) channels and recording interval.
    explicit NodeRecorder(std::vector<Channel> channels, int interval = 1)
        : channels_(std::move(channels))
        , data_(channels_.size())
        , interval_{interval}
    {}

    /// Add a recording channel after construction.
    void add(std::size_t node, std::size_t dof) {
        channels_.push_back({node, dof});
        data_.emplace_back();
    }

    void on_start([[maybe_unused]] const ModelT& model) override {
        std::println("  ── Observer: NodeRecorder ({} channels, every {} steps) ──",
                     channels_.size(), interval_);
    }

    void on_step(const solve::StepEvent& ev,
                 const ModelT& model) override
    {
        if (ev.step % interval_ != 0) return;

        times_.push_back(ev.time);

        // Read the model's localized state vector so node-local DOF indices
        // map to the correct entries regardless of PETSc global layout.
        const PetscScalar* u_arr = nullptr;
        VecGetArrayRead(model.displacement(), &u_arr);

        for (std::size_t i = 0; i < channels_.size(); ++i) {
            const auto& ch = channels_[i];
            const auto& node = model.domain().node(ch.node);
            const auto  dofs = node.dofs();

            double val = 0.0;
            if (ch.dof < dofs.size()) {
                PetscInt global_idx = dofs[ch.dof];
                val = static_cast<double>(u_arr[global_idx]);
            }
            data_[i].push_back(val);
        }

        VecRestoreArrayRead(model.displacement(), &u_arr);
    }

    void on_end([[maybe_unused]] const ModelT& model) override {
        std::println("  ── NodeRecorder: {} samples × {} channels ──",
                     times_.size(), channels_.size());
    }

    // ── Accessors ────────────────────────────────────────────────────

    [[nodiscard]] std::span<const double> times() const noexcept {
        return times_;
    }

    [[nodiscard]] std::span<const double> history(std::size_t channel) const {
        return data_.at(channel);
    }

    [[nodiscard]] const std::vector<Channel>& channels() const noexcept {
        return channels_;
    }

    [[nodiscard]] std::size_t num_samples() const noexcept {
        return times_.size();
    }

    // ── CSV export ───────────────────────────────────────────────────

    void write_csv(const std::string& filename) const {
        std::ofstream ofs(filename);
        if (!ofs) return;

        // Header
        ofs << "time";
        for (const auto& ch : channels_)
            ofs << ',' << node_recorder_column(ch.node, ch.dof);
        ofs << '\n';

        // Data rows
        for (std::size_t s = 0; s < times_.size(); ++s) {
            ofs << std::format("{:.8e}", times_[s]);
            for (std::size_t c = 0; c < channels_.size(); ++c)
                ofs << std::format(",{:.8e}", data_[c][s]);
            ofs << '\n';
        }
    }
};

}  // namespace fall_n::io
