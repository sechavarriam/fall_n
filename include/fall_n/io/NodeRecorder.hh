// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::NodeRecorder, an observer that records the history of chosen nodal degrees of freedom
/// and writes it as CSV; NodalComponent, the names of the six degrees of freedom of a node;
/// node_recorder_column, the CSV column name of a channel; and recorder_schema, the version id
/// of the CSV layout.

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

#include <fall_n/mesh/detail/node_ranks.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/solve/Observer.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/io/detail/output_file.hh>
#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/util/Label.hh>
#include <fall_n/util/log.hh>

namespace fall_n::io {

/// Version id of the layout of the CSV that NodeRecorder::write_csv writes: the column "time",
/// then one column per channel named by node_recorder_column. The number after the slash grows
/// when a column name or meaning changes. The CSV does not carry the id; tests/data/schema.txt
/// lists it with the columns.
inline constexpr std::string_view recorder_schema{"fall_n.csv.recorder/1"};

/// Name of a nodal degree of freedom, in the local order of the degrees of freedom of a node;
/// the underlying value is that local index. ux, uy and uz are the translations u_x, u_y, u_z
/// along the global axes [L]; rx, ry and rz are the rotations θ_x, θ_y, θ_z about them [rad].
enum class NodalComponent : std::uint8_t { ux, uy, uz, rx, ry, rz };

/// Label table of NodalComponent: "ux", "uy", "uz", "rx", "ry" and "rz", the suffixes of the
/// NodeRecorder columns. Found by argument-dependent lookup (util::Labelled).
[[nodiscard]] constexpr std::array<util::Label<NodalComponent>, 6> labels(NodalComponent) noexcept
{
    using enum NodalComponent;
    return {{{ux, "ux"}, {uy, "uy"}, {uz, "uz"}, {rx, "rx"}, {ry, "ry"}, {rz, "rz"}}};
}
static_assert(util::is_complete(labels(NodalComponent{})));

/// Column name of one NodeRecorder channel in the CSV.
///
/// \param node_id  user id of the node, the key of Domain::node(id)
/// \param dof      local index of the degree of freedom in the node
/// \return `node_<node_id>_<label>` with the label of NodalComponent when dof < 6, for example
///         `node_42_ux`; `node_<node_id>_dof_<dof>` for a higher index
[[nodiscard]] inline std::string node_recorder_column(std::size_t node_id, std::size_t dof)
{
    if (dof < util::label_count<NodalComponent>) {
        return std::format("node_{}_{}", node_id,
                           util::to_string(static_cast<NodalComponent>(dof)));
    }
    return std::format("node_{}_dof_{}", node_id, dof);
}

/// Observer that records the value of chosen nodal degrees of freedom every interval steps.
///
/// A channel names a node and one of its local degrees of freedom. At each recorded step the
/// recorder appends the time of the step and, for every channel, the entry of
/// Model::displacement() at that degree of freedom: a translation [L] or a rotation [rad], or
/// 0 when the node has no degree of freedom with that index. The samples stay in memory, one
/// vector per channel, until write_csv writes them. The time is the physical time [T] under
/// DynamicAnalysis and the load parameter [-] under NonlinearAnalysis. For example, the
/// channels `{{42, 0}, {42, 2}, {99, 0}}` with interval 1 record u_x and u_z of node 42 and
/// u_x of node 99 at every step.
///
/// On a model with several ranks every rank holds the samples of every channel and rank 0 writes
/// the file. With the scope petsc::Scope::this_rank each rank records the nodes that it has, and
/// writes the file that it is asked for.
///
/// \tparam ModelType  model type of the analysis with node(id) and displacement(), as
///                 fall_n::Model
template <typename ModelType>
class NodeRecorder : public solve::Observer<ModelType> {
public:
    /// One recorded quantity: a degree of freedom of a node.
    struct Channel {
        std::size_t node; ///< user id of the node, the key of Domain::node(id)
        std::size_t dof;  ///< local index of the degree of freedom, numbered as NodalComponent
    };

private:
    std::vector<Channel> channels_;         ///< the channels, in column order
    std::vector<std::vector<double>> data_; ///< data_[c][s], channel c at sample s, [L] or [rad]
    std::vector<double> times_;             ///< time of each sample, [T] or [-]
    int interval_;                          ///< recording period in steps [-]
    petsc::Scope scope_;                    ///< whose nodes the channels name
    bool is_writer_{true};                  ///< this rank writes the file

public:
    /// Recorder of the given channels, sampled every interval steps.
    ///
    /// \param channels  the channels, in column order
    /// \param interval  recording period in steps [-]
    /// \param scope     the nodes of every rank, or those of this rank
    /// \pre interval > 0 (not checked): on_step takes the step number modulo interval
    explicit NodeRecorder(std::vector<Channel> channels,
                          int interval = 1,
                          petsc::Scope scope = petsc::Scope::all_ranks)
        : channels_(std::move(channels)),
          data_(channels_.size()),
          interval_{interval},
          scope_{scope}
    {
    }

    /// Appends a channel after construction.
    ///
    /// \param node  user id of the node, the key of Domain::node(id)
    /// \param dof   local index of the degree of freedom in the node
    /// \pre no sample has been recorded yet (not checked): the history of the added channel
    ///      starts empty, so it would be shorter than times() and write_csv would read past its
    ///      end
    void add(std::size_t node, std::size_t dof)
    {
        channels_.push_back({node, dof});
        data_.emplace_back();
    }

    /// Logs a header line with the number of channels and the interval at util::Level::info;
    /// earlier samples are kept. The batch entry points of the analyses call it once before the
    /// first step.
    void on_start([[maybe_unused]] const ModelType& model) override
    {
        util::info("io::NodeRecorder", "Observer: NodeRecorder ({} channels, every {} steps)",
                   channels_.size(), interval_);
    }

    /// Records the time and the value of every channel when the step number is a multiple of
    /// interval. The analyses call it after every converged step, once the model holds the
    /// converged state.
    ///
    /// \param ev     step number and time of the step
    /// \param model  the model at the converged state, read only
    /// \throws fall_n::Error of kind usage when the mesh has no node of a channel, or the rank in
    ///         the scope this_rank
    void on_step(const solve::StepEvent& ev, const ModelType& model) override
    {
        if (ev.step % interval_ != 0)
            return;

        times_.push_back(ev.time);

        // The entries of the field of the model at the local indices of each node. One rank reads
        // each channel, and one sum tells the sample to all.
        const PetscScalar* u_arr = nullptr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(model.displacement(), &u_arr));

        const bool is_shared = scope_ == petsc::Scope::all_ranks;
        std::vector<double> sample(channels_.size(), 0.0);
        for (std::size_t i = 0; i < channels_.size(); ++i) {
            const auto& ch = channels_[i];
            if (is_shared && !mesh::detail::owns_node(model, ch.node)) {
                continue;
            }
            const auto node = model.node(ch.node);
            if (ch.dof < node.num_dofs()) {
                sample[i] = static_cast<double>(u_arr[node.dof(ch.dof)]);
            }
        }
        FALL_N_PETSC_CHECK(VecRestoreArrayRead(model.displacement(), &u_arr));

        if (is_shared) {
            const MPI_Comm comm = solve::detail::comm_of(model);
            petsc::detail::sum_ranks(comm, sample);
            is_writer_ = petsc::detail::is_first_rank(comm);
        }
        for (std::size_t i = 0; i < channels_.size(); ++i) {
            data_[i].push_back(sample[i]);
        }
    }

    /// Logs the number of samples and channels at util::Level::info. The batch entry points of
    /// the analyses call it once when the run ends.
    void on_end([[maybe_unused]] const ModelType& model) override
    {
        util::info("io::NodeRecorder", "NodeRecorder: {} samples × {} channels", times_.size(),
                   channels_.size());
    }

    // ── Accessors ────────────────────────────────────────────────────

    /// Time of each sample: physical time [T] under DynamicAnalysis, load parameter [-] under
    /// NonlinearAnalysis.
    [[nodiscard]] std::span<const double> times() const noexcept { return times_; }

    /// Samples of one channel, in the order of times(), [L] or [rad].
    ///
    /// \param channel  position of the channel in channels()
    /// \throws std::out_of_range when channel ≥ channels().size()
    [[nodiscard]] std::span<const double> history(std::size_t channel) const
    {
        return data_.at(channel);
    }

    /// The channels, in column order.
    [[nodiscard]] const std::vector<Channel>& channels() const noexcept { return channels_; }

    /// Number of recorded samples [-], the length of times().
    [[nodiscard]] std::size_t num_samples() const noexcept { return times_.size(); }

    // ── CSV export ───────────────────────────────────────────────────

    /// Writes the samples as CSV in the layout recorder_schema.
    ///
    /// The header is `time` followed by node_recorder_column of every channel; each row holds
    /// the time and the channel values of one sample, in the format {:.8e}. In the scope
    /// all_ranks only rank 0 of the model writes, and the call returns on the others without
    /// waiting for it.
    ///
    /// \param filename  path of the file; its directory is created when missing
    /// \throws fall_n::Error of kind io when the file cannot be written
    void write_csv(const std::string& filename) const
    {
        if (!is_writer_) {
            return;
        }
        constexpr std::string_view caller{"fall_n::io::NodeRecorder::write_csv"};
        std::ofstream ofs = detail::open_text(filename, caller);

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
        detail::close_text(ofs, filename, caller);
    }
};

} // namespace fall_n::io
