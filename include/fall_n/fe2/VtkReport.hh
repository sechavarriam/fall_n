// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::fe2::VtkReport, the value that the write_output member of every FE² local model returns
/// (ContinuumLocal, XfemPatch, XfemLocal and LocalVariant): whether one VTK snapshot of the local
/// model was written, the paths of its files and the crack counts at that snapshot. It lives in
/// its own header so that every local model can name it without including the others.

#include <cstddef>
#include <string>

namespace fall_n::fe2 {

/// Result of one VTK snapshot of a local model: the files written and the crack counts.
///
/// A path is empty when the file was not written for this snapshot, because the output level,
/// the crack filter or the placement excludes it, or because the local model does not produce
/// that file (ContinuumLocal writes no rebar files). The paths are those handed to the writer,
/// so they are relative to the working directory unless the output root was absolute. When
/// written is false only status is meaningful.
struct VtkReport {
    /// True when the snapshot files were written.
    bool written{false};
    /// Volume mesh of the local model with the displacement and the cell fields (.vtu).
    std::string mesh_path{};
    /// Integration-point cloud with the material fields (.vtu); empty at the minimal output level.
    std::string gauss_path{};
    /// Volume mesh at the current coordinates (.vtu); written only by an XFEM local model when
    /// the placement asks for both configurations.
    std::string current_mesh_path{};
    /// Integration-point cloud at the current coordinates (.vtu); written only by an XFEM local
    /// model when the placement asks for both configurations, except at the minimal output
    /// level.
    std::string current_gauss_path{};
    /// Every crack record of the local model, drawn as small oriented quadrilaterals (.vtu).
    std::string cracks_path{};
    /// The crack records whose opening exceeds the visibility threshold of the snapshot (.vtu).
    std::string cracks_visible_path{};
    /// Reinforcing bars as line cells at the reference coordinates (.vtu).
    std::string rebar_path{};
    /// Reinforcing bars as line cells at the current coordinates (.vtu); written only when the
    /// placement asks for both configurations.
    std::string current_rebar_path{};
    /// Reinforcing bars as tube surfaces at the reference coordinates (.vtu).
    std::string rebar_tubes_path{};
    /// Reinforcing bars as tube surfaces at the current coordinates (.vtu); written only when the
    /// placement asks for both configurations.
    std::string current_tubes_path{};
    /// Number of crack records of the local model at the snapshot, one per cracked point [-].
    std::size_t num_cracks{0};
    /// Number of crack records with a crack whose opening exceeds the visibility threshold of
    /// the snapshot [-]; an XFEM local model sets it, a continuum local model leaves 0.
    std::size_t num_visible{0};
    /// Number of active crack planes of an XFEM local model [-]; 0 for a continuum local model.
    std::size_t num_planes{0};
    /// Identifier of the active crack plane with the highest activation sequence of an XFEM local
    /// model; 0 when no plane is active or for a continuum local model.
    int last_plane_id{0};
    /// Free-text outcome: "written" on success, otherwise the reason why nothing was written
    /// (output not configured, model not initialized, or the message of an exception).
    std::string status{"not_written"};
};

} // namespace fall_n::fe2
