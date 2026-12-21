// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::VtkOptions, the VTK output settings that the local models share: how often
/// fe2::ContinuumLocal writes, which files and arrays a snapshot holds, where its geometry is
/// placed and how the continuum block is oriented.

#include <array>
#include <string>

#include <fall_n/io/vtk/output_options.hh>

namespace fall_n::fe2 {

/// VTK output of a local model (ContinuumLocal, XfemPatch, XfemLocal).
///
/// The fields follow the order of use of a snapshot: whether one is written at the end of a
/// step, which files it holds, which crack and quadrature-point arrays, in which configuration
/// and with which axes. directory, interval and axes are read by ContinuumLocal only; the XFEM
/// patch writes on demand (write_output) and places its output through PatchSpec.
struct VtkOptions {
    /// Directory of the VTK files of ContinuumLocal; ".", the working directory, by default.
    /// Changing it through set_output starts new collections there.
    std::string directory{"."};
    /// ContinuumLocal::finish_step writes a snapshot when its call count is a multiple of
    /// interval [-]; a value ≤ 0 writes none, while write_output still writes on demand. 1 by
    /// default.
    int interval{1};
    /// Files and arrays of a snapshot; io::vtk::OutputLevel::full by default.
    io::vtk::OutputLevel level{io::vtk::OutputLevel::full};
    /// Crack-plane files of a snapshot; io::vtk::CrackFilter::both by default.
    io::vtk::CrackFilter crack_filter{io::vtk::CrackFilter::both};
    /// Quadrature-point arrays of a snapshot; io::vtk::FieldSet::full by default.
    io::vtk::FieldSet point_fields{io::vtk::FieldSet::full};
    /// Configuration of the written geometry; io::vtk::Placement::reference by default.
    io::vtk::Placement placement{io::vtk::Placement::reference};
    /// Writes the continuum and quadrature-point fields; false keeps only the geometry, the
    /// crack planes and the bars. True by default.
    bool volume_fields{true};
    /// Beam local axes e_x, e_y, e_z of the continuum block in global components [-], one row
    /// each, written with the mesh of ContinuumLocal; the identity by default. The solve does
    /// not read them.
    std::array<std::array<double, 3>, 3> axes{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};

    /// Memberwise equality.
    [[nodiscard]] constexpr bool operator==(const VtkOptions&) const = default;
};

} // namespace fall_n::fe2
