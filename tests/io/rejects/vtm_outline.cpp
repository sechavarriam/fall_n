// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The beam profile of io::vtk::FrameExporter must model io::vtk::Outline; a profile without
// point(i) is rejected.

#include <cstddef>

#include <fall_n/elem/Beam.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/mat/spaces.hh>

namespace {

struct BeamModel {
    using element_type = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>;
};

struct CountOnly {
    static constexpr std::size_t local_dim = 2;
    [[nodiscard]] std::size_t num_points() const { return 4; }
};

} // namespace

static_assert(sizeof(fall_n::io::vtk::FrameExporter<BeamModel, CountOnly>) > 0);
