// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The shell thickness profile of io::vtk::FrameExporter must model io::vtk::Thickness; a
// profile without offset(i) is rejected.

#include <cstddef>

#include <fall_n/elem/Shell.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/Outline.hh>

namespace {

struct ShellModel {
    using element_type = fall_n::elem::MITC4<>;
};

struct CountOnly {
    static constexpr std::size_t local_dim = 1;
    [[nodiscard]] static constexpr std::size_t num_offsets() { return 3; }
};

} // namespace

static_assert(sizeof(fall_n::io::vtk::FrameExporter<ShellModel,
                                                    fall_n::io::vtk::RectangleOutline<1>,
                                                    CountOnly>) > 0);
