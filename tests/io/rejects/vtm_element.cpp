// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// io::vtk::FrameExporter draws 3D beams and shells; a model of continuum elements is rejected.
// The exporter reads only element_type from the model at class scope.

#include <fall_n/elem/Continuum.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/mat/spaces.hh>

namespace {

struct SolidModel {
    using element_type = fall_n::elem::Continuum<fall_n::mat::Solid3D>;
};

} // namespace

static_assert(sizeof(fall_n::io::vtk::FrameExporter<SolidModel>) > 0);
