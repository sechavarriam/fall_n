// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The exporter of a mixed model of elem::StructuralElement checks its beam profile like the
// single-type exporter: a profile without point(i) is rejected.

#include <cstddef>

#include <fall_n/Element.hh>
#include <fall_n/io/vtk/FrameExporter.hh>

namespace {

struct MixedModel {
    using element_type = fall_n::elem::StructuralElement;
};

struct CountOnly {
    static constexpr std::size_t local_dim = 2;
    [[nodiscard]] std::size_t num_points() const { return 4; }
};

} // namespace

static_assert(sizeof(fall_n::io::vtk::FrameExporter<MixedModel, CountOnly>) > 0);
