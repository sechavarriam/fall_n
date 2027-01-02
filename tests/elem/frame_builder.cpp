// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests elem::FrameBuilder on the domain of a one-story building: the chained setters register
// a material per physical group, build_elements makes a corotational beam on every column and
// beam cell and an MITC4 shell on the slab cell, and a FrameModel built from those elements
// solves a linear lateral load.

#include <cstddef>
#include <utility>
#include <vector>

#include "doctest.h"

#include <fall_n/Error.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/FrameBuilder.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/io/query.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/building.hh>

namespace {

using FrameBeam = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3, fall_n::kin::beam::Corotational>;
using Slab = fall_n::elem::MITC4<fall_n::mat::Shell3D>;

// Elastic rectangular section 0.3 m x 0.5 m [m, MPa].
fall_n::Material<fall_n::mat::Timoshenko3D> make_section(double E)
{
    const double b = 0.3, h = 0.5;
    return fall_n::Material{fall_n::mat::ElasticSection3D{{.E = E,
                                                           .G = E / 2.4,
                                                           .A = b * h,
                                                           .Iy = b * h * h * h / 12.0,
                                                           .Iz = h * b * b * b / 12.0,
                                                           .J = 0.003,
                                                           .ky = 5.0 / 6.0,
                                                           .kz = 5.0 / 6.0}}};
}

} // namespace

TEST_CASE("frame builder makes a beam per frame cell and a shell per slab cell")
{
    // One story on a 6 m x 5 m bay: 4 columns, 4 beams and 1 slab, in that cell order.
    auto [domain, grid] = fall_n::mesh::make_building(
        {.x_axes = {0.0, 6.0}, .y_axes = {0.0, 5.0}, .num_stories = 1, .story_height = 3.0});
    REQUIRE(domain.num_cells() == 9);

    const auto column_material = make_section(30000.0);
    const auto beam_material = make_section(25000.0);
    const fall_n::Material slab_material{
        fall_n::mat::ElasticShellSection{{.E = 25000.0, .nu = 0.2, .t = 0.15}}};

    auto elements = fall_n::elem::FrameBuilder<>{}
                        .set_frame_material("Columns", column_material)
                        .set_frame_material("Beams", beam_material)
                        .set_shell_material("Slabs", slab_material)
                        .build_elements(domain);

    REQUIRE(elements.size() == 9);
    for (std::size_t e = 0; e < 8; ++e) {
        CHECK(elements[e].as<FrameBeam>() != nullptr);
    }
    CHECK(elements[8].as<Slab>() != nullptr);

    // A FrameModel takes the elements through its constructor for pre-built elements.
    fall_n::FrameModel<3> model{domain, std::move(elements)};
    model.fix(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    model.setup();
    const auto roof = static_cast<std::size_t>(grid.node_id(1, 1, 1));
    model.add_load(roof, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0);

    fall_n::LinearAnalysis analysis{model};
    REQUIRE(analysis.solve());
    CHECK(fall_n::io::translation(model, roof)[0] > 0.0);
}

TEST_CASE("frame builder lists the shell cells and rejects a group without a material")
{
    auto [domain, grid] = fall_n::mesh::make_building(
        {.x_axes = {0.0, 6.0}, .y_axes = {0.0, 5.0}, .num_stories = 1, .story_height = 3.0});
    const fall_n::Material slab_material{
        fall_n::mat::ElasticShellSection{{.E = 25000.0, .nu = 0.2, .t = 0.15}}};

    fall_n::elem::FrameBuilder<> builder;
    builder.set_frame_material("Columns", make_section(30000.0))
        .set_shell_material("Slabs", slab_material);

    // The beam cells have no material yet.
    CHECK_THROWS_AS(builder.build_elements(domain), fall_n::Error);

    builder.set_frame_material("Beams", make_section(25000.0));
    std::vector<const fall_n::mesh::Cell<3>*> shells;
    const auto elements = builder.build_elements(domain, &shells);
    CHECK(elements.size() == 9);
    REQUIRE(shells.size() == 1);
    CHECK(shells.front()->group() == "Slabs");
}
