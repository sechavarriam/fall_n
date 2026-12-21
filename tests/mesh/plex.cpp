// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests that a DMPlex built from a mixed beam and shell domain labels its points and lays out DOFs on vertices.

#include <cstddef>
#include <memory>
#include <utility>

#include <petsc.h>

#include "doctest.h"

#include <fall_n/Domain.hh>
#include <fall_n/Material.hh>
#include <fall_n/Model.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mesh/Lagrange.hh>

namespace {

using BeamElement = fall_n::elem::Beam<fall_n::mat::Timoshenko3D, 3>;
using ShellElement = fall_n::elem::MITC4<>;
using StructuralModel = fall_n::FrameModel;

// One two-node beam and one four-node shell sharing an edge.
fall_n::Domain<3> make_mixed_domain()
{
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 5.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 5.0, 0.0);
    domain.add_node(3, 5.0, 5.0, 0.0);

    {
        PetscInt conn[2] = {0, 1};
        auto& beam =
            domain.add_cell<fall_n::mesh::Lagrange<3, 2>>(fall_n::gauss::Legendre<2>{}, 0, conn);
        beam.set_group("beam");
    }

    {
        PetscInt conn[4] = {0, 1, 2, 3};
        auto& shell = domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2>>(
            fall_n::gauss::Legendre<2, 2>{}, 1, conn);
        shell.set_group("shell");
    }

    domain.build();
    return domain;
}

} // namespace

TEST_CASE("DMPlex labels capture the mixed topology")
{
    auto domain = make_mixed_domain();

    PetscInt plex_dim = -1;
    DMGetDimension(domain.plex.dm, &plex_dim);
    CHECK(plex_dim == 2);
    CHECK(domain.plex_dim() == 2);

    PetscInt cell_start = -1, cell_end = -1;
    PetscInt vertex_start = -1, vertex_end = -1;
    DMPlexGetHeightStratum(domain.plex.dm, 0, &cell_start, &cell_end);
    DMPlexGetDepthStratum(domain.plex.dm, 0, &vertex_start, &vertex_end);

    CHECK((cell_end - cell_start) == 2);
    CHECK((vertex_end - vertex_start) == 4);

    DMLabel point_role{nullptr};
    DMLabel topo_dim{nullptr};
    DMLabel phys_group{nullptr};

    DMGetLabel(domain.plex.dm, fall_n::Domain<3>::stratum_label.data(), &point_role);
    DMGetLabel(domain.plex.dm, fall_n::Domain<3>::dim_label.data(), &topo_dim);
    DMGetLabel(domain.plex.dm, fall_n::Domain<3>::group_label.data(), &phys_group);

    REQUIRE(point_role != nullptr);
    REQUIRE(topo_dim != nullptr);
    REQUIRE(phys_group != nullptr);

    // Point role: 1 for cells, 0 for vertices
    PetscInt value = -1;
    DMLabelGetValue(point_role, domain.cell(0).plex_id(), &value);
    CHECK(value == 1);
    DMLabelGetValue(point_role, domain.node(0).plex_id.value(), &value);
    CHECK(value == 0);

    // Topological dimension of each point
    DMLabelGetValue(topo_dim, domain.cell(0).plex_id(), &value);
    CHECK(value == 1);
    DMLabelGetValue(topo_dim, domain.cell(1).plex_id(), &value);
    CHECK(value == 2);
    DMLabelGetValue(topo_dim, domain.node(0).plex_id.value(), &value);
    CHECK(value == 0);

    const auto beam_group = domain.group_id("beam");
    const auto shell_group = domain.group_id("shell");
    REQUIRE(beam_group.has_value());
    REQUIRE(shell_group.has_value());
    CHECK(beam_group != shell_group);

    DMLabelGetValue(phys_group, domain.cell(0).plex_id(), &value);
    CHECK(value == *beam_group);
    DMLabelGetValue(phys_group, domain.cell(1).plex_id(), &value);
    CHECK(value == *shell_group);
}

TEST_CASE("structural model layout puts the DOFs on depth-zero vertices")
{
    auto domain = make_mixed_domain();

    fall_n::mat::TimoshenkoMaterial3D beam_relation{{.E = 21000.0,
                                                     .G = 8000.0,
                                                     .A = 0.40 * 0.40,
                                                     .Iy = 0.40 * 0.40 * 0.40 * 0.40 / 12.0,
                                                     .Iz = 0.40 * 0.40 * 0.40 * 0.40 / 12.0,
                                                     .J = 0.02,
                                                     .ky = 5.0 / 6.0,
                                                     .kz = 5.0 / 6.0}};
    fall_n::Material<fall_n::mat::Timoshenko3D> beam_material{beam_relation,
                                                              fall_n::mat::ElasticUpdate{}};

    fall_n::mat::MindlinShellMaterial shell_relation{{.E = 26000.0, .nu = 0.20, .t = 0.18}};
    fall_n::Material<fall_n::mat::Shell3D> shell_material{shell_relation,
                                                          fall_n::mat::ElasticUpdate{}};

    StructuralModel::container_type elements;
    elements.emplace_back(BeamElement{std::addressof(domain.cell(0)), beam_material});
    elements.emplace_back(ShellElement{std::addressof(domain.cell(1)), shell_material});

    StructuralModel model(domain, std::move(elements));
    model.setup();

    PetscSection local_section{nullptr};
    DMGetLocalSection(domain.plex.dm, &local_section);
    REQUIRE(local_section != nullptr);

    PetscInt cell_start = -1, cell_end = -1;
    PetscInt vertex_start = -1, vertex_end = -1;
    DMPlexGetHeightStratum(domain.plex.dm, 0, &cell_start, &cell_end);
    DMPlexGetDepthStratum(domain.plex.dm, 0, &vertex_start, &vertex_end);
    CHECK((cell_end - cell_start) == 2);
    CHECK((vertex_end - vertex_start) == 4);

    // Six DOFs on every vertex, none on the cells
    for (const auto& node : domain.nodes()) {
        PetscInt ndof = -1;
        PetscSectionGetDof(local_section, node.plex_id.value(), &ndof);
        CHECK(ndof == 6);
    }

    for (std::size_t e = 0; e < domain.num_cells(); ++e) {
        PetscInt ndof = -1;
        PetscSectionGetDof(local_section, domain.cell(e).plex_id(), &ndof);
        CHECK(ndof == 0);
    }
}
