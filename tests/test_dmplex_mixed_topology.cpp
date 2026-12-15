// Tests that a DMPlex built from a mixed beam and shell domain labels its points and lays out DOFs on vertices.

#include <petsc.h>

#include "doctest.h"

#include "header_files.hh"

namespace {

using BeamElem = BeamElement<fall_n::mat::TimoshenkoBeam3D, 3>;
using ShellElem = ShellElement<fall_n::mat::MindlinReissnerShell3D>;
using StructuralPolicy = SingleElementPolicy<StructuralElement>;
using StructuralModel =
    Model<fall_n::mat::TimoshenkoBeam3D, fall_n::kin::SmallStrain, 6, StructuralPolicy>;

// One two-node beam and one four-node shell sharing an edge.
fall_n::Domain<3> make_mixed_domain() {
    fall_n::Domain<3> domain;
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 5.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 5.0, 0.0);
    domain.add_node(3, 5.0, 5.0, 0.0);

    {
        PetscInt conn[2] = {0, 1};
        auto& beam = domain.make_element<fall_n::mesh::Lagrange<3, 2>>(
            fall_n::gauss::Legendre<2>{}, 0, conn);
        beam.set_group("beam");
    }

    {
        PetscInt conn[4] = {0, 1, 2, 3};
        auto& shell = domain.make_element<fall_n::mesh::Lagrange<3, 2, 2>>(
            fall_n::gauss::Legendre<2, 2>{}, 1, conn);
        shell.set_group("shell");
    }

    domain.build();
    return domain;
}

} // namespace

TEST_CASE("DMPlex labels capture the mixed topology") {
    auto domain = make_mixed_domain();

    PetscInt plex_dim = -1;
    DMGetDimension(domain.mesh.dm, &plex_dim);
    CHECK(plex_dim == 2);
    CHECK(domain.plex_dim() == 2);

    PetscInt cStart = -1, cEnd = -1;
    PetscInt vStart = -1, vEnd = -1;
    DMPlexGetHeightStratum(domain.mesh.dm, 0, &cStart, &cEnd);
    DMPlexGetDepthStratum(domain.mesh.dm, 0, &vStart, &vEnd);

    CHECK((cEnd - cStart) == 2);
    CHECK((vEnd - vStart) == 4);

    DMLabel point_role{nullptr};
    DMLabel topo_dim{nullptr};
    DMLabel phys_group{nullptr};

    DMGetLabel(domain.mesh.dm, fall_n::Domain<3>::stratum_label.data(), &point_role);
    DMGetLabel(domain.mesh.dm, fall_n::Domain<3>::dim_label.data(), &topo_dim);
    DMGetLabel(domain.mesh.dm, fall_n::Domain<3>::group_label.data(), &phys_group);

    REQUIRE(point_role != nullptr);
    REQUIRE(topo_dim != nullptr);
    REQUIRE(phys_group != nullptr);

    // Point role: 1 for cells, 0 for vertices
    PetscInt value = -1;
    DMLabelGetValue(point_role, domain.cell(0).plex_id(), &value);
    CHECK(value == 1);
    DMLabelGetValue(point_role, domain.node(0).sieve_id.value(), &value);
    CHECK(value == 0);

    // Topological dimension of each point
    DMLabelGetValue(topo_dim, domain.cell(0).plex_id(), &value);
    CHECK(value == 1);
    DMLabelGetValue(topo_dim, domain.cell(1).plex_id(), &value);
    CHECK(value == 2);
    DMLabelGetValue(topo_dim, domain.node(0).sieve_id.value(), &value);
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

TEST_CASE("structural model layout puts the DOFs on depth-zero vertices") {
    auto domain = make_mixed_domain();

    fall_n::mat::TimoshenkoBeamMaterial3D beam_relation{
        21000.0, 8000.0, 0.40 * 0.40,
        0.40 * 0.40 * 0.40 * 0.40 / 12.0,
        0.40 * 0.40 * 0.40 * 0.40 / 12.0,
        0.02, 5.0 / 6.0, 5.0 / 6.0
    };
    fall_n::Material<fall_n::mat::TimoshenkoBeam3D> beam_material{beam_relation, fall_n::mat::ElasticUpdate{}};

    fall_n::mat::MindlinShellMaterial shell_relation{26000.0, 0.20, 0.18};
    fall_n::Material<fall_n::mat::MindlinReissnerShell3D> shell_material{shell_relation, fall_n::mat::ElasticUpdate{}};

    StructuralPolicy::container_type elements;
    elements.emplace_back(BeamElem{std::addressof(domain.cell(0)), beam_material});
    elements.emplace_back(ShellElem{std::addressof(domain.cell(1)), shell_material});

    StructuralModel model(domain, std::move(elements));
    model.setup();

    PetscSection local_section{nullptr};
    DMGetLocalSection(domain.mesh.dm, &local_section);
    REQUIRE(local_section != nullptr);

    PetscInt cStart = -1, cEnd = -1;
    PetscInt vStart = -1, vEnd = -1;
    DMPlexGetHeightStratum(domain.mesh.dm, 0, &cStart, &cEnd);
    DMPlexGetDepthStratum(domain.mesh.dm, 0, &vStart, &vEnd);
    CHECK((cEnd - cStart) == 2);
    CHECK((vEnd - vStart) == 4);

    // Six DOFs on every vertex, none on the cells
    for (const auto& node : domain.nodes()) {
        PetscInt ndof = -1;
        PetscSectionGetDof(local_section, node.sieve_id.value(), &ndof);
        CHECK(ndof == 6);
    }

    for (std::size_t e = 0; e < domain.num_cells(); ++e) {
        PetscInt ndof = -1;
        PetscSectionGetDof(local_section, domain.cell(e).plex_id(), &ndof);
        CHECK(ndof == 0);
    }
}
