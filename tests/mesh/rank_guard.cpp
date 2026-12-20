// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Domain::build on one rank builds the plex; on more ranks it refuses with the single-rank
// message, because fall_n never distributes the mesh. CTest runs this program on one rank
// (rank_guard_serial) and, when mpiexec is available, on two (rank_guard_two_ranks).

#include <fall_n/Domain.hh>
#include <fall_n/gauss/Legendre.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/petsc/Session.hh>

#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

// One Hex8 cell on the unit cube.
void build_unit_cube(fall_n::Domain<3>& domain)
{
    domain.reserve_nodes(8);
    domain.add_node(0, 0.0, 0.0, 0.0);
    domain.add_node(1, 1.0, 0.0, 0.0);
    domain.add_node(2, 0.0, 1.0, 0.0);
    domain.add_node(3, 1.0, 1.0, 0.0);
    domain.add_node(4, 0.0, 0.0, 1.0);
    domain.add_node(5, 1.0, 0.0, 1.0);
    domain.add_node(6, 0.0, 1.0, 1.0);
    domain.add_node(7, 1.0, 1.0, 1.0);
    std::array<PetscInt, 8> nodes{0, 1, 2, 3, 4, 5, 6, 7};
    domain.add_cell<fall_n::mesh::Lagrange<3, 2, 2, 2>>(fall_n::gauss::Legendre<2, 2, 2>{}, 0,
                                                        nodes.data());
    domain.build();
}

} // namespace

int main(int argc, char** argv)
{
    const fall_n::petsc::Session session{argc, argv};
    int ranks = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &ranks);

    bool passed = false;
    {
        fall_n::Domain<3> domain;
        try {
            build_unit_cube(domain);
            passed = ranks == 1 && domain.num_cells() == 1;
        } catch (const fall_n::Error& error) {
            passed = ranks > 1 && error.kind() == fall_n::ErrorKind::unsupported &&
                     std::string{error.what()}.find("one rank") != std::string::npos;
        }
    }
    std::printf("Domain::build on %d rank(s): %s\n", ranks, passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}
