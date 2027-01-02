// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// The ranks of a test that runs with mpiexec, and the directory where they write together.
#pragma once

#include <filesystem>
#include <format>
#include <string>
#include <string_view>

#include <petscsys.h>

#include "paths.hh"

namespace fall_n::test {

/// Rank of the caller in PETSC_COMM_WORLD.
inline int world_rank()
{
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    return rank;
}

/// Number of ranks of PETSC_COMM_WORLD.
inline int world_size()
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return size;
}

/// Output directory that the ranks of a run share, test_output/<name>_np<ranks>/. Rank 0 empties it
/// at the first call of a process, and every rank of PETSC_COMM_WORLD makes the call.
/// \param name  the CTest name of the test on one rank, for example "io.ranks"
inline std::filesystem::path shared_dir(std::string_view name)
{
    const std::string whole = std::format("{}_np{}", name, world_size());
    std::filesystem::path dir = std::filesystem::path{"test_output"} / whole;
    if (world_rank() == 0) {
        dir = out_dir(whole);
    }
    MPI_Barrier(PETSC_COMM_WORLD);
    return dir;
}

} // namespace fall_n::test
