// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Forward declaration of mesh::Cell, for the headers that use a cell only through a pointer
/// or a reference and compile without PETSc, such as the continuum formulations of kin.
/// mesh/Cell.hh defines the class.

#include <cstddef>

namespace fall_n::mesh {

template <std::size_t dim>
class Cell;

} // namespace fall_n::mesh
