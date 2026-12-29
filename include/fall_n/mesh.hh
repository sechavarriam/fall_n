// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::mesh, cells bound to nodes, the PETSc DMPlex mesh, the Gmsh
/// reader and the mesh generators. It declares nothing itself.

/// \defgroup box_builders Box builders
/// Builders of the structured hexahedral mesh of a box, by the kind or by the type of its cells.

#include <fall_n/mesh/BoundCell.hh>
#include <fall_n/mesh/Lagrange.hh>
#include <fall_n/mesh/Serendipity.hh>
#include <fall_n/mesh/Simplex.hh>
#include <fall_n/mesh/Cell.hh>
#include <fall_n/mesh/FaceSide.hh>
#include <fall_n/mesh/Field.hh>
#include <fall_n/mesh/Plex.hh>
#include <fall_n/mesh/Spectral.hh>
#include <fall_n/mesh/box.hh>
#include <fall_n/mesh/building.hh>
#include <fall_n/mesh/cell_size.hh>
#include <fall_n/mesh/forward.hh>
#include <fall_n/mesh/msh/CellType.hh>
#include <fall_n/mesh/msh/DomainBuilder.hh>
#include <fall_n/mesh/partition.hh>
