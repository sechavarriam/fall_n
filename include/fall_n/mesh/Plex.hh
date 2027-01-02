// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mesh::Plex, the owner of the PETSc DMPlex that stores the incidence graph of the mesh
/// entities of a Domain [KnepleyKarpeev2009_DMPlex], [PETScUsersManual2026]. The plex holds
/// topology and labels only; the coordinates stay in the Domain. Domain::build fills it, and
/// Model lays the degrees of freedom out on it with a PetscSection.

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <petsc.h>

#include <fall_n/petsc/check.hh>

namespace fall_n::mesh {

/// Owner of one PETSc DMPlex, the incidence graph of the topological entities of a mesh.
///
/// A DMPlex numbers every topological entity of the mesh (cell, face, edge or vertex) with one
/// integer of its chart [0, N) and stores, for each entity, its cone: the entities of lower
/// dimension that cover it [KnepleyKarpeev2009_DMPlex]. An entity is not a geometric point
/// and the plex stores no coordinates. The library calls the integer of an entity its plex
/// id, and the depth level of an entity its stratum.
///
/// Domain::build makes a non-interpolated plex: the cone of a cell lists its vertices and the
/// plex has no edge or face entities. The members below follow the order of that assembly:
/// set_dim, set_chart, set_cone_size for every cell, set_up, set_cone for every cell,
/// symmetrize, then set_label.
///
/// The DM is created on first use by any member, so a Domain that holds geometry only can
/// exist before PetscInitialize. The Plex owns the DM, destroys it in its destructor and is
/// movable but not copyable.
///
/// The DM lives on the communicator given to the constructor, PETSC_COMM_SELF by default. On a
/// communicator of several ranks each rank builds the plex of its own cells, and share() says
/// which of its vertices belong to another rank.
///
/// Every PETSc call is checked with FALL_N_PETSC_CHECK and throws petsc::Error on failure; the
/// destructor and the move assignment destroy the DM without a check, since they must not throw.
class Plex {

    MPI_Comm comm_{PETSC_COMM_SELF}; ///< communicator of the DM; not owned

public:
    /// The DMPlex handle, owned by this object; null until the first member call creates it.
    DM dm{nullptr};

    /// Communicator on which the DM lives, or will live once it is created.
    [[nodiscard]] MPI_Comm comm() const noexcept { return comm_; }

    /// Creates the DM, of type DMPLEX on comm(), if it does not exist yet.
    ///
    /// The DM uses the finite-element adjacency of PETSc (DMSetBasicAdjacency with
    /// useCone = false and useClosure = true): entity q is adjacent to p when q lies in the
    /// closure of the star of p, that is, when both belong to a common cell [PETScUsersManual2026].
    ///
    /// \pre PetscInitialize has run (not checked)
    /// \post dm is not null
    void ensure_created()
    {
        if (dm != nullptr)
            return;
        FALL_N_PETSC_CHECK(DMCreate(comm_, &dm));
        FALL_N_PETSC_CHECK(DMSetType(dm, DMPLEX));
        FALL_N_PETSC_CHECK(DMSetBasicAdjacency(dm, PETSC_FALSE, PETSC_TRUE));
    }

    /// Sets the chart of the plex, the range [0, N) of plex ids (DMPlexSetChart).
    ///
    /// \param N  number of topological entities [-]. Every cell, face, edge and vertex of an
    ///           interpolated plex counts; the non-interpolated plex of Domain::build has
    ///           N = num_cells() + num_nodes().
    void set_chart(PetscInt N)
    {
        ensure_created();
        FALL_N_PETSC_CHECK(DMPlexSetChart(dm, 0, N));
    }

    /// Sets the topological dimension of the mesh (DMSetDimension).
    ///
    /// \param dim  largest topological dimension of the cells [-]; Domain::build passes
    ///             Domain::plex_dim()
    void set_dim(PetscInt dim)
    {
        ensure_created();
        FALL_N_PETSC_CHECK(DMSetDimension(dm, dim));
    }

    /// Allocates the cone storage (DMSetUp).
    ///
    /// \pre the chart and the cone size of every entity are set (not checked)
    void set_up()
    {
        ensure_created();
        FALL_N_PETSC_CHECK(DMSetUp(dm));
    }

    /// Sets the number of entities in the cone of one entity (DMPlexSetConeSize).
    ///
    /// \param point_idx  plex id of the entity, inside the chart; an index of the incidence
    ///                   graph, not a geometric point
    /// \param N          number of entities that cover it [-]; for a cell of the
    ///                   non-interpolated plex, its number of nodes
    /// \pre set_chart has run and set_up has not (not checked)
    void set_cone_size(PetscInt point_idx, PetscInt N)
    {
        ensure_created();
        FALL_N_PETSC_CHECK(DMPlexSetConeSize(dm, point_idx, N));
    }

    /// Sets the cone of one entity, the plex ids of the entities that cover it (DMPlexSetCone).
    ///
    /// For a cell of the non-interpolated plex of Domain::build the cone lists the plex ids of
    /// its nodes in the local node order of the cell.
    ///
    /// \param point_idx  plex id of the entity
    /// \param cone_idx   array of as many plex ids as the cone size of point_idx; read and
    ///                   copied into the DM, the caller keeps ownership
    /// \pre set_up has run (not checked)
    void set_cone(PetscInt point_idx, PetscInt* cone_idx)
    {
        ensure_created();
        FALL_N_PETSC_CHECK(DMPlexSetCone(dm, point_idx, cone_idx));
    }

    /// Completes the incidence graph after the cones are set.
    ///
    /// DMPlexSymmetrize builds the support of every entity, the inverse relation of the cone,
    /// and DMPlexStratify computes the strata. In the non-interpolated plex of Domain::build
    /// every vertex has depth 0 and every cell depth 1, whatever its topological dimension.
    ///
    /// \pre every cone is set (not checked)
    void symmetrize()
    {
        ensure_created();
        FALL_N_PETSC_CHECK(DMPlexSymmetrize(dm));
        FALL_N_PETSC_CHECK(DMPlexStratify(dm));
    }

    /// Says which entities of this rank belong to another one (DMGetPointSF, PetscSFSetGraph).
    ///
    /// Every rank of comm() calls it, with nothing when it owns all of its entities.
    ///
    /// \param ghosts  plex ids on this rank of the entities that another rank owns
    /// \param owners  owner of each of them: its rank and the plex id of the entity there
    /// \pre set_chart and symmetrize have run (not checked)
    void share(std::vector<PetscInt> ghosts, std::vector<PetscSFNode> owners)
    {
        ensure_created();
        PetscInt first = 0;
        PetscInt last = 0;
        FALL_N_PETSC_CHECK(DMPlexGetChart(dm, &first, &last));
        PetscSF shared = nullptr; // owned by the DM
        FALL_N_PETSC_CHECK(DMGetPointSF(dm, &shared));
        FALL_N_PETSC_CHECK(PetscSFSetGraph(shared, last, static_cast<PetscInt>(ghosts.size()),
                                           ghosts.data(), PETSC_COPY_VALUES, owners.data(),
                                           PETSC_COPY_VALUES));
    }

    /// The DMLabel of the given name, created empty if the DM does not have it.
    ///
    /// \param name  label name; it is copied to a NUL-terminated string before it reaches the
    ///              PETSc C interface, so any view works
    /// \return a handle owned by the DM; the caller must not destroy it
    DMLabel label(std::string_view name)
    {
        ensure_created();

        const std::string c_name{name}; // PETSc needs a NUL-terminated name
        DMLabel dm_label{nullptr};
        FALL_N_PETSC_CHECK(DMGetLabel(dm, c_name.c_str(), &dm_label));
        if (dm_label == nullptr) {
            FALL_N_PETSC_CHECK(DMCreateLabel(dm, c_name.c_str()));
            FALL_N_PETSC_CHECK(DMGetLabel(dm, c_name.c_str(), &dm_label));
        }
        return dm_label;
    }

    /// Writes a value of a DMLabel on one entity (DMLabelSetValue), creating the label if needed.
    ///
    /// \param label_name  label name
    /// \param point       plex id of the entity that receives the value
    /// \param value       label value [-]
    void set_label(std::string_view label_name, PetscInt point, PetscInt value)
    {
        auto dm_label = label(label_name);
        FALL_N_PETSC_CHECK(DMLabelSetValue(dm_label, point, value));
    }

    /// Empty plex without a DM, on PETSC_COMM_SELF.
    Plex() = default;

    /// Empty plex without a DM, on a communicator.
    ///
    /// \param comm  communicator of the DM; it must outlive the plex
    explicit Plex(MPI_Comm comm) noexcept : comm_{comm} {}

    /// Takes over the DM of other and leaves other without a DM.
    Plex(Plex&& other) noexcept : comm_{other.comm_}, dm(other.dm) { other.dm = nullptr; }

    /// Destroys the DM of this object, then takes over the DM of other and leaves other
    /// without a DM. Self-assignment does nothing. The code of DMDestroy is discarded, because
    /// the assignment cannot throw.
    Plex& operator=(Plex&& other) noexcept
    {
        if (this != &other) {
            if (dm != nullptr)
                static_cast<void>(DMDestroy(&dm));
            comm_ = other.comm_;
            dm = other.dm;
            other.dm = nullptr;
        }
        return *this;
    }

    /// Not copyable: two owners of one DM handle would destroy it twice.
    Plex(const Plex&) = delete;
    /// Not copyable: two owners of one DM handle would destroy it twice.
    Plex& operator=(const Plex&) = delete;

    /// Destroys the DM if this object holds one. The code of DMDestroy is discarded, because a
    /// destructor cannot throw.
    ///
    /// \pre PetscFinalize has not run while a DM is held (not checked)
    ~Plex()
    {
        if (dm != nullptr)
            static_cast<void>(DMDestroy(&dm));
    }
};

} // namespace fall_n::mesh
