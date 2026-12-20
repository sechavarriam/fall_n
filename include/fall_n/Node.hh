// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::Node, a point of the ambient affine space with degrees of freedom attached: its
/// coordinates, a user id, the PETSc indices of its degrees of freedom and the plex id of the
/// vertex entity that stands for it in the DMPlex of its Domain.

#include <array>
#include <concepts>
#include <ranges>
#include <cstddef>
#include <utility>
#include <span>
#include <optional>

#include <petscsys.h>

#include <fall_n/mesh/DofStorage.hh>
#include <fall_n/geom/Point.hh>

namespace fall_n {

/// Point of the ambient affine space with degrees of freedom attached: the analysis node.
///
/// A Node is a geom::Point<Dim>, so it models geom::AffinePoint, plus a user id, the PETSc
/// indices of its degrees of freedom and the plex id of its vertex entity in the DMPlex. The
/// plex id names a topological entity of the mesh, not a geometric point. A Domain makes one
/// Node per geom::Vertex, with the same id and coordinates: the Vertex is the geometric node of
/// the mesh and the Node is the same location as the analysis sees it. Constraints are not
/// stored here; Model keeps them.
///
/// Life cycle of the indices. The node starts with no degrees of freedom. During its setup
/// each element calls set_num_dof with the number of degrees of freedom per node of its
/// formulation. Domain::build sets the plex id. Model reads num_dofs() to lay out its
/// PetscSection on the plex id, then stores the indices with set_dof_index: entry k is
/// offset + k, where offset is the offset of the plex id in the local PetscSection, so the
/// entries index the local vector of the DM.
///
/// \tparam Dim      dimension of the ambient space, 1 ≤ Dim ≤ 3 (math::Embeddable, required by
///                  the base geom::Point)
/// \tparam Storage  container of the indices, a model of mesh::DofStorage; mesh::SmallDofs<6>
///                  by default, which holds up to six indices without allocation
template <std::size_t Dim, mesh::DofStorage Storage = mesh::SmallDofs<>>
class Node : public geom::Point<Dim> {

    std::size_t id_{};    ///< user id, the id of the geom::Vertex this node comes from
    Storage dof_indices_; ///< PETSc indices of the degrees of freedom, one per degree of freedom

public:
    /// Dimension of the ambient space [-].
    static constexpr std::size_t dim = Dim;

    /// Plex id of the vertex entity of this node in the DMPlex of its Domain.
    ///
    /// Empty until Domain::build sets it through set_plex_id. Domain::build gives the k-th node
    /// in storage order the plex id num_cells() + k, after the plex ids of the cells. Model reads
    /// it to find the PetscSection entry of the node. It is public, and the setter is
    /// set_plex_id.
    std::optional<PetscInt> plex_id;

    /// User id of the node, the key of Domain::node(id).
    [[nodiscard]] std::size_t id() const noexcept { return id_; }
    /// Number of degrees of freedom of the node, the number of stored indices [-].
    [[nodiscard]] std::size_t num_dofs() const noexcept { return dof_indices_.size(); }

    /// Sets the plex id of the vertex entity of this node (the member plex_id).
    ///
    /// \param id  index in the chart of the DMPlex, not a user id
    constexpr void set_plex_id(PetscInt id) noexcept { plex_id = id; }
    /// Sets the user id.
    ///
    /// The id table of a Domain that holds this node is not rebuilt, so changing the id of such
    /// a node breaks Domain::node(id).
    constexpr void set_id(std::size_t id) noexcept { id_ = id; }

    /// Sets the number of degrees of freedom to n.
    ///
    /// Added entries are zero and the first min(n, num_dofs()) keep their values. Elements call
    /// it during their setup, before Model lays out the PetscSection; when several elements
    /// share the node, the last call sets the count. The function is noexcept, so an
    /// allocation failure of a heap-backed Storage terminates the program.
    ///
    /// \param n  number of degrees of freedom of the node [-]
    void set_num_dof(std::size_t n) noexcept { dof_indices_.resize(n); }

    /// Stores the PETSc index of degree of freedom i.
    ///
    /// \param i    local degree of freedom of the node
    /// \param val  index in the local vector of the DM
    /// \pre i < num_dofs() (not checked)
    void set_dof_index(std::size_t i, PetscInt val) noexcept { dof_indices_[i] = val; }

    /// Replaces all indices with the values of a sized range, converted to PetscInt.
    ///
    /// The number of degrees of freedom becomes the size of the range. Model passes
    /// offset, offset + 1, …, offset + num_dofs() − 1.
    ///
    /// \param idxs  sized range of values convertible to PetscInt; read only
    void set_dof_index(std::ranges::sized_range auto&& idxs)
        requires std::convertible_to<std::ranges::range_value_t<decltype(idxs)>, PetscInt>
    {
        auto n = std::ranges::size(idxs);
        dof_indices_.resize(n);
        std::size_t k = 0;
        for (auto&& v : idxs)
            dof_indices_[k++] = static_cast<PetscInt>(v);
    }

    /// The PETSc indices of the degrees of freedom of the node, in local order.
    ///
    /// Entry k indexes degree of freedom k of the node in the local vector of the DM. The view
    /// is invalidated by set_num_dof and set_dof_index.
    [[nodiscard]] std::span<const PetscInt> dofs() const noexcept
    {
        return {dof_indices_.data(), dof_indices_.size()};
    }
    /// The PETSc indices of the degrees of freedom of the node, writable.
    [[nodiscard]] std::span<PetscInt> dofs() noexcept
    {
        return {dof_indices_.data(), dof_indices_.size()};
    }

    /// No default node: a node always has an id and coordinates.
    Node() = delete;

    /// Node with an id of any integral type and Dim coordinates.
    ///
    /// \param tag   user id, converted to std::size_t
    /// \param args  coordinates x_1 … x_Dim in the global Cartesian frame [L]
    template <std::floating_point... Args>
        requires(sizeof...(Args) == Dim)
    Node(std::integral auto tag, Args... args)
        : geom::Point<Dim>(args...), id_{static_cast<std::size_t>(tag)}
    {
    }

    /// Node with a std::size_t id and Dim coordinates.
    ///
    /// \param tag   user id
    /// \param args  coordinates x_1 … x_Dim in the global Cartesian frame [L]
    template <std::floating_point... Args>
        requires(sizeof...(Args) == Dim)
    Node(std::size_t tag, Args... args) : geom::Point<Dim>(args...), id_{tag}
    {
    }

    /// Node with an id and a coordinate array, as Domain makes it from a geom::Vertex.
    ///
    /// \param tag     user id
    /// \param coords  coordinates in the global Cartesian frame [L]; copied
    Node(std::size_t tag, const std::array<double, Dim>& coords)
        : geom::Point<Dim>(coords), id_{tag}
    {
    }
};

} // namespace fall_n
