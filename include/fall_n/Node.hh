// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::Node, a node of a model: a vertex of its mesh with the unknowns that the model carries
/// there.

#include <cstddef>

#include <petscsys.h>

#include <fall_n/DofMap.hh>
#include <fall_n/geom/Vertex.hh>
#include <fall_n/mesh/Field.hh>

namespace fall_n {

/// A node of a model: a vertex of its mesh with the unknowns that the model carries there.
///
/// A mesh has vertices, and the unknowns are of the problem posed on it (DofMap), so a node
/// exists only within a model: Model::node(id) gives one node and Model::nodes() all of them.
/// The same vertex has other unknowns, with other indices, as a node of another model.
///
/// It is a view of two pointers, passed by value. It stores nothing and is valid while the
/// domain keeps its vertices and the model stays at its address.
///
/// \code
/// const auto top = model.node(7);
/// top.coord(2);                          // position [L]
/// top.dofs<elem::Rotation<3>>();         // local indices of its rotation
/// \endcode
///
/// \tparam Dim  dimension of the ambient space
template <std::size_t Dim>
class Node {
    const geom::Vertex<Dim>* vertex_; ///< the vertex, not owned
    const DofMap* map_;               ///< the unknowns of the model, not owned

public:
    /// Dimension of the ambient space.
    static constexpr std::size_t dim = Dim;

    /// View of a vertex and of the unknowns of a map.
    ///
    /// \param vertex  a vertex of the domain of the map; it must outlive the node
    /// \param map     map of the model; it must outlive the node
    Node(const geom::Vertex<Dim>& vertex, const DofMap& map) noexcept : vertex_{&vertex}, map_{&map}
    {
    }

    /// User id of the node, the id of its vertex.
    [[nodiscard]] std::size_t id() const noexcept { return vertex_->id(); }

    /// The vertex of the node, its position in the mesh.
    [[nodiscard]] const geom::Vertex<Dim>& vertex() const noexcept { return *vertex_; }

    /// Coordinate i of the node [L].
    ///
    /// \param i  global axis, i < Dim (not checked)
    [[nodiscard]] double coord(std::size_t i) const noexcept { return vertex_->coord(i); }

    /// The Dim coordinates of the node [L].
    [[nodiscard]] decltype(auto) coord() const noexcept { return vertex_->coord(); }

    /// Plex id of the node, its point in the DM and in the section of the model.
    [[nodiscard]] PetscInt plex_id() const { return map_->plex_id(id()); }

    /// Number of unknowns of the node, over all its fields [-].
    [[nodiscard]] std::size_t num_dofs() const { return map_->num_dofs(id()); }

    /// Local indices of the unknowns of the node, over all its fields (DofMap::dofs).
    ///
    /// \throws fall_n::Error of kind usage before Model::setup()
    [[nodiscard]] mesh::DofRange dofs() const { return map_->dofs(id()); }

    /// Local index of one unknown of the node.
    ///
    /// \param i  position among the unknowns of the node, i < num_dofs() (not checked)
    /// \throws fall_n::Error of kind usage before Model::setup()
    [[nodiscard]] PetscInt dof(std::size_t i) const { return dofs()[static_cast<PetscInt>(i)]; }

    /// True when the node carries the field F with the tag.
    ///
    /// \tparam F  the field, a model of mesh::Field
    template <mesh::Field F>
    [[nodiscard]] bool has(int tag = 0) const
    {
        return map_->template has<F>(id(), tag);
    }

    /// Local indices of the components of the field F; empty when the node does not carry it.
    ///
    /// \tparam F  the field, a model of mesh::Field
    /// \throws fall_n::Error of kind usage before Model::setup()
    template <mesh::Field F>
    [[nodiscard]] mesh::DofRange dofs(int tag = 0) const
    {
        return map_->template dofs<F>(id(), tag);
    }
};

} // namespace fall_n
