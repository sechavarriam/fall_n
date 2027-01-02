// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::detail::NodeFields, the unknowns of an element that uses the same fields on every node
/// of its cell.

#include <cstddef>
#include <format>
#include <string_view>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/DofMap.hh>
#include <fall_n/Error.hh>
#include <fall_n/mesh/Field.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem::detail {

/// The unknowns of an element that uses the same fields on every node of its cell.
///
/// The element vectors run over the nodes of the cell and, on each node, over the components of
/// Fields in the order given here. The indices are read from the map once, after the model has
/// numbered its unknowns, and stay with the element. A node may carry other fields for other
/// elements: this one neither declares nor reads them.
///
/// \tparam Fields  fields of the element on each node, models of mesh::Field
template <mesh::Field... Fields>
class NodeFields {
    std::vector<PetscInt> indices_{}; ///< local indices in element order; empty before index()

public:
    /// Declares the fields on every node of the cell.
    ///
    /// \param map   map of the model
    /// \param cell  cell of the element
    template <class Cell>
    static void declare(DofMap& map, const Cell& cell)
    {
        for (std::size_t i = 0; i < cell.num_nodes(); ++i) {
            const auto node = static_cast<std::size_t>(cell.node_id(i));
            (map.declare<Fields>(node), ...);
        }
    }

    /// Reads the indices of the unknowns of the cell from a map that has numbered them.
    ///
    /// \param map   map of the model, after DofMap::set_up()
    /// \param cell  cell of the element
    /// \throws fall_n::Error of kind usage when a node does not carry one of the fields
    template <class Cell>
    void index(const DofMap& map, const Cell& cell)
    {
        indices_.clear();
        indices_.reserve(cell.num_nodes() * (std::size_t{0} + ... + Fields::num_components));
        for (std::size_t i = 0; i < cell.num_nodes(); ++i) {
            const auto node = static_cast<std::size_t>(cell.node_id(i));
            const auto append = [this, node](mesh::DofRange dofs, std::string_view name) {
                if (dofs.empty()) {
                    throw Error{ErrorKind::usage,
                                std::format("fall_n::elem: node {} does not carry the field '{}' "
                                            "in the map; call declare_dofs with the same map first",
                                            node, name)};
                }
                indices_.insert(indices_.end(), dofs.begin(), dofs.end());
            };
            (append(map.dofs<Fields>(node), Fields::name), ...);
        }
    }

    /// Local indices of the unknowns, in element order.
    ///
    /// \throws fall_n::Error of kind usage before index()
    [[nodiscard]] const std::vector<PetscInt>& indices() const
    {
        if (indices_.empty()) {
            throw Error{ErrorKind::usage,
                        "fall_n::elem: the element has no indices of unknowns yet; Model::setup() "
                        "gives them, or index_dofs(map) of an element outside a model"};
        }
        return indices_;
    }

    /// Values of the unknowns in a local vector, in element order.
    ///
    /// \param u_local  local vector of the DM of the map; only read
    /// \throws fall_n::Error of kind usage before index()
    [[nodiscard]] Eigen::VectorXd gather(petsc::DofField u_local) const
    {
        const auto& dofs = indices();
        const auto count = static_cast<PetscInt>(dofs.size());
        Eigen::VectorXd u_e(count);
        FALL_N_PETSC_CHECK(VecGetValues(u_local, count, dofs.data(), u_e.data()));
        return u_e;
    }
};

} // namespace fall_n::elem::detail
