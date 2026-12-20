// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Free functions that read nodal values from the state of a model: translation, the
/// translation of one node; nodal_dof_value, one degree of freedom of a node in a vector; and
/// the envelopes over all nodes max_translation and max_component. The observers of fall_n::io
/// and post-processing code call them; they hold no state and change nothing in the model.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>

#include <petsc.h>
#include <Eigen/Dense>

#include <fall_n/petsc/check.hh>

namespace fall_n::io {

// ─────────────────────────────────────────────────────────────────────────────
//  Values at one node
// ─────────────────────────────────────────────────────────────────────────────

/// Translation u = (u_x, u_y, u_z) of a node in the current state of the model [L].
///
/// Reads the first three degrees of freedom of the node in Model::displacement(), the local
/// vector of the DM, so the local indices of the node apply whatever the layout of the global
/// vector. A node with fewer than three degrees of freedom has zeros in the missing components.
///
/// \tparam ModelType   model type with domain().node(id) and displacement(), as fall_n::Model
/// \param model     the model, read only
/// \param node_id   user id of the node, the key of Domain::node(id)
/// \return the translation of the node [L]
/// \pre the node exists and displacement() is not null, that is, the model is set up
///      (not checked)
template <typename ModelType>
Eigen::Vector3d translation(const ModelType& model, std::size_t node_id)
{
    const auto& node = model.domain().node(node_id);
    const auto dofs = node.dofs();

    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(model.displacement(), &values));

    Eigen::Vector3d u = Eigen::Vector3d::Zero();
    for (std::size_t d = 0; d < 3 && d < dofs.size(); ++d)
        u[static_cast<Eigen::Index>(d)] = values[dofs[d]];

    FALL_N_PETSC_CHECK(VecRestoreArrayRead(model.displacement(), &values));
    return u;
}

/// Value of one degree of freedom of a node in a vector laid out as the local vector of the DM.
///
/// Reads the entry with VecGetValues at the local index of the degree of freedom.
///
/// \tparam ModelType   model type with domain().node(id), as fall_n::Model
/// \param model     the model, read only; only its domain is used
/// \param vec       vector indexed by the local indices of the DM, such as
///                  Model::displacement(); borrowed
/// \param node_id   user id of the node, the key of Domain::node(id)
/// \param dof       local index of the degree of freedom in the node, numbered as NodalComponent
/// \return the entry: [L] or [rad] for a displacement vector; 0 when the node has no degree of
///         freedom with index dof
/// \pre the node exists, and vec has the layout of the local vector of the DM with the entry
///      held by this process (not checked); a global vector of an analysis, such as
///      StepEvent::velocity, has another layout
template <typename ModelType>
double nodal_dof_value(const ModelType& model, Vec vec, std::size_t node_id, std::size_t dof)
{
    const auto& node = model.domain().node(node_id);
    const auto dofs = node.dofs();
    if (dof >= dofs.size())
        return 0.0;

    PetscScalar val;
    PetscInt idx = dofs[dof];
    FALL_N_PETSC_CHECK(VecGetValues(vec, 1, &idx, &val));
    return static_cast<double>(val);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Envelope queries (max over all nodes)
// ─────────────────────────────────────────────────────────────────────────────

/// Largest translation norm over all nodes of the model, in the current state [L].
///
///     max over nodes n of ‖u_n‖,  u_n = translation(model, n)
///
/// \tparam ModelType  model type with domain().nodes(), domain().node(id) and displacement(), as
///                 fall_n::Model
/// \param model    the model, read only
/// \return the largest norm, ≥ 0; 0 for a model without nodes
/// \pre the model is set up (not checked)
template <typename ModelType>
double max_translation(const ModelType& model)
{
    double max_u = 0.0;
    for (const auto& node : model.domain().nodes())
        max_u = std::max(max_u, translation(model, node.id()).norm());
    return max_u;
}

/// Largest magnitude of one translation component over all nodes of the model, in the current
/// state [L].
///
///     max over nodes n of |u_n[comp]|,  u_n = translation(model, n)
///
/// \tparam ModelType  model type with domain().nodes(), domain().node(id) and displacement(), as
///                 fall_n::Model
/// \param model    the model, read only
/// \param comp     component: 0 for x, 1 for y, 2 for z
/// \return the largest magnitude, ≥ 0; 0 for a model without nodes
/// \pre comp < 3 and the model is set up (not checked)
template <typename ModelType>
double max_component(const ModelType& model, std::size_t comp)
{
    double max_u = 0.0;
    for (const auto& node : model.domain().nodes()) {
        max_u = std::max(max_u,
                         std::abs(translation(model, node.id())[static_cast<Eigen::Index>(comp)]));
    }
    return max_u;
}

} // namespace fall_n::io
