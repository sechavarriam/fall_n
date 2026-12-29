// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Free functions that read nodal values from the state of a model: translation, the
/// translation of one node; reaction, the assembled internal force at one node; nodal_dof_value,
/// one degree of freedom of a node in a vector; and the envelopes over all nodes max_translation
/// and max_component. The observers of fall_n::io and post-processing code call them; they hold
/// no state and commit nothing.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <type_traits>

#include <petsc.h>
#include <Eigen/Dense>

#include <fall_n/elem/capabilities.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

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

/// Reaction r of a node in the current state of the model: the internal force f_int assembled
/// at its degrees of freedom.
///
/// The elements evaluate f_int at Model::displacement() and add it into a local vector of the
/// DM, as the residual of NonlinearAnalysis does; the entries of the node are returned. At a
/// constrained degree of freedom without a nodal load, r = f_int is the force that the support
/// exerts on the model; where a load f_ext also acts, the support exerts f_int − f_ext. At a
/// free degree of freedom of a converged state, f_int equals the applied load. When the
/// element type lists its degrees of freedom (elem::DofIndexed) only the elements that hold
/// the node are evaluated, otherwise every element; the sum is the same. The forces of the
/// terms registered with Model::add_term, such as the penalty ties of embedded bars, are not
/// included.
///
/// Evaluating an element sets the trial state of its material points to the current
/// displacement, from their committed state; after a converged step this is the trial state
/// that the analysis left. Nothing is committed.
///
/// \tparam ModelType  model type with domain().node(id), dm(), displacement() and elements(),
///                    whose elements model FiniteElement, as fall_n::Model
/// \param model    the model; not const because its elements evaluate their internal force
/// \param node_id  user id of the node, the key of Domain::node(id)
/// \return one entry per degree of freedom of the node, in the order of Node::dofs(): forces
///         [F] at translations and moments [F·L] at rotations
/// \pre the node exists and displacement() is not null, that is, the model is set up
///      (not checked)
template <typename ModelType>
Eigen::VectorXd reaction(ModelType& model, std::size_t node_id)
{
    const auto dofs = model.domain().node(node_id).dofs();
    const auto holds_node = [dofs](auto& element) {
        if constexpr (elem::DofIndexed<std::remove_reference_t<decltype(element)>>) {
            const auto& element_dofs = element.dofs();
            // A handle over an element without dofs() lists none; evaluate it.
            return element_dofs.empty() || std::ranges::any_of(element_dofs, [dofs](PetscInt i) {
                       return std::ranges::find(dofs, i) != dofs.end();
                   });
        } else {
            return true;
        }
    };

    petsc::DMLocalVector f_int{model.dm()};
    FALL_N_PETSC_CHECK(VecSet(f_int, 0.0));
    for (auto& element : model.elements()) {
        if (holds_node(element))
            element.add_internal_force(model.displacement(), f_int);
    }
    FALL_N_PETSC_CHECK(VecAssemblyBegin(f_int));
    FALL_N_PETSC_CHECK(VecAssemblyEnd(f_int));

    const PetscScalar* values = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(f_int, &values));
    Eigen::VectorXd r(static_cast<Eigen::Index>(dofs.size()));
    for (std::size_t d = 0; d < dofs.size(); ++d)
        r[static_cast<Eigen::Index>(d)] = values[dofs[d]];
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(f_int, &values));
    return r;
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
/// \param dof       local index of the degree of freedom in the node. io::NodalComponent
///                  numbers it for a node of a frame, a shell or a solid: translations 0 to
///                  2, rotations 3 to 5. On a node that xfem::Continuum enriches the indices
///                  from 3 on are the components of the enriched vectors, three per crack
///                  plane (xfem::EnrichedDisplacement), and not rotations
/// \return the entry: [L] or [rad] for a displacement vector; 0 when the node has no degree of
///         freedom with index dof
/// \pre the node exists, and vec has the layout of the local vector of the DM with the entry
///      held by this process (not checked); a global vector of an analysis, such as
///      StepEvent::velocity, has another layout
template <typename ModelType>
double
nodal_dof_value(const ModelType& model, petsc::DofField vec, std::size_t node_id, std::size_t dof)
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
