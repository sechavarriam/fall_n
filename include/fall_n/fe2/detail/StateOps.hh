// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::detail::StateOps, the operations that move the displacement state of a persistent
/// continuum local model between the solver vector and the model: synchronize, commit the
/// material histories of every element, and revert them. Used by fe2::ContinuumLocal.

#include <utility>

#include <petsc.h>

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::fe2::detail {

/// Synchronize, commit and revert operations on the state of a local model.
///
/// The total displacement of the model is the solver vector of the free DOFs scattered to a
/// local (ghosted) vector plus the vector of imposed values, u = u_free + u_imposed. The class
/// holds two non-owning handles and is cheap to build for each call. A failed PETSc call throws
/// petsc::Error.
///
/// \tparam ModelType  model with dm() (a DM), prescribed() and displacement() (petsc::DofField),
///                 commit(petsc::DofField) and revert(), as fall_n::Model
template <typename ModelType>
class StateOps {
    /// Model whose state the operations change; not owned, may be null.
    ModelType* model_{nullptr};
    /// Global solver vector of the free displacements [L]; not owned, may be null.
    petsc::Unknowns displacement_{};

    /// Calls fn with the total displacement u = u_free + u_imposed in a local vector.
    ///
    /// The vector is borrowed from the DM and returned after fn; fn must not keep it. Does
    /// nothing when the model or the solver vector is null.
    ///
    /// \tparam Fn  callable with the signature void(petsc::DofField)
    template <typename Fn>
    void with_total_u_(Fn&& fn) const
    {
        if (!model_ || !displacement_) {
            return;
        }

        DM dm = model_->dm();

        petsc::DMLocalVector u_lease{dm};
        const petsc::DofField u_local = u_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        petsc::to_dof_field(dm, displacement_, INSERT_VALUES, u_local);
        FALL_N_PETSC_CHECK(VecAXPY(u_local, 1.0, model_->prescribed()));

        std::forward<Fn>(fn)(u_local);
    }

public:
    /// Operations on no model; every call does nothing.
    StateOps() = default;

    /// Operations on a model and its solver vector.
    ///
    /// \param model         local model, not owned; must outlive the object
    /// \param displacement  global solver vector of the free displacements, not owned
    StateOps(ModelType* model, petsc::Unknowns displacement) noexcept
        : model_{model}, displacement_{displacement}
    {
    }

    /// Copies the total displacement u_free + u_imposed into model->displacement().
    ///
    /// The material histories do not change. Does nothing without a model or solver vector.
    void sync() const
    {
        with_total_u_([&](petsc::DofField u_local) {
            FALL_N_PETSC_CHECK(VecCopy(u_local, model_->displacement()));
        });
    }

    /// Commits every element at the total displacement (Model::commit) and then synchronizes as
    /// sync().
    ///
    /// Each element advances its material histories to the state at u_free + u_imposed, so
    /// call it only for an accepted step. Does nothing without a model or solver vector.
    void commit() const
    {
        with_total_u_([&](petsc::DofField u_local) {
            model_->commit(u_local);
            FALL_N_PETSC_CHECK(VecCopy(u_local, model_->displacement()));
        });
    }

    /// Reverts every element to its last committed material state (Model::revert).
    ///
    /// The displacement vectors do not change. Does nothing without a model.
    void revert() const
    {
        if (!model_) {
            return;
        }

        model_->revert();
    }
};

} // namespace fall_n::fe2::detail
