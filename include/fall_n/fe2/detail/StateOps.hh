// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fe2::detail::StateOps, the operations that move the displacement state of a persistent
/// continuum local model between the solver vector and the model: synchronize, commit the
/// material histories of every element, and revert them. Used by fe2::ContinuumLocal.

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
/// \tparam ModelType  model with set_trial(petsc::Unknowns), commit(petsc::Unknowns) and revert(),
///                    as fall_n::Model
template <typename ModelType>
class StateOps {
    /// Model whose state the operations change; not owned, may be null.
    ModelType* model_{nullptr};
    /// Global solver vector of the free displacements [L]; not owned, may be null.
    petsc::Unknowns displacement_{};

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

    /// Leaves the solver vector as the trial displacement of the model (Model::set_trial): the
    /// total field u_free + u_imposed, which Model::trial_displacement() then shows.
    ///
    /// The material histories and the committed displacement do not change. Does nothing
    /// without a model or solver vector.
    void sync() const
    {
        if (model_ && displacement_) {
            model_->set_trial(displacement_);
        }
    }

    /// Commits the solver vector in the model (Model::commit): the total displacement
    /// u_free + u_imposed and the material histories of the elements are accepted together.
    ///
    /// Call it only for an accepted step. Does nothing without a model or solver vector.
    void commit() const
    {
        if (model_ && displacement_) {
            model_->commit(displacement_);
        }
    }

    /// Discards the trial state of the model (Model::revert): the trial displacement and the
    /// trial material state of every element. Does nothing without a model.
    void revert() const
    {
        if (!model_) {
            return;
        }

        model_->revert();
    }
};

} // namespace fall_n::fe2::detail
