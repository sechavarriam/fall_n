// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::petsc, PETSc support: owned handles, error checks, the session,
/// element matrices and degree-of-freedom numbering. It declares nothing itself.

#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/Session.hh>
#include <fall_n/petsc/Sparsity.hh>
#include <fall_n/petsc/dof.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/ksp.hh>
