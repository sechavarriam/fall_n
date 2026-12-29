// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of the core of fall_n: Domain, Node, Material, Element, FiniteElement,
/// Model, the three analyses, the error type, the version and the umbrellas of util, petsc,
/// math, gauss, geom, mesh, bc, kin, mat, elem, solve and io. The namespaces rc, xfem, fe2 and
/// optim have their own umbrellas and are included apart.

#include <fall_n/version.hh>
#include <fall_n/Error.hh>
#include <fall_n/Domain.hh>
#include <fall_n/DofMap.hh>
#include <fall_n/FiniteElement.hh>
#include <fall_n/Element.hh>
#include <fall_n/Material.hh>
#include <fall_n/Node.hh>
#include <fall_n/Model.hh>
#include <fall_n/LinearAnalysis.hh>
#if defined(FALL_N_WITH_SLEPC)
#include <fall_n/BucklingAnalysis.hh>
#endif
#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/ExplicitAnalysis.hh>
#if defined(FALL_N_WITH_SLEPC)
#include <fall_n/ModalAnalysis.hh>
#endif
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/transfer_state.hh>
#include <fall_n/util.hh>
#include <fall_n/petsc.hh>
#include <fall_n/math.hh>
#include <fall_n/gauss.hh>
#include <fall_n/geom.hh>
#include <fall_n/mesh.hh>
#include <fall_n/bc.hh>
#include <fall_n/kin.hh>
#include <fall_n/mat.hh>
#include <fall_n/elem.hh>
#include <fall_n/solve.hh>
#include <fall_n/io.hh>
