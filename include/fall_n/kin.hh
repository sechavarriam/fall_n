// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of the kinematics module fall_n::kin: the strain and stress measures, the
/// continuum formulations kin::SmallStrain, kin::TotalLagrangian, kin::UpdatedLagrangian and
/// kin::Corotational with the point carrier kin::Measures, the beam formulations of kin::beam,
/// the bar formulations of kin::truss, and the shell formulations and MITC transverse shear
/// interpolations of kin::shell.

/// \defgroup kinematic_policies Kinematic policies
/// Formulations that an element takes as its KinematicPolicy: the continuum formulations of
/// kin and the beam, bar and shell formulations of kin::beam, kin::truss and kin::shell.

/// \defgroup shear_policies Transverse shear policies
/// MITC interpolations of the transverse shear strain that a shell element takes as its
/// MITCPolicy.

#include <fall_n/kin/StrainMeasure.hh>
#include <fall_n/kin/Formulation.hh>
#include <fall_n/kin/Evaluation.hh>
#include <fall_n/kin/gradients.hh>
#include <fall_n/kin/SmallStrain.hh>
#include <fall_n/kin/TotalLagrangian.hh>
#include <fall_n/kin/UpdatedLagrangian.hh>
#include <fall_n/kin/Corotational.hh>
#include <fall_n/kin/assembly.hh>
#include <fall_n/kin/Measures.hh>
#include <fall_n/kin/beam/Formulation.hh>
#include <fall_n/kin/beam/Axes.hh>
#include <fall_n/kin/beam/detail/rotation.hh>
#include <fall_n/kin/beam/SmallRotation.hh>
#include <fall_n/kin/beam/Corotational.hh>
#include <fall_n/kin/truss/Formulation.hh>
#include <fall_n/kin/truss/SmallStrain.hh>
#include <fall_n/kin/truss/Corotational.hh>
#include <fall_n/kin/truss/TotalLagrangian.hh>
#include <fall_n/kin/truss/Logarithmic.hh>
#include <fall_n/kin/truss/UpdatedLagrangian.hh>
#include <fall_n/kin/shell/jacobian.hh>
#include <fall_n/kin/shell/MITC4Shear.hh>
#include <fall_n/kin/shell/MITC9Shear.hh>
#include <fall_n/kin/shell/MITC16Shear.hh>
#include <fall_n/kin/shell/Formulation.hh>
#include <fall_n/kin/shell/SmallRotation.hh>
#include <fall_n/kin/shell/Corotational.hh>
