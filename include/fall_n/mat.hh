// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::mat, constitutive spaces, laws, instances, stress updates and
/// fiber sections. It declares nothing itself.

/// \defgroup storage_policies Storage policies
/// Strain storages that a mat::Instance takes as its StoragePolicy.

/// \defgroup state_storages State storages
/// Storages of the internal variables of a point that a mat::PointBlock takes as its
/// StoragePolicy.

/// \defgroup update_policies Stress-update policies
/// Stress updates that a fall_n::Material applies to its instance.

/// \defgroup return_policies Return-mapping policies
/// Algorithms that mat::Plasticity takes as its ReturnPolicy.

/// \defgroup plasticity_policies Plasticity policies
/// Yield criteria, hardening laws, flow rules and yield functions that mat::Plasticity
/// takes as its CriterionPolicy, HardeningPolicy, FlowPolicy and YieldPolicy.

#include <fall_n/mat/branches.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/YieldCriterion.hh>
#include <fall_n/mat/AssociatedFlow.hh>
#include <fall_n/mat/BeamResultants.hh>
#include <fall_n/mat/BeamStrain.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/State.hh>
#include <fall_n/mat/ConstitutiveLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/StateStorage.hh>
#include <fall_n/mat/PointCriterion.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/ConsistencyResidual.hh>
#include <fall_n/mat/PointProblem.hh>
#include <fall_n/mat/ConsistencyProblem.hh>
#include <fall_n/mat/LinearSolver.hh>
#include <fall_n/mat/StepControl.hh>
#include <fall_n/mat/Newton.hh>
#include <fall_n/mat/ContinuumProblem.hh>
#include <fall_n/mat/ShearRetention.hh>
#include <fall_n/mat/CrackBandParameters.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/mat/ShellResultants.hh>
#include <fall_n/mat/ShellStrain.hh>
#include <fall_n/mat/VoigtVector.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/mat/Stress.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/CyclicCrackBand3D.hh>
#include <fall_n/mat/DamageProblem.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/mat/ElasticSection3D.hh>
#include <fall_n/mat/ElasticShellSection.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/StoredEnergy.hh>
#include <fall_n/mat/Hyperelastic.hh>
#include <fall_n/mat/FiniteStrainDamage.hh>
#include <fall_n/mat/FixedCrackBand3D.hh>
#include <fall_n/mat/LinearElastic3D.hh>
#include <fall_n/mat/LinearIsotropicHardening.hh>
#include <fall_n/mat/ReturnMapping.hh>
#include <fall_n/mat/VonMises.hh>
#include <fall_n/mat/YieldFunction.hh>
#include <fall_n/mat/Plasticity.hh>
#include <fall_n/mat/StrainStorage.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/KentPark.hh>
#include <fall_n/mat/KoBatheParameters.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/KoBathePlaneStress.hh>
#include <fall_n/mat/PointBlock.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/SectionPoints.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/check_law.hh>
#include <fall_n/mat/moduli.hh>
#include <fall_n/mat/sample_curve.hh>
#include <fall_n/mat/serialize.hh>
#include <fall_n/mat/uniaxial_stress.hh>
