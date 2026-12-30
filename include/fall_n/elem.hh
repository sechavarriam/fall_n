// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::elem, element kernels: continuum, truss, beams and shells,
/// material points and sections, and the frame builder. It declares nothing itself.

#include <fall_n/elem/HostedSection.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/HostedPoint.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/PointSnapshot.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/ElementRef.hh>
#include <fall_n/elem/ElementBlocks.hh>
#include <fall_n/elem/Shell.hh>
#include <fall_n/elem/FrameBuilder.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include <fall_n/elem/Truss.hh>
