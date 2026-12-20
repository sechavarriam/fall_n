// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Umbrella header of fall_n::io, output: VTK exporters, recorders, queries and output schemas.
/// It declares nothing itself.

#include <fall_n/io/query.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/ElementRecorder.hh>
#include <fall_n/io/EnergyRecorder.hh>
#include <fall_n/io/FiberRecorder.hh>
#include <fall_n/io/NodeRecorder.hh>
#include <fall_n/io/PeakTracker.hh>
#include <fall_n/io/Progress.hh>
#include <fall_n/io/vtk/legend.hh>
#include <fall_n/io/vtk/CurveWriter.hh>
#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/io/vtk/Reduction.hh>
#include <fall_n/io/vtk/FrameExporter.hh>
#include <fall_n/io/vtk/output_options.hh>
#include <fall_n/io/vtk/cells.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/io/vtk/Recorder.hh>
#include <fall_n/io/vtk/point_fields.hh>
