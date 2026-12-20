// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// io::vtk::ThicknessSamples puts its first and last samples on the two faces of the shell, so it
// needs at least two samples.

#include <fall_n/io/vtk/Outline.hh>

static_assert(sizeof(fall_n::io::vtk::ThicknessSamples<1>) > 0);
