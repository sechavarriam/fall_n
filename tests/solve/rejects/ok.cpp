// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the control laws of NonlinearAnalysis: solve_incremental and
// begin_incremental accept solve::LoadControl.

#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/solve/Control.hh>

namespace {

using SolidModel = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;

} // namespace

bool run(fall_n::NonlinearAnalysis<SolidModel>& analysis)
{
    analysis.begin_incremental({.count = 10, .max_bisections = 4}, fall_n::solve::LoadControl{});
    return analysis.solve_incremental({.count = 10, .max_bisections = 4},
                                      fall_n::solve::LoadControl{});
}
