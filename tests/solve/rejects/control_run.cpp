// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// NonlinearAnalysis::solve_incremental takes its control law through solve::Control; a law
// without apply(p, f_full, f_ext, model) is rejected.

#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mat/spaces.hh>

namespace {

using SolidModel = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;

struct NoApply {};

} // namespace

bool run(fall_n::NonlinearAnalysis<SolidModel>& analysis)
{
    return analysis.solve_incremental({.count = 10, .max_bisections = 4}, NoApply{});
}
