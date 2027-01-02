// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Positive control of the control laws of NonlinearAnalysis: solve_incremental and
// begin_incremental accept solve::LoadControl. And of the capabilities: a model offers the ones
// of the three analyses, and solve::Problem borrows a model that has a name.

#include <fall_n/DynamicAnalysis.hh>
#include <fall_n/LinearAnalysis.hh>
#include <fall_n/Model.hh>
#include <fall_n/NonlinearAnalysis.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/solve/Control.hh>
#include <fall_n/solve/Problem.hh>

namespace {

using SolidModel = fall_n::Model<fall_n::elem::Continuum<fall_n::mat::Solid3D>>;

} // namespace

bool run(fall_n::NonlinearAnalysis<SolidModel>& analysis)
{
    analysis.begin_incremental({.count = 10, .max_bisections = 4}, fall_n::solve::LoadControl{});
    return analysis.solve_incremental({.count = 10, .max_bisections = 4},
                                      fall_n::solve::LoadControl{});
}

bool solve_linear(SolidModel& model)
{
    fall_n::LinearAnalysis<SolidModel> analysis{model};
    return analysis.solve();
}

void integrate(SolidModel& model)
{
    fall_n::DynamicAnalysis<SolidModel> analysis{model};
    analysis.setup();
}

fall_n::solve::Problem borrow(SolidModel& model)
{
    return fall_n::solve::Problem{model};
}
