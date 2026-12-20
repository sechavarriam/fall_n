// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Checks the options of the fe2 local models value by value against the values the local models
// used: every default of fe2::ContinuumLocalOptions and of its groups, the normalization that
// the constructor of fe2::ContinuumLocal applies, the runtime state that set_options seeds, and
// the VTK, trace and plane-activation settings of the XFEM patch, the default materials and the
// independence of the copies of a material prototype.

#include <cmath>
#include <limits>

#include <Eigen/Dense>

#include "doctest.h"

#include <fall_n/fe2/ContinuumLocal.hh>
#include <fall_n/fe2/ContinuumLocalOptions.hh>
#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/fe2/VtkOptions.hh>
#include <fall_n/fe2/XfemPatch.hh>
#include <fall_n/mat/KoBathe3D.hh>
#include <fall_n/mat/MenegottoPinto.hh>
#include <fall_n/mat/Strain.hh>
#include <fall_n/rc/detail/KoBatheConcrete.hh>

namespace fe2 = fall_n::fe2;
namespace io = fall_n::io;

namespace {

/// Straight beam element of unit length along x, at rest.
fe2::BeamEnds rest_ends()
{
    fe2::BeamEnds ends;
    ends.element_id = 0;
    ends.point_a = {0.0, 0.0, 0.0};
    ends.point_b = {1.0, 0.0, 0.0};
    ends.up = {0.0, 1.0, 0.0};
    ends.face_a.centroid = Eigen::Vector3d{0.0, 0.0, 0.0};
    ends.face_a.R = Eigen::Matrix3d::Identity();
    ends.face_b.centroid = Eigen::Vector3d{1.0, 0.0, 0.0};
    ends.face_b.R = Eigen::Matrix3d::Identity();
    return ends;
}

} // namespace

TEST_CASE("the option groups of ContinuumLocal default to the values the local model used")
{
    const fe2::NewtonLimits newton{};
    CHECK(newton.max_iter == 50);
    CHECK(newton.atol == 1.0e-6);
    CHECK(newton.rtol == 1.0e-2);

    const fe2::SubstepOptions substep{};
    CHECK(substep.when == fe2::Substep::never);
    CHECK(substep.auto_after == 3);
    CHECK(substep.first_fraction == 1.0);
    CHECK(substep.grow_factor == 2.0);
    CHECK(substep.easy_iter == 8);
    CHECK(substep.hard_iter == 18);
    CHECK(substep.cut_factor == 0.5);
    CHECK(substep.max_steps == 30);
    CHECK(substep.max_cuts == 10);

    const fe2::RescueOptions rescue{};
    CHECK(rescue.max_tries == 0);
    CHECK(rescue.min_progress == 0.75);
    CHECK(rescue.extra_steps == 12);
    CHECK(rescue.extra_cuts == 4);
    CHECK(rescue.first_fraction == 0.5);

    const fe2::LocalTangent tangent{};
    CHECK(tangent.mode == fe2::TangentMode::condensed);
    CHECK(tangent.rtol == 1.0e-1);
    CHECK(tangent.col_rtol == 5.0e-1);
    CHECK(tangent.norm == fe2::Norm::state_weighted);
    CHECK(tangent.correction == fe2::Correction::diagonal_floor);
    CHECK(tangent.floor == 1.0);

    const fe2::BondOptions bond{};
    CHECK(bond.penalty == 1.0e6);
    CHECK(!bond.law.saturating);
    CHECK(bond.law.slip_scale == 5.0e-4);
    CHECK(bond.law.residual_ratio == 0.2);
    CHECK(!bond.law.adaptive);
    CHECK(bond.law.max_slip_factor == 1.0);
    CHECK(bond.law.min_residual_ratio == -1.0);

    const fe2::VtkOptions output{};
    CHECK(output.interval == 1);
    CHECK(output.level == io::vtk::OutputLevel::full);
    CHECK(output.crack_filter == io::vtk::CrackFilter::both);
    CHECK(output.point_fields == io::vtk::FieldSet::full);
    CHECK(output.placement == io::vtk::Placement::reference);
    CHECK(output.volume_fields);
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            CHECK(output.axes[i][j] == (i == j ? 1.0 : 0.0));
        }
    }
}

TEST_CASE("ContinuumLocalOptions defaults to the values the local model used")
{
    const fe2::ContinuumLocalOptions options{};
    CHECK(options.interior == fe2::Interior::faces);
    CHECK(options.bond == fe2::BondOptions{});
    CHECK(options.newton == fe2::NewtonLimits{});
    CHECK(options.engine == fe2::LocalEngine::snes);
    CHECK(options.first.count == 15);
    CHECK(options.first.max_bisections == 6);
    CHECK(options.substep == fe2::SubstepOptions{});
    CHECK(options.rescue == fe2::RescueOptions{});
    CHECK(options.trace == fall_n::solve::Trace::off);
    CHECK(options.tangent == fe2::LocalTangent{});
    CHECK(options.forces == fe2::Homogenization::reaction);
    CHECK(options.min_opening == 0.5e-3);
    CHECK(options.vtk == fe2::VtkOptions{});

    // the defaults are in range, so the normalization keeps them
    CHECK(fe2::detail::normalize(options) == options);
}

TEST_CASE("normalize brings out-of-range values into range")
{
    fe2::ContinuumLocalOptions options{};
    options.substep = {.first_fraction = 2.0,
                       .grow_factor = 40.0,
                       .easy_iter = -3,
                       .hard_iter = -1,
                       .cut_factor = 1.0e-6,
                       .max_steps = 0,
                       .max_cuts = -2};
    options.rescue = {.max_tries = -1,
                      .min_progress = 1.5,
                      .extra_steps = -4,
                      .extra_cuts = -5,
                      .first_fraction = 0.0};
    options.tangent.rtol = -0.1;
    options.tangent.col_rtol = -0.5;
    options.bond.law.slip_scale = -2.0e-3;
    options.bond.law.residual_ratio = 1.5;
    options.bond.law.max_slip_factor = 0.5;
    options.bond.law.min_residual_ratio = -3.0;

    const auto normalized = fe2::detail::normalize(options);
    // the first sub-step is clamped to [1e-12, 1]
    CHECK(normalized.substep.first_fraction == 1.0);
    // the growth factor is clamped to [1, 16]
    CHECK(normalized.substep.grow_factor == 16.0);
    // easy ≥ 0, hard ≥ easy + 1, shrink in [1e-3, 1]
    CHECK(normalized.substep.easy_iter == 0);
    CHECK(normalized.substep.hard_iter == 1);
    CHECK(normalized.substep.cut_factor == 1.0e-3);
    // both limits at least 1
    CHECK(normalized.substep.max_steps == 1);
    CHECK(normalized.substep.max_cuts == 1);
    // rescue counts at least 0, progress in [0, 1], first fraction in [1e-12, 1]
    CHECK(normalized.rescue.max_tries == 0);
    CHECK(normalized.rescue.min_progress == 1.0);
    CHECK(normalized.rescue.extra_steps == 0);
    CHECK(normalized.rescue.extra_cuts == 0);
    CHECK(normalized.rescue.first_fraction == 1.0e-12);
    // both check tolerances at least 0
    CHECK(normalized.tangent.rtol == 0.0);
    CHECK(normalized.tangent.col_rtol == 0.0);
    // slip scale floored in magnitude, ratio in [0, 1], adaptive factor at least 1
    CHECK(normalized.bond.law.slip_scale == 2.0e-3);
    CHECK(normalized.bond.law.residual_ratio == 1.0);
    CHECK(normalized.bond.law.max_slip_factor == 1.0);
    CHECK(normalized.bond.law.min_residual_ratio == -3.0);

    // a NaN growth factor counts as 1; a tiny slip scale is floored
    options = {};
    options.substep.grow_factor = std::numeric_limits<double>::quiet_NaN();
    options.bond.law.slip_scale = 0.0;
    const auto floored = fe2::detail::normalize(options);
    CHECK(floored.substep.grow_factor == 1.0);
    CHECK(floored.bond.law.slip_scale == 1.0e-12);

    // values in range are kept
    options = {};
    options.substep = {.when = fe2::Substep::on_failure,
                       .auto_after = 7,
                       .first_fraction = 0.25,
                       .grow_factor = 3.0,
                       .easy_iter = 4,
                       .hard_iter = 9,
                       .cut_factor = 0.25,
                       .max_steps = 12,
                       .max_cuts = 5};
    CHECK(fe2::detail::normalize(options) == options);
}

TEST_CASE("ContinuumLocal runs with the normalized options and set_options seeds its state")
{
    fe2::Coordinator coordinator;
    coordinator.add(rest_ends());
    coordinator.build(fe2::LocalSpec{0.20, 0.20, 2, 2, 4});
    auto& domain = coordinator.domains()[0];

    const fe2::ContinuumLocal<> plain{domain, 30.0, "."};
    CHECK(plain.options() == fe2::ContinuumLocalOptions{});
    CHECK(!plain.is_substepping());
    CHECK(!plain.has_layers());

    fe2::ContinuumLocalOptions options{};
    options.interior = fe2::Interior::layers;
    options.substep.when = fe2::Substep::always;
    options.substep.max_cuts = 0;
    options.tangent.rtol = -1.0;
    fe2::ContinuumLocal<> local{domain, 30.0, ".", options};
    CHECK(local.options() == fe2::detail::normalize(options));
    CHECK(local.options().substep.max_cuts == 1);
    CHECK(local.is_substepping());
    CHECK(local.has_layers());

    // set_tangent_mode, the TangentSelectable member, writes TangentEvaluating::mode
    local.set_tangent_mode(fe2::TangentMode::fd_only);
    CHECK(local.options().tangent.mode == fe2::TangentMode::fd_only);

    // a change of SubstepOptions::when moves the current rule; other changes keep it
    auto next = local.options();
    next.substep.when = fe2::Substep::never;
    local.set_options(next);
    CHECK(!local.is_substepping());
    next.tangent.norm = fe2::Norm::relative;
    local.set_options(next);
    CHECK(!local.is_substepping());
    CHECK(local.options().tangent.norm == fe2::Norm::relative);
}

TEST_CASE("the XFEM patch keeps its VTK settings, its trace and its plane activation by default")
{
    const fe2::XfemPatchOptions options{};
    // full output level, both crack files, every point field, reference placement, volume fields
    CHECK(options.vtk == fe2::VtkOptions{});
    // no trace of the patch solves
    CHECK(options.trace == fall_n::solve::Trace::off);
    CHECK(options.transition_steps == 3);
    CHECK(options.max_cuts == 6);

    // automatic crack planes are tried after each converged solve
    const fe2::XfemPatch patch{};
    CHECK(patch.checkpoint().plane_activation == fe2::PlaneActivation::after_solve);
    CHECK(patch.options().vtk == fe2::VtkOptions{});
}

TEST_CASE("a VTK group reaches the continuum local model as one value")
{
    fe2::Coordinator coordinator;
    coordinator.add(rest_ends());
    coordinator.build(fe2::LocalSpec{0.20, 0.20, 2, 2, 4});

    fe2::ContinuumLocal<> local{coordinator.domains()[0], 30.0, "."};
    const fe2::VtkOptions sparse{.interval = 0,
                                 .level = fall_n::io::vtk::OutputLevel::minimal,
                                 .crack_filter = fall_n::io::vtk::CrackFilter::visible,
                                 .point_fields = fall_n::io::vtk::FieldSet::damage,
                                 .placement = fall_n::io::vtk::Placement::current,
                                 .volume_fields = false};
    local.set_output(sparse);
    CHECK(local.options().vtk == sparse);
}

TEST_CASE("the default materials are the Ko-Bathe concrete and the steel the local model used")
{
    // G_f 0.06 N/mm, t_p from the fit of the law, l_b 100 mm, stabilized cracks, the secant
    // tangent and the default options of the law
    const fall_n::rc::detail::KoBatheConcrete concrete{.fc_MPa = 30.0};
    CHECK(!concrete.ft_ratio.has_value());
    CHECK(concrete.Gf_Nmm == 0.06);
    CHECK(concrete.lb_mm == 100.0);
    CHECK(concrete.tangent == fall_n::mat::Tangent::secant);
    const auto stabilized = fall_n::mat::CrackStabilization::stabilized_default();
    CHECK(concrete.stabilization.eta_N == stabilized.eta_N);
    CHECK(concrete.stabilization.eta_S == stabilized.eta_S);
    CHECK(concrete.stabilization.smooth_closure == stabilized.smooth_closure);

    // E_s 200000 MPa, f_y 420 MPa, b 0.01, the curvature parameters 20, 18.5 and 0.15, and no
    // isotropic hardening
    const auto& steel = fall_n::rc::detail::local_steel;
    CHECK(steel.E == 200000.0);
    CHECK(steel.fy == 420.0);
    CHECK(steel.b == 0.01);
    CHECK(steel.R0 == 20.0);
    CHECK(steel.cR1 == 18.5);
    CHECK(steel.cR2 == 0.15);
    CHECK(steel.a1 == 0.0);
    CHECK(steel.a2 == 1.0);
}

TEST_CASE("a copy of a material prototype keeps a history of its own")
{
    const auto prototype = fall_n::rc::detail::make_steel();
    auto yielded = prototype;
    const auto untouched = prototype;

    // five times the yield strain, then back to zero strain
    fall_n::mat::Strain<1> strain;
    strain.set_components(5.0 * 420.0 / 200000.0);
    yielded.commit(strain);
    strain.set_components(0.0);

    // the yielded copy unloads to a residual stress; the prototype and the other copy are virgin
    CHECK(std::abs(yielded.stress(strain).components()) > 100.0);
    CHECK(std::abs(prototype.stress(strain).components()) < 1.0e-12);
    CHECK(std::abs(untouched.stress(strain).components()) < 1.0e-12);
}
