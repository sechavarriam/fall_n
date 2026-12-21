// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests for the XFEM patch local model of fe2: curvature signs, mesh bias and crack planes.

#include <fall_n/fe2/PatchSpec.hh>
#include <fall_n/fe2/XfemPatch.hh>
#include <fall_n/Error.hh>

#include <petsc.h>
#include <vtkCellData.h>
#include <vtkDataArray.h>
#include <vtkNew.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

#include <cmath>
#include <filesystem>
#include <vector>

namespace {

fall_n::fe2::PatchSpec make_patch()
{
    fall_n::fe2::PatchSpec patch{};
    patch.site = 2;
    patch.length_m = 0.10;
    patch.width_m = 0.20;
    patch.depth_m = 0.20;
    patch.nx = 1;
    patch.ny = 1;
    patch.nz = 2;
    return patch;
}

// Sample of the patch with a curvature κ_y and an axial translation of the loaded face.
fall_n::fe2::SiteSample make_sample(std::size_t index, double curvature_y, double axial_translation)
{
    fall_n::fe2::SiteSample sample{};
    sample.index = index;
    sample.time = 0.01 * static_cast<double>(index);
    sample.physical_time = sample.time;
    sample.curvature_y = curvature_y;
    sample.top_translation = Eigen::Vector3d{0.0, 0.0, axial_translation};
    return sample;
}

} // namespace

TEST_CASE("prism axes preserve the beam-section curvature signs")
{
    const double eps = fall_n::fe2::XfemPatch::prism_strain(0.001, 0.010, -0.004, 0.25, -0.10);
    CHECK(std::abs(eps - 0.0039) < 1.0e-14);

    // A positive beam kappa_y extends the positive prism-x fibres.
    const double u_plus =
        fall_n::fe2::XfemPatch::top_displacement(0.002, 3.0, 0.010, 0.0, 0.25, 0.0);
    const double u_minus =
        fall_n::fe2::XfemPatch::top_displacement(0.002, 3.0, 0.010, 0.0, -0.25, 0.0);
    CHECK(u_plus > u_minus);
}

TEST_CASE("local curvature sign probe")
{
    const auto patch = make_patch();
    fall_n::fe2::XfemPatch adapter;
    const bool initialized = adapter.initialize(patch);
    fall_n::fe2::SiteSample sample{};
    sample.site = patch.site;
    sample.index = 1;
    sample.time = 0.01;
    sample.physical_time = 0.01;
    sample.z_over_l = patch.crack_z_over_l;
    sample.curvature_y = 1.0e-5;
    sample.top_translation = Eigen::Vector3d{0.0, 0.0, 0.0};

    const bool boundary_ok = initialized && adapter.apply_sample(sample);
    const auto step = boundary_ok ? adapter.solve_sample(sample) : fall_n::fe2::PatchReport{};
    const auto response = adapter.response();

    // The probe converges and exports a moment response.
    CHECK((initialized && boundary_ok && step.converged));
    CHECK((response.is_valid() && response.resultants.size() > 1));
    // Positive kappa_y gives a positive homogenized M_y and flexural secant stiffness.
    CHECK((response.resultants.size() > 1 && response.resultants(1) > 0.0));
    CHECK((response.tangent.rows() > 1 && response.tangent.cols() > 1 &&
           response.tangent(1, 1) > 0.0));
}

TEST_CASE("macro-inferred crack position and both-end bias")
{
    fall_n::fe2::PatchSpec biased_patch = make_patch();
    biased_patch.nz = 6;
    biased_patch.length_m = 0.60;
    biased_patch.crack_z_over_l = 0.18;
    biased_patch.bias_power = 2.0;
    biased_patch.bias_end = fall_n::mesh::BiasEnd::both;

    fall_n::fe2::XfemPatch adapter;
    const bool ok = adapter.initialize(biased_patch);

    CHECK(ok);
    CHECK(adapter.bias_end() == fall_n::mesh::BiasEnd::both);
    // The crack bias is the default mesh bias.
    CHECK(adapter.refined_end() == fall_n::mesh::BiasEnd::both);
    CHECK(std::abs(adapter.bias_power() - 2.0) < 1.0e-14);
    CHECK(std::abs(adapter.adjusted_crack_z() - 0.18) < 1.0e-12);
    const auto* grid = adapter.grid();
    CHECK(grid != nullptr);
    if (grid != nullptr && grid->z_coordinates.size() >= 5) {
        // Both-end bias refines the fixed-end and loaded-end sides of the patch.
        const auto& z = grid->z_coordinates;
        const double first = z[1] - z[0];
        const double middle = z[z.size() / 2] - z[z.size() / 2 - 1];
        const double last = z.back() - z[z.size() - 2];
        CHECK(first < middle);
        CHECK(last < middle);
    }
}

TEST_CASE("mesh refinement bias independent of the crack site")
{
    fall_n::fe2::PatchSpec refined_patch = make_patch();
    refined_patch.nz = 6;
    refined_patch.length_m = 0.60;
    refined_patch.crack_z_over_l = 0.10;
    refined_patch.bias_end = fall_n::mesh::BiasEnd::z_min;
    refined_patch.graded_end = fall_n::mesh::BiasEnd::both;

    fall_n::fe2::XfemPatch adapter;
    const bool ok = adapter.initialize(refined_patch);

    CHECK(ok);
    // The crack-side label is kept and the explicit mesh refinement is stored.
    CHECK(adapter.bias_end() == fall_n::mesh::BiasEnd::z_min);
    CHECK(adapter.refined_end() == fall_n::mesh::BiasEnd::both);
    const auto* grid = adapter.grid();
    CHECK(grid != nullptr);
    if (grid != nullptr && grid->z_coordinates.size() >= 5) {
        // The refinement resolves the fixed-end and loaded-end sides.
        const auto& z = grid->z_coordinates;
        const double first = z[1] - z[0];
        const double middle = z[z.size() / 2] - z[z.size() / 2 - 1];
        const double last = z.back() - z[z.size() - 2];
        CHECK(first < middle);
        CHECK(last < middle);
    }
}

TEST_CASE("prescribed arbitrary crack planes")
{
    fall_n::fe2::PatchSpec prescribed_patch = make_patch();
    prescribed_patch.nz = 3;
    prescribed_patch.length_m = 0.30;
    prescribed_patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::prescribed;
    prescribed_patch.crack_planes.push_back(
        fall_n::fe2::PlaneSpec{.point = {0.0, 0.0, 0.11},
                               .normal = {0.20, 0.35, 1.0},
                               .id = 10,
                               .sequence = 2,
                               .source = fall_n::xfem::PlaneSource::prescribed,
                               .activation_step = 4,
                               .activation_time = 0.125,
                               .criterion = 0.0,
                               .active = true});

    fall_n::fe2::XfemPatch adapter;
    const bool ok = adapter.initialize(prescribed_patch);

    CHECK(ok);
    // The active plane is counted and keeps its id and sequence metadata.
    CHECK(adapter.num_active_planes() == 1);
    CHECK(adapter.last_plane_id() == 10);
    const auto& records = adapter.plane_records();
    CHECK((!records.empty() && records.front().plane == 10 && records.front().sequence == 2 &&
           records.front().source == fall_n::xfem::PlaneSource::prescribed));
}

TEST_CASE("hybrid mode activates an automatic plane after an accepted step")
{
    fall_n::fe2::PatchSpec hybrid_patch = make_patch();
    hybrid_patch.nz = 3;
    hybrid_patch.length_m = 0.30;
    hybrid_patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::hybrid;
    hybrid_patch.automatic_planes.max_count = 1;
    hybrid_patch.automatic_planes.onset_multiplier = 0.0;
    hybrid_patch.automatic_planes.min_angle_deg = 5.0;
    hybrid_patch.automatic_planes.min_spacing_factor = 0.0;
    hybrid_patch.crack_planes.push_back(
        fall_n::fe2::PlaneSpec{.point = {0.0, 0.0, 0.08},
                               .normal = {1.0, 0.0, 0.0},
                               .id = 10,
                               .sequence = 2,
                               .source = fall_n::xfem::PlaneSource::prescribed,
                               .active = true});

    fall_n::fe2::XfemPatch adapter;
    const bool initialized = adapter.initialize(hybrid_patch);
    fall_n::fe2::SiteSample sample{};
    sample.site = hybrid_patch.site;
    sample.index = 12;
    sample.time = 0.20;
    sample.physical_time = 0.20;
    sample.z_over_l = hybrid_patch.crack_z_over_l;
    // below the cohesive strength of the prescribed plane
    sample.top_translation = Eigen::Vector3d{0.0, 0.0, 1.0e-5};

    const bool boundary_ok = initialized && adapter.apply_sample(sample);
    const auto step = boundary_ok ? adapter.solve_sample(sample) : fall_n::fe2::PatchReport{};

    bool saw_auto_plane = false;
    for (const auto& record : adapter.plane_records()) {
        saw_auto_plane = saw_auto_plane || (record.source == fall_n::xfem::PlaneSource::automatic &&
                                            record.activation_step == 12 &&
                                            std::abs(record.activation_time - 0.20) < 1.0e-14);
    }
    // The step converges before the automatic activation.
    CHECK((initialized && boundary_ok && step.converged));
    CHECK(adapter.num_active_planes() == 2);
    // The automatic activation records its step and time.
    CHECK(saw_auto_plane);
}

TEST_CASE("automatic mode stays solvable after the first activation")
{
    // With an empty crack-plane list the adapter seeds an inactive placeholder
    // plane. An inactive plane cuts no element and enriches no node, while the
    // per-node enriched DOF count is sized from the total plane count. Unless the
    // rebuild accounts for this, every enriched node owns a 3-DOF block that no
    // element assembles, leaving identically zero rows in the Jacobian.
    fall_n::fe2::PatchSpec auto_patch = make_patch();
    auto_patch.nz = 3;
    auto_patch.length_m = 0.30;
    auto_patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;
    auto_patch.automatic_planes.max_count = 1;
    auto_patch.automatic_planes.onset_multiplier = 0.0;
    auto_patch.automatic_planes.min_angle_deg = 5.0;
    auto_patch.automatic_planes.min_spacing_factor = 0.0;

    fall_n::fe2::XfemPatch adapter;
    const bool initialized = adapter.initialize(auto_patch);

    const auto step_at = [&](int index, double time, double uz) {
        fall_n::fe2::SiteSample sample{};
        sample.site = auto_patch.site;
        sample.index = index;
        sample.time = time;
        sample.physical_time = time;
        sample.z_over_l = auto_patch.crack_z_over_l;
        sample.top_translation = Eigen::Vector3d{0.0, 0.0, uz};
        if (!adapter.apply_sample(sample)) {
            return fall_n::fe2::PatchReport{};
        }
        return adapter.solve_sample(sample);
    };

    const auto first = initialized ? step_at(12, 0.20, 1.0e-4) : fall_n::fe2::PatchReport{};
    // The first step converges and activates a plane.
    CHECK((initialized && first.converged));
    CHECK(adapter.num_active_planes() >= 1);

    // Solve once more on the model rebuilt around the activated automatic plane.
    const auto second = step_at(13, 0.21, 1.05e-4);
    CHECK(second.converged);
}

TEST_CASE("the default cohesive fracture energy is that of concrete in MN and m")
{
    const fall_n::fe2::XfemPatchOptions options{};
    // 0.10 N/mm = 1.0e-4 MN/m
    CHECK(options.cohesive.fracture_energy == doctest::Approx(1.0e-4));
    // linear softening ends at δ_f = 2 G_f / f_t, about 0.067 mm
    const double final_opening =
        2.0 * options.cohesive.fracture_energy / options.cohesive.tensile_strength;
    CHECK(final_opening == doctest::Approx(6.6667e-5).epsilon(1.0e-4));
}

// The patch imposes the rotation L κ of its loaded face from the curvatures, so a boundary
// sample has no rotation fields of its own.
template <typename Sample>
concept HasRotationFields = requires(const Sample& sample) { sample.rotation_y; } ||
                            requires(const Sample& sample) { sample.rotation_z; } ||
                            requires(const Sample& sample) { sample.top_rotation; };
static_assert(!HasRotationFields<fall_n::fe2::SiteSample>);

// A patch specification holds only what the patch reads or writes.
template <typename Spec>
concept HasUnreadFields = requires(const Spec& spec) { spec.boundary_mode; } ||
                          requires(const Spec& spec) { spec.z_over_l; } ||
                          requires(const Spec& spec) { spec.warm_start_required; } ||
                          requires(const Spec& spec) { spec.output.section_point; } ||
                          requires(const Spec& spec) { spec.output.xi; };
static_assert(!HasUnreadFields<fall_n::fe2::PatchSpec>);

TEST_CASE("solve_sample solves the sample it is given")
{
    auto patch = make_patch();
    patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;

    // a patch solved at one sample, then asked for another one without apply_sample
    fall_n::fe2::XfemPatch moved;
    REQUIRE(moved.initialize(patch));
    const auto first = make_sample(1, 1.0e-5, 0.0);
    REQUIRE(moved.apply_sample(first));
    REQUIRE(moved.solve_sample(first).converged);
    const auto second = make_sample(2, 3.0e-5, 0.0);
    REQUIRE(moved.solve_sample(second).converged);

    // a patch solved at the second sample directly
    fall_n::fe2::XfemPatch direct;
    REQUIRE(direct.initialize(patch));
    REQUIRE(direct.apply_sample(second));
    REQUIRE(direct.solve_sample(second).converged);

    CHECK(moved.last_sample().curvature_y == second.curvature_y);
    CHECK(moved.response().strain_ref(1) == doctest::Approx(3.0e-5));
    CHECK(moved.response().resultants(1) ==
          doctest::Approx(direct.response().resultants(1)).epsilon(1.0e-8));
}

TEST_CASE("a checkpoint taken before a plane activation is refused")
{
    fall_n::fe2::PatchSpec auto_patch = make_patch();
    auto_patch.nz = 3;
    auto_patch.length_m = 0.30;
    auto_patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;
    auto_patch.automatic_planes.max_count = 1;
    auto_patch.automatic_planes.onset_multiplier = 0.0;
    auto_patch.automatic_planes.min_angle_deg = 5.0;
    auto_patch.automatic_planes.min_spacing_factor = 0.0;

    fall_n::fe2::XfemPatch adapter;
    REQUIRE(adapter.initialize(auto_patch));
    const auto sample = make_sample(12, 0.0, 1.0e-4);
    REQUIRE(adapter.apply_sample(sample));
    const auto before = adapter.checkpoint();
    REQUIRE(adapter.solve_sample(sample).converged);
    REQUIRE(adapter.num_active_planes() == 1);

    // The activation rebuilt the domain and renumbered the DOFs, so the model part of the
    // checkpoint cannot be put back.
    bool refused = false;
    try {
        adapter.restore(before);
    } catch (const fall_n::Error& error) {
        refused = error.kind() == fall_n::ErrorKind::unsupported;
    }
    CHECK(refused);

    // the patch is left as it was and goes on solving
    CHECK(adapter.num_active_planes() == 1);
    const auto next = make_sample(13, 0.0, 1.05e-4);
    REQUIRE(adapter.apply_sample(next));
    CHECK(adapter.solve_sample(next).converged);

    // a checkpoint of the rebuilt model is put back
    const auto after = adapter.checkpoint();
    adapter.restore(after);
    CHECK(adapter.num_active_planes() == 1);
}

TEST_CASE("a model checkpoint is refused by a patch without that model")
{
    auto patch = make_patch();
    patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;

    fall_n::fe2::XfemPatch solved;
    REQUIRE(solved.initialize(patch));
    const auto sample = make_sample(1, 2.0e-5, 1.0e-6);
    REQUIRE(solved.apply_sample(sample));
    REQUIRE(solved.solve_sample(sample).converged);
    const auto checkpoint = solved.checkpoint();
    REQUIRE(checkpoint.model.has_value());

    // The displacements and cohesive histories of the checkpoint belong to the domain of the
    // other patch, so they cannot be put back here.
    fall_n::fe2::XfemPatch fresh;
    bool refused = false;
    try {
        fresh.restore(checkpoint);
    } catch (const fall_n::Error& error) {
        refused = error.kind() == fall_n::ErrorKind::unsupported;
    }
    CHECK(refused);
    CHECK(fresh.num_nodes() == 0);
}

TEST_CASE("a built patch is built again with another mesh and solves")
{
    auto patch = make_patch();
    patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;
    fall_n::fe2::XfemPatch adapter;
    REQUIRE(adapter.initialize(patch));
    const auto coarse_nodes = adapter.num_nodes();

    patch.nz = 4;
    REQUIRE(adapter.initialize(patch));
    CHECK(adapter.num_nodes() > coarse_nodes);
    CHECK(adapter.num_initializations() == 2);
    const auto sample = make_sample(1, 1.0e-5, 0.0);
    REQUIRE(adapter.apply_sample(sample));
    CHECK(adapter.solve_sample(sample).converged);
}

TEST_CASE("a seed plane on a node level moves to the middle of the next cell")
{
    // uniform mesh: half a cell up
    fall_n::fe2::PatchSpec uniform = make_patch();
    uniform.nz = 4;
    uniform.length_m = 0.40;
    uniform.crack_z_over_l = 0.5;
    fall_n::fe2::XfemPatch uniform_adapter;
    REQUIRE(uniform_adapter.initialize(uniform));
    CHECK(uniform_adapter.adjusted_crack_z() == doctest::Approx(0.625));

    // graded mesh: the node levels are not at k/nz
    fall_n::fe2::PatchSpec graded = uniform;
    graded.bias_power = 2.0;
    graded.bias_end = fall_n::mesh::BiasEnd::z_min;
    fall_n::fe2::XfemPatch level_source;
    REQUIRE(level_source.initialize(graded));
    REQUIRE(level_source.grid() != nullptr);
    const auto levels = level_source.grid()->z_coordinates;
    REQUIRE(levels.size() == 5);
    const double level_ratio = levels[1] / graded.length_m;
    REQUIRE(std::abs(level_ratio * 4.0 - std::round(level_ratio * 4.0)) > 1.0e-3);

    graded.crack_z_over_l = level_ratio;
    fall_n::fe2::XfemPatch graded_adapter;
    REQUIRE(graded_adapter.initialize(graded));
    const double ratio = graded_adapter.adjusted_crack_z();
    CHECK(ratio == doctest::Approx(0.5 * (levels[1] + levels[2]) / graded.length_m));
    for (const double level : levels) {
        CHECK(std::abs(ratio * graded.length_m - level) > 1.0e-6);
    }
}

TEST_CASE("the VTK report counts the visible cracks and the minimal level writes the mesh only")
{
    // single mode: the seed plane is active, and an axial elongation opens it
    const auto patch = make_patch();
    fall_n::fe2::XfemPatch adapter;
    REQUIRE(adapter.initialize(patch));
    const auto sample = make_sample(1, 0.0, 1.0e-5);
    REQUIRE(adapter.apply_sample(sample));
    REQUIRE(adapter.solve_sample(sample).converged);
    const auto dir = fall_n::test::out_dir("fe2.xfem_patch");

    const auto all = adapter.write_output(dir / "all", 0.0, 1, 0.0);
    REQUIRE(all.written);
    REQUIRE(all.num_cracks > 0);
    CHECK(all.num_visible > 0);
    CHECK(all.num_visible <= all.num_cracks);
    // no opening reaches one length unit
    const auto none = adapter.write_output(dir / "none", 0.0, 2, 1.0);
    REQUIRE(none.written);
    CHECK(none.num_visible == 0);

    fall_n::fe2::VtkOptions vtk{};
    vtk.level = fall_n::io::vtk::OutputLevel::minimal;
    adapter.set_output(vtk);
    const auto minimal = adapter.write_output(dir / "minimal", 0.0, 3, 0.0);
    REQUIRE(minimal.written);
    CHECK(std::filesystem::exists(minimal.mesh_path));
    CHECK(minimal.rebar_path.empty());
    CHECK(minimal.rebar_tubes_path.empty());
    CHECK(!std::filesystem::exists(dir / "minimal" / "managed_xfem_step_000003_rebar.vtu"));
    CHECK(!std::filesystem::exists(dir / "minimal" / "managed_xfem_step_000003_rebar_tubes.vtu"));

    // both configurations: the current mesh and points are reported with the current bars
    vtk.level = fall_n::io::vtk::OutputLevel::full;
    vtk.placement = fall_n::io::vtk::Placement::both;
    adapter.set_output(vtk);
    const auto both = adapter.write_output(dir / "both", 0.0, 4, 0.0);
    REQUIRE(both.written);
    CHECK(std::filesystem::exists(both.current_mesh_path));
    CHECK(std::filesystem::exists(both.current_gauss_path));
    CHECK(std::filesystem::exists(both.current_rebar_path));
}

TEST_CASE("the observation bars carry the strain imposed on the patch")
{
    // moment control: the solve updates the secant that sets the curvature from M_y
    fall_n::fe2::XfemPatchOptions options{};
    options.downscaling = fall_n::fe2::XfemPatchOptions::PatchDownscaling::bending_dual;
    auto patch = make_patch();
    patch.xfem_multiplane_mode = fall_n::fe2::PlaneMode::automatic;
    fall_n::fe2::XfemPatch adapter{options};
    REQUIRE(adapter.initialize(patch));
    auto sample = make_sample(1, 0.0, 0.0);
    sample.moment_y = 1.0e-4;
    REQUIRE(adapter.apply_sample(sample));
    REQUIRE(adapter.solve_sample(sample).converged);
    const double kappa_imposed = adapter.response().strain_ref(1);
    REQUIRE(kappa_imposed != 0.0);

    const auto snapshot =
        adapter.write_output(fall_n::test::out_dir("fe2.xfem_patch") / "bars", 0.0, 1, 0.0);
    REQUIRE(snapshot.written);
    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(snapshot.rebar_path.c_str());
    reader->Update();
    auto* strain = reader->GetOutput()->GetCellData()->GetArray("axial_strain");
    REQUIRE(strain != nullptr);
    REQUIRE(strain->GetNumberOfTuples() > 0);

    // bar 0 lies at x = −(b/2 − cover − d/2)
    const double x_bar =
        -(0.5 * patch.width_m - options.overlay.cover - 0.5 * options.overlay.diameter);
    CHECK(strain->GetTuple1(0) == doctest::Approx(kappa_imposed * x_bar).epsilon(1.0e-10));
}
