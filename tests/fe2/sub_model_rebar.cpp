// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// Tests SubModelSolver::solve_reinforced() on prismatic hex domains with embedded rebar lines.
//
// Checks the mixed hex + line domain builder, convergence and stiffening by the rebar,
// the reaction-based effective modulus, and the VTK Gauss-point export with crack fields.
// The VTK files are written to the system temporary directory and removed afterwards.

#include "tests/support/library.hh"

#include <cmath>
#include <filesystem>
#include <string>

#include <vtkFieldData.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkStringArray.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "doctest.h"
#include "paths.hh"

using namespace fall_n;

TEST_CASE("reinforced domain builder")
{
    mesh::BoxSpec spec{
        .width = 0.40,
        .height = 0.60,
        .length = 1.00,
        .num_cells_x = 2,
        .num_cells_y = 3,
        .num_cells_z = 4,
    };

    // 4 corner rebar bars at section corner positions
    rc::LongitudinalBars rebar;
    rebar.bars = {
        {-0.20, -0.30, 0.0005, 0.025, "Rebar"}, // corner (-w/2, -h/2)
        {0.20, -0.30, 0.0005, 0.025, "Rebar"},  // corner (+w/2, -h/2)
        {-0.20, 0.30, 0.0005, 0.025, "Rebar"},  // corner (-w/2, +h/2)
        {0.20, 0.30, 0.0005, 0.025, "Rebar"},   // corner (+w/2, +h/2)
    };

    auto result = rc::make_reinforced_box(spec, rebar);

    auto& domain = result.domain;
    auto& grid = result.grid;
    auto& range = result.bar_range;

    // Hex elements: 2*3*4 = 24
    const std::size_t num_hex =
        static_cast<std::size_t>(spec.num_cells_x * spec.num_cells_y * spec.num_cells_z);
    // Rebar elements: 4 bars * 4 z-segments = 16
    const std::size_t num_rebar = 4 * static_cast<std::size_t>(spec.num_cells_z);
    const std::size_t num_total = num_hex + num_rebar;

    CHECK(domain.num_cells() == num_total);
    CHECK(range.first == num_hex);
    CHECK(range.end == num_total);

    // Rebar elements are 2-node lines, hex elements have 8 nodes.
    CHECK(domain.cell(range.first).num_nodes() == 2);
    CHECK(domain.cell(0).num_nodes() == 8);

    // Grid metadata
    CHECK(grid.num_cells_x == spec.num_cells_x);
    CHECK(grid.num_cells_y == spec.num_cells_y);
    CHECK(grid.num_cells_z == spec.num_cells_z);

    // Nodes: hex (nx+1)(ny+1)(nz+1) = 60 + 4 bars × (nz+1) rebar = 80
    const std::size_t num_hex_nodes = 60;
    const std::size_t num_rebar_nodes = 4 * static_cast<std::size_t>(spec.num_cells_z + 1);
    CHECK(domain.num_nodes() == num_hex_nodes + num_rebar_nodes);
}

TEST_CASE("reinforced solve converges and is stiffer than unreinforced")
{
    mesh::BoxSpec spec{
        .width = 0.30,
        .height = 0.30,
        .length = 1.00,
        .num_cells_x = 2,
        .num_cells_y = 2,
        .num_cells_z = 4,
    };

    // Both cases go through solve_reinforced, so E_eff is reaction-based in both.
    constexpr double imposed_disp = 0.0001; // 0.1 mm → ε = 0.01%

    rc::LongitudinalBars no_rebar; // empty bar list
    auto unr_rd = rc::make_reinforced_box(spec, no_rebar);

    fe2::LocalDomain unr_sub;
    unr_sub.domain = std::move(unr_rd.domain);
    unr_sub.grid = std::move(unr_rd.grid);

    auto face_min = unr_sub.grid.face_nodes(mesh::BoxFace::z_min);
    auto face_max = unr_sub.grid.face_nodes(mesh::BoxFace::z_max);

    for (auto nid : face_min)
        unr_sub.bc_a.emplace_back(static_cast<std::size_t>(nid), Eigen::Vector3d{0.0, 0.0, 0.0});
    for (auto nid : face_max)
        unr_sub.bc_b.emplace_back(static_cast<std::size_t>(nid),
                                  Eigen::Vector3d{0.0, 0.0, imposed_disp});

    fe2::SubModelSolver solver(30.0); // f'c = 30 MPa
    fall_n::mat::MenegottoPintoParameters steel{200000.0, 420.0, 0.01};

    auto unr_result =
        solver.solve_reinforced(unr_sub, steel, unr_rd.bar_range, {}, spec.num_cells_z);

    REQUIRE(unr_result.converged);
    CHECK(unr_result.E_eff > 0.0);

    // ── Reinforced solve ────────────────────────────────────────────
    rc::LongitudinalBars rebar;
    rebar.bars = {
        {0.0, 0.0, 0.0002, 0.016, "Rebar"}, // center bar
    };

    auto reinforced = rc::make_reinforced_box(spec, rebar);

    fe2::LocalDomain rc_sub;
    rc_sub.domain = std::move(reinforced.domain);
    rc_sub.grid = std::move(reinforced.grid);
    rc_sub.rebar_range = reinforced.bar_range;
    rc_sub.rebar_embeddings = std::move(reinforced.embeddings);
    rc_sub.rebar_diameters = std::move(reinforced.diameters);

    face_min = rc_sub.grid.face_nodes(mesh::BoxFace::z_min);
    face_max = rc_sub.grid.face_nodes(mesh::BoxFace::z_max);

    // Append rebar face-end nodes to BC lists
    {
        const std::size_t rpb =
            static_cast<std::size_t>(rc_sub.grid.step * rc_sub.grid.num_cells_z + 1);
        for (std::size_t b = 0; b < rc_sub.rebar_diameters.size(); ++b) {
            face_min.push_back(rc_sub.rebar_embeddings[b * rpb].node);
            face_max.push_back(rc_sub.rebar_embeddings[b * rpb + rpb - 1].node);
        }
    }

    for (auto nid : face_min)
        rc_sub.bc_a.emplace_back(static_cast<std::size_t>(nid), Eigen::Vector3d{0.0, 0.0, 0.0});
    for (auto nid : face_max)
        rc_sub.bc_b.emplace_back(static_cast<std::size_t>(nid),
                                 Eigen::Vector3d{0.0, 0.0, imposed_disp});

    std::vector<double> rebar_areas = {0.0002};
    rc_sub.rebar_areas = rebar_areas;

    auto rc_result =
        solver.solve_reinforced(rc_sub, steel, reinforced.bar_range, rebar_areas, spec.num_cells_z);

    REQUIRE(rc_result.converged);
    CHECK(rc_result.E_eff > 0.0);

    INFO("unreinforced E_eff = " << unr_result.E_eff
                                 << " MPa, stress_zz = " << unr_result.avg_stress[2]
                                 << " MPa, strain_zz = " << unr_result.avg_strain[2]);
    INFO("reinforced E_eff = " << rc_result.E_eff << " MPa, stress_zz = " << rc_result.avg_stress[2]
                               << " MPa, strain_zz = " << rc_result.avg_strain[2]);

    // Concrete + rebar composite is stiffer than concrete alone.
    CHECK(rc_result.E_eff > unr_result.E_eff);

    // Sanity bounds: E_c ≈ 4700√30 ≈ 25700 MPa; with rule-of-mixtures and a small rebar
    // area the increase is modest.
    CHECK(unr_result.E_eff > 10000.0);
    CHECK(unr_result.E_eff < 50000.0);
    CHECK(rc_result.E_eff < unr_result.E_eff * 2.0);

    fe2::SubModelSolver explicit_alpha_solver(30.0);
    fe2::PenaltyOptions alpha_options;
    alpha_options.mode = fe2::PenaltyMode::explicit_alpha;
    alpha_options.alpha_penalty = 1.0e4 * 4700.0 * std::sqrt(30.0);
    explicit_alpha_solver.set_penalty(alpha_options);

    auto alpha_result = explicit_alpha_solver.solve_reinforced(rc_sub, steel, reinforced.bar_range,
                                                               rebar_areas, spec.num_cells_z);

    // An explicit penalty alpha converges and preserves the reinforced effective stiffness.
    REQUIRE(alpha_result.converged);
    CHECK(std::abs(alpha_result.E_eff - rc_result.E_eff) /
              std::max(1.0, std::abs(rc_result.E_eff)) <
          5.0e-2);
}

// Solve a reinforced sub-model under tension large enough to initiate cracking in the
// Ko-Bathe concrete model, write the VTK Gauss cloud, read it back, and check that the
// stress, strain and crack point-data arrays are present.
TEST_CASE("VTK Gauss-point export carries crack fields")
{
    mesh::BoxSpec spec{
        .width = 0.30,
        .height = 0.30,
        .length = 1.00,
        .num_cells_x = 2,
        .num_cells_y = 2,
        .num_cells_z = 4,
    };

    // One center rebar
    rc::LongitudinalBars rebar;
    rebar.bars = {{0.0, 0.0, 0.0002, 0.016, "Rebar"}};

    auto rd = rc::make_reinforced_box(spec, rebar);

    fe2::LocalDomain sub;
    sub.domain = std::move(rd.domain);
    sub.grid = std::move(rd.grid);
    sub.rebar_range = rd.bar_range;
    sub.rebar_embeddings = std::move(rd.embeddings);
    sub.rebar_diameters = std::move(rd.diameters);

    // Eccentric tension: linear profile eps(y) = eps_mean + kappa·y so the max-y edge
    // exceeds the cracking threshold (ft/Ee ≈ 5.6×10⁻⁵, edge reaches 1.2×10⁻⁴ = 2.1×
    // onset) while the min-y edge stays elastic. Cracking initiates locally and
    // propagates as a stable wedge. With the octahedral tau_o (Eq. 2b) a uniform tension
    // tie of this slenderness snaps back at first cracking (the band releases more
    // elastic energy than the section absorbs) and no plain-Newton continuation
    // traverses it at any step size; the eccentric case keeps committed cracked Gauss
    // points and VTK crack fields on a stable branch.
    constexpr double eps_mean = 7.5e-5;
    constexpr double kappa = 3.0e-4; // strain gradient per metre of y

    auto face_min = sub.grid.face_nodes(mesh::BoxFace::z_min);
    auto face_max = sub.grid.face_nodes(mesh::BoxFace::z_max);

    // Append rebar face-end nodes to BC lists
    {
        const std::size_t rpb = static_cast<std::size_t>(sub.grid.step * sub.grid.num_cells_z + 1);
        for (std::size_t b = 0; b < sub.rebar_diameters.size(); ++b) {
            face_min.push_back(sub.rebar_embeddings[b * rpb].node);
            face_max.push_back(sub.rebar_embeddings[b * rpb + rpb - 1].node);
        }
    }

    for (auto nid : face_min)
        sub.bc_a.emplace_back(static_cast<std::size_t>(nid), Eigen::Vector3d(0.0, 0.0, 0.0));

    // Structured grid ids follow nid = iz·NX·NY + iy·NX + ix, so iy (and its y) invert in
    // O(1). Rebar end nodes live past the structured range; the center bar sits at y = 0
    // and takes eps_mean directly.
    const int nxn = sub.grid.num_nodes_x();
    const int nyn = sub.grid.num_nodes_y();
    const PetscInt structured_total = sub.grid.num_nodes();
    for (auto nid : face_max) {
        double y = 0.0;
        if (nid < structured_total) {
            const int iy = (static_cast<int>(nid) % (nxn * nyn)) / nxn;
            y = sub.grid.y(iy);
        }
        const double dz = (eps_mean + kappa * y) * spec.length;
        sub.bc_b.emplace_back(static_cast<std::size_t>(nid), Eigen::Vector3d(0.0, 0.0, dz));
    }

    fe2::SubModelSolver solver(30.0);
    fall_n::mat::MenegottoPintoParameters steel{200000.0, 420.0, 0.01};
    std::vector<double> rebar_areas = {0.0002};
    sub.rebar_areas = rebar_areas;

    auto vtk_prefix = (fall_n::test::out_dir("fe2.sub_model_rebar") / "crack").string();

    auto result = solver.solve_reinforced(sub, steel, rd.bar_range, rebar_areas, spec.num_cells_z,
                                          vtk_prefix);

    CHECK(result.converged);

    // ── Gauss cloud VTU file exists and has content ─────────────────
    std::string gauss_path = vtk_prefix + "_gauss.vtu";
    CHECK(std::filesystem::exists(gauss_path));

    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(gauss_path.c_str());
    reader->Update();

    auto* grid = reader->GetOutput();
    REQUIRE(grid != nullptr);

    auto* pd = grid->GetPointData();
    const auto npts = grid->GetNumberOfPoints();

    // Gauss points: 2×2×2 per hex element, 16 hex → 128 QPs, plus truss QPs.
    INFO("gauss points = " << npts);
    CHECK(npts > 0);

    // ── Stress / strain tensor fields ───────────────────────────────
    CHECK(pd->GetArray("qp_stress_xx") != nullptr);
    CHECK(pd->GetArray("qp_strain_xx") != nullptr);
    CHECK(pd->GetArray("qp_stress_von_mises") != nullptr);

    // ── Crack fields (tension exceeds the crack threshold) ──────────
    auto* num_cracks = pd->GetArray("qp_num_cracks");
    CHECK(num_cracks != nullptr);

    if (num_cracks != nullptr) {
        // At least one Gauss point is cracked.
        int cracked_count = 0;
        for (vtkIdType i = 0; i < num_cracks->GetNumberOfTuples(); ++i) {
            if (num_cracks->GetComponent(i, 0) > 0.5)
                ++cracked_count;
        }
        INFO("cracked GPs = " << cracked_count << " / " << num_cracks->GetNumberOfTuples());
        CHECK(cracked_count > 0);
    }

    CHECK(pd->GetArray("qp_crack_normal_1") != nullptr);
    CHECK(pd->GetArray("qp_crack_strain_1") != nullptr);
    CHECK(pd->GetArray("qp_crack_closed_1") != nullptr);

    // ── Fracture history fields ─────────────────────────────────────
    CHECK(pd->GetArray("qp_sigma_o_peak") != nullptr);
    CHECK(pd->GetArray("qp_tau_o_peak") != nullptr);

    // ── Equivalent plastic strain ───────────────────────────────────
    CHECK(pd->GetArray("qp_equivalent_plastic_strain") != nullptr);

    // ── Schema id in the field data ─────────────────────────────────
    auto* schema = vtkStringArray::SafeDownCast(grid->GetFieldData()->GetAbstractArray("schema"));
    REQUIRE(schema != nullptr);
    CHECK(schema->GetValue(0) == "fall_n.vtk.model/1");

    // ── Mesh export ─────────────────────────────────────────────────
    std::string mesh_path = vtk_prefix + "_mesh.vtu";
    CHECK(std::filesystem::exists(mesh_path));

    // Remove the temporary files.
    std::filesystem::remove(gauss_path);
    std::filesystem::remove(mesh_path);
}
