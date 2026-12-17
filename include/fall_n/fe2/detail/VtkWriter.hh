#pragma once

/// \file
/// fe2::detail::VtkWriter, the VTK output of the continuum local model of a two-scale site: at
/// each snapshot the mesh and quadrature-point files of io::vtk::ModelExporter, the crack planes
/// as quadrilaterals, and the reinforcing bars as lines and as tubes with their bond-slip
/// fields, registered in four ParaView collections. File and array names are an output schema
/// (schema id io::vtk::local_schema_id for the crack and bar files). Formats after [vtkBook].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <petsc.h>

#include <fall_n/fe2/Coordinator.hh>
#include <fall_n/rc/BondSlip.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/vtk/cells.hh>
#include <fall_n/io/vtk/Legend.hh>
#include <fall_n/io/vtk/ModelExporter.hh>
#include <fall_n/xfem/PlaneLevelSet.hh>
#include <fall_n/mat/CrackRecord.hh>
#include <fall_n/io/vtk/OutputOptions.hh>

namespace fall_n::fe2::detail {

/// VTK writer of the continuum local model of one two-scale site.
///
/// Files of the snapshot of step n, with P = `<output_dir>/nlsub_<site_id>_step_<n>` and n
/// zero-padded to six digits:
/// - `P_mesh.vtu` and, with volume fields, `P_gauss.vtu`: mesh and quadrature-point cloud of
///   io::vtk::ModelExporter; with Placement::both also `P_current_mesh.vtu` and
///   `P_current_gauss.vtu` in current coordinates, which no collection lists.
/// - `P_cracks.vtu` and `P_cracks_visible.vtu`, as the CrackFilter selects, unless the
///   OutputLevel is minimal.
/// - `P_rebar.vtu` and `P_rebar_tubes.vtu` when the block has bars, unless the OutputLevel is
///   minimal.
/// Collections `<output_dir>/nlsub_<site_id>_{mesh,gauss,cracks,rebar}.pvd` list the snapshots;
/// finalize() writes them. The bar collection registers two files at each time, and so does
/// the crack collection with CrackFilter::both.
/// Known limitation: the PETSc return codes are not checked.
class VtkWriter {
    /// Collection of the mesh files; empty in a default-constructed writer.
    std::optional<io::vtk::PvdWriter> pvd_mesh_{};
    /// Collection of the quadrature-point files; empty in a default-constructed writer.
    std::optional<io::vtk::PvdWriter> pvd_gauss_{};
    /// Collection of the crack-plane files; empty in a default-constructed writer.
    std::optional<io::vtk::PvdWriter> pvd_cracks_{};
    /// Collection of the bar line and tube files; empty in a default-constructed writer.
    std::optional<io::vtk::PvdWriter> pvd_rebar_{};
    /// Directory of every file of the writer.
    std::string output_dir_{};
    /// Macro element that hosts the site, written in the arrays "parent_element_id".
    std::size_t parent_element_id_{0};
    /// Id of the site in the file names and the arrays "site_id".
    std::size_t site_id_{0};
    /// Output level: which files and arrays are written.
    io::vtk::OutputLevel profile_{io::vtk::OutputLevel::full};
    /// Which crack-plane files are written.
    io::vtk::CrackFilter crack_filter_mode_{io::vtk::CrackFilter::both};
    /// Quadrature-point arrays that ModelExporter writes.
    io::vtk::FieldSet gauss_field_profile_{
        io::vtk::FieldSet::full};
    /// Configuration in which mesh and quadrature points are placed.
    io::vtk::Placement placement_frame_{io::vtk::Placement::reference};
    /// Whether the continuum volume fields are written.
    ///
    /// False suppresses the projected material fields of the mesh and the quadrature-point
    /// file. The mesh geometry with its displacement, the crack planes and the bars are still
    /// written, enough to overlay and warp many sites at a fraction of the disk use.
    bool emit_volume_fields_{true};

    /// Whether volume fields are written: enabled and the output level is not minimal.
    [[nodiscard]] bool emits_volume_fields_() const noexcept
    {
        return emit_volume_fields_ &&
               profile_ != io::vtk::OutputLevel::minimal;
    }

    /// Bond-slip state of the tie of one bar node, per Cartesian component.
    struct BondSample {
        /// True when the node has a tie.
        bool valid{false};
        /// Gap g = u_b − Σ_a N_a u_a of the tie, global components [L].
        Eigen::Vector3d slip{Eigen::Vector3d::Zero()};
        /// Tie force f(g) of the bond law, per component [F].
        Eigen::Vector3d force{Eigen::Vector3d::Zero()};
        /// Tie stiffness df/dg of the bond law, per component [F/L].
        Eigen::Vector3d tangent{Eigen::Vector3d::Zero()};
    };

    /// Bond-slip state of a bar segment, the mean of the valid samples of its two end nodes.
    struct RebarBondSlipSegment {
        /// True when at least one end node has a tie.
        bool valid{false};
        /// Mean gap [L].
        Eigen::Vector3d slip{Eigen::Vector3d::Zero()};
        /// Mean tie force per component [F].
        Eigen::Vector3d force{Eigen::Vector3d::Zero()};
        /// Mean tie stiffness per component [F/L].
        Eigen::Vector3d tangent{Eigen::Vector3d::Zero()};
    };

    /// Path prefix `<output_dir>/nlsub_<site_id>_step_<n>` of the files of a snapshot.
    ///
    /// \param step_count  step number n, zero-padded to six digits [-]
    [[nodiscard]] std::string snapshot_prefix_(int step_count) const
    {
        return std::format("{}/nlsub_{}_step_{:06d}",
                           output_dir_,
                           site_id_,
                           step_count);
    }

    /// Writes one quadrilateral per crack of the records, centered at the record position.
    ///
    /// The quad is normal to the crack, with side 0.4 min(dx, dy, dz) of the nominal grid
    /// spacing and in-plane axes t₁ = n × e_x (n × e_y when |n_x| ≥ 0.9) and t₂ = n × t₁. Cracks
    /// with ‖n‖² < 10⁻²⁰ are skipped. A crack is visible when max(|opening|, |largest opening|)
    /// exceeds min_crack_opening. Cell data, one tuple per quad: "crack_strain" and
    /// "crack_strain_max" (opening and largest opening, a crack strain [-] for a smeared record
    /// and a normal jump [L] for an XFEM record), "crack_visible" (1 or 0), "crack_normal",
    /// "crack_strain_vector" (opening · n), the code "crack_state" (io::vtk::CrackState),
    /// "crack_plane_id" (the record's plane for crack 1, else 1; 2 and 3 for cracks 2 and 3),
    /// "crack_sequence_id" (the record's sequence, else the crack index),
    /// "crack_activation_step", "crack_activation_time", the code "crack_source"
    /// (xfem::PlaneSource), "site_id" and "parent_element_id". Point data "displacement" holds
    /// the record's displacement at the four corners. Field data: the legends of the two codes
    /// and the schema id.
    ///
    /// \param filename           path of the .vtu file
    /// \param sub                block, for its grid spacing
    /// \param cracks             crack records with positions (CrackReport::collect)
    /// \param min_crack_opening  visibility threshold, unit of the openings
    /// \param visible_only       true to skip the cracks that are not visible
    void write_crack_planes_vtu_(const std::string& filename,
                                 const LocalDomain& sub,
                                 const std::vector<mat::CrackRecord>& cracks,
                                 double min_crack_opening,
                                 bool visible_only) const
    {
        const double half = 0.4 * std::min({sub.grid.dx, sub.grid.dy, sub.grid.dz})
                          / 2.0;

        vtkNew<vtkPoints> pts;
        vtkNew<vtkUnstructuredGrid> grid;
        // The records of a smeared local model carry the crack strain of each
        // integration point, so the arrays are named after the strain.
        vtkNew<vtkDoubleArray> opening_arr;
        opening_arr->SetName("crack_strain");
        opening_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> opening_max_arr;
        opening_max_arr->SetName("crack_strain_max");
        opening_max_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> visible_arr;
        visible_arr->SetName("crack_visible");
        visible_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> normal_arr;
        normal_arr->SetName("crack_normal");
        normal_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> opening_vec_arr;
        opening_vec_arr->SetName("crack_strain_vector");
        opening_vec_arr->SetNumberOfComponents(3);

        auto state_arr = io::vtk::make_code_array("crack_state");

        vtkNew<vtkDoubleArray> plane_id_arr;
        plane_id_arr->SetName("crack_plane_id");
        plane_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> sequence_id_arr;
        sequence_id_arr->SetName("crack_sequence_id");
        sequence_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> activation_step_arr;
        activation_step_arr->SetName("crack_activation_step");
        activation_step_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> activation_time_arr;
        activation_time_arr->SetName("crack_activation_time");
        activation_time_arr->SetNumberOfComponents(1);

        auto source_arr = io::vtk::make_code_array("crack_source");

        vtkNew<vtkDoubleArray> site_arr;
        site_arr->SetName("site_id");
        site_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> parent_arr;
        parent_arr->SetName("parent_element_id");
        parent_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> disp_arr;
        disp_arr->SetName("displacement");
        disp_arr->SetNumberOfComponents(3);

        for (const auto& cr : cracks) {
            auto add_quad = [&](const Eigen::Vector3d& n_vec,
                                double opening,
                                double opening_max,
                                bool closed,
                                int plane_id,
                                int sequence_id,
                                int activation_step,
                                double activation_time,
                                int source_id) {
                if (n_vec.squaredNorm() < 1.0e-20) {
                    return;
                }
                const double visible_opening =
                    std::max(std::abs(opening), std::abs(opening_max));
                const bool visible = visible_opening > min_crack_opening;
                if (visible_only && !visible) {
                    return;
                }

                Eigen::Vector3d t1;
                if (std::abs(n_vec[0]) < 0.9) {
                    t1 = n_vec.cross(Eigen::Vector3d::UnitX()).normalized();
                } else {
                    t1 = n_vec.cross(Eigen::Vector3d::UnitY()).normalized();
                }
                const Eigen::Vector3d t2 = n_vec.cross(t1).normalized();

                const auto& c = cr.position;
                const Eigen::Vector3d corners[4] = {
                    c - half * t1 - half * t2,
                    c + half * t1 - half * t2,
                    c + half * t1 + half * t2,
                    c - half * t1 + half * t2,
                };

                vtkIdType ids[4];
                for (int k = 0; k < 4; ++k) {
                    ids[k] = pts->InsertNextPoint(
                        corners[k][0], corners[k][1], corners[k][2]);
                    disp_arr->InsertNextTuple3(cr.displacement[0],
                                               cr.displacement[1],
                                               cr.displacement[2]);
                }

                grid->InsertNextCell(VTK_QUAD, 4, ids);
                opening_arr->InsertNextValue(opening);
                opening_max_arr->InsertNextValue(opening_max);
                visible_arr->InsertNextValue(visible ? 1.0 : 0.0);
                normal_arr->InsertNextTuple3(n_vec[0], n_vec[1], n_vec[2]);
                const Eigen::Vector3d opening_vec = opening * n_vec;
                opening_vec_arr->InsertNextTuple3(
                    opening_vec[0], opening_vec[1], opening_vec[2]);
                io::vtk::push_code(state_arr.GetPointer(),
                                       closed ? io::vtk::CrackState::closed
                                              : io::vtk::CrackState::open);
                plane_id_arr->InsertNextValue(static_cast<double>(plane_id));
                sequence_id_arr->InsertNextValue(
                    static_cast<double>(sequence_id));
                activation_step_arr->InsertNextValue(
                    static_cast<double>(activation_step));
                activation_time_arr->InsertNextValue(activation_time);
                source_arr->InsertNextValue(source_id);
                site_arr->InsertNextValue(static_cast<double>(site_id_));
                parent_arr->InsertNextValue(
                    static_cast<double>(parent_element_id_));
            };

            if (cr.num_cracks >= 1) {
                add_quad(cr.normal_1,
                         cr.opening_1,
                         cr.opening_max_1,
                         cr.closed_1,
                         cr.plane > 0 ? cr.plane : 1,
                         cr.sequence > 0 ? cr.sequence : 1,
                         cr.activation_step,
                         cr.activation_time,
                         cr.source);
            }
            if (cr.num_cracks >= 2) {
                add_quad(cr.normal_2,
                         cr.opening_2,
                         cr.opening_max_2,
                         cr.closed_2,
                         2,
                         cr.sequence > 0 ? cr.sequence : 2,
                         cr.activation_step,
                         cr.activation_time,
                         cr.source);
            }
            if (cr.num_cracks >= 3) {
                add_quad(cr.normal_3,
                         cr.opening_3,
                         cr.opening_max_3,
                         cr.closed_3,
                         3,
                         cr.sequence > 0 ? cr.sequence : 3,
                         cr.activation_step,
                         cr.activation_time,
                         cr.source);
            }
        }

        grid->SetPoints(pts);
        grid->GetCellData()->AddArray(opening_arr);
        grid->GetCellData()->AddArray(opening_max_arr);
        grid->GetCellData()->AddArray(visible_arr);
        grid->GetCellData()->AddArray(normal_arr);
        grid->GetCellData()->AddArray(opening_vec_arr);
        grid->GetCellData()->AddArray(state_arr);
        grid->GetCellData()->AddArray(plane_id_arr);
        grid->GetCellData()->AddArray(sequence_id_arr);
        grid->GetCellData()->AddArray(activation_step_arr);
        grid->GetCellData()->AddArray(activation_time_arr);
        grid->GetCellData()->AddArray(source_arr);
        grid->GetCellData()->AddArray(site_arr);
        grid->GetCellData()->AddArray(parent_arr);
        grid->GetPointData()->AddArray(disp_arr);
        grid->GetPointData()->SetActiveVectors("displacement");
        io::vtk::add_legend<io::vtk::CrackState>(
            grid->GetFieldData(), "crack_state");
        // crack_source stores the ordinal of xfem::PlaneSource; records of
        // smeared local models keep the first one, unspecified.
        io::vtk::add_legend<xfem::PlaneSource>(
            grid->GetFieldData(), "crack_source");
        io::vtk::add_schema(grid->GetFieldData(),
                                io::vtk::local_schema_id);
        io::vtk::write_grid(grid, filename);
    }

    /// Writes the bar cells of the block as VTK line cells.
    ///
    /// Point data "displacement": total displacement u_free + u_imposed of each bar node [L].
    /// Cell data, one tuple per bar cell: "axial_stress" [F/L²] and "axial_strain" [-] (first
    /// component at the first field point of the cell, 0 when absent), "bar_area" [L²],
    /// "tube_radius" (half the bar diameter, 0 when unknown) [L], "steel_stress_ratio" (see the
    /// deviation below) [-] and "bar_id" [-]. Field data: the schema id. Writes nothing when the
    /// block has no bars.
    ///
    /// \tparam ModelT  model with dm(), prescribed(), domain() and elements(), whose fields(Vec)
    ///                 return stress and strain per field point
    /// \param filename      path of the .vtu file
    /// \param model         local model
    /// \param displacement  global solver vector of the free displacements [L], not owned
    /// \param sub           block with the bar cell range, areas and diameters
    /// \pre the bar cells are stored bar by bar, sub.grid.num_cells_z cells per bar, so that
    ///      cell k of the range belongs to bar k / num_cells_z, and rebar_areas has one entry
    ///      per bar (not checked)
    template <typename ModelT>
    void write_rebar_vtu_(const std::string& filename,
                          ModelT& model,
                          Vec displacement,
                          const LocalDomain& sub) const
    {
        if (!sub.has_rebar()) {
            return;
        }

        DM dm = model.dm();
        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        DMGlobalToLocal(dm, displacement, INSERT_VALUES, u_local);
        VecAXPY(u_local, 1.0, model.prescribed());

        const PetscScalar* u_arr;
        VecGetArrayRead(u_local, &u_arr);

        auto& domain = model.domain();

        vtkNew<vtkPoints> pts;
        vtkNew<vtkUnstructuredGrid> grid;

        vtkNew<vtkDoubleArray> disp_arr;
        disp_arr->SetName("displacement");
        disp_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> stress_arr;
        stress_arr->SetName("axial_stress");
        stress_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> area_arr;
        area_arr->SetName("bar_area");
        area_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> tube_rad_arr;
        tube_rad_arr->SetName("tube_radius");
        tube_rad_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> strain_arr;
        strain_arr->SetName("axial_strain");
        strain_arr->SetNumberOfComponents(1);

        // |σ| / 420, see the deviation at its computation.
        vtkNew<vtkDoubleArray> steel_stress_ratio_arr;
        steel_stress_ratio_arr->SetName("steel_stress_ratio");
        steel_stress_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bar_id_arr;
        bar_id_arr->SetName("bar_id");
        bar_id_arr->SetNumberOfComponents(1);

        const int nz = sub.grid.num_cells_z;
        std::size_t bar_idx = 0;
        for (std::size_t i = sub.rebar_range.first;
             i < sub.rebar_range.end;
             ++i, ++bar_idx)
        {
            auto& geom = domain.cells()[i];
            const std::size_t nn = geom.num_nodes();
            const double area =
                sub.rebar_areas[bar_idx / static_cast<std::size_t>(nz)];

            std::vector<vtkIdType> local_perm(nn);
            const std::size_t vtk_nn =
                io::vtk::node_ordering_into(1, nn, local_perm.data());
            std::vector<vtkIdType> ids(vtk_nn);
            for (std::size_t vtk_k = 0; vtk_k < vtk_nn; ++vtk_k) {
                auto& nd = domain.node(
                    geom.node_id(static_cast<std::size_t>(local_perm[vtk_k])));
                ids[vtk_k] = pts->InsertNextPoint(
                    nd.coord(0), nd.coord(1), nd.coord(2));

                Eigen::Vector3d disp = Eigen::Vector3d::Zero();
                for (std::size_t d = 0; d < 3; ++d) {
                    disp[d] = u_arr[nd.dofs()[d]];
                }
                disp_arr->InsertNextTuple3(disp[0], disp[1], disp[2]);
            }

            grid->InsertNextCell(
                io::vtk::cell_type(1, vtk_nn),
                static_cast<vtkIdType>(vtk_nn),
                ids.data());
            area_arr->InsertNextValue(area);

            auto& elem = model.elements()[i];
            auto gf = elem.fields(u_local);
            double axial_sigma = 0.0;
            if (!gf.empty() && !gf[0].stress.empty()) {
                axial_sigma = gf[0].stress[0];
            }
            stress_arr->InsertNextValue(axial_sigma);

            double diam = 0.0;
            const std::size_t bar_b =
                bar_idx / static_cast<std::size_t>(nz);
            if (bar_b < sub.rebar_diameters.size()) {
                diam = sub.rebar_diameters[bar_b];
            }
            tube_rad_arr->InsertNextValue(diam / 2.0);

            double axial_eps = 0.0;
            if (!gf.empty() && !gf[0].strain.empty()) {
                axial_eps = gf[0].strain[0];
            }
            strain_arr->InsertNextValue(axial_eps);

            // Deviation from the yield ratio |σ|/f_y: the writer does not receive the bar law,
            // so it divides by a fixed 420, the nominal yield stress in MPa of Grade 420 bars.
            // The ratio is a yield ratio only for f_y = 420 MPa with stresses in MPa.
            constexpr double fy = 420.0;
            steel_stress_ratio_arr->InsertNextValue(
                std::abs(axial_sigma) / std::max(1.0, fy));
            bar_id_arr->InsertNextValue(
                static_cast<double>(bar_idx / static_cast<std::size_t>(nz)));
        }

        VecRestoreArrayRead(u_local, &u_arr);
        DMRestoreLocalVector(dm, &u_local);

        grid->SetPoints(pts);
        if (disp_arr->GetNumberOfTuples() > 0) {
            grid->GetPointData()->AddArray(disp_arr);
            grid->GetPointData()->SetActiveVectors("displacement");
        }
        if (stress_arr->GetNumberOfTuples() > 0) {
            grid->GetCellData()->AddArray(stress_arr);
            grid->GetCellData()->AddArray(area_arr);
            grid->GetCellData()->AddArray(tube_rad_arr);
            grid->GetCellData()->AddArray(strain_arr);
            grid->GetCellData()->AddArray(steel_stress_ratio_arr);
            grid->GetCellData()->AddArray(bar_id_arr);
        }
        io::vtk::add_schema(grid->GetFieldData(),
                                io::vtk::local_schema_id);
        io::vtk::write_grid(grid, filename);
    }

    /// Writes each bar segment as a ten-sided tube with the bar fields and the bond-slip fields.
    ///
    /// A segment joins two consecutive nodes of a bar cell in VTK order; its tube has radius
    /// diameter/2 and ten quadrilateral faces, and segments with length ≤ 10⁻¹⁴ or radius ≤ 0
    /// are skipped, so bars without a diameter do not appear. The bond state of a node is the
    /// tie whose bar_id is the node's DMPlex point: the gap g, and per component the force and
    /// stiffness of penalty_law at g with penalty stiffness α; a segment takes the mean of its
    /// valid end samples (RebarBondSlipSegment). With e the unit axis of the segment, s the
    /// mean gap, f the mean force and k the mean stiffness per component, the cell data are,
    /// besides those of write_rebar_vtu_: "bond_slip" |s| [L], "bond_slip_axial" s·e [L],
    /// "bond_slip_transverse" √(|s|² − (s·e)²) [L], "bond_slip_vector" s [L], "bond_force" |f|
    /// [F], "bond_force_axial" f·e [F], "bond_force_transverse" [F], "bond_tangent_axial"
    /// Σ_i e_i² k_i [F/L], "bond_tangent_ratio" (axial tangent / α, 0 when α ≤ 0) [-],
    /// "bond_effective_slip_reference", "bond_residual_stiffness_ratio" and
    /// "bond_adaptive_fraction" (the scales s, r and w of penalty_law at the axial slip,
    /// rc::BondScales), "bond_slip_ratio" (|s| over the reference slip s₀ of the law, 0 when
    /// s₀ ≤ 0) [-] and "bond_slip_valid" (1 or 0). Point data "displacement": the end-node
    /// displacement at each tube corner [L]. Writes nothing when the block has no bars.
    ///
    /// \tparam ModelT  as write_rebar_vtu_
    /// \param filename           path of the .vtu file
    /// \param model              local model
    /// \param displacement       global solver vector of the free displacements [L], not owned
    /// \param sub                block with the bar cell range, areas and diameters
    /// \param penalty_couplings  ties of the embedded bar nodes, not owned; nullptr for none
    /// \param penalty_alpha      penalty stiffness α of the ties [F/L]
    /// \param penalty_law        bond law of the ties
    /// \pre as write_rebar_vtu_
    template <typename ModelT>
    void write_rebar_tubes_vtu_(const std::string& filename,
                                ModelT& model,
                                Vec displacement,
                                const LocalDomain& sub,
                                const std::vector<rc::Tie>*
                                    penalty_couplings = nullptr,
                                double penalty_alpha = 0.0,
                                const rc::BondSlip& penalty_law =
                                    rc::BondSlip{}) const
    {
        if (!sub.has_rebar()) {
            return;
        }

        DM dm = model.dm();
        Vec u_local;
        DMGetLocalVector(dm, &u_local);
        VecSet(u_local, 0.0);
        DMGlobalToLocal(dm, displacement, INSERT_VALUES, u_local);
        VecAXPY(u_local, 1.0, model.prescribed());

        const PetscScalar* u_arr;
        VecGetArrayRead(u_local, &u_arr);

        auto& domain = model.domain();

        PetscSection local_section = nullptr;
        DMGetLocalSection(dm, &local_section);
        std::map<PetscInt, BondSample> bond_slip_samples;
        if (penalty_couplings && local_section) {
            for (const auto& pc : *penalty_couplings) {
                const auto gap =
                    rc::penalty_coupling_gap(pc, local_section, u_arr);
                BondSample sample;
                sample.valid = true;
                for (int d = 0; d < 3; ++d) {
                    const auto response = penalty_law.evaluate(
                        gap[static_cast<std::size_t>(d)],
                        penalty_alpha);
                    sample.slip[d] = gap[static_cast<std::size_t>(d)];
                    sample.force[d] = response.force;
                    sample.tangent[d] = response.tangent;
                }
                bond_slip_samples[pc.bar_id] = sample;
            }
        }

        // Bond sample of the node at a DMPlex point; invalid when no tie has that bar node.
        const auto node_bond_slip_sample =
            [&](PetscInt sieve_point) -> BondSample {
            const auto it = bond_slip_samples.find(sieve_point);
            if (it == bond_slip_samples.end()) {
                return {};
            }
            return it->second;
        };

        // Mean of the valid samples of the two end nodes of a segment.
        const auto segment_bond_slip =
            [](const BondSample& a,
               const BondSample& b) -> RebarBondSlipSegment {
            RebarBondSlipSegment segment;
            double weight = 0.0;
            if (a.valid) {
                segment.slip += a.slip;
                segment.force += a.force;
                segment.tangent += a.tangent;
                weight += 1.0;
            }
            if (b.valid) {
                segment.slip += b.slip;
                segment.force += b.force;
                segment.tangent += b.tangent;
                weight += 1.0;
            }
            if (weight > 0.0) {
                segment.valid = true;
                segment.slip /= weight;
                segment.force /= weight;
                segment.tangent /= weight;
            }
            return segment;
        };

        vtkNew<vtkPoints> pts;
        vtkNew<vtkUnstructuredGrid> grid;

        vtkNew<vtkDoubleArray> disp_arr;
        disp_arr->SetName("displacement");
        disp_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> stress_arr;
        stress_arr->SetName("axial_stress");
        stress_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> area_arr;
        area_arr->SetName("bar_area");
        area_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> tube_rad_arr;
        tube_rad_arr->SetName("tube_radius");
        tube_rad_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> strain_arr;
        strain_arr->SetName("axial_strain");
        strain_arr->SetNumberOfComponents(1);

        // |σ| / 420, with the deviation stated in write_rebar_vtu_.
        vtkNew<vtkDoubleArray> steel_stress_ratio_arr;
        steel_stress_ratio_arr->SetName("steel_stress_ratio");
        steel_stress_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bar_id_arr;
        bar_id_arr->SetName("bar_id");
        bar_id_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_arr;
        bond_slip_arr->SetName("bond_slip");
        bond_slip_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_axial_arr;
        bond_slip_axial_arr->SetName("bond_slip_axial");
        bond_slip_axial_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_transverse_arr;
        bond_slip_transverse_arr->SetName("bond_slip_transverse");
        bond_slip_transverse_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_vector_arr;
        bond_slip_vector_arr->SetName("bond_slip_vector");
        bond_slip_vector_arr->SetNumberOfComponents(3);

        vtkNew<vtkDoubleArray> bond_force_arr;
        bond_force_arr->SetName("bond_force");
        bond_force_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_force_axial_arr;
        bond_force_axial_arr->SetName("bond_force_axial");
        bond_force_axial_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_force_transverse_arr;
        bond_force_transverse_arr->SetName("bond_force_transverse");
        bond_force_transverse_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_tangent_axial_arr;
        bond_tangent_axial_arr->SetName("bond_tangent_axial");
        bond_tangent_axial_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_tangent_ratio_arr;
        bond_tangent_ratio_arr->SetName("bond_tangent_ratio");
        bond_tangent_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_effective_slip_reference_arr;
        bond_effective_slip_reference_arr->SetName(
            "bond_effective_slip_reference");
        bond_effective_slip_reference_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_residual_stiffness_ratio_arr;
        bond_residual_stiffness_ratio_arr->SetName(
            "bond_residual_stiffness_ratio");
        bond_residual_stiffness_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_adaptive_fraction_arr;
        bond_adaptive_fraction_arr->SetName("bond_adaptive_fraction");
        bond_adaptive_fraction_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_ratio_arr;
        bond_slip_ratio_arr->SetName("bond_slip_ratio");
        bond_slip_ratio_arr->SetNumberOfComponents(1);

        vtkNew<vtkDoubleArray> bond_slip_valid_arr;
        bond_slip_valid_arr->SetName("bond_slip_valid");
        bond_slip_valid_arr->SetNumberOfComponents(1);

        // Appends the ten faces of the tube of one segment and their cell data.
        auto insert_tube_segment =
            [&](const Eigen::Vector3d& p0,
                const Eigen::Vector3d& p1,
                const Eigen::Vector3d& u0,
                const Eigen::Vector3d& u1,
                double radius,
                double axial_sigma,
                double axial_eps,
                double area,
                double bar_id,
                const RebarBondSlipSegment& bond_slip)
        {
            const Eigen::Vector3d axis = p1 - p0;
            const double length = axis.norm();
            if (length <= 1.0e-14 || radius <= 0.0) {
                return;
            }
            const Eigen::Vector3d e = axis / length;
            const double axial_slip = bond_slip.slip.dot(e);
            const double slip_norm = bond_slip.slip.norm();
            const double transverse_slip = std::sqrt(std::max(
                0.0, slip_norm * slip_norm - axial_slip * axial_slip));
            const double axial_force = bond_slip.force.dot(e);
            const double force_norm = bond_slip.force.norm();
            const double transverse_force = std::sqrt(std::max(
                0.0, force_norm * force_norm - axial_force * axial_force));
            const double axial_tangent =
                e.x() * e.x() * bond_slip.tangent.x() +
                e.y() * e.y() * bond_slip.tangent.y() +
                e.z() * e.z() * bond_slip.tangent.z();
            const double slip_ratio =
                penalty_law.slip_scale > 0.0
                    ? slip_norm / penalty_law.slip_scale
                    : 0.0;
            const auto effective_bond =
                penalty_law.scales(axial_slip);
            const double tangent_ratio =
                penalty_alpha > 0.0 ? axial_tangent / penalty_alpha : 0.0;
            Eigen::Vector3d a = std::abs(e.dot(Eigen::Vector3d::UnitX())) < 0.9
                ? Eigen::Vector3d::UnitX()
                : Eigen::Vector3d::UnitY();
            Eigen::Vector3d n1 = e.cross(a).normalized();
            Eigen::Vector3d n2 = e.cross(n1).normalized();

            constexpr int sides = 10;
            constexpr double two_pi = 6.283185307179586476925286766559;
            for (int s = 0; s < sides; ++s) {
                const double th0 = two_pi * static_cast<double>(s) /
                                   static_cast<double>(sides);
                const double th1 = two_pi * static_cast<double>(s + 1) /
                                   static_cast<double>(sides);
                const Eigen::Vector3d r0 =
                    radius * (std::cos(th0) * n1 + std::sin(th0) * n2);
                const Eigen::Vector3d r1 =
                    radius * (std::cos(th1) * n1 + std::sin(th1) * n2);
                const Eigen::Vector3d corners[4] = {
                    p0 + r0, p1 + r0, p1 + r1, p0 + r1};
                const Eigen::Vector3d disps[4] = {u0, u1, u1, u0};
                vtkIdType ids[4];
                for (int k = 0; k < 4; ++k) {
                    ids[k] = pts->InsertNextPoint(
                        corners[k][0], corners[k][1], corners[k][2]);
                    disp_arr->InsertNextTuple3(
                        disps[k][0], disps[k][1], disps[k][2]);
                }
                grid->InsertNextCell(VTK_QUAD, 4, ids);
                stress_arr->InsertNextValue(axial_sigma);
                area_arr->InsertNextValue(area);
                tube_rad_arr->InsertNextValue(radius);
                strain_arr->InsertNextValue(axial_eps);
                // Fixed 420 instead of f_y of the bar law, as in write_rebar_vtu_.
                constexpr double fy = 420.0;
                steel_stress_ratio_arr->InsertNextValue(
                    std::abs(axial_sigma) / std::max(1.0, fy));
                bar_id_arr->InsertNextValue(bar_id);
                bond_slip_arr->InsertNextValue(slip_norm);
                bond_slip_axial_arr->InsertNextValue(axial_slip);
                bond_slip_transverse_arr->InsertNextValue(transverse_slip);
                bond_slip_vector_arr->InsertNextTuple3(
                    bond_slip.slip.x(),
                    bond_slip.slip.y(),
                    bond_slip.slip.z());
                bond_force_arr->InsertNextValue(force_norm);
                bond_force_axial_arr->InsertNextValue(axial_force);
                bond_force_transverse_arr->InsertNextValue(transverse_force);
                bond_tangent_axial_arr->InsertNextValue(axial_tangent);
                bond_tangent_ratio_arr->InsertNextValue(tangent_ratio);
                bond_effective_slip_reference_arr->InsertNextValue(
                    effective_bond.slip_scale);
                bond_residual_stiffness_ratio_arr->InsertNextValue(
                    effective_bond.residual_ratio);
                bond_adaptive_fraction_arr->InsertNextValue(
                    effective_bond.weight);
                bond_slip_ratio_arr->InsertNextValue(slip_ratio);
                bond_slip_valid_arr->InsertNextValue(
                    bond_slip.valid ? 1.0 : 0.0);
            }
        };

        const int nz = sub.grid.num_cells_z;
        std::size_t bar_idx = 0;
        for (std::size_t i = sub.rebar_range.first;
             i < sub.rebar_range.end;
             ++i, ++bar_idx)
        {
            auto& geom = domain.cells()[i];
            const std::size_t nn = geom.num_nodes();
            const std::size_t bar_b =
                bar_idx / static_cast<std::size_t>(nz);
            const double area =
                sub.rebar_areas[bar_b];
            const double radius =
                (bar_b < sub.rebar_diameters.size())
                    ? 0.5 * sub.rebar_diameters[bar_b]
                    : 0.0;

            std::vector<vtkIdType> local_perm(nn);
            const std::size_t vtk_nn =
                io::vtk::node_ordering_into(1, nn, local_perm.data());
            std::vector<Eigen::Vector3d> coords(vtk_nn);
            std::vector<Eigen::Vector3d> disps(vtk_nn);
            std::vector<BondSample> bond_slips(vtk_nn);
            for (std::size_t vtk_k = 0; vtk_k < vtk_nn; ++vtk_k) {
                auto& nd = domain.node(
                    geom.node_id(static_cast<std::size_t>(local_perm[vtk_k])));
                coords[vtk_k] = Eigen::Vector3d{
                    nd.coord(0), nd.coord(1), nd.coord(2)};
                Eigen::Vector3d disp = Eigen::Vector3d::Zero();
                for (std::size_t d = 0; d < 3; ++d) {
                    disp[d] = u_arr[nd.dofs()[d]];
                }
                disps[vtk_k] = disp;
                if (nd.plex_id.has_value()) {
                    bond_slips[vtk_k] =
                        node_bond_slip_sample(nd.plex_id.value());
                }
            }

            auto& elem = model.elements()[i];
            auto gf = elem.fields(u_local);
            double axial_sigma = 0.0;
            double axial_eps = 0.0;
            if (!gf.empty()) {
                if (!gf[0].stress.empty()) {
                    axial_sigma = gf[0].stress[0];
                }
                if (!gf[0].strain.empty()) {
                    axial_eps = gf[0].strain[0];
                }
            }

            for (std::size_t k = 0; k + 1 < coords.size(); ++k) {
                insert_tube_segment(coords[k],
                                    coords[k + 1],
                                    disps[k],
                                    disps[k + 1],
                                    radius,
                                    axial_sigma,
                                    axial_eps,
                                    area,
                                    static_cast<double>(bar_b),
                                    segment_bond_slip(
                                        bond_slips[k], bond_slips[k + 1]));
            }
        }

        VecRestoreArrayRead(u_local, &u_arr);
        DMRestoreLocalVector(dm, &u_local);

        grid->SetPoints(pts);
        if (disp_arr->GetNumberOfTuples() > 0) {
            grid->GetPointData()->AddArray(disp_arr);
            grid->GetPointData()->SetActiveVectors("displacement");
        }
        if (stress_arr->GetNumberOfTuples() > 0) {
            grid->GetCellData()->AddArray(stress_arr);
            grid->GetCellData()->AddArray(area_arr);
            grid->GetCellData()->AddArray(tube_rad_arr);
            grid->GetCellData()->AddArray(strain_arr);
            grid->GetCellData()->AddArray(steel_stress_ratio_arr);
            grid->GetCellData()->AddArray(bar_id_arr);
            grid->GetCellData()->AddArray(bond_slip_arr);
            grid->GetCellData()->AddArray(bond_slip_axial_arr);
            grid->GetCellData()->AddArray(bond_slip_transverse_arr);
            grid->GetCellData()->AddArray(bond_slip_vector_arr);
            grid->GetCellData()->AddArray(bond_force_arr);
            grid->GetCellData()->AddArray(bond_force_axial_arr);
            grid->GetCellData()->AddArray(bond_force_transverse_arr);
            grid->GetCellData()->AddArray(bond_tangent_axial_arr);
            grid->GetCellData()->AddArray(bond_tangent_ratio_arr);
            grid->GetCellData()->AddArray(
                bond_effective_slip_reference_arr);
            grid->GetCellData()->AddArray(
                bond_residual_stiffness_ratio_arr);
            grid->GetCellData()->AddArray(bond_adaptive_fraction_arr);
            grid->GetCellData()->AddArray(bond_slip_ratio_arr);
            grid->GetCellData()->AddArray(bond_slip_valid_arr);
        }
        io::vtk::add_schema(grid->GetFieldData(),
                                io::vtk::local_schema_id);
        io::vtk::write_grid(grid, filename);
    }

public:
    /// Writer without directory or collections; configure a real writer before writing.
    VtkWriter() = default;

    /// Writer of one site in a directory, with its four collections.
    ///
    /// \param output_dir         directory of the files
    /// \param parent_element_id  macro element that hosts the site
    /// \param profile            output level
    /// \param site_id            id of the site in names and arrays; the default (the largest
    ///                           std::size_t) selects parent_element_id
    VtkWriter(std::string output_dir,
                         std::size_t parent_element_id,
                         io::vtk::OutputLevel profile =
                             io::vtk::OutputLevel::full,
                         std::size_t site_id =
                             std::numeric_limits<std::size_t>::max())
        : output_dir_{std::move(output_dir)}
        , parent_element_id_{parent_element_id}
        , site_id_{site_id == std::numeric_limits<std::size_t>::max()
                       ? parent_element_id
                       : site_id}
        , profile_{profile}
    {
        pvd_mesh_.emplace(output_dir_ + "/nlsub_"
                          + std::to_string(site_id_) + "_mesh");
        pvd_gauss_.emplace(output_dir_ + "/nlsub_"
                           + std::to_string(site_id_) + "_gauss");
        pvd_cracks_.emplace(output_dir_ + "/nlsub_"
                            + std::to_string(site_id_) + "_cracks");
        pvd_rebar_.emplace(output_dir_ + "/nlsub_"
                           + std::to_string(site_id_) + "_rebar");
    }

    /// Sets the output level.
    void set_profile(io::vtk::OutputLevel profile) noexcept
    {
        profile_ = profile;
    }

    /// Sets which crack-plane files are written.
    void set_crack_filter(io::vtk::CrackFilter mode) noexcept
    {
        crack_filter_mode_ = mode;
    }

    /// Sets the quadrature-point arrays of the cloud files.
    void set_point_fields(io::vtk::FieldSet profile) noexcept
    {
        gauss_field_profile_ = profile;
    }

    /// Sets the configuration in which mesh and quadrature points are placed.
    void set_placement(io::vtk::Placement frame) noexcept
    {
        placement_frame_ = frame;
    }

    /// Enables or disables the continuum volume fields (see emit_volume_fields_).
    void set_emit_volume_fields(bool value) noexcept
    {
        emit_volume_fields_ = value;
    }

    /// Whether volume fields are enabled; the minimal output level suppresses them anyway.
    [[nodiscard]] bool volume_fields() const noexcept
    {
        return emit_volume_fields_;
    }

    /// Output level.
    [[nodiscard]] io::vtk::OutputLevel profile() const noexcept
    {
        return profile_;
    }

    /// Crack-plane files written.
    [[nodiscard]] io::vtk::CrackFilter crack_filter() const noexcept
    {
        return crack_filter_mode_;
    }

    /// Quadrature-point arrays of the cloud files.
    [[nodiscard]] io::vtk::FieldSet
    point_fields() const noexcept
    {
        return gauss_field_profile_;
    }

    /// Configuration of the mesh and quadrature points.
    [[nodiscard]] io::vtk::Placement placement() const noexcept
    {
        return placement_frame_;
    }

    /// Path of the mesh file of a step, `<prefix>_mesh.vtu`.
    ///
    /// \param step_count  step number [-]
    [[nodiscard]] std::string mesh_path(int step_count) const
    {
        return snapshot_prefix_(step_count) + "_mesh.vtu";
    }

    /// Path of the quadrature-point file of a step, `<prefix>_gauss.vtu`.
    [[nodiscard]] std::string gauss_path(int step_count) const
    {
        return snapshot_prefix_(step_count) + "_gauss.vtu";
    }

    /// Path of the file of every crack of a step, `<prefix>_cracks.vtu`.
    [[nodiscard]] std::string cracks_path(int step_count) const
    {
        return snapshot_prefix_(step_count) + "_cracks.vtu";
    }

    /// Path of the file of the visible cracks of a step, `<prefix>_cracks_visible.vtu`.
    [[nodiscard]] std::string visible_cracks_path(int step_count) const
    {
        return snapshot_prefix_(step_count) + "_cracks_visible.vtu";
    }

    /// Path of the bar line file of a step, `<prefix>_rebar.vtu`.
    [[nodiscard]] std::string rebar_path(int step_count) const
    {
        return snapshot_prefix_(step_count) + "_rebar.vtu";
    }

    /// Path of the bar tube file of a step, `<prefix>_rebar_tubes.vtu`.
    [[nodiscard]] std::string tubes_path(int step_count) const
    {
        return snapshot_prefix_(step_count) + "_rebar_tubes.vtu";
    }

    /// Writes the files of one snapshot and registers them in the collections.
    ///
    /// The mesh file is always written, with "displacement", the local axes and, with volume
    /// fields, the projected material fields; the quadrature-point file only with volume
    /// fields, with "site_id", "parent_element_id" and "material_id" = 1, and at the padded
    /// level with neutral damage and crack arrays where the laws lack them. Placement::both
    /// adds the current-coordinate pair. Unless the level is minimal, the crack files follow the
    /// crack filter and, when the block has bars, the bar line and tube files are written.
    ///
    /// \tparam ModelT  model accepted by io::vtk::ModelExporter and write_rebar_vtu_
    /// \param time               time of the snapshot in the collections, pseudo-time [-] or
    ///                           physical time [T]
    /// \param step_count         step number in the file names [-]
    /// \param model              local model
    /// \param displacement       global solver vector of the free displacements [L], not owned
    /// \param sub                block of the local model
    /// \param local_ex           local x axis written as cell array "local_x", global
    ///                           components [-]
    /// \param local_ey           local y axis, cell array "local_y" [-]
    /// \param local_ez           local z axis, cell array "local_z" [-]
    /// \param cracks             crack records with positions (CrackReport::collect)
    /// \param min_crack_opening  visibility threshold, unit of the openings
    /// \param penalty_couplings  ties of the embedded bar nodes, not owned; nullptr for none
    /// \param penalty_alpha      penalty stiffness α of the ties [F/L]
    /// \param penalty_law        bond law of the ties
    /// \pre the writer was built with an output directory (not checked; a default writer
    ///      writes under `/nlsub_0_step_<n>` and registers nothing)
    template <typename ModelT>
    void write_snapshot(double time,
                        int step_count,
                        ModelT& model,
                        Vec displacement,
                        const LocalDomain& sub,
                        const std::array<double, 3>& local_ex,
                        const std::array<double, 3>& local_ey,
                        const std::array<double, 3>& local_ez,
                        const std::vector<mat::CrackRecord>& cracks,
                        double min_crack_opening,
                        const std::vector<rc::Tie>*
                            penalty_couplings = nullptr,
                        double penalty_alpha = 0.0,
                        const rc::BondSlip& penalty_law =
                            rc::BondSlip{})
    {
        const auto prefix = snapshot_prefix_(step_count);

        io::vtk::ModelExporter exporter{model};
        exporter.set_point_fields(gauss_field_profile_);
        exporter.set_current_point_coordinates(
            placement_frame_ == io::vtk::Placement::current);
        exporter.set_displacement();
        if (emits_volume_fields_()) {
            exporter.compute_material_fields();
            if (profile_ == io::vtk::OutputLevel::padded) {
                exporter.add_crack_defaults();
            }
        }
        exporter.set_gauss_metadata(
            site_id_,
            parent_element_id_,
            1.0);
        exporter.set_local_axes(local_ex, local_ey, local_ez);
        exporter.write_mesh(prefix + "_mesh.vtu");
        if (emits_volume_fields_()) {
            exporter.write_gauss_points(prefix + "_gauss.vtu");
        }

        if (placement_frame_ == io::vtk::Placement::both) {
            io::vtk::ModelExporter current_exporter{model};
            current_exporter.set_point_fields(gauss_field_profile_);
            current_exporter.set_current_point_coordinates(true);
            current_exporter.set_displacement();
            if (emits_volume_fields_()) {
                current_exporter.compute_material_fields();
                if (profile_ == io::vtk::OutputLevel::padded) {
                    current_exporter.add_crack_defaults();
                }
            }
            current_exporter.set_gauss_metadata(
                site_id_,
                parent_element_id_,
                1.0);
            current_exporter.set_local_axes(local_ex, local_ey, local_ez);
            current_exporter.write_mesh(prefix + "_current_mesh.vtu");
            if (emits_volume_fields_()) {
                current_exporter.write_gauss_points(
                    prefix + "_current_gauss.vtu");
            }
        }

        if (pvd_mesh_) {
            pvd_mesh_->add(time, prefix + "_mesh.vtu");
        }
        if (pvd_gauss_ && emits_volume_fields_()) {
            pvd_gauss_->add(time, prefix + "_gauss.vtu");
        }

        if (profile_ != io::vtk::OutputLevel::minimal) {
            const bool write_raw =
                crack_filter_mode_ == io::vtk::CrackFilter::all ||
                crack_filter_mode_ == io::vtk::CrackFilter::both;
            const bool write_visible =
                crack_filter_mode_ == io::vtk::CrackFilter::visible ||
                crack_filter_mode_ == io::vtk::CrackFilter::both;
            if (write_raw) {
                write_crack_planes_vtu_(prefix + "_cracks.vtu",
                                        sub,
                                        cracks,
                                        min_crack_opening,
                                        false);
            }
            if (write_visible) {
                write_crack_planes_vtu_(prefix + "_cracks_visible.vtu",
                                        sub,
                                        cracks,
                                        min_crack_opening,
                                        true);
            }
            if (pvd_cracks_) {
                if (write_raw) {
                    pvd_cracks_->add(time, prefix + "_cracks.vtu");
                }
                if (write_visible) {
                    pvd_cracks_->add(
                        time, prefix + "_cracks_visible.vtu");
                }
            }
        }

        if (profile_ != io::vtk::OutputLevel::minimal && sub.has_rebar()) {
            write_rebar_vtu_(prefix + "_rebar.vtu", model, displacement, sub);
            write_rebar_tubes_vtu_(
                prefix + "_rebar_tubes.vtu",
                model,
                displacement,
                sub,
                penalty_couplings,
                penalty_alpha,
                penalty_law);
            if (pvd_rebar_) {
                pvd_rebar_->add(time, prefix + "_rebar.vtu");
                pvd_rebar_->add(time, prefix + "_rebar_tubes.vtu");
            }
        }
    }

    /// Writes the four collections with every snapshot registered so far.
    ///
    /// Call it after the last snapshot; a later call rewrites them. The quadrature-point
    /// collection is written even when no snapshot had volume fields.
    void finalize()
    {
        if (pvd_mesh_) {
            pvd_mesh_->write();
        }
        if (pvd_gauss_) {
            pvd_gauss_->write();
        }
        if (pvd_cracks_) {
            pvd_cracks_->write();
        }
        if (pvd_rebar_) {
            pvd_rebar_->write();
        }
    }
};

}  // namespace fall_n::fe2::detail
