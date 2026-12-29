// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// FrameExporter, the VTK export of beam and shell models: a .vtm multiblock index with the
/// five polydata blocks axis, surface, sections, material_sites and fibers, each written as a
/// .vtp file next to it [vtkBook]. One class serves models of one element type, a partial
/// specialization serves mixed models of the handle Element<3>. The point fields come from
/// Reduction.hh and the beam solids from the outlines of Outline.hh.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <concepts>

#include <Eigen/Dense>
#include <petsc.h>

#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkCompositeDataSet.h>
#include <vtkDataSetAttributes.h>
#include <vtkDataObject.h>
#include <vtkDoubleArray.h>
#include <vtkFieldData.h>
#include <vtkInformation.h>
#include <vtkMultiBlockDataSet.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkXMLPolyDataWriter.h>

#include <fall_n/Error.hh>
#include <fall_n/io/vtk/Outline.hh>
#include <fall_n/io/vtk/Reduction.hh>
#include <fall_n/Element.hh>
#include <fall_n/elem/ElementRef.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/io/vtk/legend.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/demand_ranks.hh>

namespace fall_n::io::vtk {

namespace detail {

/// True when T is a beam element type that Reduction supports; false by default.
template <typename T>
struct is_beam : std::false_type {};

/// True for every two-node 3D beam elem::Beam, whatever its kinematic formulation.
template <typename Space, typename KinematicPolicy>
struct is_beam<elem::Beam<Space, 3, KinematicPolicy>> : std::true_type {};

/// True for every N-node elem::TimoshenkoBeam.
template <std::size_t N, typename Space>
struct is_beam<elem::TimoshenkoBeam<N, Space>> : std::true_type {};

/// True when T is a shell element type that Reduction supports; false by default.
template <typename T>
struct is_shell : std::false_type {};

/// True for every MITC shell elem::Shell.
template <std::size_t N, typename SP, typename MP, typename KP>
struct is_shell<elem::Shell<N, SP, MP, KP>> : std::true_type {};

/// Empty VTK double array named name, with num_components components per tuple.
///
/// \param name            array name written to the file (part of the output schema)
/// \param num_components  components per tuple, 1 for a scalar and 3 for a vector
inline vtkSmartPointer<vtkDoubleArray> make_array(std::string_view name, int num_components = 1)
{
    auto arr = vtkSmartPointer<vtkDoubleArray>::New();
    arr->SetName(std::string(name).c_str());
    arr->SetNumberOfComponents(num_components);
    return arr;
}

/// Appends the scalar value to the one-component array arr.
inline void push(vtkDoubleArray* arr, double value)
{
    arr->InsertNextValue(value);
}

/// Appends the vector value as one tuple to the three-component array arr.
inline void push(vtkDoubleArray* arr, const Eigen::Vector3d& value)
{
    arr->InsertNextTuple3(value[0], value[1], value[2]);
}

/// Regular grid of points in the natural coordinates (ξ, η) ∈ [−1, 1]² of a shell element, on
/// which the exporter draws its mid-surface, faces and boundary.
struct ShellGrid {
    /// Natural coordinates (ξ, η) of the grid points; point (i, j) has index j side + i, so ξ
    /// varies fastest [-].
    std::vector<std::array<double, 2>> points;
    /// Quadrilateral cells of the grid as indices into points, counterclockwise in (ξ, η).
    std::vector<std::array<int, 4>> quads;
    /// Segments of the boundary of [−1, 1]² as pairs of indices into points.
    std::vector<std::array<int, 2>> edges;
    int side; ///< number of grid points along each side
};

/// Grid of side × side points in the natural square of a shell with n_nodes nodes.
///
/// The side grows with the order of the element: side = 2 for fewer than 9 nodes, 3 for 9 to
/// 15 nodes and 4 for 16 or more, with points evenly spaced in ξ and η.
///
/// \param n_nodes  number of nodes of the shell element
inline ShellGrid make_grid(std::size_t n_nodes)
{
    int side = 2;
    if (n_nodes >= 9)
        side = 3;
    if (n_nodes >= 16)
        side = 4;

    ShellGrid g;
    g.side = side;
    g.points.reserve(side * side);

    for (int j = 0; j < side; ++j) {
        for (int i = 0; i < side; ++i) {
            double xi = -1.0 + 2.0 * i / (side - 1);
            double eta = -1.0 + 2.0 * j / (side - 1);
            g.points.push_back({xi, eta});
        }
    }

    // Sub-quads (each cell is a bilinear quad in the parametric grid)
    for (int j = 0; j < side - 1; ++j) {
        for (int i = 0; i < side - 1; ++i) {
            int i00 = j * side + i;
            int i10 = j * side + (i + 1);
            int i01 = (j + 1) * side + i;
            int i11 = (j + 1) * side + (i + 1);
            g.quads.push_back({i00, i10, i11, i01});
        }
    }

    // Boundary edges (wireframe outline)
    for (int i = 0; i < side - 1; ++i) {
        g.edges.push_back({i, i + 1});                                           // bottom
        g.edges.push_back({(side - 1) * side + i, (side - 1) * side + i + 1});   // top
        g.edges.push_back({i * side, (i + 1) * side});                           // left
        g.edges.push_back({i * side + (side - 1), (i + 1) * side + (side - 1)}); // right
    }

    return g;
}

/// Polydata without points that stands for a block the model does not have, such as the
/// fibers of a model without fiber sections. Its field data holds the array "block_present"
/// with the single value 0, so a reader tells it from a block that is empty by chance.
inline vtkSmartPointer<vtkPolyData> empty_block()
{
    auto poly = vtkSmartPointer<vtkPolyData>::New();
    auto pts = vtkSmartPointer<vtkPoints>::New();
    auto marker = vtkSmartPointer<vtkDoubleArray>::New();
    marker->SetName("block_present");
    marker->InsertNextValue(0.0);
    poly->SetPoints(pts);
    poly->GetFieldData()->AddArray(marker);
    return poly;
}

/// Outline drawn at a beam station: a rectangle fitted to the section of snapshot, or fallback.
///
/// Only a RectangleOutline is resized; any other outline type is returned as fallback. With
/// beam properties A > 0, I_y > 0 and I_z > 0, the rectangle has the area and the ratio of
/// second moments of the section, which recovers b and h exactly for a solid rectangle:
///
///     a = √(I_y / I_z) = h / b,   b = √(A / a),   h = √(A a),
///
/// with b along the local y axis and h along the local z axis. Otherwise, with fibers, it is
/// the bounding box of the fiber centroids, which is smaller than the section by about one
/// fiber size. When neither gives a positive finite size, the result is fallback.
///
/// \tparam OutlineType  outline type, a model of Outline
/// \param snapshot  section state at the station
/// \param fallback  outline used when no fit applies; it also fixes the sampling of the ring
template <typename OutlineType>
OutlineType fit_outline(const mat::SectionSnapshot& snapshot, const OutlineType& fallback)
{
    if constexpr (is_rectangle_v<OutlineType>) {
        if (snapshot.has_beam()) {
            const auto& sec = *snapshot.beam;
            if (sec.area > 0.0 && sec.inertia_y > 0.0 && sec.inertia_z > 0.0) {
                const double aspect = std::sqrt(sec.inertia_y / sec.inertia_z);
                if (std::isfinite(aspect) && aspect > 0.0) {
                    const double width = std::sqrt(sec.area / aspect);
                    const double height = std::sqrt(sec.area * aspect);
                    return OutlineType{width, height};
                }
            }
        }

        if (snapshot.has_fibers()) {
            double y_min = snapshot.fibers.front().y;
            double y_max = snapshot.fibers.front().y;
            double z_min = snapshot.fibers.front().z;
            double z_max = snapshot.fibers.front().z;

            for (const auto& fiber : snapshot.fibers) {
                y_min = std::min(y_min, fiber.y);
                y_max = std::max(y_max, fiber.y);
                z_min = std::min(z_min, fiber.z);
                z_max = std::max(z_max, fiber.z);
            }

            const double width = y_max - y_min;
            const double height = z_max - z_min;

            if (std::isfinite(width) && std::isfinite(height) && width > 0.0 && height > 0.0) {
                return OutlineType{width, height};
            }
        }
    }
    return fallback;
}

/// Stores block at position idx of the in-memory multiblock mb with the block name name.
/// write_index writes the index file itself and does not use it.
///
/// \param mb     multiblock data set, not owned
/// \param block  data object to store; mb holds a reference to it
/// \param name   block name stored in the metadata of the block
inline void
set_block(vtkMultiBlockDataSet* mb, unsigned int idx, vtkDataObject* block, const char* name)
{
    mb->SetBlock(idx, block);
    mb->GetMetaData(idx)->Set(vtkCompositeDataSet::NAME(), name);
}

/// Copy of name safe for a file name: every character other than ASCII letters, digits, '_'
/// and '-' becomes '_'.
inline std::string sanitize(std::string_view name)
{
    std::string out;
    out.reserve(name.size());
    for (const char ch : name) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') ||
            ch == '_' || ch == '-') {
            out.push_back(ch);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

/// Copy of value safe inside an XML attribute: &, ", ', < and > become their entities.
inline std::string escape_xml(std::string_view value)
{
    std::string out;
    out.reserve(value.size());
    for (const char ch : value) {
        switch (ch) {
        case '&':
            out += "&amp;";
            break;
        case '"':
            out += "&quot;";
            break;
        case '\'':
            out += "&apos;";
            break;
        case '<':
            out += "&lt;";
            break;
        case '>':
            out += "&gt;";
            break;
        default:
            out.push_back(ch);
            break;
        }
    }
    return out;
}

/// The file that a rank writes for a file of its model: filename in the scope this_rank, and the
/// one of open_part otherwise.
template <typename ModelType>
[[nodiscard]] std::string
rank_file(const std::string& filename, const ModelType& model, petsc::Scope scope)
{
    return scope == petsc::Scope::this_rank ? filename
                                            : open_part(filename, solve::detail::comm_of(model));
}

/// Writes the blocks as .vtp files and the .vtm index filename that lists them in order.
///
/// Block k named n is written in ASCII as the file stem + "_" + sanitize(n) + ".vtp" in the
/// directory of filename, with stem the file name of filename without its extension, and the
/// index refers to it by that relative file name, with index k and name n.
/// Before writing, each block loses the information keys of its point and cell arrays and
/// gains the field-data string "schema" = frame_schema_id (legend.hh), so the blocks are
/// modified in place. The parent directory is created when missing. The VTK writer reports a
/// failed .vtp through its own error output; this function does not detect it.
///
/// \param filename  path of the .vtm index
/// \param blocks    (name, polydata) pairs in index order; the pointers are not owned
/// \pre every pointer in blocks is non-null (not checked)
/// \throws fall_n::Error of kind io when the index file cannot be opened
/// \throws std::filesystem::filesystem_error  when the directory cannot be created
inline void
write_index(const std::string& filename,
            std::span<const std::pair<std::string, vtkSmartPointer<vtkPolyData>>> blocks)
{
    namespace fs = std::filesystem;

    const fs::path vtm_path{filename};
    if (!vtm_path.parent_path().empty()) {
        fs::create_directories(vtm_path.parent_path());
    }

    const std::string stem = vtm_path.stem().string();

    for (const auto& [name, poly] : blocks) {
        const fs::path sidecar = vtm_path.parent_path() / (stem + "_" + sanitize(name) + ".vtp");
        // Information keys such as L2_NORM_RANGE are cleared: some VTK readers fail to parse
        // them when the writer stores them in the file.
        for (auto* dsa : {static_cast<vtkDataSetAttributes*>(poly->GetPointData()),
                          static_cast<vtkDataSetAttributes*>(poly->GetCellData())}) {
            if (dsa == nullptr)
                continue;
            for (int i = 0; i < dsa->GetNumberOfArrays(); ++i)
                if (auto* arr = dsa->GetAbstractArray(i))
                    if (arr->HasInformation())
                        arr->GetInformation()->Clear();
        }
        add_schema(poly->GetFieldData(), frame_schema_id);
        vtkNew<vtkXMLPolyDataWriter> writer;
        writer->SetFileName(sidecar.string().c_str());
        writer->SetInputData(poly);
        writer->SetDataModeToAscii();
        writer->Write();
    }

    std::ofstream vtm(filename);
    if (!vtm) {
        throw Error{ErrorKind::io, "fall_n::io::vtk::FrameExporter: failed to open '" + filename +
                                       "' for writing."};
    }

    vtm << "<?xml version=\"1.0\"?>\n";
    vtm << "<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\" "
           "byte_order=\"LittleEndian\" header_type=\"UInt64\">\n";
    vtm << "  <vtkMultiBlockDataSet>\n";
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& [name, _poly] = blocks[i];
        const std::string sidecar = stem + "_" + sanitize(name) + ".vtp";
        vtm << "    <DataSet index=\"" << i << "\" name=\"" << escape_xml(name) << "\" file=\""
            << escape_xml(sidecar) << "\"/>\n";
    }
    vtm << "  </vtkMultiBlockDataSet>\n";
    vtm << "</VTKFile>\n";
}

/// Fields at the point (y, z) of the cross-section of a beam at the natural coordinate ξ, for
/// the surface and sections blocks.
///
/// With r = (0, y, z) in the local axes and R the element frame of the last evaluation:
///  - reference position x₀(ξ) + Rᵀ r, global components;
///  - displacement, global components: u_g(ξ) + Rᵀ (θ(ξ) × r) when the element provides
///    global_displacement (elem::Beam) and u_petsc is not null, with u_g the interpolated
///    global nodal translations, which keeps the warped rings attached to the axis also for
///    the corotational policy; otherwise Rᵀ (u_c(ξ) + θ(ξ) × r) from the local DOFs, as for
///    elem::TimoshenkoBeam. θ is always interpolated from the local DOFs, so for the
///    corotational policy it is the deformational rotation in the corotated frame;
///  - strain ε − z κ_y + y κ_z and the section shear strains γ_y, γ_z from B(ξ) u_loc
///    [Spacone1996_FibreBeamColumnModel];
///  - with beam properties in snapshot, the elastic estimates σ_xx = E ε_xx and, when G > 0,
///    τ_xy = G γ_xy and τ_xz = G γ_xz; the other stresses stay NaN.
///
/// For the corotational policy R is the current frame, so the reference ring is also drawn
/// in the current frame; the warped ring has the current orientation to first order in θ.
///
/// \tparam ElementType  elem::Beam or elem::TimoshenkoBeam
/// \tparam Dofs   local DOF vector of the element, Reduction<ElementType>::dofs_type
/// \param element   beam element
/// \param u_loc     local DOFs of the element [L, rad]
/// \param xi        natural coordinate ξ ∈ [−1, 1] of the station [-]
/// \param y         coordinate of the point on the local y axis of the section [L]
/// \param z         coordinate of the point on the local z axis of the section [L]
/// \param snapshot  section state used for the elastic moduli
/// \param u_petsc   local PETSc vector of the model DOFs for the global displacement, or null;
///                  not owned
template <typename ElementType, typename Dofs>
BeamPoint reconstruct_beam_point(const ElementType& element,
                                 const Dofs& u_loc,
                                 double xi,
                                 double y,
                                 double z,
                                 const mat::SectionSnapshot& snapshot,
                                 petsc::DofField u_petsc = {})
{
    BeamPoint out;
    const auto& geom = element.geometry();
    const auto& R = element.rotation();

    const std::array<double, 1> xi_arr = {xi};
    const auto x_ref = geom.position(xi_arr);
    const Eigen::Vector3d x_ref_mid = Eigen::Map<const Eigen::Vector3d>(x_ref.data());
    const Eigen::Vector3d offset_local{0.0, y, z};

    // u_local has its type written: with auto it would be an Eigen expression that refers to
    // the vector returned by local_translation and to the cross product, both destroyed at the
    // end of the statement, and the displacement below would read freed memory.
    const Eigen::Vector3d theta = element.local_rotation(xi, u_loc);
    const Eigen::Vector3d u_local =
        element.local_translation(xi, u_loc) + theta.cross(offset_local);
    const auto e = element.strain_at(xi, u_loc);

    out.reference_position = x_ref_mid + R.transpose() * offset_local;

    if constexpr (elem::DisplacementSource<decltype(element), double>) {
        if (u_petsc) {
            out.displacement = element.global_displacement(xi, u_petsc) +
                               R.transpose() * theta.cross(offset_local);
        } else {
            out.displacement = R.transpose() * u_local;
        }
    } else {
        out.displacement = R.transpose() * u_local;
    }
    out.y = y;
    out.z = z;
    out.strain_xx = e[0] - z * e[1] + y * e[2];
    out.gamma_xy = e[3];
    out.gamma_xz = e[4];

    if (snapshot.has_beam()) {
        const auto& sec = *snapshot.beam;
        out.stress_xx = sec.young_modulus * out.strain_xx;
        if (sec.shear_modulus > 0.0) {
            out.stress_xy = sec.shear_modulus * out.gamma_xy;
            out.stress_xz = sec.shear_modulus * out.gamma_xz;
        }
    }

    return out;
}

/// Implementation of FrameExporter for a model whose elements are all of one beam or shell
/// type; FrameExporter derives from it and adds only the constructor defaults.
///
/// The blocks carry only the arrays of the element family of the model (see FrameExporter).
/// For a shell model the fibers block is empty_block(). Unlike the mixed-model exporter, it
/// does not check the array sizes before writing.
///
/// \tparam ModelType      model whose element_type is one beam or shell type that
///                        Reduction supports (checked at compile time)
/// \tparam OutlineType    outline of the beam sections, a model of Outline (checked at
///                         compile time)
/// \tparam ThicknessType  samples through the shell thickness, a model of Thickness with a
///                            static num_offsets() (the concept is checked at compile time)
template <typename ModelType, typename OutlineType, typename ThicknessType>
class FrameExporterBase {
    /// Element type of the model.
    using element_type = typename ModelType::element_type;
    /// Point-field recovery for ElementType.
    using ReductionPolicy = Reduction<element_type>;

    /// True when ElementType is a supported beam type.
    static constexpr bool is_beam_model = is_beam<element_type>::value;
    /// True when ElementType is a supported shell type.
    static constexpr bool is_shell_model = is_shell<element_type>::value;

    const ModelType* model_;          ///< exported model; not owned
    OutlineType beam_profile_;        ///< outline drawn when no fit applies
    ThicknessType thickness_profile_; ///< samples of the shell sections block
    /// Local PETSc vector of the model DOFs that write() reads; not owned.
    petsc::DofField displacement_{};
    /// Yield strain ε_y of the yield measures [-]; 0 omits them.
    double yield_strain_{0.0};
    /// Whose elements the files hold on several ranks.
    petsc::Scope scope_{petsc::Scope::all_ranks};

    static_assert(is_beam_model || is_shell_model,
                  "io::vtk::FrameExporter supports 3D beam and shell elements only.");
    static_assert(Outline<OutlineType>, "OutlineType must satisfy io::vtk::Outline.");
    static_assert(Thickness<ThicknessType>, "ThicknessType must satisfy io::vtk::Thickness.");

public:
    /// Exporter of model that reads the displacement vector of the model.
    ///
    /// \param model              model to export; it must outlive the exporter (not checked)
    /// \param beam_profile       outline of the beam sections, used as given or as the
    ///                           sampling of a fitted rectangle (detail::fit_outline)
    /// \param thickness_profile  samples through the shell thickness for the sections block
    explicit FrameExporterBase(const ModelType& model,
                               OutlineType beam_profile,
                               ThicknessType thickness_profile)
        : model_{std::addressof(model)},
          beam_profile_{std::move(beam_profile)},
          thickness_profile_{std::move(thickness_profile)},
          displacement_{model.displacement()}
    {
    }

    /// Selects the PETSc vector that write() reads.
    ///
    /// The exporter keeps the handle, not a copy, so write() uses the values the vector holds
    /// when it runs.
    ///
    /// \param state  local PETSc vector of the model DOFs, not owned; null selects the
    ///               displacement vector of the model
    void set_displacement(petsc::DofField state = {}) noexcept
    {
        displacement_ = state != nullptr ? state : model_->displacement();
    }

    /// Sets the yield strain ε_y of the yield measures of the material_sites and fibers
    /// blocks; a value ≤ 0 omits those arrays.
    ///
    /// Every fiber, concrete included, is compared with this one strain; no material value of
    /// the model enters.
    ///
    /// \param eps_y  yield strain ε_y [-]
    void set_yield_strain(double eps_y) noexcept { yield_strain_ = eps_y; }

    /// Chooses whose cells the files hold when the model is on several ranks.
    ///
    /// \param scope  all_ranks, the default, makes each rank write its part of the model beside the
    ///               given name (part_filename), and rank 0 the .pvd of the same stem that lists
    ///               them; this_rank writes the part of the calling rank at the given name
    void set_scope(petsc::Scope scope) noexcept { scope_ = scope; }

    /// Writes the .vtm index filename and its five .vtp blocks, with the local DOFs of every
    /// element taken from the selected displacement vector.
    ///
    /// \param filename  path of the .vtm index
    /// \pre the selected displacement vector is not null, which holds after the model is set
    ///      up (not checked)
    /// \throws fall_n::Error of kind io when the index file cannot be opened
    void write(const std::string& filename) const
    {
        const auto accessor = [&](const auto& element) {
            return ReductionPolicy::local_state(element, displacement_);
        };
        write(filename, accessor);
    }

    /// Writes the .vtm index filename and its five .vtp blocks, with the local DOFs of every
    /// element given by accessor.
    ///
    /// The strains, resultants and recovered stresses follow the local DOFs of accessor. The
    /// displacement arrays of the elements that provide global_displacement still read the
    /// selected displacement vector when it is not null.
    ///
    /// \tparam StateAccessor  callable const ElementType& → Reduction<ElementType>::dofs_type
    /// \param filename  path of the .vtm index
    /// \param accessor  local DOFs u_loc of each element [L, rad]
    /// \throws fall_n::Error of kind io when the index file cannot be opened
    template <typename StateAccessor>
    void write(const std::string& filename, StateAccessor&& accessor) const
    {
        const std::array<std::pair<std::string, vtkSmartPointer<vtkPolyData>>, 5> blocks{
            {{"axis", build_axis_block(accessor)},
             {"surface", build_surface_block(accessor)},
             {"sections", build_sections_block(accessor)},
             {"material_sites", build_points_block(accessor)},
             {"fibers", build_fibers_block(accessor)}}};
        write_index(rank_file(filename, *model_, scope_), blocks);
    }

protected:
    /// Block "axis" of the model's element family.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_axis_block(StateAccessor&& accessor) const
    {
        if constexpr (is_beam_model) {
            return build_beam_axis(std::forward<StateAccessor>(accessor));
        } else {
            return build_shell_axis(std::forward<StateAccessor>(accessor));
        }
    }

    /// Block "surface" of the model's element family.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_surface_block(StateAccessor&& accessor) const
    {
        if constexpr (is_beam_model) {
            return build_beam_surface(std::forward<StateAccessor>(accessor));
        } else {
            return build_shell_surface(std::forward<StateAccessor>(accessor));
        }
    }

    /// Block "sections" of the model's element family.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_sections_block(StateAccessor&& accessor) const
    {
        if constexpr (is_beam_model) {
            return build_beam_sections(std::forward<StateAccessor>(accessor));
        } else {
            return build_shell_sections(std::forward<StateAccessor>(accessor));
        }
    }

    /// Block "material_sites" of the model's element family.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_points_block(StateAccessor&& accessor) const
    {
        if constexpr (is_beam_model) {
            return build_beam_points(std::forward<StateAccessor>(accessor));
        } else {
            return build_shell_points(std::forward<StateAccessor>(accessor));
        }
    }

    /// Block "fibers": the fibers of a beam model, empty_block() for a shell model.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_fibers_block(StateAccessor&& accessor) const
    {
        if constexpr (is_beam_model) {
            return build_beam_fibers(std::forward<StateAccessor>(accessor));
        } else {
            return empty_block();
        }
    }

    /// Block "axis" of a beam model: per element, one polyline through the stations ξ = −1,
    /// the integration points ξ_g and ξ = 1, at their reference positions.
    ///
    /// Each point carries the displacement (global; from global_displacement when the element
    /// provides it and the displacement vector is set, else Rᵀ u_c(ξ) from the local DOFs),
    /// the section strain B(ξ) u_loc, the resultants at the integration points (NaN at the
    /// end nodes) and its station_role. Strains and resultants are in the local axes.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_beam_axis(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto axial_strain = make_array("axial_strain");
        auto curvature_y = make_array("curvature_y");
        auto curvature_z = make_array("curvature_z");
        auto shear_y = make_array("shear_y");
        auto shear_z = make_array("shear_z");
        auto twist_rate = make_array("twist_rate");
        auto axial_force = make_array("axial_force");
        auto moment_y = make_array("moment_y");
        auto moment_z = make_array("moment_z");
        auto shear_force_y = make_array("shear_force_y");
        auto shear_force_z = make_array("shear_force_z");
        auto torque = make_array("torque");
        auto station_role = make_code_array("station_role");

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            std::vector<vtkIdType> ids;
            ids.reserve(element.num_points() + 2);

            auto append_station = [&](double xi, std::optional<std::size_t> gp_index,
                                      StationRole role) {
                const std::array<double, 1> xi_arr = {xi};
                const auto x_ref = element.geometry().position(xi_arr);
                const Eigen::Vector3d x = Eigen::Map<const Eigen::Vector3d>(x_ref.data());

                Eigen::Vector3d u;
                if constexpr (elem::DisplacementSource<decltype(element), double>) {
                    if (displacement_) {
                        u = element.global_displacement(xi, displacement_);
                    } else {
                        u = element.rotation().transpose() * element.local_translation(xi, u_loc);
                    }
                } else {
                    u = element.rotation().transpose() * element.local_translation(xi, u_loc);
                }

                const auto e = element.strain_at(xi, u_loc);

                const vtkIdType id = points->InsertNextPoint(x[0], x[1], x[2]);
                ids.push_back(id);

                push(displacement, u);
                push(axial_strain, e[0]);
                push(curvature_y, e[1]);
                push(curvature_z, e[2]);
                push(shear_y, e[3]);
                push(shear_z, e[4]);
                push(twist_rate, e[5]);

                if (gp_index.has_value()) {
                    const auto s = element.point_resultants(*gp_index, u_loc);
                    push(axial_force, s[0]);
                    push(moment_y, s[1]);
                    push(moment_z, s[2]);
                    push(shear_force_y, s[3]);
                    push(shear_force_z, s[4]);
                    push(torque, s[5]);
                } else {
                    push(axial_force, missing());
                    push(moment_y, missing());
                    push(moment_z, missing());
                    push(shear_force_y, missing());
                    push(shear_force_z, missing());
                    push(torque, missing());
                }
                push_code(station_role, role);
            };

            append_station(-1.0, std::nullopt, StationRole::end_node);
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                append_station(element.geometry().xi(gp)[0], gp, StationRole::integration_point);
            }
            append_station(1.0, std::nullopt, StationRole::end_node);

            lines->InsertNextCell(static_cast<vtkIdType>(ids.size()));
            for (const auto id : ids) {
                lines->InsertCellPoint(id);
            }
        }

        poly->SetPoints(points);
        poly->SetLines(lines);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(axial_strain);
        poly->GetPointData()->AddArray(curvature_y);
        poly->GetPointData()->AddArray(curvature_z);
        poly->GetPointData()->AddArray(shear_y);
        poly->GetPointData()->AddArray(shear_z);
        poly->GetPointData()->AddArray(twist_rate);
        poly->GetPointData()->AddArray(axial_force);
        poly->GetPointData()->AddArray(moment_y);
        poly->GetPointData()->AddArray(moment_z);
        poly->GetPointData()->AddArray(shear_force_y);
        poly->GetPointData()->AddArray(shear_force_z);
        poly->GetPointData()->AddArray(torque);
        poly->GetPointData()->AddArray(station_role);
        add_legend<StationRole>(poly->GetFieldData(), "station_role");
        return poly;
    }

    /// Snapshot of the first section of element for its local DOFs u_loc, drawn at the end
    /// ξ = −1; empty without sections.
    template <typename Dofs>
    static mat::SectionSnapshot first_section_snapshot(const element_type& element,
                                                       const Dofs& u_loc)
    {
        return element.num_points() == 0 ? mat::SectionSnapshot{}
                                         : fall_n::elem::section_snapshot(element, 0, u_loc);
    }

    /// Snapshot of the last section of element for its local DOFs u_loc, drawn at the end
    /// ξ = 1; empty without sections.
    template <typename Dofs>
    static mat::SectionSnapshot last_section_snapshot(const element_type& element,
                                                      const Dofs& u_loc)
    {
        return element.num_points() == 0
                   ? mat::SectionSnapshot{}
                   : fall_n::elem::section_snapshot(element, element.num_points() - 1, u_loc);
    }

    /// Block "surface" of a beam model: the outline swept along each element.
    ///
    /// A ring of the outline, fitted to the section by detail::fit_outline, is placed at
    /// ξ = −1 (first section), at each integration point (its section) and at ξ = 1 (last
    /// section); consecutive rings are joined by quadrilaterals. The point fields are those of
    /// reconstruct_beam_point.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_beam_surface(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto polys = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto section_y = make_array("section_y");
        auto section_z = make_array("section_z");
        auto strain_xx = make_array("strain_xx");
        auto gamma_xy = make_array("gamma_xy");
        auto gamma_xz = make_array("gamma_xz");
        auto stress_xx = make_array("elastic_stress_xx");
        auto stress_xy = make_array("elastic_stress_xy");
        auto stress_xz = make_array("elastic_stress_xz");

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);

            std::vector<std::pair<double, mat::SectionSnapshot>> stations;
            stations.reserve(element.num_points() + 2);
            stations.emplace_back(-1.0, first_section_snapshot(element, u_loc));
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                stations.emplace_back(element.geometry().xi(gp)[0],
                                      fall_n::elem::section_snapshot(element, gp, u_loc));
            }
            stations.emplace_back(1.0, last_section_snapshot(element, u_loc));

            std::vector<std::vector<vtkIdType>> rings;
            rings.reserve(stations.size());

            for (const auto& [xi, sec_snapshot] : stations) {
                const auto profile = fit_outline(sec_snapshot, beam_profile_);
                const auto ring_size = profile.num_points();
                std::vector<vtkIdType> ring;
                ring.reserve(ring_size);
                for (std::size_t i = 0; i < ring_size; ++i) {
                    const auto yz = profile.point(i);
                    const auto field = reconstruct_beam_point(element, u_loc, xi, yz[0], yz[1],
                                                              sec_snapshot, displacement_);
                    const vtkIdType id = points->InsertNextPoint(field.reference_position[0],
                                                                 field.reference_position[1],
                                                                 field.reference_position[2]);
                    ring.push_back(id);
                    push(displacement, field.displacement);
                    push(section_y, field.y);
                    push(section_z, field.z);
                    push(strain_xx, field.strain_xx);
                    push(gamma_xy, field.gamma_xy);
                    push(gamma_xz, field.gamma_xz);
                    push(stress_xx, field.stress_xx);
                    push(stress_xy, field.stress_xy);
                    push(stress_xz, field.stress_xz);
                }
                rings.push_back(std::move(ring));
            }

            for (std::size_t s = 0; s + 1 < rings.size(); ++s) {
                const auto ring_size = rings[s].size();
                for (std::size_t i = 0; i < ring_size; ++i) {
                    const auto i1 = (i + 1) % ring_size;
                    polys->InsertNextCell(4);
                    polys->InsertCellPoint(rings[s][i]);
                    polys->InsertCellPoint(rings[s][i1]);
                    polys->InsertCellPoint(rings[s + 1][i1]);
                    polys->InsertCellPoint(rings[s + 1][i]);
                }
            }
        }

        poly->SetPoints(points);
        poly->SetPolys(polys);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(section_y);
        poly->GetPointData()->AddArray(section_z);
        poly->GetPointData()->AddArray(strain_xx);
        poly->GetPointData()->AddArray(gamma_xy);
        poly->GetPointData()->AddArray(gamma_xz);
        poly->GetPointData()->AddArray(stress_xx);
        poly->GetPointData()->AddArray(stress_xy);
        poly->GetPointData()->AddArray(stress_xz);
        return poly;
    }

    /// Block "sections" of a beam model: one closed polygon per station, the same rings as the
    /// surface block, tagged end_section at ξ = ±1 and integration_point at ξ_g.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_beam_sections(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto polys = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto section_role = make_code_array("section_role");
        auto section_y = make_array("section_y");
        auto section_z = make_array("section_z");
        auto strain_xx = make_array("strain_xx");
        auto stress_xx = make_array("elastic_stress_xx");

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);

            auto append_ring = [&](double xi, SectionRole role,
                                   const mat::SectionSnapshot& sec_snapshot) {
                const auto profile = fit_outline(sec_snapshot, beam_profile_);
                const auto ring_size = profile.num_points();
                std::vector<vtkIdType> ring;
                ring.reserve(ring_size);
                for (std::size_t i = 0; i < ring_size; ++i) {
                    const auto yz = profile.point(i);
                    const auto field = reconstruct_beam_point(element, u_loc, xi, yz[0], yz[1],
                                                              sec_snapshot, displacement_);
                    const vtkIdType id = points->InsertNextPoint(field.reference_position[0],
                                                                 field.reference_position[1],
                                                                 field.reference_position[2]);
                    ring.push_back(id);
                    push(displacement, field.displacement);
                    push_code(section_role, role);
                    push(section_y, field.y);
                    push(section_z, field.z);
                    push(strain_xx, field.strain_xx);
                    push(stress_xx, field.stress_xx);
                }

                polys->InsertNextCell(static_cast<vtkIdType>(ring.size()));
                for (const auto id : ring) {
                    polys->InsertCellPoint(id);
                }
            };

            append_ring(-1.0, SectionRole::end_section, first_section_snapshot(element, u_loc));
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                append_ring(element.geometry().xi(gp)[0], SectionRole::integration_point,
                            fall_n::elem::section_snapshot(element, gp, u_loc));
            }
            append_ring(1.0, SectionRole::end_section, last_section_snapshot(element, u_loc));
        }

        poly->SetPoints(points);
        poly->SetPolys(polys);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(section_role);
        add_legend<SectionRole>(poly->GetFieldData(), "section_role");
        poly->GetPointData()->AddArray(section_y);
        poly->GetPointData()->AddArray(section_z);
        poly->GetPointData()->AddArray(strain_xx);
        poly->GetPointData()->AddArray(stress_xx);
        return poly;
    }

    /// Block "material_sites" of a beam model: one vertex per integration point at its
    /// reference position, with the sample of Reduction::sample.
    ///
    /// The displacement is SectionSample::displacement, built from the local DOFs, so for the
    /// corotational policy it lacks the rigid motion of the element, unlike the other blocks.
    /// With a yield strain set, the section's fibers give the yield measures; a section
    /// without fibers gets zeros.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_beam_points(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto verts = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto axial_strain = make_array("axial_strain");
        auto curvature_y = make_array("curvature_y");
        auto curvature_z = make_array("curvature_z");
        auto shear_y = make_array("shear_y");
        auto shear_z = make_array("shear_z");
        auto twist_rate = make_array("twist_rate");
        auto axial_force = make_array("axial_force");
        auto moment_y = make_array("moment_y");
        auto moment_z = make_array("moment_z");
        auto shear_force_y = make_array("shear_force_y");
        auto shear_force_z = make_array("shear_force_z");
        auto torque = make_array("torque");

        // Yield measures, written when yield_strain_ > 0: yield_ratio is the largest
        // |fiber strain| of the section over yield_strain_, max_fiber_strain and
        // min_fiber_strain the extreme fiber strains, and num_yielded_fibers the count of
        // fibers with |strain| ≥ yield_strain_. Every fiber, concrete included, is compared
        // with this one yield strain. The fiber strains are those of the section snapshot, at
        // the section strain that the section stores.
        auto yield_ratio = make_array("yield_ratio");
        auto max_fiber_strain = make_array("max_fiber_strain");
        auto min_fiber_strain = make_array("min_fiber_strain");
        auto yielded_fibers = make_array("num_yielded_fibers");
        const bool has_yield = yield_strain_ > 0.0;

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                const auto sample = ReductionPolicy::sample(element, u_loc, gp);
                const vtkIdType id = points->InsertNextPoint(sample.reference_position[0],
                                                             sample.reference_position[1],
                                                             sample.reference_position[2]);
                verts->InsertNextCell(1);
                verts->InsertCellPoint(id);

                push(displacement, sample.displacement);
                push(axial_strain, sample.strain[0]);
                push(curvature_y, sample.strain[1]);
                push(curvature_z, sample.strain[2]);
                push(shear_y, sample.strain[3]);
                push(shear_z, sample.strain[4]);
                push(twist_rate, sample.strain[5]);
                push(axial_force, sample.resultants[0]);
                push(moment_y, sample.resultants[1]);
                push(moment_z, sample.resultants[2]);
                push(shear_force_y, sample.resultants[3]);
                push(shear_force_z, sample.resultants[4]);
                push(torque, sample.resultants[5]);

                if (has_yield && sample.section.has_fibers()) {
                    // ∓1e30 start the search for the extremes; the first fiber replaces them.
                    double max_eps = -1e30, min_eps = 1e30;
                    int n_yielded = 0;
                    for (const auto& f : sample.section.fibers) {
                        max_eps = std::max(max_eps, f.strain_xx);
                        min_eps = std::min(min_eps, f.strain_xx);
                        if (std::abs(f.strain_xx) >= yield_strain_)
                            ++n_yielded;
                    }
                    const double abs_max = std::max(std::abs(max_eps), std::abs(min_eps));
                    push(yield_ratio, abs_max / yield_strain_);
                    push(max_fiber_strain, max_eps);
                    push(min_fiber_strain, min_eps);
                    push(yielded_fibers, static_cast<double>(n_yielded));
                } else if (has_yield) {
                    push(yield_ratio, 0.0);
                    push(max_fiber_strain, 0.0);
                    push(min_fiber_strain, 0.0);
                    push(yielded_fibers, 0.0);
                }
            }
        }

        poly->SetPoints(points);
        poly->SetVerts(verts);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(axial_strain);
        poly->GetPointData()->AddArray(curvature_y);
        poly->GetPointData()->AddArray(curvature_z);
        poly->GetPointData()->AddArray(shear_y);
        poly->GetPointData()->AddArray(shear_z);
        poly->GetPointData()->AddArray(twist_rate);
        poly->GetPointData()->AddArray(axial_force);
        poly->GetPointData()->AddArray(moment_y);
        poly->GetPointData()->AddArray(moment_z);
        poly->GetPointData()->AddArray(shear_force_y);
        poly->GetPointData()->AddArray(shear_force_z);
        poly->GetPointData()->AddArray(torque);
        if (has_yield) {
            poly->GetPointData()->AddArray(yield_ratio);
            poly->GetPointData()->AddArray(max_fiber_strain);
            poly->GetPointData()->AddArray(min_fiber_strain);
            poly->GetPointData()->AddArray(yielded_fibers);
        }
        return poly;
    }

    /// Block "fibers" of a beam model: one vertex per fiber of every fiber section, at the
    /// reference position x₀(ξ_g) + Rᵀ (0, y_f, z_f) of its centroid.
    ///
    /// The displacement follows reconstruct_beam_point with r = (0, y_f, z_f). The fiber
    /// strain and stress come from the section snapshot: the section evaluates them at the
    /// section strain of the exported DOFs, from the committed fiber histories. Integration
    /// points without fibers add nothing.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_beam_fibers(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto verts = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto fiber_y = make_array("fiber_y");
        auto fiber_z = make_array("fiber_z");
        auto fiber_area = make_array("fiber_area");
        auto fiber_strain_xx = make_array("fiber_strain_xx");
        auto fiber_stress_xx = make_array("fiber_stress_xx");

        // Written when yield_strain_ > 0: yield_ratio is |fiber strain| over yield_strain_,
        // yielded is 1 when that ratio is ≥ 1 and 0 otherwise, element_id is the position of
        // the element in the model and integration_point_id the index of its integration
        // point. Every fiber, concrete included, is compared with this one yield strain.
        auto yield_ratio = make_array("yield_ratio");
        auto yielded = make_array("yielded");
        auto element_id = make_array("element_id");
        auto point_id = make_array("integration_point_id");
        const bool has_yield = yield_strain_ > 0.0;

        std::size_t elem_counter = 0;
        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                const auto site = ReductionPolicy::sample(element, u_loc, gp);
                if (!site.section.has_fibers()) {
                    continue;
                }

                const auto xi = element.geometry().xi(gp)[0];
                const auto theta = element.local_rotation(xi, u_loc);
                const auto u_center = element.local_translation(xi, u_loc);
                const auto& R = element.rotation();

                for (const auto& fiber : site.section.fibers) {
                    const Eigen::Vector3d offset_local{0.0, fiber.y, fiber.z};
                    const Eigen::Vector3d u_local = u_center + theta.cross(offset_local);
                    const Eigen::Vector3d x =
                        site.reference_position + R.transpose() * offset_local;

                    Eigen::Vector3d u_disp;
                    if constexpr (elem::DisplacementSource<decltype(element), double>) {
                        if (displacement_) {
                            u_disp = element.global_displacement(xi, displacement_) +
                                     R.transpose() * theta.cross(offset_local);
                        } else {
                            u_disp = R.transpose() * u_local;
                        }
                    } else {
                        u_disp = R.transpose() * u_local;
                    }

                    const vtkIdType id = points->InsertNextPoint(x[0], x[1], x[2]);
                    verts->InsertNextCell(1);
                    verts->InsertCellPoint(id);
                    push(displacement, u_disp);
                    push(fiber_y, fiber.y);
                    push(fiber_z, fiber.z);
                    push(fiber_area, fiber.area);
                    push(fiber_strain_xx, fiber.strain_xx);
                    push(fiber_stress_xx, fiber.stress_xx);

                    if (has_yield) {
                        const double di = std::abs(fiber.strain_xx) / yield_strain_;
                        push(yield_ratio, di);
                        push(yielded, di >= 1.0 ? 1.0 : 0.0);
                        push(element_id, static_cast<double>(
                                             solve::detail::element_place(*model_, elem_counter)));
                        push(point_id, static_cast<double>(gp));
                    }
                }
            }
            ++elem_counter;
        }

        poly->SetPoints(points);
        poly->SetVerts(verts);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(fiber_y);
        poly->GetPointData()->AddArray(fiber_z);
        poly->GetPointData()->AddArray(fiber_area);
        poly->GetPointData()->AddArray(fiber_strain_xx);
        poly->GetPointData()->AddArray(fiber_stress_xx);
        if (has_yield) {
            poly->GetPointData()->AddArray(yield_ratio);
            poly->GetPointData()->AddArray(yielded);
            poly->GetPointData()->AddArray(element_id);
            poly->GetPointData()->AddArray(point_id);
        }
        return poly;
    }

    /// Block "axis" of a shell model: the boundary of each element's grid (make_grid) on the
    /// reference mid-surface, as two-point lines, with the displacement of the mid-surface in
    /// global components (from global_displacement when the element provides it and the
    /// displacement vector is set, else Rᵀ u_m from the local DOFs).
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_shell_axis(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();
        auto displacement = make_array("displacement", 3);

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            const auto grid = make_grid(element.num_nodes());

            std::vector<vtkIdType> ids(grid.points.size());
            for (std::size_t i = 0; i < grid.points.size(); ++i) {
                const auto x_ref = element.geometry().position(grid.points[i]);
                const Eigen::Vector3d x = Eigen::Map<const Eigen::Vector3d>(x_ref.data());

                Eigen::Vector3d u;
                if constexpr (elem::DisplacementSource<decltype(element), std::array<double, 2>>) {
                    if (displacement_) {
                        u = element.global_displacement(grid.points[i], displacement_);
                    } else {
                        u = element.rotation().transpose() *
                            element.local_translation(grid.points[i], u_loc);
                    }
                } else {
                    u = element.rotation().transpose() *
                        element.local_translation(grid.points[i], u_loc);
                }

                ids[i] = points->InsertNextPoint(x[0], x[1], x[2]);
                push(displacement, u);
            }
            for (const auto& edge : grid.edges) {
                lines->InsertNextCell(2);
                lines->InsertCellPoint(ids[edge[0]]);
                lines->InsertCellPoint(ids[edge[1]]);
            }
        }

        poly->SetPoints(points);
        poly->SetLines(lines);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        return poly;
    }

    /// Block "surface" of a shell model: the bottom (ζ = −½) and top (ζ = ½) faces of each
    /// element as the quadrilaterals of its grid, with the fields of
    /// Reduction::thickness_point.
    ///
    /// When the element provides global_displacement and the displacement vector is set, the
    /// displacement is u_g + Rᵀ (θ × (0, 0, z)), with u_g the interpolated global nodal
    /// translations, so the warped faces of corotational shells follow the rigid motion.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_shell_surface(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto polys = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto thickness_offset = make_array("thickness_offset");
        auto strain_xx = make_array("strain_xx");
        auto strain_yy = make_array("strain_yy");
        auto gamma_xy = make_array("gamma_xy");
        auto stress_xx = make_array("elastic_stress_xx");
        auto stress_yy = make_array("elastic_stress_yy");
        auto stress_xy = make_array("elastic_stress_xy");

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            const auto grid = make_grid(element.num_nodes());

            for (const double zeta : {-0.5, 0.5}) {
                std::vector<vtkIdType> ids(grid.points.size());
                for (std::size_t i = 0; i < grid.points.size(); ++i) {
                    auto field =
                        ReductionPolicy::thickness_point(element, u_loc, grid.points[i], zeta);

                    // The total global displacement replaces the one from the local DOFs,
                    // which lacks the rigid motion of a corotational shell.
                    if constexpr (elem::DisplacementSource<decltype(element),
                                                           std::array<double, 2>>) {
                        if (displacement_) {
                            const auto theta = element.local_rotation(grid.points[i], u_loc);
                            const Eigen::Vector3d offset{0.0, 0.0, field.offset};
                            field.displacement =
                                element.global_displacement(grid.points[i], displacement_) +
                                element.rotation().transpose() * theta.cross(offset);
                        }
                    }

                    ids[i] = points->InsertNextPoint(field.reference_position[0],
                                                     field.reference_position[1],
                                                     field.reference_position[2]);
                    push(displacement, field.displacement);
                    push(thickness_offset, field.offset);
                    push(strain_xx, field.strain_xx);
                    push(strain_yy, field.strain_yy);
                    push(gamma_xy, field.gamma_xy);
                    push(stress_xx, field.stress_xx);
                    push(stress_yy, field.stress_yy);
                    push(stress_xy, field.stress_xy);
                }

                for (const auto& quad : grid.quads) {
                    polys->InsertNextCell(4);
                    polys->InsertCellPoint(ids[quad[0]]);
                    polys->InsertCellPoint(ids[quad[1]]);
                    polys->InsertCellPoint(ids[quad[2]]);
                    polys->InsertCellPoint(ids[quad[3]]);
                }
            }
        }

        poly->SetPoints(points);
        poly->SetPolys(polys);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(thickness_offset);
        poly->GetPointData()->AddArray(strain_xx);
        poly->GetPointData()->AddArray(strain_yy);
        poly->GetPointData()->AddArray(gamma_xy);
        poly->GetPointData()->AddArray(stress_xx);
        poly->GetPointData()->AddArray(stress_yy);
        poly->GetPointData()->AddArray(stress_xy);
        return poly;
    }

    /// Block "sections" of a shell model: at each integration point, one polyline through the
    /// samples of the thickness profile, with the fields of Reduction::thickness_point.
    ///
    /// The displacement comes from the local DOFs, without the replacement of the surface
    /// block, so for a corotational shell it lacks the rigid motion.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_shell_sections(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto thickness_offset = make_array("thickness_offset");
        auto strain_xx = make_array("strain_xx");
        auto stress_xx = make_array("elastic_stress_xx");

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                std::vector<vtkIdType> ids;
                ids.reserve(ThicknessType::num_offsets());

                for (std::size_t k = 0; k < ThicknessType::num_offsets(); ++k) {
                    const auto field = ReductionPolicy::sample_thickness(
                        element, u_loc, ReductionPolicy::sample(element, u_loc, gp),
                        thickness_profile_.offset(k));
                    const vtkIdType id = points->InsertNextPoint(field.reference_position[0],
                                                                 field.reference_position[1],
                                                                 field.reference_position[2]);
                    ids.push_back(id);
                    push(displacement, field.displacement);
                    push(thickness_offset, field.offset);
                    push(strain_xx, field.strain_xx);
                    push(stress_xx, field.stress_xx);
                }

                lines->InsertNextCell(static_cast<vtkIdType>(ids.size()));
                for (const auto id : ids) {
                    lines->InsertCellPoint(id);
                }
            }
        }

        poly->SetPoints(points);
        poly->SetLines(lines);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(thickness_offset);
        poly->GetPointData()->AddArray(strain_xx);
        poly->GetPointData()->AddArray(stress_xx);
        return poly;
    }

    /// Block "material_sites" of a shell model: one vertex per integration point at its
    /// reference position, with the displacement of SectionSample (from the local DOFs) and
    /// the eight generalized strains of the shell in the local axes.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_shell_points(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto verts = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = make_array("displacement", 3);
        auto membrane_11 = make_array("membrane_11");
        auto membrane_22 = make_array("membrane_22");
        auto membrane_12 = make_array("membrane_12");
        auto curvature_11 = make_array("curvature_11");
        auto curvature_22 = make_array("curvature_22");
        auto curvature_12 = make_array("curvature_12");
        auto shear_13 = make_array("shear_13");
        auto shear_23 = make_array("shear_23");

        for (const auto& element : model_->elements()) {
            const auto u_loc = accessor(element);
            for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                const auto sample = ReductionPolicy::sample(element, u_loc, gp);
                const vtkIdType id = points->InsertNextPoint(sample.reference_position[0],
                                                             sample.reference_position[1],
                                                             sample.reference_position[2]);
                verts->InsertNextCell(1);
                verts->InsertCellPoint(id);
                push(displacement, sample.displacement);
                push(membrane_11, sample.strain[0]);
                push(membrane_22, sample.strain[1]);
                push(membrane_12, sample.strain[2]);
                push(curvature_11, sample.strain[3]);
                push(curvature_22, sample.strain[4]);
                push(curvature_12, sample.strain[5]);
                push(shear_13, sample.strain[6]);
                push(shear_23, sample.strain[7]);
            }
        }

        poly->SetPoints(points);
        poly->SetVerts(verts);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(membrane_11);
        poly->GetPointData()->AddArray(membrane_22);
        poly->GetPointData()->AddArray(membrane_12);
        poly->GetPointData()->AddArray(curvature_11);
        poly->GetPointData()->AddArray(curvature_22);
        poly->GetPointData()->AddArray(curvature_12);
        poly->GetPointData()->AddArray(shear_13);
        poly->GetPointData()->AddArray(shear_23);
        return poly;
    }
};

/// Calls visitor with element viewed as its concrete type.
///
/// The accepted types, matched exactly and in this order, are elem::Beam<mat::Timoshenko3D, 3>
/// with the small-rotation and the corotational policy, elem::TimoshenkoBeam<2>, <3> and <4>,
/// and elem::MITC4, MITC9 and MITC16 with the small-rotation and the corotational policy.
///
/// \tparam F  callable with a const reference to each accepted type
/// \throws fall_n::Error of kind unsupported when element has any other type
template <typename F>
void dispatch(const Element<3>& element, F&& visitor)
{
    if (const auto* beam = element.template as<elem::Beam<mat::Timoshenko3D, 3>>()) {
        visitor(*beam);
        return;
    }
    if (const auto* beam =
            element.template as<elem::Beam<mat::Timoshenko3D, 3, kin::beam::Corotational>>()) {
        visitor(*beam);
        return;
    }
    if (const auto* beam = element.template as<elem::TimoshenkoBeam<2>>()) {
        visitor(*beam);
        return;
    }
    if (const auto* beam = element.template as<elem::TimoshenkoBeam<3>>()) {
        visitor(*beam);
        return;
    }
    if (const auto* beam = element.template as<elem::TimoshenkoBeam<4>>()) {
        visitor(*beam);
        return;
    }
    // MITC shells: small-rotation, then corotational.
    if (const auto* s = element.template as<elem::MITC4<>>()) {
        visitor(*s);
        return;
    }
    if (const auto* s = element.template as<elem::MITC9<>>()) {
        visitor(*s);
        return;
    }
    if (const auto* s = element.template as<elem::MITC16<>>()) {
        visitor(*s);
        return;
    }
    if (const auto* s = element.template as<
                        elem::MITC4<mat::Shell3D, fall_n::kin::shell::detail::Corotational>>()) {
        visitor(*s);
        return;
    }
    if (const auto* s = element.template as<
                        elem::MITC9<mat::Shell3D, fall_n::kin::shell::detail::Corotational>>()) {
        visitor(*s);
        return;
    }
    if (const auto* s = element.template as<
                        elem::MITC16<mat::Shell3D, fall_n::kin::shell::detail::Corotational>>()) {
        visitor(*s);
        return;
    }
    throw Error{
        ErrorKind::unsupported,
        std::string("fall_n::io::vtk::FrameExporter: unsupported structural element type '") +
            element.concrete_type().name() + "'."};
}

/// Calls visitor with the element of a model of several types, by its concrete type.
///
/// \tparam F  callable with a const reference to each beam or shell type of the list
/// \throws fall_n::Error of kind unsupported when the element is neither a beam nor a shell
template <typename... Es, typename F>
void dispatch(const elem::ElementRef<Es...>& element, F&& visitor)
{
    element.visit([&visitor](const auto& concrete) {
        using E = std::remove_cvref_t<decltype(concrete)>;
        if constexpr (is_beam<E>::value || is_shell<E>::value) {
            visitor(concrete);
        } else {
            throw Error{ErrorKind::unsupported,
                        "fall_n::io::vtk::FrameExporter: an element of the model is neither a "
                        "beam nor a shell."};
        }
    });
}

/// Whether the elements of a model may be of several types: those of the handle Element<3>, and
/// those of a model that lists its types.
template <typename E>
inline constexpr bool is_mixed = std::same_as<E, Element<3>> || elem::detail::is_element_ref<E>;

} // namespace detail

/// VTK multiblock export of a beam or shell model: axis, surface, sections, material sites and
/// fibers.
///
/// write(path) writes the index path (.vtm) and, next to it, one ASCII .vtp per block, in this
/// index order (detail::write_index):
///  0. "axis": beams, one polyline per element through ξ = −1, the integration points and
///     ξ = 1; shells, the boundary of the element grid on the mid-surface;
///  1. "surface": beams, the section outline swept along the element; shells, the bottom and
///     top faces;
///  2. "sections": beams, one outline polygon per station; shells, one line through the
///     thickness samples at each integration point;
///  3. "material_sites": one vertex per integration point;
///  4. "fibers": one vertex per fiber of each fiber section; detail::empty_block() for a shell
///     model and for a mixed model without fibers.
///
/// Points are reference positions in global coordinates. The point array "displacement" is
/// the displacement in global components [L] and the active vector of each block, so warping
/// by it draws the deformed shape. The other arrays are scalars in the units of the model,
/// and their components refer to the local axes of the element frame (the rows of
/// element.rotation()); NaN marks a missing value. By name:
///  - section_y, section_z: coordinates of a ring point in the local section axes [L];
///    thickness_offset: signed distance z from the shell mid-surface along e₃ [L];
///  - axial_strain ε [-], curvature_y κ_y and curvature_z κ_z [1/L], shear_y γ_y and shear_z
///    γ_z [-], twist_rate θ' [rad/L]: the beam section strain;
///  - axial_force N, shear_force_y V_y, shear_force_z V_z [F], moment_y M_y, moment_z M_z and
///    torque T [F·L]: the beam resultants, at integration points only;
///  - membrane_11, membrane_22, membrane_12 [-], curvature_11, curvature_22, curvature_12
///    [1/L], shear_13, shear_23 [-]: the shell generalized strain;
///  - strain_xx, strain_yy, gamma_xy, gamma_xz [-]: the point strains of Reduction.hh (γ
///    engineering); elastic_stress_xx, elastic_stress_yy, elastic_stress_xy and
///    elastic_stress_xz [F/L²]: their elastic estimates, not the stresses of the section laws;
///  - fiber_y, fiber_z [L], fiber_area [L²], fiber_strain_xx [-], fiber_stress_xx [F/L²]: the
///    fiber state of the section snapshot, at the section strain that the section stores;
///  - with a yield strain set (set_yield_strain): yield_ratio, max_fiber_strain,
///    min_fiber_strain and num_yielded_fibers on the material sites, and yield_ratio,
///    yielded, element_id and integration_point_id on the fibers;
///  - station_role (axis) and section_role (sections): Int32 codes of StationRole and
///    SectionRole, with their legends station_role_labels and section_role_labels.
///
/// Every block also carries the field-data string "schema" = frame_schema_id.
///
/// This primary template serves a model of one beam or shell element type, and each block
/// holds only the arrays of that family. The specialization for models of the handle
/// Element<3> writes every array in every block.
///
/// \tparam ModelType      model whose element_type is one type that Reduction supports
/// \tparam OutlineType    outline of the beam sections, a model of Outline
/// \tparam ThicknessType  samples through the shell thickness, a model of Thickness with a
///                            static num_offsets()
template <typename ModelType,
          typename OutlineType = RectangleOutline<1>,
          typename ThicknessType = ThicknessSamples<3>>
class FrameExporter : public detail::FrameExporterBase<ModelType, OutlineType, ThicknessType> {
    /// Implementation that holds the state and writes the blocks.
    using Base = detail::FrameExporterBase<ModelType, OutlineType, ThicknessType>;

public:
    /// Exporter of model that reads the displacement vector of the model.
    ///
    /// \param model              model to export; it must outlive the exporter (not checked)
    /// \param beam_profile       outline of the beam sections; by default a rectangle with
    ///                           one point inside each edge, fitted to each section
    /// \param thickness_profile  samples through the shell thickness; by default the two
    ///                           faces and the mid-surface
    explicit FrameExporter(const ModelType& model,
                           OutlineType beam_profile = {},
                           ThicknessType thickness_profile = {})
        : Base(model, std::move(beam_profile), std::move(thickness_profile))
    {
    }
};

/// FrameExporter for a model that may mix beam and shell types: one of the handle Element<3>, or
/// one that lists its element types.
///
/// Every element is visited as its concrete type through detail::dispatch, which throws for a
/// type outside its list, such as a solid. Each block carries the union of the arrays that the primary template
/// writes in it for beams and for shells, and the Int32 code array "structural_family" (beam
/// or shell, legend structural_family_labels), with NaN where an array does not apply. Shell
/// points have the station_role none on the axis and the section_role integration_point on
/// the sections, and with a yield strain set the shell material sites get zero yield
/// measures. The fibers block is detail::empty_block() when no element has fibers. write()
/// checks that every point array has one tuple per point before writing.
///
/// \tparam ModelType      model whose element_type is Element<3> or an elem::ElementRef
/// \tparam OutlineType    outline of the beam sections, a model of Outline (checked at
///                         compile time)
/// \tparam ThicknessType  samples through the shell thickness, a model of Thickness with a
///                            static num_offsets() (the concept is checked at compile time)
template <typename ModelType, typename OutlineType, typename ThicknessType>
    requires detail::is_mixed<typename ModelType::element_type>
class FrameExporter<ModelType, OutlineType, ThicknessType> {
    const ModelType* model_{nullptr};   ///< exported model; not owned
    OutlineType beam_profile_{};        ///< outline drawn when no fit applies
    ThicknessType thickness_profile_{}; ///< samples of the shell sections
    /// Local PETSc vector of the model DOFs that write() reads; not owned.
    petsc::DofField displacement_{};
    /// Yield strain ε_y of the yield measures [-]; 0 omits them.
    double yield_strain_{0.0};
    /// Whose elements the files hold on several ranks.
    petsc::Scope scope_{petsc::Scope::all_ranks};

    static_assert(Outline<OutlineType>, "OutlineType must satisfy io::vtk::Outline.");
    static_assert(Thickness<ThicknessType>, "ThicknessType must satisfy io::vtk::Thickness.");

    /// Checks that every numeric point array of poly has one tuple per point.
    ///
    /// \param name  block name, quoted in the message
    /// \throws fall_n::Error of kind usage naming the block and the array when a size differs
    static void validate_poly_block(vtkPolyData* poly, std::string_view name)
    {
        const auto npts = poly->GetNumberOfPoints();
        auto* pdata = poly->GetPointData();
        for (int i = 0; i < pdata->GetNumberOfArrays(); ++i) {
            auto* arr = pdata->GetArray(i);
            if (arr == nullptr)
                continue;
            if (arr->GetNumberOfTuples() != npts) {
                throw Error{ErrorKind::usage,
                            "fall_n::io::vtk::FrameExporter::write: block '" + std::string(name) +
                                "' has " + std::to_string(npts) + " points but array '" +
                                arr->GetName() + "' has " +
                                std::to_string(arr->GetNumberOfTuples()) + " tuples."};
            }
        }
    }

    /// Block "axis": for beams, the polylines of the single-type exporter; for shells, the
    /// boundary of the element grid with NaN beam arrays and the station_role none.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_axis_block(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = detail::make_array("displacement", 3);
        auto family = make_code_array("structural_family");
        auto axial_strain = detail::make_array("axial_strain");
        auto curvature_y = detail::make_array("curvature_y");
        auto curvature_z = detail::make_array("curvature_z");
        auto shear_y = detail::make_array("shear_y");
        auto shear_z = detail::make_array("shear_z");
        auto twist_rate = detail::make_array("twist_rate");
        auto axial_force = detail::make_array("axial_force");
        auto moment_y = detail::make_array("moment_y");
        auto moment_z = detail::make_array("moment_z");
        auto shear_force_y = detail::make_array("shear_force_y");
        auto shear_force_z = detail::make_array("shear_force_z");
        auto torque = detail::make_array("torque");
        auto station_role = make_code_array("station_role");

        for (const auto& wrapped : model_->elements()) {
            detail::dispatch(wrapped, [&](const auto& element) {
                using ElementType = std::remove_cvref_t<decltype(element)>;
                const auto u_loc = accessor(element);

                if constexpr (detail::is_beam<ElementType>::value) {
                    std::vector<vtkIdType> ids;
                    ids.reserve(element.num_points() + 2);

                    auto append_station = [&](double xi, std::optional<std::size_t> gp_index,
                                              StationRole role) {
                        const std::array<double, 1> xi_arr = {xi};
                        const auto x_ref = element.geometry().position(xi_arr);
                        const Eigen::Vector3d x = Eigen::Map<const Eigen::Vector3d>(x_ref.data());

                        // The global DOFs give the displacement where the element allows it,
                        // so the warped polylines of adjacent elements stay connected; the
                        // corotational local DOFs hold only the deformational part.
                        Eigen::Vector3d u;
                        if constexpr (elem::DisplacementSource<decltype(element), double>) {
                            if (displacement_) {
                                u = element.global_displacement(xi, displacement_);
                            } else {
                                u = element.rotation().transpose() *
                                    element.local_translation(xi, u_loc);
                            }
                        } else {
                            u = element.rotation().transpose() *
                                element.local_translation(xi, u_loc);
                        }

                        const auto e = element.strain_at(xi, u_loc);

                        const vtkIdType id = points->InsertNextPoint(x[0], x[1], x[2]);
                        ids.push_back(id);

                        detail::push(displacement, u);
                        push_code(family, StructuralFamily::beam);
                        detail::push(axial_strain, e[0]);
                        detail::push(curvature_y, e[1]);
                        detail::push(curvature_z, e[2]);
                        detail::push(shear_y, e[3]);
                        detail::push(shear_z, e[4]);
                        detail::push(twist_rate, e[5]);
                        if (gp_index.has_value()) {
                            const auto s = element.point_resultants(*gp_index, u_loc);
                            detail::push(axial_force, s[0]);
                            detail::push(moment_y, s[1]);
                            detail::push(moment_z, s[2]);
                            detail::push(shear_force_y, s[3]);
                            detail::push(shear_force_z, s[4]);
                            detail::push(torque, s[5]);
                        } else {
                            detail::push(axial_force, detail::missing());
                            detail::push(moment_y, detail::missing());
                            detail::push(moment_z, detail::missing());
                            detail::push(shear_force_y, detail::missing());
                            detail::push(shear_force_z, detail::missing());
                            detail::push(torque, detail::missing());
                        }
                        push_code(station_role, role);
                    };

                    append_station(-1.0, std::nullopt, StationRole::end_node);
                    for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                        append_station(element.geometry().xi(gp)[0], gp,
                                       StationRole::integration_point);
                    }
                    append_station(1.0, std::nullopt, StationRole::end_node);

                    lines->InsertNextCell(static_cast<vtkIdType>(ids.size()));
                    for (const auto id : ids)
                        lines->InsertCellPoint(id);
                } else {
                    const auto grid = detail::make_grid(element.num_nodes());

                    std::vector<vtkIdType> ids(grid.points.size());
                    for (std::size_t i = 0; i < grid.points.size(); ++i) {
                        const auto x_ref = element.geometry().position(grid.points[i]);
                        const Eigen::Vector3d x = Eigen::Map<const Eigen::Vector3d>(x_ref.data());

                        Eigen::Vector3d u;
                        if constexpr (elem::DisplacementSource<decltype(element),
                                                               std::array<double, 2>>) {
                            if (displacement_) {
                                u = element.global_displacement(grid.points[i], displacement_);
                            } else {
                                u = element.rotation().transpose() *
                                    element.local_translation(grid.points[i], u_loc);
                            }
                        } else {
                            u = element.rotation().transpose() *
                                element.local_translation(grid.points[i], u_loc);
                        }

                        ids[i] = points->InsertNextPoint(x[0], x[1], x[2]);
                        detail::push(displacement, u);
                        push_code(family, StructuralFamily::shell);
                        detail::push(axial_strain, detail::missing());
                        detail::push(curvature_y, detail::missing());
                        detail::push(curvature_z, detail::missing());
                        detail::push(shear_y, detail::missing());
                        detail::push(shear_z, detail::missing());
                        detail::push(twist_rate, detail::missing());
                        detail::push(axial_force, detail::missing());
                        detail::push(moment_y, detail::missing());
                        detail::push(moment_z, detail::missing());
                        detail::push(shear_force_y, detail::missing());
                        detail::push(shear_force_z, detail::missing());
                        detail::push(torque, detail::missing());
                        push_code(station_role, StationRole::none);
                    }
                    for (const auto& edge : grid.edges) {
                        lines->InsertNextCell(2);
                        lines->InsertCellPoint(ids[edge[0]]);
                        lines->InsertCellPoint(ids[edge[1]]);
                    }
                }
            });
        }

        poly->SetPoints(points);
        poly->SetLines(lines);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(family);
        add_legend<StructuralFamily>(poly->GetFieldData(), "structural_family");
        poly->GetPointData()->AddArray(axial_strain);
        poly->GetPointData()->AddArray(curvature_y);
        poly->GetPointData()->AddArray(curvature_z);
        poly->GetPointData()->AddArray(shear_y);
        poly->GetPointData()->AddArray(shear_z);
        poly->GetPointData()->AddArray(twist_rate);
        poly->GetPointData()->AddArray(axial_force);
        poly->GetPointData()->AddArray(moment_y);
        poly->GetPointData()->AddArray(moment_z);
        poly->GetPointData()->AddArray(shear_force_y);
        poly->GetPointData()->AddArray(shear_force_z);
        poly->GetPointData()->AddArray(torque);
        poly->GetPointData()->AddArray(station_role);
        add_legend<StationRole>(poly->GetFieldData(), "station_role");
        return poly;
    }

    /// Block "surface": the swept outlines of the beams (reconstruct_beam_point) and the
    /// bottom and top faces of the shells (Reduction::thickness_point, with the global
    /// displacement where the element provides it). The shell points leave gamma_xz and
    /// elastic_stress_xz NaN.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_surface_block(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto polys = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = detail::make_array("displacement", 3);
        auto family = make_code_array("structural_family");
        auto section_y = detail::make_array("section_y");
        auto section_z = detail::make_array("section_z");
        auto thickness_offset = detail::make_array("thickness_offset");
        auto strain_xx = detail::make_array("strain_xx");
        auto strain_yy = detail::make_array("strain_yy");
        auto gamma_xy = detail::make_array("gamma_xy");
        auto gamma_xz = detail::make_array("gamma_xz");
        auto stress_xx = detail::make_array("elastic_stress_xx");
        auto stress_yy = detail::make_array("elastic_stress_yy");
        auto stress_xy = detail::make_array("elastic_stress_xy");
        auto stress_xz = detail::make_array("elastic_stress_xz");

        for (const auto& wrapped : model_->elements()) {
            detail::dispatch(wrapped, [&](const auto& element) {
                using ElementType = std::remove_cvref_t<decltype(element)>;
                const auto u_loc = accessor(element);

                if constexpr (detail::is_beam<ElementType>::value) {
                    auto first_snapshot = element.num_points() == 0
                                              ? mat::SectionSnapshot{}
                                              : fall_n::elem::section_snapshot(element, 0, u_loc);
                    auto last_snapshot = element.num_points() == 0
                                             ? mat::SectionSnapshot{}
                                             : fall_n::elem::section_snapshot(
                                                   element, element.num_points() - 1, u_loc);

                    std::vector<std::pair<double, mat::SectionSnapshot>> stations;
                    stations.reserve(element.num_points() + 2);
                    stations.emplace_back(-1.0, first_snapshot);
                    for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                        stations.emplace_back(element.geometry().xi(gp)[0],
                                              fall_n::elem::section_snapshot(element, gp, u_loc));
                    }
                    stations.emplace_back(1.0, last_snapshot);

                    std::vector<std::vector<vtkIdType>> rings;
                    rings.reserve(stations.size());

                    for (const auto& [xi, sec_snapshot] : stations) {
                        const auto profile = detail::fit_outline(sec_snapshot, beam_profile_);
                        const auto ring_size = profile.num_points();
                        std::vector<vtkIdType> ring;
                        ring.reserve(ring_size);

                        for (std::size_t i = 0; i < ring_size; ++i) {
                            const auto yz = profile.point(i);
                            const auto field = detail::reconstruct_beam_point(
                                element, u_loc, xi, yz[0], yz[1], sec_snapshot, displacement_);
                            const vtkIdType id = points->InsertNextPoint(
                                field.reference_position[0], field.reference_position[1],
                                field.reference_position[2]);
                            ring.push_back(id);
                            detail::push(displacement, field.displacement);
                            push_code(family, StructuralFamily::beam);
                            detail::push(section_y, field.y);
                            detail::push(section_z, field.z);
                            detail::push(thickness_offset, detail::missing());
                            detail::push(strain_xx, field.strain_xx);
                            detail::push(strain_yy, detail::missing());
                            detail::push(gamma_xy, field.gamma_xy);
                            detail::push(gamma_xz, field.gamma_xz);
                            detail::push(stress_xx, field.stress_xx);
                            detail::push(stress_yy, detail::missing());
                            detail::push(stress_xy, field.stress_xy);
                            detail::push(stress_xz, field.stress_xz);
                        }
                        rings.push_back(std::move(ring));
                    }

                    for (std::size_t s = 0; s + 1 < rings.size(); ++s) {
                        const auto ring_size = rings[s].size();
                        for (std::size_t i = 0; i < ring_size; ++i) {
                            const auto i1 = (i + 1) % ring_size;
                            polys->InsertNextCell(4);
                            polys->InsertCellPoint(rings[s][i]);
                            polys->InsertCellPoint(rings[s][i1]);
                            polys->InsertCellPoint(rings[s + 1][i1]);
                            polys->InsertCellPoint(rings[s + 1][i]);
                        }
                    }
                } else {
                    const auto grid = detail::make_grid(element.num_nodes());

                    for (const double zeta : {-0.5, 0.5}) {
                        std::vector<vtkIdType> ids(grid.points.size());
                        for (std::size_t i = 0; i < grid.points.size(); ++i) {
                            auto field = Reduction<ElementType>::thickness_point(
                                element, u_loc, grid.points[i], zeta);

                            // The total global displacement replaces the one from the local
                            // DOFs, which lacks the rigid motion of a corotational shell.
                            if constexpr (elem::DisplacementSource<decltype(element),
                                                                   std::array<double, 2>>) {
                                if (displacement_) {
                                    const auto theta =
                                        element.local_rotation(grid.points[i], u_loc);
                                    const Eigen::Vector3d offset{0.0, 0.0, field.offset};
                                    field.displacement =
                                        element.global_displacement(grid.points[i], displacement_) +
                                        element.rotation().transpose() * theta.cross(offset);
                                }
                            }

                            ids[i] = points->InsertNextPoint(field.reference_position[0],
                                                             field.reference_position[1],
                                                             field.reference_position[2]);
                            detail::push(displacement, field.displacement);
                            push_code(family, StructuralFamily::shell);
                            detail::push(section_y, detail::missing());
                            detail::push(section_z, detail::missing());
                            detail::push(thickness_offset, field.offset);
                            detail::push(strain_xx, field.strain_xx);
                            detail::push(strain_yy, field.strain_yy);
                            detail::push(gamma_xy, field.gamma_xy);
                            detail::push(gamma_xz, detail::missing());
                            detail::push(stress_xx, field.stress_xx);
                            detail::push(stress_yy, field.stress_yy);
                            detail::push(stress_xy, field.stress_xy);
                            detail::push(stress_xz, detail::missing());
                        }

                        for (const auto& quad : grid.quads) {
                            polys->InsertNextCell(4);
                            polys->InsertCellPoint(ids[quad[0]]);
                            polys->InsertCellPoint(ids[quad[1]]);
                            polys->InsertCellPoint(ids[quad[2]]);
                            polys->InsertCellPoint(ids[quad[3]]);
                        }
                    }
                }
            });
        }

        poly->SetPoints(points);
        poly->SetPolys(polys);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(family);
        add_legend<StructuralFamily>(poly->GetFieldData(), "structural_family");
        poly->GetPointData()->AddArray(section_y);
        poly->GetPointData()->AddArray(section_z);
        poly->GetPointData()->AddArray(thickness_offset);
        poly->GetPointData()->AddArray(strain_xx);
        poly->GetPointData()->AddArray(strain_yy);
        poly->GetPointData()->AddArray(gamma_xy);
        poly->GetPointData()->AddArray(gamma_xz);
        poly->GetPointData()->AddArray(stress_xx);
        poly->GetPointData()->AddArray(stress_yy);
        poly->GetPointData()->AddArray(stress_xy);
        poly->GetPointData()->AddArray(stress_xz);
        return poly;
    }

    /// Block "sections": one outline polygon per beam station (end_section at ξ = ±1,
    /// integration_point at ξ_g) and, for shells, one polyline through the thickness samples
    /// at each integration point (integration_point), whose displacement comes from the local
    /// DOFs and so lacks the rigid motion of a corotational shell.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_sections_block(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto polys = vtkSmartPointer<vtkCellArray>::New();
        auto lines = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = detail::make_array("displacement", 3);
        auto family = make_code_array("structural_family");
        auto section_role = make_code_array("section_role");
        auto section_y = detail::make_array("section_y");
        auto section_z = detail::make_array("section_z");
        auto thickness_offset = detail::make_array("thickness_offset");
        auto strain_xx = detail::make_array("strain_xx");
        auto stress_xx = detail::make_array("elastic_stress_xx");

        for (const auto& wrapped : model_->elements()) {
            detail::dispatch(wrapped, [&](const auto& element) {
                using ElementType = std::remove_cvref_t<decltype(element)>;
                const auto u_loc = accessor(element);

                if constexpr (detail::is_beam<ElementType>::value) {
                    auto first_snapshot = element.num_points() == 0
                                              ? mat::SectionSnapshot{}
                                              : fall_n::elem::section_snapshot(element, 0, u_loc);
                    auto last_snapshot = element.num_points() == 0
                                             ? mat::SectionSnapshot{}
                                             : fall_n::elem::section_snapshot(
                                                   element, element.num_points() - 1, u_loc);

                    auto append_ring = [&](double xi, SectionRole role,
                                           const mat::SectionSnapshot& snapshot) {
                        const auto profile = detail::fit_outline(snapshot, beam_profile_);
                        const auto ring_size = profile.num_points();
                        std::vector<vtkIdType> ring;
                        ring.reserve(ring_size);

                        for (std::size_t i = 0; i < ring_size; ++i) {
                            const auto yz = profile.point(i);
                            const auto field = detail::reconstruct_beam_point(
                                element, u_loc, xi, yz[0], yz[1], snapshot, displacement_);
                            const vtkIdType id = points->InsertNextPoint(
                                field.reference_position[0], field.reference_position[1],
                                field.reference_position[2]);
                            ring.push_back(id);
                            detail::push(displacement, field.displacement);
                            push_code(family, StructuralFamily::beam);
                            push_code(section_role, role);
                            detail::push(section_y, field.y);
                            detail::push(section_z, field.z);
                            detail::push(thickness_offset, detail::missing());
                            detail::push(strain_xx, field.strain_xx);
                            detail::push(stress_xx, field.stress_xx);
                        }

                        polys->InsertNextCell(static_cast<vtkIdType>(ring.size()));
                        for (const auto id : ring)
                            polys->InsertCellPoint(id);
                    };

                    append_ring(-1.0, SectionRole::end_section, first_snapshot);
                    for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                        append_ring(element.geometry().xi(gp)[0], SectionRole::integration_point,
                                    fall_n::elem::section_snapshot(element, gp, u_loc));
                    }
                    append_ring(1.0, SectionRole::end_section, last_snapshot);
                } else {
                    for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                        std::vector<vtkIdType> ids;
                        ids.reserve(ThicknessType::num_offsets());
                        const auto site = Reduction<ElementType>::sample(element, u_loc, gp);

                        for (std::size_t k = 0; k < ThicknessType::num_offsets(); ++k) {
                            const auto field = Reduction<ElementType>::sample_thickness(
                                element, u_loc, site, thickness_profile_.offset(k));
                            const vtkIdType id = points->InsertNextPoint(
                                field.reference_position[0], field.reference_position[1],
                                field.reference_position[2]);
                            ids.push_back(id);
                            detail::push(displacement, field.displacement);
                            push_code(family, StructuralFamily::shell);
                            push_code(section_role, SectionRole::integration_point);
                            detail::push(section_y, detail::missing());
                            detail::push(section_z, detail::missing());
                            detail::push(thickness_offset, field.offset);
                            detail::push(strain_xx, field.strain_xx);
                            detail::push(stress_xx, field.stress_xx);
                        }

                        lines->InsertNextCell(static_cast<vtkIdType>(ids.size()));
                        for (const auto id : ids)
                            lines->InsertCellPoint(id);
                    }
                }
            });
        }

        poly->SetPoints(points);
        poly->SetPolys(polys);
        poly->SetLines(lines);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(family);
        add_legend<StructuralFamily>(poly->GetFieldData(), "structural_family");
        poly->GetPointData()->AddArray(section_role);
        add_legend<SectionRole>(poly->GetFieldData(), "section_role");
        poly->GetPointData()->AddArray(section_y);
        poly->GetPointData()->AddArray(section_z);
        poly->GetPointData()->AddArray(thickness_offset);
        poly->GetPointData()->AddArray(strain_xx);
        poly->GetPointData()->AddArray(stress_xx);
        return poly;
    }

    /// Block "material_sites": one vertex per integration point of every element, with the
    /// sample of Reduction::sample. Its displacement comes from the local DOFs, so for the
    /// corotational policies it lacks the rigid motion of the element.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_points_block(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto verts = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = detail::make_array("displacement", 3);
        auto family = make_code_array("structural_family");
        auto axial_strain = detail::make_array("axial_strain");
        auto curvature_y = detail::make_array("curvature_y");
        auto curvature_z = detail::make_array("curvature_z");
        auto shear_y = detail::make_array("shear_y");
        auto shear_z = detail::make_array("shear_z");
        auto twist_rate = detail::make_array("twist_rate");
        auto axial_force = detail::make_array("axial_force");
        auto moment_y = detail::make_array("moment_y");
        auto moment_z = detail::make_array("moment_z");
        auto shear_force_y = detail::make_array("shear_force_y");
        auto shear_force_z = detail::make_array("shear_force_z");
        auto torque = detail::make_array("torque");
        auto membrane_11 = detail::make_array("membrane_11");
        auto membrane_22 = detail::make_array("membrane_22");
        auto membrane_12 = detail::make_array("membrane_12");
        auto curvature_11 = detail::make_array("curvature_11");
        auto curvature_22 = detail::make_array("curvature_22");
        auto curvature_12 = detail::make_array("curvature_12");
        auto shear_13 = detail::make_array("shear_13");
        auto shear_23 = detail::make_array("shear_23");

        // Yield measures, written when yield_strain_ > 0: yield_ratio is the largest
        // |fiber strain| of the section over yield_strain_, max_fiber_strain and
        // min_fiber_strain the extreme fiber strains, and num_yielded_fibers the count of
        // fibers with |strain| ≥ yield_strain_. Every fiber, concrete included, is compared
        // with this one yield strain; shells and sections without fibers get zeros.
        auto yield_ratio = detail::make_array("yield_ratio");
        auto max_fiber_strain = detail::make_array("max_fiber_strain");
        auto min_fiber_strain = detail::make_array("min_fiber_strain");
        auto yielded_fibers = detail::make_array("num_yielded_fibers");
        const bool has_yield = yield_strain_ > 0.0;

        for (const auto& wrapped : model_->elements()) {
            detail::dispatch(wrapped, [&](const auto& element) {
                using ElementType = std::remove_cvref_t<decltype(element)>;
                const auto u_loc = accessor(element);

                for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                    const auto sample = Reduction<ElementType>::sample(element, u_loc, gp);
                    const vtkIdType id = points->InsertNextPoint(sample.reference_position[0],
                                                                 sample.reference_position[1],
                                                                 sample.reference_position[2]);
                    verts->InsertNextCell(1);
                    verts->InsertCellPoint(id);
                    detail::push(displacement, sample.displacement);

                    if constexpr (detail::is_beam<ElementType>::value) {
                        push_code(family, StructuralFamily::beam);
                        detail::push(axial_strain, sample.strain[0]);
                        detail::push(curvature_y, sample.strain[1]);
                        detail::push(curvature_z, sample.strain[2]);
                        detail::push(shear_y, sample.strain[3]);
                        detail::push(shear_z, sample.strain[4]);
                        detail::push(twist_rate, sample.strain[5]);
                        detail::push(axial_force, sample.resultants[0]);
                        detail::push(moment_y, sample.resultants[1]);
                        detail::push(moment_z, sample.resultants[2]);
                        detail::push(shear_force_y, sample.resultants[3]);
                        detail::push(shear_force_z, sample.resultants[4]);
                        detail::push(torque, sample.resultants[5]);
                        detail::push(membrane_11, detail::missing());
                        detail::push(membrane_22, detail::missing());
                        detail::push(membrane_12, detail::missing());
                        detail::push(curvature_11, detail::missing());
                        detail::push(curvature_22, detail::missing());
                        detail::push(curvature_12, detail::missing());
                        detail::push(shear_13, detail::missing());
                        detail::push(shear_23, detail::missing());

                        if (has_yield && sample.section.has_fibers()) {
                            // ∓1e30 start the search; the first fiber replaces them.
                            double max_eps = -1e30, min_eps = 1e30;
                            int n_yielded = 0;
                            for (const auto& f : sample.section.fibers) {
                                max_eps = std::max(max_eps, f.strain_xx);
                                min_eps = std::min(min_eps, f.strain_xx);
                                if (std::abs(f.strain_xx) >= yield_strain_)
                                    ++n_yielded;
                            }
                            const double abs_max = std::max(std::abs(max_eps), std::abs(min_eps));
                            detail::push(yield_ratio, abs_max / yield_strain_);
                            detail::push(max_fiber_strain, max_eps);
                            detail::push(min_fiber_strain, min_eps);
                            detail::push(yielded_fibers, static_cast<double>(n_yielded));
                        } else if (has_yield) {
                            detail::push(yield_ratio, 0.0);
                            detail::push(max_fiber_strain, 0.0);
                            detail::push(min_fiber_strain, 0.0);
                            detail::push(yielded_fibers, 0.0);
                        }
                    } else {
                        push_code(family, StructuralFamily::shell);
                        detail::push(axial_strain, detail::missing());
                        detail::push(curvature_y, detail::missing());
                        detail::push(curvature_z, detail::missing());
                        detail::push(shear_y, detail::missing());
                        detail::push(shear_z, detail::missing());
                        detail::push(twist_rate, detail::missing());
                        detail::push(axial_force, detail::missing());
                        detail::push(moment_y, detail::missing());
                        detail::push(moment_z, detail::missing());
                        detail::push(shear_force_y, detail::missing());
                        detail::push(shear_force_z, detail::missing());
                        detail::push(torque, detail::missing());
                        detail::push(membrane_11, sample.strain[0]);
                        detail::push(membrane_22, sample.strain[1]);
                        detail::push(membrane_12, sample.strain[2]);
                        detail::push(curvature_11, sample.strain[3]);
                        detail::push(curvature_22, sample.strain[4]);
                        detail::push(curvature_12, sample.strain[5]);
                        detail::push(shear_13, sample.strain[6]);
                        detail::push(shear_23, sample.strain[7]);

                        if (has_yield) {
                            detail::push(yield_ratio, 0.0);
                            detail::push(max_fiber_strain, 0.0);
                            detail::push(min_fiber_strain, 0.0);
                            detail::push(yielded_fibers, 0.0);
                        }
                    }
                }
            });
        }

        poly->SetPoints(points);
        poly->SetVerts(verts);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(family);
        add_legend<StructuralFamily>(poly->GetFieldData(), "structural_family");
        poly->GetPointData()->AddArray(axial_strain);
        poly->GetPointData()->AddArray(curvature_y);
        poly->GetPointData()->AddArray(curvature_z);
        poly->GetPointData()->AddArray(shear_y);
        poly->GetPointData()->AddArray(shear_z);
        poly->GetPointData()->AddArray(twist_rate);
        poly->GetPointData()->AddArray(axial_force);
        poly->GetPointData()->AddArray(moment_y);
        poly->GetPointData()->AddArray(moment_z);
        poly->GetPointData()->AddArray(shear_force_y);
        poly->GetPointData()->AddArray(shear_force_z);
        poly->GetPointData()->AddArray(torque);
        poly->GetPointData()->AddArray(membrane_11);
        poly->GetPointData()->AddArray(membrane_22);
        poly->GetPointData()->AddArray(membrane_12);
        poly->GetPointData()->AddArray(curvature_11);
        poly->GetPointData()->AddArray(curvature_22);
        poly->GetPointData()->AddArray(curvature_12);
        poly->GetPointData()->AddArray(shear_13);
        poly->GetPointData()->AddArray(shear_23);
        if (has_yield) {
            poly->GetPointData()->AddArray(yield_ratio);
            poly->GetPointData()->AddArray(max_fiber_strain);
            poly->GetPointData()->AddArray(min_fiber_strain);
            poly->GetPointData()->AddArray(yielded_fibers);
        }
        return poly;
    }

    /// Block "fibers": one vertex per fiber of every beam fiber section, as in the
    /// single-type exporter, or detail::empty_block() when no element has fibers. element_id
    /// counts every element of the model, shells included.
    template <typename StateAccessor>
    vtkSmartPointer<vtkPolyData> build_fibers_block(StateAccessor&& accessor) const
    {
        auto poly = vtkSmartPointer<vtkPolyData>::New();
        auto points = vtkSmartPointer<vtkPoints>::New();
        auto verts = vtkSmartPointer<vtkCellArray>::New();

        auto displacement = detail::make_array("displacement", 3);
        auto family = make_code_array("structural_family");
        auto fiber_y = detail::make_array("fiber_y");
        auto fiber_z = detail::make_array("fiber_z");
        auto fiber_area = detail::make_array("fiber_area");
        auto fiber_strain_xx = detail::make_array("fiber_strain_xx");
        auto fiber_stress_xx = detail::make_array("fiber_stress_xx");

        // Written when yield_strain_ > 0: yield_ratio is |fiber strain| over yield_strain_,
        // yielded is 1 when that ratio is ≥ 1 and 0 otherwise, element_id is the position of
        // the element in the model and integration_point_id the index of its integration
        // point. Every fiber, concrete included, is compared with this one yield strain.
        auto yield_ratio = detail::make_array("yield_ratio");
        auto yielded = detail::make_array("yielded");
        auto element_id = detail::make_array("element_id");
        auto point_id = detail::make_array("integration_point_id");
        const bool has_yield = yield_strain_ > 0.0;

        std::size_t elem_counter = 0;
        for (const auto& wrapped : model_->elements()) {
            detail::dispatch(wrapped, [&](const auto& element) {
                using ElementType = std::remove_cvref_t<decltype(element)>;
                if constexpr (!detail::is_beam<ElementType>::value) {
                    return;
                } else {
                    const auto u_loc = accessor(element);
                    for (std::size_t gp = 0; gp < element.num_points(); ++gp) {
                        const auto site = Reduction<ElementType>::sample(element, u_loc, gp);
                        if (!site.section.has_fibers())
                            continue;

                        const auto xi = element.geometry().xi(gp)[0];
                        const auto theta = element.local_rotation(xi, u_loc);
                        const auto u_center = element.local_translation(xi, u_loc);
                        const auto& R = element.rotation();

                        for (const auto& fiber : site.section.fibers) {
                            const Eigen::Vector3d offset_local{0.0, fiber.y, fiber.z};
                            const Eigen::Vector3d u_local = u_center + theta.cross(offset_local);
                            const Eigen::Vector3d x =
                                site.reference_position + R.transpose() * offset_local;

                            Eigen::Vector3d u_disp;
                            if constexpr (elem::DisplacementSource<decltype(element), double>) {
                                if (displacement_) {
                                    u_disp = element.global_displacement(xi, displacement_) +
                                             R.transpose() * theta.cross(offset_local);
                                } else {
                                    u_disp = R.transpose() * u_local;
                                }
                            } else {
                                u_disp = R.transpose() * u_local;
                            }

                            const vtkIdType id = points->InsertNextPoint(x[0], x[1], x[2]);
                            verts->InsertNextCell(1);
                            verts->InsertCellPoint(id);
                            detail::push(displacement, u_disp);
                            push_code(family, StructuralFamily::beam);
                            detail::push(fiber_y, fiber.y);
                            detail::push(fiber_z, fiber.z);
                            detail::push(fiber_area, fiber.area);
                            detail::push(fiber_strain_xx, fiber.strain_xx);
                            detail::push(fiber_stress_xx, fiber.stress_xx);

                            if (has_yield) {
                                const double di = std::abs(fiber.strain_xx) / yield_strain_;
                                detail::push(yield_ratio, di);
                                detail::push(yielded, di >= 1.0 ? 1.0 : 0.0);
                                detail::push(element_id,
                                             static_cast<double>(solve::detail::element_place(
                                                 *model_, elem_counter)));
                                detail::push(point_id, static_cast<double>(gp));
                            }
                        }
                    }
                }
            });
            ++elem_counter;
        }

        if (points->GetNumberOfPoints() == 0) {
            return detail::empty_block();
        }

        poly->SetPoints(points);
        poly->SetVerts(verts);
        poly->GetPointData()->AddArray(displacement);
        poly->GetPointData()->SetVectors(displacement);
        poly->GetPointData()->AddArray(family);
        add_legend<StructuralFamily>(poly->GetFieldData(), "structural_family");
        poly->GetPointData()->AddArray(fiber_y);
        poly->GetPointData()->AddArray(fiber_z);
        poly->GetPointData()->AddArray(fiber_area);
        poly->GetPointData()->AddArray(fiber_strain_xx);
        poly->GetPointData()->AddArray(fiber_stress_xx);
        if (has_yield) {
            poly->GetPointData()->AddArray(yield_ratio);
            poly->GetPointData()->AddArray(yielded);
            poly->GetPointData()->AddArray(element_id);
            poly->GetPointData()->AddArray(point_id);
        }
        return poly;
    }

public:
    /// Exporter of model that reads the displacement vector of the model.
    ///
    /// \param model              model to export; it must outlive the exporter (not checked)
    /// \param beam_profile       outline of the beam sections, used as given or as the
    ///                           sampling of a fitted rectangle (detail::fit_outline)
    /// \param thickness_profile  samples through the shell thickness for the sections block
    explicit FrameExporter(const ModelType& model,
                           OutlineType beam_profile = {},
                           ThicknessType thickness_profile = {})
        : model_{std::addressof(model)},
          beam_profile_{std::move(beam_profile)},
          thickness_profile_{std::move(thickness_profile)},
          displacement_{model.displacement()}
    {
    }

    /// Selects the PETSc vector that write() reads; the exporter keeps the handle, not a copy.
    ///
    /// \param state  local PETSc vector of the model DOFs, not owned; null selects the
    ///               displacement vector of the model
    void set_displacement(petsc::DofField state = {}) noexcept
    {
        displacement_ = state != nullptr ? state : model_->displacement();
    }

    /// Sets the yield strain ε_y of the yield measures of the material_sites and fibers
    /// blocks; a value ≤ 0 omits those arrays. Every fiber, concrete included, is compared
    /// with this one strain.
    ///
    /// \param eps_y  yield strain ε_y [-]
    void set_yield_strain(double eps_y) noexcept { yield_strain_ = eps_y; }

    /// Chooses whose cells the files hold when the model is on several ranks.
    ///
    /// \param scope  all_ranks, the default, makes each rank write its part of the model beside the
    ///               given name (part_filename), and rank 0 the .pvd of the same stem that lists
    ///               them; this_rank writes the part of the calling rank at the given name
    void set_scope(petsc::Scope scope) noexcept { scope_ = scope; }

    /// Writes the .vtm index filename and its five .vtp blocks, with the local DOFs of every
    /// element taken from the selected displacement vector.
    ///
    /// \param filename  path of the .vtm index
    /// \pre the selected displacement vector is not null, which holds after the model is set
    ///      up (not checked)
    /// \throws fall_n::Error of kind unsupported for an element type outside detail::dispatch,
    ///         of kind usage for a block with inconsistent array sizes, and of kind io for an
    ///         index file that cannot be opened
    void write(const std::string& filename) const
    {
        const auto accessor = [&](const auto& concrete_element) {
            using ElementType = std::remove_cvref_t<decltype(concrete_element)>;
            using ReductionPolicy = Reduction<ElementType>;
            return ReductionPolicy::local_state(concrete_element, displacement_);
        };
        write(filename, accessor);
    }

    /// Writes the .vtm index filename and its five .vtp blocks, with the local DOFs of every
    /// element given by accessor.
    ///
    /// The strains, resultants and recovered stresses follow the local DOFs of accessor. The
    /// displacement arrays of the elements that provide global_displacement still read the
    /// selected displacement vector when it is not null.
    ///
    /// \tparam StateAccessor  callable on a const reference to each concrete element type E of
    ///                        detail::dispatch, returning Reduction<E>::dofs_type
    /// \param filename  path of the .vtm index
    /// \param accessor  local DOFs u_loc of each element [L, rad]
    /// \throws fall_n::Error of kind unsupported for an element type outside detail::dispatch,
    ///         of kind usage for a block with inconsistent array sizes, and of kind io for an
    ///         index file that cannot be opened
    template <typename StateAccessor>
    void write(const std::string& filename, StateAccessor&& accessor) const
    {
        auto&& state_accessor = accessor;

        auto axis = build_axis_block(
            [&](const auto& concrete_element) { return state_accessor(concrete_element); });
        auto surface = build_surface_block(
            [&](const auto& concrete_element) { return state_accessor(concrete_element); });
        auto sections = build_sections_block(
            [&](const auto& concrete_element) { return state_accessor(concrete_element); });
        auto material_sites = build_points_block(
            [&](const auto& concrete_element) { return state_accessor(concrete_element); });
        auto fibers = build_fibers_block(
            [&](const auto& concrete_element) { return state_accessor(concrete_element); });

        validate_poly_block(axis, "axis");
        validate_poly_block(surface, "surface");
        validate_poly_block(sections, "sections");
        validate_poly_block(material_sites, "material_sites");
        validate_poly_block(fibers, "fibers");

        const std::array<std::pair<std::string, vtkSmartPointer<vtkPolyData>>, 5> blocks{
            {{"axis", axis},
             {"surface", surface},
             {"sections", sections},
             {"material_sites", material_sites},
             {"fibers", fibers}}};
        detail::write_index(detail::rank_file(filename, *model_, scope_), blocks);
    }
};

} // namespace fall_n::io::vtk
