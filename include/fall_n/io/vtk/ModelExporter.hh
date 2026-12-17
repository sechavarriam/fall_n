#pragma once

/// \file
/// fall_n::io::vtk::ModelExporter, the VTK export of a continuum Model for ParaView: a mesh file
/// with the displacement and nodal fields, and a cloud of integration points with the strain,
/// stress and internal fields of every material point. Integration-point fields reach the nodes
/// by lumped L2 projection, weighted least-squares polynomial patch recovery or volume averaging
/// (Projection, patch_recover, lumped_weights) [zienkiewicz1]; the files are VTK XML
/// unstructured grids [vtkBook].

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <concepts>
#include <span>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include <fall_n/io/vtk/cells.hh>

#include <vtkNew.h>
#include <vtkSmartPointer.h>
#include <vtkCellData.h>
#include <vtkDoubleArray.h>
#include <vtkInformation.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/Branch.hh>
#include <fall_n/io/vtk/Legend.hh>
#include <fall_n/io/vtk/detail/invariants.hh>
#include <fall_n/io/vtk/OutputOptions.hh>
#include <fall_n/util/Label.hh>

namespace fall_n::io::vtk::detail {

/// Clears the information object of every array of `dsa` before a write.
///
/// vtkXMLWriter writes the information keys of an array (L2_NORM_RANGE, for one) as
/// <InformationKey> elements inside its <DataArray>, and some readers fail to parse some key
/// types. Clearing them drops that optional metadata and leaves the values unchanged.
///
/// \param dsa  point or cell data of a grid (not owned); a null pointer is ignored
inline void strip_info(vtkDataSetAttributes* dsa) {
    if (dsa == nullptr) return;
    for (int i = 0; i < dsa->GetNumberOfArrays(); ++i) {
        if (auto* arr = dsa->GetAbstractArray(i)) {
            if (arr->HasInformation()) {
                arr->GetInformation()->Clear();
            }
        }
    }
}

}  // namespace fall_n::io::vtk::detail

namespace fall_n::io::vtk {

/// Writes `grid` as a VTK XML unstructured grid (.vtu) in ASCII data mode.
///
/// The information objects of the point and cell arrays are cleared first (strip_info). The
/// return value of the VTK writer is not read, so a failed write is not reported.
///
/// \param grid      grid to write (not owned)
/// \param filename  path of the .vtu file; an existing file is replaced
/// \pre grid is not null (not checked)
inline void write_grid(vtkUnstructuredGrid* grid, const std::string& filename) {
    detail::strip_info(grid->GetPointData());
    detail::strip_info(grid->GetCellData());
    vtkNew<vtkXMLUnstructuredGridWriter> writer;
    writer->SetFileName(filename.c_str());
    writer->SetInputData(grid);
    writer->SetDataModeToAscii();
    writer->Write();
}

/// Method that transfers integration-point fields to the mesh nodes.
///
/// ModelExporter::compute_material_fields takes an optional Projection. Without one it uses
/// lumped_l2 when every element has positive nodal lump weights (detail::has_positive_lumping),
/// patch_recovery otherwise, and volume_average when the element type has no cell() or an
/// element returns a null cell.
enum class Projection {
    /// Lumped L2 projection: f_I = Σ_g N_I w_g J_e f_g / Σ_g N_I w_g J_e, summed over the
    /// elements around node I.
    lumped_l2,
    /// Weighted least-squares polynomial fit to the integration-point values of the elements
    /// around each node, evaluated at the node (patch_recover).
    patch_recovery,
    /// Average of the element means of the field, weighted by element measure.
    volume_average,
};

/// Label table of Projection, found by argument-dependent lookup: "lumped_l2",
/// "patch_recovery", "volume_average".
///
/// \return one util::Label per enumerator, with the enumerator name as text
[[nodiscard]] constexpr std::array<util::Label<Projection>, 3>
labels(Projection) noexcept
{
    using enum Projection;
    return {{{lumped_l2, "lumped_l2"},
             {patch_recovery, "patch_recovery"},
             {volume_average, "volume_average"}}};
}
static_assert(util::is_complete(labels(Projection{})));

/// Label of `strategy` from labels(Projection), such as "patch_recovery".
[[nodiscard]] constexpr std::string_view
to_string(Projection strategy) noexcept
{
    return util::to_string(strategy);
}

/// Nodal lump weights of one cell, m_I = Σ_g N_I(ξ_g) w_g J_e(ξ_g).
///
/// They are the row sums of the consistent mass matrix of the cell for unit density. J_e is
/// the measure density of the cell (|det J| for a volume cell, the area or length density for
/// a surface or line cell), so m_I has the unit of the cell measure. With exact integration
/// the weights add up to the cell measure; they are positive for Lagrange cells of degree 1
/// and 2, and zero or negative at the corners of quadratic simplices and quadratic
/// serendipity cells.
///
/// \tparam GeometryLike  a cell with num_nodes(), num_points(), xi(g), weight(g),
///                       measure_density(ξ) and shape(i, ξ), as mesh::Cell provides
/// \param geom  cell to integrate
/// \param out   buffer of at least geom.num_nodes() entries for m_I [L³, L² or L] (not owned;
///              not checked)
/// \return geom.num_nodes()
template <typename GeometryLike>
std::size_t lumped_weights(const GeometryLike& geom, double* out) {
    const auto nn = geom.num_nodes();
    for (std::size_t i = 0; i < nn; ++i) out[i] = 0.0;

    for (std::size_t g = 0; g < geom.num_points(); ++g) {
        const auto xi = geom.xi(g);
        const double wJ = geom.weight(g) * geom.measure_density(xi);
        for (std::size_t i = 0; i < nn; ++i) {
            out[i] += geom.shape(i, xi) * wJ;
        }
    }

    return nn;
}

}  // namespace fall_n::io::vtk

namespace fall_n::io::vtk::detail {

/// True when every nodal lump weight m_I of `geom` (lumped_weights) exceeds `tol`.
///
/// It is the condition under which the exporter picks Projection::lumped_l2: a weight
/// m_I ≤ 0 lets the lumped projection divide by a small or negative sum and give nodal
/// values outside the range of the data. A cell with more than 64 nodes returns false.
///
/// \tparam GeometryLike  a cell as lumped_weights requires
/// \param geom  cell to test
/// \param tol   absolute lower bound on m_I, in the unit of the cell measure [L³, L² or L];
///              1e-12 by default
/// \return true when m_I > tol for every node of the cell
template <typename GeometryLike>
bool has_positive_lumping(
    const GeometryLike& geom,
    double tol = 1.0e-12) noexcept
{
    // Size of the local weight buffer: the 64 nodes of a cubic Lagrange hexahedron.
    constexpr std::size_t max_local_nodes = 64;
    if (geom.num_nodes() > max_local_nodes) {
        return false;
    }

    std::array<double, max_local_nodes> lump{};
    const auto nn = lumped_weights(geom, lump.data());
    for (std::size_t i = 0; i < nn; ++i) {
        if (!(lump[i] > tol)) {
            return false;
        }
    }
    return true;
}

/// One sample of a recovery patch: an integration point with its position, weight and index.
///
/// \tparam dim  spatial dimension of the model
template <std::size_t dim>
struct PatchSample {
    /// Position x_g of the integration point in the reference configuration [L].
    std::array<double, dim> coord{};
    /// Weight ω_g of the sample in the least-squares fit; the exporter stores |w_g J_e(ξ_g)|,
    /// the quadrature measure of the point [L³, L² or L].
    double                  weight{1.0};
    /// Index g of the point in the flat value array; its values start at g · num_components.
    std::size_t             index{};
};

/// Number of terms of the complete polynomial of degree `degree` in dim variables.
///
/// It is 1 for degree ≤ 0, dim + 1 for degree 1 and (dim + 1)(dim + 2)/2 for degree 2 or
/// more: 2 and 3 in 1D, 3 and 6 in 2D, 4 and 10 in 3D. Degrees above 2 count as 2, as in
/// fill_patch_basis.
///
/// \tparam dim     number of variables, 1 to 3; larger values count as 3
/// \param  degree  polynomial degree [-]
/// \return the number of monomials that fill_patch_basis writes
template <std::size_t dim>
constexpr int basis_size(int degree) noexcept {
    if (degree <= 0) return 1;
    if constexpr (dim == 1) {
        return degree == 1 ? 2 : 3;
    } else if constexpr (dim == 2) {
        return degree == 1 ? 3 : 6;
    } else {
        return degree == 1 ? 4 : 10;
    }
}

}  // namespace fall_n::io::vtk::detail

namespace fall_n::io::vtk {

/// Writes the monomials of the complete polynomial of degree `degree` at x into `out`.
///
/// The order is 1; x₀, x₁, x₂ for degree ≥ 1; x₀², x₀x₁, x₀x₂, x₁², x₁x₂, x₂² for degree ≥ 2;
/// each list restricted to the first dim variables. Degrees above 2 give the quadratic basis.
///
/// \tparam dim     number of variables, 1 to 3
/// \param  x       point, in the scaled patch coordinates of patch_recover [-]
/// \param  degree  polynomial degree; ≤ 0 writes the constant only [-]
/// \param  out     buffer of at least detail::basis_size<dim>(degree) entries (not owned; not
///                 checked)
template <std::size_t dim>
void fill_patch_basis(const std::array<double, dim>& x,
                      int degree,
                      double* out) noexcept
{
    out[0] = 1.0;
    if (degree <= 0) return;

    if constexpr (dim == 1) {
        out[1] = x[0];
        if (degree >= 2) {
            out[2] = x[0] * x[0];
        }
        return;
    }

    if constexpr (dim == 2) {
        const double x0 = x[0];
        const double x1 = x[1];
        out[1] = x0;
        out[2] = x1;
        if (degree >= 2) {
            out[3] = x0 * x0;
            out[4] = x0 * x1;
            out[5] = x1 * x1;
        }
        return;
    }

    const double x0 = x[0];
    const double x1 = x[1];
    const double x2 = x[2];
    out[1] = x0;
    out[2] = x1;
    out[3] = x2;
    if (degree >= 2) {
        out[4] = x0 * x0;
        out[5] = x0 * x1;
        out[6] = x0 * x2;
        out[7] = x1 * x1;
        out[8] = x1 * x2;
        out[9] = x2 * x2;
    }
}

/// Value at `eval_coord` of a weighted least-squares polynomial fitted to the samples of a patch.
///
/// With h the largest distance from eval_coord to a sample and the scaled coordinates
/// ξ̃_g = (x_g − eval_coord)/h, it fits p(ξ̃) = P(ξ̃)ᵀ a to the sample values f_g, one column
/// of a per component, by minimizing
///
///     Σ_g ω_g (P(ξ̃_g)ᵀ a − f_g)² ,  that is  (Σ_g ω_g P_g P_gᵀ) a = Σ_g ω_g P_g f_g ,
///
/// with ω_g = max(|weight_g|, 1e-14) and P the monomials of fill_patch_basis. Since ξ̃ = 0 at
/// eval_coord, the recovered value is the constant coefficient a₀. The scaling by h keeps the
/// entries of the normal matrix of order one. The fit tries the complete quadratic first and
/// the linear polynomial next, skipping a degree when the patch has fewer samples than terms
/// or the normal matrix is rank deficient (rank of its full-pivoting LU). It returns the
/// ω-weighted mean of the samples when neither degree fits, when every sample sits at
/// eval_coord (h² ≤ 1e-28 [L²]) or when num_components > 6, the Voigt size in 3D.
///
/// This is the patch recovery of Zienkiewicz and Zhu [zienkiewicz1]. Deviation from
/// [zienkiewicz1]: the samples are all the integration points of the patch, weighted by their
/// quadrature measure, not the superconvergent points with equal weights, and the polynomial
/// is the complete quadratic whatever the element degree, because the exporter serves every
/// cell type with one routine. The recovered value therefore has no superconvergence
/// property.
///
/// \tparam dim             spatial dimension of the samples, 1 to 3
/// \param  observations    samples of the patch (not owned)
/// \param  flat_values     values of all samples, num_components per sample; the sample with
///                         index g starts at g · num_components (not checked)
/// \param  num_components  number of components of the field [-]
/// \param  eval_coord      evaluation point, the node of the patch [L]
/// \param  out             buffer of num_components entries for the recovered value (not owned)
/// \return false for an empty patch, leaving `out` unchanged; true otherwise
template <std::size_t dim>
bool patch_recover(
    std::span<const detail::PatchSample<dim>> observations,
    std::span<const double> flat_values,
    int num_components,
    const std::array<double, dim>& eval_coord,
    double* out)
{
    // ω-weighted mean of the samples, the fallback of the fit.
    auto weighted_average = [&]() -> bool {
        double total_weight = 0.0;
        for (int c = 0; c < num_components; ++c) out[c] = 0.0;

        for (const auto& obs : observations) {
            const double w = std::max(std::abs(obs.weight), 1.0e-14);
            const double* values =
                flat_values.data() + obs.index * num_components;
            total_weight += w;
            for (int c = 0; c < num_components; ++c) {
                out[c] += w * values[c];
            }
        }

        if (total_weight <= 0.0) {
            return false;
        }

        for (int c = 0; c < num_components; ++c) {
            out[c] /= total_weight;
        }
        return true;
    };

    if (observations.empty()) {
        return false;
    }

    // Patch radius h², the largest squared distance from eval_coord to a sample [L²].
    double h2 = 0.0;
    for (const auto& obs : observations) {
        double r2 = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            const double dx = obs.coord[d] - eval_coord[d];
            r2 += dx * dx;
        }
        h2 = std::max(h2, r2);
    }

    // Every sample at eval_coord: the scaled coordinates are undefined.
    if (h2 <= 1.0e-28) {
        return weighted_average();
    }

    // Fixed sizes of the normal matrix (complete quadratic) and of the right-hand side
    // (at most the six Voigt components of a 3D tensor).
    constexpr int max_terms = detail::basis_size<dim>(2);
    constexpr int max_components = 6;
    if (num_components > max_components) {
        return weighted_average();
    }

    const double h = std::sqrt(h2);
    std::array<double, max_terms> basis_buffer{};
    using NormalMatrix = Eigen::Matrix<double, max_terms, max_terms>;
    using RHSMatrix = Eigen::Matrix<double, max_terms, max_components>;

    // Complete quadratic first, then linear.
    for (int degree = 2; degree >= 1; --degree) {
        const int terms = detail::basis_size<dim>(degree);
        if (observations.size() < static_cast<std::size_t>(terms)) {
            continue;
        }

        NormalMatrix normal = NormalMatrix::Zero();
        RHSMatrix rhs = RHSMatrix::Zero();

        for (const auto& observation : observations) {
            std::array<double, dim> local{};
            for (std::size_t d = 0; d < dim; ++d) {
                local[d] = (observation.coord[d] - eval_coord[d]) / h;
            }

            fill_patch_basis<dim>(local, degree, basis_buffer.data());

            const double weight = std::max(std::abs(observation.weight), 1.0e-14);
            const double* values =
                flat_values.data() + observation.index * num_components;

            for (int i = 0; i < terms; ++i) {
                const double bi = basis_buffer[i];
                for (int j = 0; j < terms; ++j) {
                    normal(i, j) += weight * bi * basis_buffer[j];
                }
                for (int c = 0; c < num_components; ++c) {
                    rhs(i, c) += weight * bi * values[c];
                }
            }
        }

        const Eigen::MatrixXd normal_block =
            normal.topLeftCorner(terms, terms);
        const auto lu = normal_block.fullPivLu();
        if (lu.rank() < terms) {
            continue;
        }

        const Eigen::MatrixXd rhs_block =
            rhs.topLeftCorner(terms, num_components);
        const Eigen::MatrixXd coeffs = lu.solve(rhs_block);
        for (int c = 0; c < num_components; ++c) {
            out[c] = coeffs(0, c);
        }
        return true;
    }

    return weighted_average();
}

/// VTK export of a continuum Model: a mesh file with nodal fields and a cloud of integration
/// points with the fields of every material point.
///
/// The exporter reads the model and a displacement vector and keeps no link to an analysis.
/// A typical use is set_displacement(), compute_material_fields(), write_mesh(path) and
/// write_gauss_points(path).
///
/// Mesh file (write_mesh): the domain cells with the VTK type of cell_type and the node order
/// of ordered_node_ids; point data "displacement" and the nodal_* fields; cell data
/// "local_x", "local_y", "local_z" after set_local_axes; field data "schema" with the value
/// model_schema_id.
///
/// Cloud file (write_gauss_points): one VTK_VERTEX per integration point at its position;
/// point data "gauss_id", "element_id", "material_id", "site_id", "parent_element_id",
/// "displacement" interpolated with the shape functions, and the qp_* fields that
/// point_fields() selects; field data "schema" as for the mesh.
///
/// Array names, an output schema. A Voigt tensor with prefix P (qp_strain, qp_stress and
/// qp_plastic_strain on the cloud; nodal_strain, nodal_stress and nodal_plastic_strain on the
/// mesh) gives P_voigt with all components, one array P_<suffix> per component
/// (detail::suffixes), and the scalar views of detail::stress_scalars (P_trace, P_mean,
/// P_pressure, P_deviatoric_norm, P_j2, P_von_mises, P_triaxiality, P_octahedral_shear) or of
/// detail::strain_scalars (P_trace, P_volumetric, P_deviatoric_norm, P_equivalent). Strain
/// shear components are engineering shears γ = 2ε_ij. The scalars qp_equivalent_plastic_strain
/// and qp_damage have the nodal projections nodal_equivalent_plastic_strain and nodal_damage.
/// The crack arrays are qp_num_cracks, qp_crack_normal_k (3 components), qp_crack_strain_k and
/// qp_crack_closed_k (1 closed, 0 open) for k = 1, 2, 3; the fracture history arrays are the
/// pairs qp_sigma_o_peak, qp_tau_o_peak and qp_max_principal_peak, qp_max_shear_peak, each
/// written when some point carries its measure. The nodal scalar views are computed from the
/// projected nodal tensor, not projected themselves.
///
/// Strain and stress are the pair that the element stores and reports: (ε, σ) for small
/// strain, (E, S) for the total Lagrangian policy, the corotated (ε, σ) for the corotational
/// policy, and (e, σ) for the updated Lagrangian policy (see elem::Continuum::reported_stress).
///
/// Placement. set_transform maps every point X to x₀ + Q X and rotates the displacement by Q;
/// set_offset adds a uniform translation to the displacement after that rotation. With
/// set_current_point_coordinates(true) the points are written at x₀ + Q X + u, with u the
/// displacement so exported, and the written "displacement" arrays are zero, so a Warp By
/// Vector filter does not move them a second time. Strain, stress, crack normals and local
/// axes stay in the model frame.
///
/// Known limitations. The mesh and the cloud are built once, by the first call that needs
/// them (write_mesh, set_local_axes, write_gauss_points), and keep their point positions
/// afterwards: a later set_transform, set_current_point_coordinates or set_displacement does
/// not move them, so with current coordinates an exporter serves one state only. The
/// displacement is rotated only when set_transform precedes set_displacement. An optional
/// field (plastic strain, damage, cracks, fracture history) present at some points only is
/// appended in point order without gaps, so its values do not stay on their points.
///
/// The model must outlive the exporter (not checked). Integration point ids must run
/// 0, …, N − 1 in the order of the domain cells and of the model elements, and each element
/// must have as many material points as its cell has integration points (not checked): the
/// flat buffers rely on that layout.
///
/// \tparam ModelT  a Model: it provides element_type, dim, domain(), elements() and
///                 displacement(); its elements provide material_points() with cell(),
///                 num_nodes() and num_points(), or the type-erased fields(u)
template <typename ModelT>
class ModelExporter {
public:
    /// Element type stored by the model.
    using element_type = typename ModelT::element_type;
    /// Spatial dimension of the model, 1 to 3.
    static constexpr std::size_t dim = ModelT::dim;

    /// Number of Voigt components of a symmetric tensor in dim dimensions: 1, 3 or 6.
    static constexpr int num_components = static_cast<int>(dim * (dim + 1) / 2);

private:
    /// Model to export (not owned).
    ModelT* model_;

    /// Points of the mesh grid, one per domain vertex, indexed by vertex id.
    vtkNew<vtkPoints>           mesh_points_;
    /// Mesh grid: the domain cells with the nodal and cell arrays.
    vtkNew<vtkUnstructuredGrid> mesh_grid_;
    /// True once ensure_mesh_loaded built mesh_points_ and mesh_grid_.
    bool mesh_loaded_ = false;

    /// Points of the cloud, one per integration point, indexed by integration point id.
    vtkNew<vtkPoints>           gauss_points_;
    /// Cloud grid: one VTK_VERTEX cell per integration point.
    vtkNew<vtkUnstructuredGrid> gauss_grid_;
    /// True once ensure_gauss_loaded built gauss_points_ and gauss_grid_.
    bool gauss_loaded_ = false;

    /// Named array of values that the exporter owns until it copies them into a VTK array.
    struct FieldBuffer {
        /// VTK array name, part of the output schema.
        std::string         name;
        /// Values tuple by tuple: tuple t occupies data[t · num_components …].
        std::vector<double> data;
        /// Number of components per tuple [-].
        int                 num_components;
    };

    /// Fracture history arrays of the cloud, one pair per PeakMeasure.
    ///
    /// The pair qp_sigma_o_peak, qp_tau_o_peak holds the octahedral history of the Ko–Bathe
    /// laws [Ko-Bathe2026_NewConcreteMaterialModel]; the pair qp_max_principal_peak,
    /// qp_max_shear_peak holds the principal history of the crack-band laws. A point adds its
    /// values to the pair of its measure and 0 to the other pair, so the two pairs stay
    /// aligned with each other. A pair is written only when some point carries its measure.
    struct FractureHistoryBuffers {
        /// True once a point with a measure other than principal_peak (or with none) was added.
        bool has_octahedral{false};
        /// True once a point with PeakMeasure::principal_peak was added.
        bool has_principal{false};
        /// Most compressive octahedral normal stress reached, min σ_o ≤ 0, or 0 [F/L²].
        std::vector<double> sigma_o_peak;
        /// Largest octahedral shear stress τ_o reached, or 0 [F/L²].
        std::vector<double> tau_o_peak;
        /// Largest tensile principal stress reached, max(σ₁, 0), or 0 [F/L²].
        std::vector<double> max_principal_peak;
        /// Largest Tresca radius (σ₁ − σ₃)/2 reached, or 0 [F/L²].
        std::vector<double> max_shear_peak;

        /// Appends the history of one point: its values to the pair of its measure, 0 to the
        /// other pair.
        ///
        /// \param snap  internal fields of the point
        /// \throws std::bad_optional_access  when snap.peak_normal or snap.peak_shear is empty
        void push(const mat::FieldSnapshot& snap)
        {
            const double sigma = snap.peak_normal.value();
            const double tau = snap.peak_shear.value();
            const bool principal = snap.fracture_history_measure ==
                mat::PeakMeasure::principal_peak;
            has_principal = has_principal || principal;
            has_octahedral = has_octahedral || !principal;
            sigma_o_peak.push_back(principal ? 0.0 : sigma);
            tau_o_peak.push_back(principal ? 0.0 : tau);
            max_principal_peak.push_back(principal ? sigma : 0.0);
            max_shear_peak.push_back(principal ? tau : 0.0);
        }

        /// True when some point carried a fracture history.
        [[nodiscard]] bool any() const noexcept
        {
            return has_octahedral || has_principal;
        }

        /// Extends the four arrays with zeros to num_points entries.
        ///
        /// \param num_points  number of integration points of the cloud [-]
        void pad(std::size_t num_points)
        {
            sigma_o_peak.resize(num_points, 0.0);
            tau_o_peak.resize(num_points, 0.0);
            max_principal_peak.resize(num_points, 0.0);
            max_shear_peak.resize(num_points, 0.0);
        }

        /// Moves each pair that some point carried into `fields` under its array names.
        ///
        /// \param fields  cloud fields that receive the arrays
        /// \post the arrays moved out are in a moved-from state
        void move_into(std::vector<FieldBuffer>& fields)
        {
            if (has_octahedral) {
                push_scalar_field_buffer(
                    fields, "qp_sigma_o_peak", std::move(sigma_o_peak));
                push_scalar_field_buffer(
                    fields, "qp_tau_o_peak", std::move(tau_o_peak));
            }
            if (has_principal) {
                push_scalar_field_buffer(
                    fields, "qp_max_principal_peak",
                    std::move(max_principal_peak));
                push_scalar_field_buffer(
                    fields, "qp_max_shear_peak", std::move(max_shear_peak));
            }
        }
    };

    /// Fields of the cloud, one tuple per integration point.
    std::vector<FieldBuffer> gauss_fields_;
    /// Fields of the mesh, one tuple per node: "displacement" and the nodal projections.
    std::vector<FieldBuffer> nodal_fields_;
    /// Fields of the mesh cells, one tuple per cell: the local axes.
    std::vector<FieldBuffer> cell_fields_;

    /// Projection applied by the last compute_material_fields on the material-point path;
    /// empty before it.
    std::optional<Projection> last_material_field_projection_{};
    /// Names of the point arrays attached to the mesh grid by the last write_mesh.
    std::vector<std::string> attached_mesh_point_field_names_;
    /// Names of the cell arrays attached to the mesh grid by the last write_mesh.
    std::vector<std::string> attached_mesh_cell_field_names_;
    /// Names of the point arrays attached to the cloud grid by the last write_gauss_points.
    std::vector<std::string> attached_gauss_point_field_names_;
    /// Selection of cloud arrays that write_gauss_points writes, FieldSet::full by default.
    FieldSet gauss_field_profile_{
        FieldSet::full};
    /// True after set_transform: points and displacements are mapped to the export frame.
    bool point_transform_enabled_{false};
    /// Origin x₀ of the local frame in the export frame [L].
    Eigen::Vector3d point_transform_origin_{Eigen::Vector3d::Zero()};
    /// Rotation Q from the local frame to the export frame; its columns are the local axes [-].
    Eigen::Matrix3d point_transform_basis_{Eigen::Matrix3d::Identity()};
    /// Uniform translation added to every nodal displacement after the rotation [L].
    Eigen::Vector3d displacement_offset_{Eigen::Vector3d::Zero()};
    /// True after set_offset.
    bool displacement_offset_enabled_{false};
    /// True when points are written at their current position and displacements as zero.
    bool current_point_coordinates_{false};
    /// True when write_gauss_points writes the metadata arrays; no member turns it off.
    bool gauss_metadata_enabled_{true};
    /// Value of the cloud array "site_id" (set_gauss_metadata) [-].
    double gauss_site_id_{0.0};
    /// Value of the cloud array "parent_element_id" (set_gauss_metadata) [-].
    double gauss_parent_element_id_{0.0};
    /// Value of the cloud array "material_id" (set_gauss_metadata) [-].
    double gauss_material_id_{0.0};

    /// Point (x, y, z) mapped to the export frame, x₀ + Q X, or unchanged without a transform [L].
    [[nodiscard]] Eigen::Vector3d transform_point_(
        double x,
        double y,
        double z) const noexcept
    {
        const Eigen::Vector3d local{x, y, z};
        if (!point_transform_enabled_) {
            return local;
        }
        return point_transform_origin_ + point_transform_basis_ * local;
    }

    /// Vector (x, y, z) rotated to the export frame, Q v, or unchanged without a transform.
    [[nodiscard]] Eigen::Vector3d transform_vector_(
        double x,
        double y,
        double z) const noexcept
    {
        const Eigen::Vector3d local{x, y, z};
        if (!point_transform_enabled_) {
            return local;
        }
        return point_transform_basis_ * local;
    }

    /// Exported displacement of node `node_id`, padded with zeros to three components [L].
    ///
    /// It reads the "displacement" nodal field, so it includes the rotation and the offset; it
    /// is zero when that field is absent, has another component count or is too short.
    [[nodiscard]] Eigen::Vector3d nodal_displacement_(
        std::size_t node_id) const noexcept
    {
        const auto* displacement = find_nodal_field("displacement");
        if (displacement == nullptr ||
            displacement->num_components != static_cast<int>(dim) ||
            displacement->data.size() < (node_id + 1) * dim)
        {
            return Eigen::Vector3d::Zero();
        }

        Eigen::Vector3d u = Eigen::Vector3d::Zero();
        for (std::size_t d = 0; d < dim; ++d) {
            u[static_cast<Eigen::Index>(d)] =
                displacement->data[node_id * dim + d];
        }
        return u;
    }

    /// Builds the mesh points and cells on the first call; later calls do nothing.
    ///
    /// Vertex X goes to point vertex.id() at x₀ + Q X, plus the exported displacement when
    /// current coordinates are on (coordinates beyond dim are 0). Each cell is inserted with
    /// cell_type and the VTK node order of ordered_node_ids.
    ///
    /// \pre vertex ids run 0, …, num_nodes − 1 and every cell has at most 64 nodes (not
    ///      checked)
    void ensure_mesh_loaded() {
        if (mesh_loaded_) return;

        auto& domain = model_->domain();

        // ── Nodes ────────────────────────────────────────────────────────
        mesh_points_->SetNumberOfPoints(
            static_cast<vtkIdType>(domain.num_nodes()));

        for (const auto& vertex : domain.vertices()) {
            const auto node_id = static_cast<std::size_t>(vertex.id());
            if constexpr (dim == 3) {
                auto p = transform_point_(
                    vertex.coord(0), vertex.coord(1), vertex.coord(2));
                if (current_point_coordinates_) {
                    p += nodal_displacement_(node_id);
                }
                mesh_points_->SetPoint(
                    static_cast<vtkIdType>(vertex.id()),
                    p[0], p[1], p[2]);
            } else if constexpr (dim == 2) {
                auto p = transform_point_(
                    vertex.coord(0), vertex.coord(1), 0.0);
                if (current_point_coordinates_) {
                    p += nodal_displacement_(node_id);
                }
                mesh_points_->SetPoint(
                    static_cast<vtkIdType>(vertex.id()),
                    p[0], p[1], p[2]);
            } else {
                auto p = transform_point_(vertex.coord(0), 0.0, 0.0);
                if (current_point_coordinates_) {
                    p += nodal_displacement_(node_id);
                }
                mesh_points_->SetPoint(
                    static_cast<vtkIdType>(vertex.id()),
                    p[0], p[1], p[2]);
            }
        }
        mesh_points_->Modified();

        // ── Elements ─────────────────────────────────────────────────────
        mesh_grid_->Allocate(static_cast<vtkIdType>(domain.num_cells()));
        mesh_grid_->SetPoints(mesh_points_);

        // Connectivity buffer of one cell; a cell with more nodes overflows it (not checked).
        constexpr std::size_t MAX_VTK_NODES = 64;
        vtkIdType ordered_ids[MAX_VTK_NODES];

        for (auto& elem : domain.cells()) {
            auto nn = ordered_node_ids(elem, ordered_ids);
            auto ct = cell_type(
                elem.tdim(), elem.num_nodes());
            mesh_grid_->InsertNextCell(
                ct, static_cast<vtkIdType>(nn), ordered_ids);
        }

        mesh_loaded_ = true;
    }

    /// Builds the cloud points and vertex cells on the first call; later calls do nothing.
    ///
    /// Integration point g goes to point gp.id() at x₀ + Q x_g, x_g its stored position, plus
    /// the displacement interpolated at it when current coordinates are on.
    ///
    /// \pre integration point ids run 0, …, N − 1 in the order of the domain cells (not checked)
    void ensure_gauss_loaded() {
        if (gauss_loaded_) return;

        auto& domain = model_->domain();
        const auto n_gp = domain.num_integration_points();

        gauss_points_->SetNumberOfPoints(static_cast<vtkIdType>(n_gp));
        const std::vector<double> gauss_displacement =
            current_point_coordinates_
                ? interpolate_gauss_displacement_field()
                : std::vector<double>{};

        // Adds the interpolated displacement of point gp_id to p, when there is one.
        const auto add_gauss_displacement =
            [&](std::size_t gp_id, Eigen::Vector3d& p) {
                if (gauss_displacement.size() < (gp_id + 1) * dim) {
                    return;
                }
                for (std::size_t d = 0; d < dim; ++d) {
                    p[static_cast<Eigen::Index>(d)] +=
                        gauss_displacement[gp_id * dim + d];
                }
            };

        for (const auto& elem : domain.cells()) {
            for (const auto& gp : elem.integration_points()) {
                const auto gp_id = static_cast<std::size_t>(gp.id());
                if constexpr (dim == 3) {
                    auto p = transform_point_(
                        gp.coord(0), gp.coord(1), gp.coord(2));
                    add_gauss_displacement(gp_id, p);
                    gauss_points_->SetPoint(
                        gp.id(), p[0], p[1], p[2]);
                } else if constexpr (dim == 2) {
                    auto p = transform_point_(
                        gp.coord(0), gp.coord(1), 0.0);
                    add_gauss_displacement(gp_id, p);
                    gauss_points_->SetPoint(
                        gp.id(), p[0], p[1], p[2]);
                } else {
                    auto p = transform_point_(gp.coord(0), 0.0, 0.0);
                    add_gauss_displacement(gp_id, p);
                    gauss_points_->SetPoint(
                        gp.id(), p[0], p[1], p[2]);
                }
            }
        }
        gauss_points_->Modified();

        gauss_grid_->Allocate(static_cast<vtkIdType>(n_gp));
        gauss_grid_->SetPoints(gauss_points_);

        for (auto& elem : domain.cells()) {
            for (auto& gp : elem.integration_points()) {
                const vtkIdType point_id = gp.id();
                gauss_grid_->InsertNextCell(VTK_VERTEX, 1, &point_id);
            }
        }

        gauss_loaded_ = true;
    }

    /// A vtkDoubleArray named field.name that holds a copy of field.data.
    ///
    /// \param field  buffer to copy; its size must be a multiple of num_components (not
    ///               checked; a trailing partial tuple is dropped)
    /// \return the array, owned by the smart pointer
    static auto make_vtk_array(const FieldBuffer& field)
        -> vtkSmartPointer<vtkDoubleArray>
    {
        auto vtk_array = vtkSmartPointer<vtkDoubleArray>::New();
        vtk_array->SetNumberOfComponents(field.num_components);
        vtk_array->SetNumberOfTuples(
            static_cast<vtkIdType>(field.data.size() / field.num_components));
        vtk_array->SetName(field.name.c_str());

        for (vtkIdType i = 0; i < vtk_array->GetNumberOfTuples(); ++i) {
            vtk_array->SetTuple(
                i, field.data.data() + i * field.num_components);
        }

        return vtk_array;
    }

    /// Removes from `data` every array whose name is in `names`; a null `data` is ignored.
    static void remove_named_arrays(vtkFieldData* data,
                                    const std::vector<std::string>& names)
    {
        if (data == nullptr) return;
        for (const auto& name : names) {
            data->RemoveArray(name.c_str());
        }
    }

    /// Appends a field named `name` with `num_components` components per tuple to `storage`.
    ///
    /// \param storage         field list that receives the buffer
    /// \param name            VTK array name
    /// \param data            values, tuple by tuple; moved into the buffer
    /// \param num_components  components per tuple [-]
    static void push_field_buffer(std::vector<FieldBuffer>& storage,
                                  std::string name,
                                  std::vector<double>&& data,
                                  int num_components)
    {
        storage.push_back(FieldBuffer{
            .name = std::move(name),
            .data = std::move(data),
            .num_components = num_components,
        });
    }

    /// Appends a one-component field to `storage` (push_field_buffer with one component).
    static void push_scalar_field_buffer(std::vector<FieldBuffer>& storage,
                                         std::string name,
                                         std::vector<double>&& data)
    {
        push_field_buffer(storage, std::move(name), std::move(data), 1);
    }

    /// Mesh array name of a cloud array: the prefix "qp_" replaced by "nodal_", or "nodal_"
    /// prepended when the name has no such prefix.
    static std::string nodal_name_for(std::string_view quadrature_name) {
        constexpr std::string_view qp_prefix = "qp_";
        if (quadrature_name.starts_with(qp_prefix)) {
            return std::string("nodal_") +
                std::string(quadrature_name.substr(qp_prefix.size()));
        }
        return std::string("nodal_") + std::string(quadrature_name);
    }

    /// Prefix of the arrays derived from a tensor array: its name without a trailing "_voigt".
    static std::string field_prefix_from_raw_name(std::string_view raw_name) {
        constexpr std::string_view voigt_suffix = "_voigt";
        if (raw_name.ends_with(voigt_suffix)) {
            return std::string(
                raw_name.substr(0, raw_name.size() - voigt_suffix.size()));
        }
        return std::string(raw_name);
    }

    /// Drops the cloud fields and every nodal field except "displacement"; cell fields stay.
    void clear_material_field_buffers() {
        gauss_fields_.clear();

        auto keep_from = std::remove_if(
            nodal_fields_.begin(),
            nodal_fields_.end(),
            [](const auto& field) { return field.name != "displacement"; });
        nodal_fields_.erase(keep_from, nodal_fields_.end());
    }

    /// True when a cloud field named `name` exists.
    [[nodiscard]] bool has_gauss_field_(std::string_view name) const noexcept
    {
        return std::ranges::any_of(
            gauss_fields_,
            [name](const FieldBuffer& field) { return field.name == name; });
    }

    /// True when the selection point_fields() includes the cloud field `name`.
    ///
    /// FieldSet::full writes every field. FieldSet::damage writes qp_equivalent_plastic_strain,
    /// qp_damage and the crack and fracture history arrays. FieldSet::compact writes that set
    /// plus qp_stress_von_mises, qp_stress_mean, qp_stress_octahedral_shear, the normal stress
    /// components qp_stress_xx, _yy, _zz, qp_strain_equivalent, qp_strain_volumetric and the
    /// normal strain components qp_strain_xx, _yy, _zz. The metadata arrays and the
    /// displacement of the cloud are written in every case.
    [[nodiscard]] bool should_write_gauss_field_(
        std::string_view name) const noexcept
    {
        if (gauss_field_profile_ == FieldSet::full) {
            return true;
        }

        // Crack and fracture history arrays.
        const auto is_crack_field = [](std::string_view field) {
            return field == "qp_num_cracks" ||
                   field == "qp_crack_normal_1" ||
                   field == "qp_crack_normal_2" ||
                   field == "qp_crack_normal_3" ||
                   field == "qp_crack_strain_1" ||
                   field == "qp_crack_strain_2" ||
                   field == "qp_crack_strain_3" ||
                   field == "qp_crack_closed_1" ||
                   field == "qp_crack_closed_2" ||
                   field == "qp_crack_closed_3" ||
                   field == "qp_sigma_o_peak" ||
                   field == "qp_tau_o_peak" ||
                   field == "qp_max_principal_peak" ||
                   field == "qp_max_shear_peak";
        };

        if (gauss_field_profile_ == FieldSet::damage) {
            return name == "qp_equivalent_plastic_strain" ||
                   name == "qp_damage" ||
                   is_crack_field(name);
        }

        return name == "qp_stress_von_mises" ||
               name == "qp_stress_mean" ||
               name == "qp_stress_octahedral_shear" ||
               name == "qp_stress_xx" ||
               name == "qp_stress_yy" ||
               name == "qp_stress_zz" ||
               name == "qp_strain_equivalent" ||
               name == "qp_strain_volumetric" ||
               name == "qp_strain_xx" ||
               name == "qp_strain_yy" ||
               name == "qp_strain_zz" ||
               name == "qp_equivalent_plastic_strain" ||
               name == "qp_damage" ||
               is_crack_field(name);
    }

    /// Removes from the mesh grid the point arrays that the last write_mesh attached.
    void detach_mesh_exported_arrays() {
        if (!mesh_loaded_) return;

        remove_named_arrays(
            mesh_grid_->GetPointData(), attached_mesh_point_field_names_);

        attached_mesh_point_field_names_.clear();
    }

    /// Removes from the cloud grid the point arrays that the last write_gauss_points attached.
    void detach_gauss_exported_arrays() {
        if (!gauss_loaded_) return;
        remove_named_arrays(
            gauss_grid_->GetPointData(), attached_gauss_point_field_names_);
        attached_gauss_point_field_names_.clear();
    }

    /// Adds a copy of `field` to the point data of `grid`, replacing an array of the same name.
    static void attach_point_field(vtkUnstructuredGrid* grid,
                                   const FieldBuffer& field) {
        grid->GetPointData()->AddArray(make_vtk_array(field));
    }

    /// Adds a copy of `field` to the cell data of `grid`, replacing an array of the same name.
    static void attach_cell_field(vtkUnstructuredGrid* grid,
                                  const FieldBuffer& field) {
        grid->GetCellData()->AddArray(make_vtk_array(field));
    }

    /// Removes from the mesh grid the cell arrays that the last write_mesh attached.
    void detach_mesh_cell_arrays() {
        if (!mesh_loaded_) return;
        remove_named_arrays(
            mesh_grid_->GetCellData(), attached_mesh_cell_field_names_);
        attached_mesh_cell_field_names_.clear();
    }

    /// Nodal field named `name`, or null when there is none; the pointer is valid until
    /// nodal_fields_ changes.
    [[nodiscard]] const FieldBuffer* find_nodal_field(
        std::string_view name) const noexcept
    {
        for (const auto& field : nodal_fields_) {
            if (field.name == name) {
                return std::addressof(field);
            }
        }
        return nullptr;
    }

    /// Exported displacement interpolated at every integration point, u(ξ_g) = Σ_I N_I(ξ_g) u_I.
    ///
    /// The values are laid out point by point in the order of the domain cells, dim values per
    /// point [L]. The rotation and the offset of the nodal values carry over, since Σ_I N_I = 1.
    ///
    /// \return dim · N values, or an empty vector when there is no nodal displacement
    std::vector<double> interpolate_gauss_displacement_field() const {
        const auto* displacement = find_nodal_field("displacement");
        if (displacement == nullptr ||
            displacement->num_components != static_cast<int>(dim))
        {
            return {};
        }

        // The domain cells serve every element storage, including type-erased elements
        // that give no access to their cell.
        const auto& domain = model_->domain();
        std::vector<double> gauss_displacement;
        gauss_displacement.resize(domain.num_integration_points() * dim, 0.0);

        std::size_t gp_offset = 0;
        for (const auto& geom : domain.cells()) {
            const auto nn  = geom.num_nodes();
            const auto ngp = geom.num_points();

            for (std::size_t g = 0; g < ngp; ++g) {
                const auto xi = geom.xi(g);
                double* target =
                    gauss_displacement.data() + (gp_offset + g) * dim;

                for (std::size_t i = 0; i < nn; ++i) {
                    const double Ni = geom.shape(i, xi);
                    const auto node_id = static_cast<std::size_t>(geom.node_id(i));
                    const double* nodal_u =
                        displacement->data.data() + node_id * dim;
                    for (std::size_t d = 0; d < dim; ++d) {
                        target[d] += Ni * nodal_u[d];
                    }
                }
            }

            gp_offset += ngp;
        }

        return gauss_displacement;
    }

    /// Marks "displacement" as the active vectors of the mesh and the first present of
    /// nodal_stress_von_mises, nodal_stress_xx, nodal_strain_equivalent, nodal_strain_xx as
    /// the active scalars, so ParaView opens the file with them.
    static void set_active_mesh_point_fields(vtkUnstructuredGrid* grid) {
        if (auto* pd = grid->GetPointData(); pd != nullptr) {
            if (pd->HasArray("displacement")) {
                pd->SetActiveVectors("displacement");
            }

            constexpr std::array<std::string_view, 4> scalar_candidates{
                "nodal_stress_von_mises",
                "nodal_stress_xx",
                "nodal_strain_equivalent",
                "nodal_strain_xx",
            };

            for (auto name : scalar_candidates) {
                if (pd->HasArray(name.data())) {
                    pd->SetActiveScalars(name.data());
                    break;
                }
            }
        }
    }

    /// Marks "displacement" as the active vectors of the cloud and the first present of
    /// qp_stress_von_mises, qp_stress_xx, qp_strain_equivalent, qp_strain_xx as the active
    /// scalars.
    static void set_active_gauss_point_fields(vtkUnstructuredGrid* grid) {
        if (auto* pd = grid->GetPointData(); pd != nullptr) {
            if (pd->HasArray("displacement")) {
                pd->SetActiveVectors("displacement");
            }

            constexpr std::array<std::string_view, 4> scalar_candidates{
                "qp_stress_von_mises",
                "qp_stress_xx",
                "qp_strain_equivalent",
                "qp_strain_xx",
            };

            for (auto name : scalar_candidates) {
                if (pd->HasArray(name.data())) {
                    pd->SetActiveScalars(name.data());
                    break;
                }
            }
        }
    }

    /// Appends one scalar field per Voigt component, named prefix_<suffix> (detail::suffixes).
    ///
    /// The values are copied unchanged, so strain shear components are engineering shears.
    ///
    /// \param storage  field list that receives the arrays
    /// \param prefix   array name prefix, such as "qp_stress"
    /// \param data     Voigt tensors tuple by tuple, num_components values each; it is read in
    ///                 full before the first array is appended
    static void append_tensor_component_fields(std::vector<FieldBuffer>& storage,
                                               std::string_view prefix,
                                               const std::vector<double>& data)
    {
        constexpr auto suffixes = detail::suffixes<dim>();
        constexpr std::size_t ncomp = suffixes.size();
        const auto num_tuples = data.size() / ncomp;

        std::array<std::vector<double>, ncomp> components;
        for (auto& buffer : components) {
            buffer.resize(num_tuples, 0.0);
        }

        for (std::size_t tuple = 0; tuple < num_tuples; ++tuple) {
            const double* values = data.data() + tuple * ncomp;
            for (std::size_t c = 0; c < ncomp; ++c) {
                components[c][tuple] = values[c];
            }
        }

        for (std::size_t c = 0; c < ncomp; ++c) {
            push_scalar_field_buffer(
                storage,
                std::string(prefix) + "_" + std::string(suffixes[c]),
                std::move(components[c]));
        }
    }

    /// Appends the component arrays and the scalar views of a stress tensor field.
    ///
    /// It appends num_components + 8 arrays: prefix_<suffix> per component and prefix_trace,
    /// prefix_mean, prefix_pressure, prefix_deviatoric_norm, prefix_j2, prefix_von_mises,
    /// prefix_triaxiality and prefix_octahedral_shear, with the values of
    /// detail::stress_scalars (see there for dim = 1 and 2).
    ///
    /// \param storage  field list that receives the arrays
    /// \param prefix   array name prefix, such as "qp_stress" or "nodal_stress"
    /// \param data     stresses in Voigt order, tuple by tuple [F/L²]; when it is a field of
    ///                 `storage`, the caller reserves room for the appended arrays first so that
    ///                 the reference stays valid
    static void append_stress_field_views(std::vector<FieldBuffer>& storage,
                                          std::string_view prefix,
                                          const std::vector<double>& data)
    {
        constexpr std::size_t ncomp =
            detail::num_components<dim>();
        const auto num_tuples = data.size() / ncomp;

        append_tensor_component_fields(storage, prefix, data);

        std::vector<double> trace(num_tuples, 0.0);
        std::vector<double> mean_stress(num_tuples, 0.0);
        std::vector<double> pressure(num_tuples, 0.0);
        std::vector<double> deviatoric_norm(num_tuples, 0.0);
        std::vector<double> J2(num_tuples, 0.0);
        std::vector<double> von_mises(num_tuples, 0.0);
        std::vector<double> triaxiality(num_tuples, 0.0);
        std::vector<double> octahedral_shear(num_tuples, 0.0);

        for (std::size_t tuple = 0; tuple < num_tuples; ++tuple) {
            const auto scalars =
                detail::stress_scalars<dim>(
                    data.data() + tuple * ncomp);

            trace[tuple] = scalars.trace;
            mean_stress[tuple] = scalars.mean;
            pressure[tuple] = scalars.pressure;
            deviatoric_norm[tuple] = scalars.deviatoric_norm;
            J2[tuple] = scalars.j2;
            von_mises[tuple] = scalars.von_mises;
            triaxiality[tuple] = scalars.triaxiality;
            octahedral_shear[tuple] = scalars.octahedral_shear;
        }

        push_scalar_field_buffer(
            storage, std::string(prefix) + "_trace", std::move(trace));
        push_scalar_field_buffer(
            storage, std::string(prefix) + "_mean", std::move(mean_stress));
        push_scalar_field_buffer(
            storage, std::string(prefix) + "_pressure", std::move(pressure));
        push_scalar_field_buffer(
            storage,
            std::string(prefix) + "_deviatoric_norm",
            std::move(deviatoric_norm));
        push_scalar_field_buffer(
            storage, std::string(prefix) + "_j2", std::move(J2));
        push_scalar_field_buffer(
            storage, std::string(prefix) + "_von_mises", std::move(von_mises));
        push_scalar_field_buffer(
            storage,
            std::string(prefix) + "_triaxiality",
            std::move(triaxiality));
        push_scalar_field_buffer(
            storage,
            std::string(prefix) + "_octahedral_shear",
            std::move(octahedral_shear));
    }

    /// Appends the component arrays and the scalar views of a strain tensor field.
    ///
    /// It appends num_components + 4 arrays: prefix_<suffix> per component (engineering shear
    /// for the shear components) and prefix_trace, prefix_volumetric, prefix_deviatoric_norm and
    /// prefix_equivalent, with the values of detail::strain_scalars (see there for dim = 1
    /// and 2).
    ///
    /// \param storage  field list that receives the arrays
    /// \param prefix   array name prefix, such as "qp_strain" or "nodal_plastic_strain"
    /// \param data     strains in Voigt order with engineering shear, tuple by tuple [-]; when
    ///                 it is a field of `storage`, the caller reserves room for the appended arrays
    ///                 first so that the reference stays valid
    static void append_strain_field_views(std::vector<FieldBuffer>& storage,
                                          std::string_view prefix,
                                          const std::vector<double>& data)
    {
        constexpr std::size_t ncomp =
            detail::num_components<dim>();
        const auto num_tuples = data.size() / ncomp;

        append_tensor_component_fields(storage, prefix, data);

        std::vector<double> trace(num_tuples, 0.0);
        std::vector<double> volumetric(num_tuples, 0.0);
        std::vector<double> deviatoric_norm(num_tuples, 0.0);
        std::vector<double> equivalent(num_tuples, 0.0);

        for (std::size_t tuple = 0; tuple < num_tuples; ++tuple) {
            const auto scalars =
                detail::strain_scalars<dim>(
                    data.data() + tuple * ncomp);

            trace[tuple] = scalars.trace;
            volumetric[tuple] = scalars.volumetric;
            deviatoric_norm[tuple] = scalars.deviatoric_norm;
            equivalent[tuple] = scalars.equivalent;
        }

        push_scalar_field_buffer(
            storage, std::string(prefix) + "_trace", std::move(trace));
        push_scalar_field_buffer(
            storage,
            std::string(prefix) + "_volumetric",
            std::move(volumetric));
        push_scalar_field_buffer(
            storage,
            std::string(prefix) + "_deviatoric_norm",
            std::move(deviatoric_norm));
        push_scalar_field_buffer(
            storage,
            std::string(prefix) + "_equivalent",
            std::move(equivalent));
    }

    /// Appends to the nodal fields the lumped L2 projection of an integration-point field.
    ///
    /// The L2 projection M f̃ = ∫ Nᵀ f dΩ with the row-sum lumped mass m_I = Σ_e Σ_g N_I w_g J_e
    /// gives, node by node,
    ///
    ///     f̃_I = Σ_e Σ_g N_I(ξ_g) w_g J_e(ξ_g) f_g / Σ_e Σ_g N_I(ξ_g) w_g J_e(ξ_g) ,
    ///
    /// summed over the elements e around node I [zienkiewicz1]. The shape functions, weights
    /// and measure density come from the cell of each element (element.cell()). A node keeps 0
    /// when |m_I| ≤ 1e-30; the test on |m_I| lets a node whose assembled weight is negative,
    /// as a rule with negative weights (a Keast rule on tetrahedra) can give, still receive a
    /// value.
    ///
    /// \param name        nodal array name
    /// \param gauss_data  field at the integration points, ncomp values per point, in the order
    ///                    of the model elements
    /// \param ncomp       number of components [-]
    /// \pre every element returns a non-null cell (not checked)
    void l2_project_to_nodes(const std::string& name,
                             const std::vector<double>& gauss_data,
                             int ncomp)
    {
        auto& domain = model_->domain();
        const auto num_nodes = domain.num_nodes();

        std::vector<double> nodal_sum(num_nodes * ncomp, 0.0);
        std::vector<double> nodal_weight(num_nodes, 0.0);

        std::size_t gp_offset = 0;

        for (auto& element : model_->elements()) {
            auto* geom = element.cell();
            const auto nn   = element.num_nodes();
            const auto ngp  = element.num_points();

            for (std::size_t g = 0; g < ngp; ++g) {
                auto   xi   = geom->xi(g);
                double w     = geom->weight(g);
                double Jdet  = geom->measure_density(xi);
                double wJ    = w * Jdet;

                for (std::size_t i = 0; i < nn; ++i) {
                    double Ni      = geom->shape(i, xi);
                    double contrib = Ni * wJ;

                    auto node_id = geom->node_id(i);
                    nodal_weight[node_id] += contrib;

                    for (int c = 0; c < ncomp; ++c) {
                        nodal_sum[node_id * ncomp + c] +=
                            contrib * gauss_data[(gp_offset + g) * ncomp + c];
                    }
                }
            }
            gp_offset += ngp;
        }

        // Divide by the assembled weight m_I; the test on |m_I| keeps nodes whose weight is
        // negative under a rule with negative weights (the five-point Keast rule).
        FieldBuffer fb;
        fb.name = name;
        fb.num_components = ncomp;
        fb.data.resize(num_nodes * ncomp, 0.0);

        for (std::size_t n = 0; n < num_nodes; ++n) {
            if (std::abs(nodal_weight[n]) > 1.0e-30) {
                for (int c = 0; c < ncomp; ++c) {
                    fb.data[n * ncomp + c] =
                        nodal_sum[n * ncomp + c] / nodal_weight[n];
                }
            }
        }

        nodal_fields_.push_back(std::move(fb));
    }


    /// Appends to the nodal fields the measure-weighted average of the element means of a field.
    ///
    /// Each element contributes its mean f̄_e = Σ_g w_g J_e f_g / V_e, with V_e = Σ_g w_g J_e,
    /// and each node takes
    ///
    ///     f̃_I = Σ_{e ∋ I} V_e f̄_e / Σ_{e ∋ I} V_e .
    ///
    /// It is a plain average of element means, not a patch recovery: it fits no polynomial,
    /// reproduces only constant fields and smears gradients over one element layer. Its
    /// weights V_e are positive for any rule that integrates the measure exactly. A node whose
    /// total weight is ≤ 0 keeps 0. The cells come from element.cell(); the name says spr but
    /// the method is this average.
    ///
    /// \param name        nodal array name
    /// \param gauss_data  field at the integration points, ncomp values per point, in the order
    ///                    of the model elements
    /// \param ncomp       number of components [-]
    /// \pre every element returns a non-null cell and has V_e > 0 (not checked; with V_e ≤ 0
    ///      the element adds V_e times its undivided sum)
    void spr_average_to_nodes(const std::string& name,
                              const std::vector<double>& gauss_data,
                              int ncomp)
    {
        auto& domain = model_->domain();
        const auto num_nodes = domain.num_nodes();

        std::vector<double> nodal_sum(num_nodes * ncomp, 0.0);
        std::vector<double> nodal_vol(num_nodes, 0.0);

        std::size_t gp_offset = 0;

        for (auto& element : model_->elements()) {
            auto* geom = element.cell();
            const auto nn   = element.num_nodes();
            const auto ngp  = element.num_points();

            // ── Element volume and volume-averaged field ─────────────
            double Ve = 0.0;
            std::vector<double> f_bar(ncomp, 0.0);

            for (std::size_t g = 0; g < ngp; ++g) {
                auto   xi   = geom->xi(g);
                double w    = geom->weight(g);
                double Jdet = geom->measure_density(xi);
                double wJ   = w * Jdet;
                Ve += wJ;

                for (int c = 0; c < ncomp; ++c)
                    f_bar[c] += wJ * gauss_data[(gp_offset + g) * ncomp + c];
            }

            if (Ve > 0.0) {
                for (int c = 0; c < ncomp; ++c) f_bar[c] /= Ve;
            }

            // ── Distribute to nodes ──────────────────────────────────
            for (std::size_t i = 0; i < nn; ++i) {
                auto node_id = geom->node_id(i);
                nodal_vol[node_id] += Ve;
                for (int c = 0; c < ncomp; ++c)
                    nodal_sum[node_id * ncomp + c] += Ve * f_bar[c];
            }

            gp_offset += ngp;
        }

        // ── Normalize ────────────────────────────────────────────────
        FieldBuffer fb;
        fb.name = name;
        fb.num_components = ncomp;
        fb.data.resize(num_nodes * ncomp, 0.0);

        for (std::size_t n = 0; n < num_nodes; ++n) {
            if (nodal_vol[n] > 0.0) {
                for (int c = 0; c < ncomp; ++c)
                    fb.data[n * ncomp + c] =
                        nodal_sum[n * ncomp + c] / nodal_vol[n];
            }
        }

        nodal_fields_.push_back(std::move(fb));
    }

    /// Same average as spr_average_to_nodes, with the cells taken from domain.cells().
    ///
    /// It serves the type-erased elements (elem::FEM_Element in a MultiElementPolicy model),
    /// which give no access to their cell. The field must follow the order of the domain cells.
    ///
    /// \param name        nodal array name
    /// \param gauss_data  field at the integration points, ncomp values per point, in the order
    ///                    of the domain cells
    /// \param ncomp       number of components [-]
    void spr_average_to_nodes_via_domain(const std::string& name,
                                         const std::vector<double>& gauss_data,
                                         int ncomp)
    {
        auto& domain = model_->domain();
        const auto num_nodes = domain.num_nodes();

        std::vector<double> nodal_sum(num_nodes * ncomp, 0.0);
        std::vector<double> nodal_vol(num_nodes, 0.0);

        std::size_t gp_offset = 0;

        for (const auto& geom : domain.cells()) {
            const auto nn   = geom.num_nodes();
            const auto ngp  = geom.num_points();

            double Ve = 0.0;
            std::vector<double> f_bar(ncomp, 0.0);

            for (std::size_t g = 0; g < ngp; ++g) {
                auto   xi   = geom.xi(g);
                double w    = geom.weight(g);
                double Jdet = geom.measure_density(xi);
                double wJ   = w * Jdet;
                Ve += wJ;

                for (int c = 0; c < ncomp; ++c)
                    f_bar[c] += wJ * gauss_data[(gp_offset + g) * ncomp + c];
            }

            if (Ve > 0.0) {
                for (int c = 0; c < ncomp; ++c) f_bar[c] /= Ve;
            }

            for (std::size_t i = 0; i < nn; ++i) {
                auto node_id = geom.node_id(i);
                nodal_vol[node_id] += Ve;
                for (int c = 0; c < ncomp; ++c)
                    nodal_sum[node_id * ncomp + c] += Ve * f_bar[c];
            }

            gp_offset += ngp;
        }

        FieldBuffer fb;
        fb.name = name;
        fb.num_components = ncomp;
        fb.data.resize(num_nodes * ncomp, 0.0);

        for (std::size_t n = 0; n < num_nodes; ++n) {
            if (nodal_vol[n] > 0.0) {
                for (int c = 0; c < ncomp; ++c)
                    fb.data[n * ncomp + c] =
                        nodal_sum[n * ncomp + c] / nodal_vol[n];
            }
        }

        nodal_fields_.push_back(std::move(fb));
    }

    /// Appends to the nodal fields the polynomial patch recovery of an integration-point field.
    ///
    /// The patch of node I holds every integration point of every element that has I as a
    /// node, at its reference position x_g = x(ξ_g) and with the weight |w_g J_e(ξ_g)|. Each
    /// node, corner or mid-edge, gets the value at its reference position of the weighted
    /// least-squares polynomial of patch_recover over its own patch. A node with an empty patch
    /// keeps 0. When an element returns a null cell, the method switches to
    /// spr_average_to_nodes for the whole field.
    ///
    /// \param name        nodal array name
    /// \param gauss_data  field at the integration points, ncomp values per point, in the order
    ///                    of the model elements
    /// \param ncomp       number of components, at most num_components [-]
    /// \pre vertex ids run 0, …, num_nodes − 1 (not checked)
    void patch_recover_to_nodes(const std::string& name,
                                const std::vector<double>& gauss_data,
                                int ncomp)
    {
        auto& domain = model_->domain();
        const auto num_nodes = domain.num_nodes();

        // Number of samples in the patch of each node, to reserve the patches.
        std::vector<std::size_t> patch_sizes(num_nodes, 0);
        for (const auto& element : model_->elements()) {
            const auto* geom = element.cell();
            if (geom == nullptr) {
                spr_average_to_nodes(name, gauss_data, ncomp);
                return;
            }

            const auto nn = element.num_nodes();
            const auto ngp = element.num_points();
            for (std::size_t i = 0; i < nn; ++i) {
                patch_sizes[geom->node_id(i)] += ngp;
            }
        }

        std::vector<std::vector<detail::PatchSample<dim>>> patches(num_nodes);
        for (std::size_t node = 0; node < num_nodes; ++node) {
            patches[node].reserve(patch_sizes[node]);
        }

        std::size_t gp_offset = 0;
        for (const auto& element : model_->elements()) {
            const auto* geom = element.cell();
            const auto nn = element.num_nodes();
            const auto ngp = element.num_points();

            for (std::size_t g = 0; g < ngp; ++g) {
                const auto xi = geom->xi(g);
                const auto x = geom->position(xi);
                const double sample_weight =
                    std::abs(geom->weight(g) * geom->measure_density(xi));

                detail::PatchSample<dim> observation{
                    .coord = x,
                    .weight = sample_weight,
                    .index = gp_offset + g,
                };

                for (std::size_t i = 0; i < nn; ++i) {
                    patches[geom->node_id(i)].push_back(observation);
                }
            }
            gp_offset += ngp;
        }

        FieldBuffer fb;
        fb.name = name;
        fb.num_components = ncomp;
        fb.data.resize(num_nodes * ncomp, 0.0);

        std::array<double, num_components> recovered{};
        for (std::size_t node = 0; node < num_nodes; ++node) {
            recovered.fill(0.0);
            const auto& eval_coord = domain.vertex(node).coord();
            const std::span<const detail::PatchSample<dim>> patch{
                patches[node].data(), patches[node].size()};

            if (!patch_recover<dim>(
                    patch,
                    gauss_data,
                    ncomp,
                    eval_coord,
                    recovered.data()))
            {
                continue;
            }

            for (int c = 0; c < ncomp; ++c) {
                fb.data[node * ncomp + c] = recovered[c];
            }
        }

        nodal_fields_.push_back(std::move(fb));
    }

    /// Projection to apply: `requested` when it holds one, otherwise the automatic choice.
    ///
    /// The automatic choice scans the elements in order: volume_average at the first element
    /// with a null cell, patch_recovery at the first element whose lump weights are not all
    /// positive (detail::has_positive_lumping), lumped_l2 when no element stops the scan.
    /// Without a cell() member on the element type it is volume_average.
    ///
    /// \param requested  projection asked by the caller, or empty for the automatic choice
    /// \return the projection to apply
    Projection resolve_material_field_projection(
        std::optional<Projection> requested) const
    {
        if (requested.has_value()) {
            return *requested;
        }

        if constexpr (requires(const element_type& e) { e.cell(); }) {
            for (const auto& element : model_->elements()) {
                const auto* geom = element.cell();
                if (geom == nullptr) {
                    return Projection::volume_average;
                }
                if (!detail::has_positive_lumping(*geom)) {
                    return Projection::patch_recovery;
                }
            }
            return Projection::lumped_l2;
        } else {
            return Projection::volume_average;
        }
    }

public:

    /// Exporter of `model`, with no field, no transform and the full selection of cloud arrays.
    ///
    /// \param model  model to export (not owned); it must outlive the exporter (not checked)
    explicit ModelExporter(ModelT& model)
        : model_(std::addressof(model)) {}

    /// Places the model in an export frame: points X go to x₀ + Q X, displacements u to Q u.
    ///
    /// Typical use is a local model written in the global frame of a larger model. The
    /// mapping applies to points built after this call and to displacements set after it.
    ///
    /// \param origin           position x₀ of the local origin in the export frame [L]
    /// \param local_to_global  rotation Q whose columns are the local axes in the export
    ///                         frame [-]; orthogonality is not checked
    void set_transform(const Eigen::Vector3d& origin,
                             const Eigen::Matrix3d& local_to_global)
    {
        point_transform_origin_ = origin;
        point_transform_basis_ = local_to_global;
        point_transform_enabled_ = true;
    }

    /// Removes the transform of set_transform: x₀ = 0 and Q = I.
    void clear_transform() noexcept
    {
        point_transform_enabled_ = false;
        point_transform_origin_.setZero();
        point_transform_basis_.setIdentity();
    }

    /// Sets a uniform translation added to every nodal displacement, after the rotation.
    ///
    /// It applies to the displacement set after this call; the first dim components are used.
    ///
    /// \param offset  translation in the export frame [L]
    void set_offset(const Eigen::Vector3d& offset) noexcept
    {
        displacement_offset_ = offset;
        displacement_offset_enabled_ = true;
    }

    /// Removes the translation of set_offset.
    void clear_offset() noexcept
    {
        displacement_offset_.setZero();
        displacement_offset_enabled_ = false;
    }

    /// Chooses whether points are written at their current position.
    ///
    /// With `enabled` true the mesh and the cloud are built at x₀ + Q X + u and their
    /// "displacement" arrays are written as zero. It takes effect only if called before the
    /// mesh or the cloud is built, and needs the displacement set before that.
    ///
    /// \param enabled  true for current positions, false for reference positions (default)
    void set_current_point_coordinates(bool enabled) noexcept
    {
        current_point_coordinates_ = enabled;
    }

    /// Selects the cloud arrays that write_gauss_points writes (see FieldSet).
    void set_point_fields(FieldSet profile) noexcept
    {
        gauss_field_profile_ = profile;
    }

    /// Selection of cloud arrays that write_gauss_points writes, FieldSet::full by default.
    [[nodiscard]] FieldSet
    point_fields() const noexcept
    {
        return gauss_field_profile_;
    }

    /// Sets the constant values of the cloud metadata arrays site_id, parent_element_id and
    /// material_id.
    ///
    /// They label every point of the cloud with the site that the model represents, so that
    /// clouds of several models can be told apart after they are merged. They are stored as
    /// doubles; ids above 2⁵³ lose precision.
    ///
    /// \param site_id            id of the site that the model represents, such as the
    ///                           integration point of a larger model [-]
    /// \param parent_element_id  id of the element of the larger model that holds the site [-]
    /// \param material_id        label of the material, 0 by default [-]
    void set_gauss_metadata(std::size_t site_id,
                            std::size_t parent_element_id,
                            double material_id = 0.0) noexcept
    {
        gauss_metadata_enabled_ = true;
        gauss_site_id_ = static_cast<double>(site_id);
        gauss_parent_element_id_ =
            static_cast<double>(parent_element_id);
        gauss_material_id_ = material_id;
    }

    /// Adds the damage and crack arrays that the cloud lacks, filled with neutral values.
    ///
    /// The arrays and their values are qp_damage = 0, qp_num_cracks = 0, qp_crack_normal_k =
    /// (0, 0, 0) and qp_crack_closed_k = 1 (closed) for k = 1, 2, 3. With them every model
    /// writes the same array set, whatever its laws provide. The crack strains and the fracture
    /// history arrays are not added. Call it after compute_material_fields, which clears the
    /// cloud fields.
    void add_crack_defaults()
    {
        const auto n_gp = model_->domain().num_integration_points();

        const auto add_scalar_if_missing =
            [&](std::string name, double value) {
                if (has_gauss_field_(name)) {
                    return;
                }
                push_scalar_field_buffer(
                    gauss_fields_,
                    std::move(name),
                    std::vector<double>(n_gp, value));
            };
        const auto add_vector_if_missing =
            [&](std::string name, double value) {
                if (has_gauss_field_(name)) {
                    return;
                }
                push_field_buffer(
                    gauss_fields_,
                    std::move(name),
                    std::vector<double>(n_gp * 3, value),
                    3);
            };

        add_scalar_if_missing("qp_damage", 0.0);
        add_scalar_if_missing("qp_num_cracks", 0.0);
        add_vector_if_missing("qp_crack_normal_1", 0.0);
        add_vector_if_missing("qp_crack_normal_2", 0.0);
        add_vector_if_missing("qp_crack_normal_3", 0.0);
        add_scalar_if_missing("qp_crack_closed_1", 1.0);
        add_scalar_if_missing("qp_crack_closed_2", 1.0);
        add_scalar_if_missing("qp_crack_closed_3", 1.0);
    }

    /// Stores the local axes as the cell arrays local_x, local_y and local_z of the mesh.
    ///
    /// Every cell gets the same three vectors, which fits a model with one local frame; a
    /// Glyph filter in ParaView draws them. The vectors are written as given, without the
    /// rotation of set_transform, and replace the local axes of a previous call. The call
    /// builds the mesh when it is not built yet, so with current coordinates it must follow
    /// set_displacement.
    ///
    /// \param e_x  first local axis, three components [-]
    /// \param e_y  second local axis [-]
    /// \param e_z  third local axis [-]
    void set_local_axes(const std::array<double, 3>& e_x,
                        const std::array<double, 3>& e_y,
                        const std::array<double, 3>& e_z)
    {
        ensure_mesh_loaded();
        const auto num_cells = static_cast<std::size_t>(
            mesh_grid_->GetNumberOfCells());

        // Appends a cell field named `name` with the vector v at every cell.
        auto fill = [&](const std::string& name,
                        const std::array<double, 3>& v) {
            std::vector<double> data(num_cells * 3);
            for (std::size_t c = 0; c < num_cells; ++c) {
                data[3 * c + 0] = v[0];
                data[3 * c + 1] = v[1];
                data[3 * c + 2] = v[2];
            }
            push_field_buffer(cell_fields_, name, std::move(data), 3);
        };

        // Drop the local axes of a previous call.
        auto is_axis = [](const FieldBuffer& f) {
            return f.name == "local_x" || f.name == "local_y"
                || f.name == "local_z";
        };
        std::erase_if(cell_fields_, is_axis);

        fill("local_x", e_x);
        fill("local_y", e_y);
        fill("local_z", e_z);
    }

    /// Records the displacement of the model, Model::displacement(), as the nodal field
    /// "displacement" (see set_displacement(Vec)).
    void set_displacement() {
        set_displacement(model_->displacement());
    }

    /// Records the nodal field "displacement" from the local vector `u_local`.
    ///
    /// Node n gets u_n,d = u_local[dofs_n[d]] for its first dim degrees of freedom; a degree
    /// of freedom with an index outside the local vector, or a missing one, gives 0. The
    /// values are then rotated by Q when a transform is set and shifted by the offset when one
    /// is set. The field replaces a previous "displacement".
    ///
    /// \param u_local  local PETSc vector of the model DM, indexed by the degree-of-freedom
    ///                 indices of the nodes (not owned; read only) [L]
    /// \pre node ids run 0, …, num_nodes − 1; nodes with larger ids are skipped
    void set_displacement(Vec u_local) {
        PetscInt local_size = 0;
        VecGetLocalSize(u_local, &local_size);

        const PetscScalar* u = nullptr;
        VecGetArrayRead(u_local, &u);

        FieldBuffer fb;
        fb.name = "displacement";
        fb.num_components = static_cast<int>(dim);
        fb.data.assign(model_->domain().num_nodes() * dim, 0.0);

        for (const auto& node : model_->domain().nodes()) {
            const auto node_id = node.id();
            if (node_id >= model_->domain().num_nodes()) {
                continue;
            }
            const auto dofs = node.dofs();
            for (std::size_t d = 0; d < dim && d < dofs.size(); ++d) {
                const PetscInt idx = dofs[d];
                if (idx < 0 || idx >= local_size) {
                    continue;
                }
                fb.data[node_id * dim + d] = static_cast<double>(u[idx]);
            }
        }

        VecRestoreArrayRead(u_local, &u);

        if (point_transform_enabled_) {
            const auto n = model_->domain().num_nodes();
            for (std::size_t node = 0; node < n; ++node) {
                Eigen::Vector3d v = Eigen::Vector3d::Zero();
                for (std::size_t d = 0; d < dim; ++d) {
                    v[static_cast<Eigen::Index>(d)] =
                        fb.data[node * dim + d];
                }
                const Eigen::Vector3d vg = transform_vector_(
                    v[0], v[1], v[2]);
                for (std::size_t d = 0; d < dim; ++d) {
                    fb.data[node * dim + d] =
                        vg[static_cast<Eigen::Index>(d)];
                }
            }
        }

        if (displacement_offset_enabled_) {
            const auto n = model_->domain().num_nodes();
            for (std::size_t node = 0; node < n; ++node) {
                for (std::size_t d = 0; d < dim; ++d) {
                    fb.data[node * dim + d] +=
                        displacement_offset_[
                            static_cast<Eigen::Index>(d)];
                }
            }
        }

        auto existing = std::find_if(
            nodal_fields_.begin(),
            nodal_fields_.end(),
            [](const auto& field) { return field.name == "displacement"; });

        if (existing != nodal_fields_.end()) {
            *existing = std::move(fb);
        } else {
            nodal_fields_.push_back(std::move(fb));
        }
    }

    /// Collects the fields of every material point and projects the main ones to the nodes.
    ///
    /// It first drops the previous cloud fields and nodal fields ("displacement" and the cell
    /// fields stay). Two paths exist, chosen at compile time:
    ///   - element_type has material_points(): for each point, the stored strain, the stress
    ///     (elem::Continuum::reported_stress when the element has it, else the law at the
    ///     stored strain) and the internal fields of mat::FieldSnapshot. The projection is
    ///     `requested_strategy` or the automatic choice (resolve_material_field_projection),
    ///     and last_material_field_projection() records it.
    ///   - otherwise, element_type has fields(u) (type-erased elements): one record per point.
    ///     An element with no record gets zero strain and stress at its points; an element
    ///     with fewer records than its cell has points repeats its last record. Optional
    ///     arrays are padded with zeros to the cloud size (closure flags with 1). The
    ///     projection is always the volume average over the domain cells:
    ///     `requested_strategy` is ignored and last_material_field_projection() is not
    ///     updated.
    /// An element type with neither member makes the call do nothing.
    ///
    /// The cloud receives qp_strain_voigt, qp_stress_voigt and, when some point has them,
    /// qp_plastic_strain_voigt, qp_equivalent_plastic_strain, qp_damage, the crack arrays and
    /// the fracture history arrays, with the derived arrays described in ModelExporter. The
    /// tensors and the scalars qp_equivalent_plastic_strain and qp_damage are projected to
    /// nodal_* arrays, and the nodal tensors receive their own component and scalar views.
    ///
    /// \param requested_strategy  projection to use, or empty for the automatic choice
    /// \throws std::invalid_argument  from reported_stress_input, when an updated Lagrangian
    ///         element needs the displacement and the model has none
    /// \throws std::bad_optional_access  when a point reports a fracture history without its
    ///         second invariant
    void compute_material_fields(
        std::optional<Projection> requested_strategy =
            std::nullopt)
    {
        if constexpr (requires(element_type e) { e.material_points(); }) {
            clear_material_field_buffers();

            auto& domain  = model_->domain();
            const auto total_gp = domain.num_integration_points();
            const auto resolved_strategy =
                resolve_material_field_projection(requested_strategy);
            last_material_field_projection_ = resolved_strategy;

            // ── Pre-allocate flat Gauss-point buffers ────────────────────
            std::vector<double> strain_buf;
            std::vector<double> stress_buf;
            std::vector<double> eps_p_buf;
            std::vector<double> eps_bar_p_buf;
            std::vector<double> damage_buf;

            strain_buf.reserve(total_gp * num_components);
            stress_buf.reserve(total_gp * num_components);

            bool has_plastic_strain = false;
            bool has_eps_bar_p      = false;
            bool has_damage         = false;
            bool has_cracks         = false;

            // ── Crack / fracture buffers ─────────────────────────────────
            std::vector<double> num_cracks_buf;
            std::vector<double> crack_normal_1_buf;   // 3-component vectors
            std::vector<double> crack_normal_2_buf;
            std::vector<double> crack_normal_3_buf;
            std::vector<double> crack_strain_1_buf;
            std::vector<double> crack_strain_2_buf;
            std::vector<double> crack_strain_3_buf;
            std::vector<double> crack_closed_1_buf;
            std::vector<double> crack_closed_2_buf;
            std::vector<double> crack_closed_3_buf;
            FractureHistoryBuffers fracture_history;

            // ── Material points of every model element ───────────────────
            for (const auto& element : model_->elements()) {
                const auto& mat_points = element.material_points();
                // As in Model::snapshot: an element with reported_stress gives the stress
                // that pairs with its stored strain (σ for the updated Lagrangian continuum).
                constexpr bool reports = requires(const Eigen::VectorXd& u) {
                    element.reported_stress(std::size_t{0}, u);
                };
                Eigen::VectorXd u_e;
                if constexpr (reports)
                    u_e = element.reported_stress_input(model_->displacement());
                std::size_t gp = 0;

                for (const auto& mp : mat_points) {

                    // ── Stored strain of the point ───────────────────────
                    const auto& state = mp.strain();
                    const auto* sdata = state.data();
                    for (int c = 0; c < num_components; ++c)
                        strain_buf.push_back(sdata[c]);

                    // ── Stress paired with that strain ───────────────────
                    auto push_stress = [&stress_buf](const auto& stress) {
                        const auto* sigma = stress.data();
                        for (int c = 0; c < num_components; ++c)
                            stress_buf.push_back(sigma[c]);
                    };
                    if constexpr (reports)
                        push_stress(element.reported_stress(gp, u_e));
                    else
                        push_stress(mp.stress(state));
                    ++gp;

                    // ── Internal fields: each optional of the snapshot is
                    //    present only when the law of the point has it ───
                    auto snap = mp.snapshot();

                    if (snap.has_plastic_strain()) {
                        has_plastic_strain = true;
                        for (double v : snap.plastic_strain.value())
                            eps_p_buf.push_back(v);
                    }

                    if (snap.has_equivalent_plastic_strain()) {
                        has_eps_bar_p = true;
                        eps_bar_p_buf.push_back(
                            snap.eps_bar_p.value());
                    }

                    if (snap.has_damage()) {
                        has_damage = true;
                        damage_buf.push_back(snap.damage.value());
                    }

                    // ── Smeared crack state ──────────────────────────────
                    if (snap.has_cracks()) {
                        has_cracks = true;
                        const int nc = snap.num_cracks.value();
                        num_cracks_buf.push_back(static_cast<double>(nc));

                        if (snap.crack_normal_1) {
                            const auto& n1 = snap.crack_normal_1.value();
                            crack_normal_1_buf.push_back(n1[0]);
                            crack_normal_1_buf.push_back(n1[1]);
                            crack_normal_1_buf.push_back(n1[2]);
                        } else {
                            crack_normal_1_buf.push_back(0.0);
                            crack_normal_1_buf.push_back(0.0);
                            crack_normal_1_buf.push_back(0.0);
                        }

                        if (snap.crack_normal_2) {
                            const auto& n2 = snap.crack_normal_2.value();
                            crack_normal_2_buf.push_back(n2[0]);
                            crack_normal_2_buf.push_back(n2[1]);
                            crack_normal_2_buf.push_back(n2[2]);
                        } else {
                            crack_normal_2_buf.push_back(0.0);
                            crack_normal_2_buf.push_back(0.0);
                            crack_normal_2_buf.push_back(0.0);
                        }

                        if (snap.crack_normal_3) {
                            const auto& n3 = snap.crack_normal_3.value();
                            crack_normal_3_buf.push_back(n3[0]);
                            crack_normal_3_buf.push_back(n3[1]);
                            crack_normal_3_buf.push_back(n3[2]);
                        } else {
                            crack_normal_3_buf.push_back(0.0);
                            crack_normal_3_buf.push_back(0.0);
                            crack_normal_3_buf.push_back(0.0);
                        }

                        crack_strain_1_buf.push_back(
                            snap.crack_strain_1.value_or(0.0));
                        crack_strain_2_buf.push_back(
                            snap.crack_strain_2.value_or(0.0));
                        crack_strain_3_buf.push_back(
                            snap.crack_strain_3.value_or(0.0));
                        crack_closed_1_buf.push_back(
                            snap.crack_closed_1.value_or(1.0));
                        crack_closed_2_buf.push_back(
                            snap.crack_closed_2.value_or(1.0));
                        crack_closed_3_buf.push_back(
                            snap.crack_closed_3.value_or(1.0));
                    }

                    // ── Fracturing history invariants ────────────────────
                    if (snap.has_fracture_history()) {
                        fracture_history.push(snap);
                    }
                }
            }

            // Registers a strain tensor field and its views; the reservation covers the
            // num_components + 5 appended buffers, so gauss_fields_.back() stays valid.
            auto register_gauss_strain_tensor =
                [&](std::string raw_name, std::vector<double>&& data) {
                    gauss_fields_.reserve(gauss_fields_.size() + 2 * num_components + 8);
                    push_field_buffer(
                        gauss_fields_, std::move(raw_name), std::move(data), num_components);
                    append_strain_field_views(
                        gauss_fields_,
                        field_prefix_from_raw_name(gauss_fields_.back().name),
                        gauss_fields_.back().data);
                };

            // Registers a stress tensor field and its views (num_components + 9 buffers).
            auto register_gauss_stress_tensor =
                [&](std::string raw_name, std::vector<double>&& data) {
                    gauss_fields_.reserve(gauss_fields_.size() + 2 * num_components + 16);
                    push_field_buffer(
                        gauss_fields_, std::move(raw_name), std::move(data), num_components);
                    append_stress_field_views(
                        gauss_fields_,
                        field_prefix_from_raw_name(gauss_fields_.back().name),
                        gauss_fields_.back().data);
                };

            // Nodal tensor fields (name, position in nodal_fields_) that get their views below.
            std::vector<std::pair<std::string, std::size_t>> projected_raw_fields;
            projected_raw_fields.reserve(4);

            register_gauss_strain_tensor("qp_strain_voigt", std::move(strain_buf));
            register_gauss_stress_tensor("qp_stress_voigt", std::move(stress_buf));

            if (has_plastic_strain) {
                register_gauss_strain_tensor(
                    "qp_plastic_strain_voigt", std::move(eps_p_buf));
            }
            if (has_eps_bar_p) {
                push_field_buffer(
                    gauss_fields_,
                    "qp_equivalent_plastic_strain",
                    std::move(eps_bar_p_buf),
                    1);
            }
            if (has_damage) {
                push_scalar_field_buffer(
                    gauss_fields_,
                    "qp_damage",
                    std::move(damage_buf));
            }

            // ── Smeared crack fields ─────────────────────────────────────
            if (has_cracks) {
                push_scalar_field_buffer(
                    gauss_fields_, "qp_num_cracks",
                    std::move(num_cracks_buf));
                // Crack normals as 3-component vectors, in the model frame, for a
                // Glyph filter that draws the crack planes at the integration points.
                push_field_buffer(
                    gauss_fields_, "qp_crack_normal_1",
                    std::move(crack_normal_1_buf), 3);
                push_field_buffer(
                    gauss_fields_, "qp_crack_normal_2",
                    std::move(crack_normal_2_buf), 3);
                push_field_buffer(
                    gauss_fields_, "qp_crack_normal_3",
                    std::move(crack_normal_3_buf), 3);
                push_scalar_field_buffer(
                    gauss_fields_, "qp_crack_strain_1",
                    std::move(crack_strain_1_buf));
                push_scalar_field_buffer(
                    gauss_fields_, "qp_crack_strain_2",
                    std::move(crack_strain_2_buf));
                push_scalar_field_buffer(
                    gauss_fields_, "qp_crack_strain_3",
                    std::move(crack_strain_3_buf));
                push_scalar_field_buffer(
                    gauss_fields_, "qp_crack_closed_1",
                    std::move(crack_closed_1_buf));
                push_scalar_field_buffer(
                    gauss_fields_, "qp_crack_closed_2",
                    std::move(crack_closed_2_buf));
                push_scalar_field_buffer(
                    gauss_fields_, "qp_crack_closed_3",
                    std::move(crack_closed_3_buf));
            }

            // ── Fracture history arrays ──────────────────────────────────
            fracture_history.move_into(gauss_fields_);

            // ── Project the tensors and the two projectable scalars ──────
            for (const auto& gf : gauss_fields_) {
                const bool is_raw_tensor = gf.name.ends_with("_voigt");
                const bool is_projectable_scalar =
                    gf.name == "qp_equivalent_plastic_strain" ||
                    gf.name == "qp_damage";

                if (!is_raw_tensor && !is_projectable_scalar) {
                    continue;
                }

                const auto target_name = nodal_name_for(gf.name);
                switch (resolved_strategy) {
                    case Projection::lumped_l2:
                        l2_project_to_nodes(target_name, gf.data, gf.num_components);
                        break;
                    case Projection::patch_recovery:
                        patch_recover_to_nodes(
                            target_name, gf.data, gf.num_components);
                        break;
                    case Projection::volume_average:
                        spr_average_to_nodes(
                            target_name, gf.data, gf.num_components);
                        break;
                }

                if (!nodal_fields_.empty()) {
                    if (is_raw_tensor) {
                        projected_raw_fields.push_back(
                            {target_name, nodal_fields_.size() - 1});
                    }
                }
            }

            // Views of the projected nodal tensors; the reservation keeps `field` valid
            // while the views are appended to the same vector.
            for (const auto& [name, field_index] : projected_raw_fields) {
                if (field_index >= nodal_fields_.size()) {
                    continue;
                }

                if (name == "nodal_stress_voigt") {
                    nodal_fields_.reserve(
                        nodal_fields_.size() + 2 * num_components + 16);
                    const auto& field = nodal_fields_[field_index];
                    append_stress_field_views(
                        nodal_fields_,
                        field_prefix_from_raw_name(name),
                        field.data);
                } else if (name == "nodal_strain_voigt" ||
                           name == "nodal_plastic_strain_voigt") {
                    nodal_fields_.reserve(
                        nodal_fields_.size() + 2 * num_components + 8);
                    const auto& field = nodal_fields_[field_index];
                    append_strain_field_views(
                        nodal_fields_,
                        field_prefix_from_raw_name(name),
                        field.data);
                }
            }

        }
        // ── Type-erased elements: records from fields(u) ────────────
        //
        //  An element type without material_points() (elem::FEM_Element in a
        //  MultiElementPolicy model) returns one record per material point
        //  from fields(u). An element that does not export returns none and
        //  its integration points get zero strain and stress.
        //
        else if constexpr (requires(const element_type& e, Vec u) {
                               { e.fields(u) };
                           })
        {
            clear_material_field_buffers();

            auto& domain   = model_->domain();
            const auto total_gp = domain.num_integration_points();

            std::vector<double> strain_buf;
            std::vector<double> stress_buf;
            std::vector<double> eps_p_buf;
            std::vector<double> eps_bar_p_buf;
            std::vector<double> damage_buf;

            strain_buf.reserve(total_gp * num_components);
            stress_buf.reserve(total_gp * num_components);

            bool has_plastic_strain = false;
            bool has_eps_bar_p      = false;
            bool has_damage         = false;
            bool has_cracks         = false;

            std::vector<double> num_cracks_buf;
            std::vector<double> crack_normal_1_buf;
            std::vector<double> crack_normal_2_buf;
            std::vector<double> crack_normal_3_buf;
            std::vector<double> crack_strain_1_buf;
            std::vector<double> crack_strain_2_buf;
            std::vector<double> crack_strain_3_buf;
            std::vector<double> crack_closed_1_buf;
            std::vector<double> crack_closed_2_buf;
            std::vector<double> crack_closed_3_buf;
            FractureHistoryBuffers fracture_history;

            const auto& model_elements = model_->elements();
            const auto& domain_elements = domain.cells();

            std::size_t elem_idx = 0;
            for (const auto& element : model_elements) {
                auto records = element.fields(
                    model_->displacement());

                // The point count of the domain cell, which is the count of the
                // cloud, rules over the number of records, which may differ.
                const auto ngp_geom =
                    domain_elements[elem_idx].num_points();

                if (records.empty()) {
                    // Zero strain and stress for an element that does not export.
                    for (std::size_t g = 0; g < ngp_geom; ++g) {
                        for (int c = 0; c < num_components; ++c) {
                            strain_buf.push_back(0.0);
                            stress_buf.push_back(0.0);
                        }
                    }
                    ++elem_idx;
                    continue;
                }

                // Fewer records than cell points: repeat the last record. More
                // records than cell points are all kept (not checked), which
                // shifts the values of the following elements.
                while (records.size() < ngp_geom) {
                    records.push_back(records.back());
                }

                ++elem_idx;

                for (auto& rec : records) {
                    // Strain
                    for (int c = 0; c < num_components; ++c)
                        strain_buf.push_back(
                            c < static_cast<int>(rec.strain.size())
                                ? rec.strain[c] : 0.0);

                    // Stress
                    for (int c = 0; c < num_components; ++c)
                        stress_buf.push_back(
                            c < static_cast<int>(rec.stress.size())
                                ? rec.stress[c] : 0.0);

                    const auto& snap = rec.fields;

                    if (snap.has_plastic_strain()) {
                        has_plastic_strain = true;
                        for (double v : snap.plastic_strain.value())
                            eps_p_buf.push_back(v);
                    }
                    if (snap.has_equivalent_plastic_strain()) {
                        has_eps_bar_p = true;
                        eps_bar_p_buf.push_back(
                            snap.eps_bar_p.value());
                    }
                    if (snap.has_damage()) {
                        has_damage = true;
                        damage_buf.push_back(snap.damage.value());
                    }
                    if (snap.has_cracks()) {
                        has_cracks = true;
                        num_cracks_buf.push_back(
                            static_cast<double>(snap.num_cracks.value()));

                        if (snap.crack_normal_1) {
                            const auto& n1 = snap.crack_normal_1.value();
                            crack_normal_1_buf.push_back(n1[0]);
                            crack_normal_1_buf.push_back(n1[1]);
                            crack_normal_1_buf.push_back(n1[2]);
                        } else {
                            crack_normal_1_buf.insert(
                                crack_normal_1_buf.end(), 3, 0.0);
                        }
                        if (snap.crack_normal_2) {
                            const auto& n2 = snap.crack_normal_2.value();
                            crack_normal_2_buf.push_back(n2[0]);
                            crack_normal_2_buf.push_back(n2[1]);
                            crack_normal_2_buf.push_back(n2[2]);
                        } else {
                            crack_normal_2_buf.insert(
                                crack_normal_2_buf.end(), 3, 0.0);
                        }
                        if (snap.crack_normal_3) {
                            const auto& n3 = snap.crack_normal_3.value();
                            crack_normal_3_buf.push_back(n3[0]);
                            crack_normal_3_buf.push_back(n3[1]);
                            crack_normal_3_buf.push_back(n3[2]);
                        } else {
                            crack_normal_3_buf.insert(
                                crack_normal_3_buf.end(), 3, 0.0);
                        }
                        crack_strain_1_buf.push_back(
                            snap.crack_strain_1.value_or(0.0));
                        crack_strain_2_buf.push_back(
                            snap.crack_strain_2.value_or(0.0));
                        crack_strain_3_buf.push_back(
                            snap.crack_strain_3.value_or(0.0));
                        crack_closed_1_buf.push_back(
                            snap.crack_closed_1.value_or(1.0));
                        crack_closed_2_buf.push_back(
                            snap.crack_closed_2.value_or(1.0));
                        crack_closed_3_buf.push_back(
                            snap.crack_closed_3.value_or(1.0));
                    }
                    if (snap.has_fracture_history()) {
                        fracture_history.push(snap);
                    }
                }
            }

            // ── Pad the optional buffers at their end to the cloud size, so
            //    the VTK arrays have one tuple per point. Values are appended
            //    without gaps, so a point that lacks a field shifts the values
            //    of the points after it. ──

            auto pad_scalar = [&](std::vector<double>& buf) {
                buf.resize(total_gp, 0.0);
            };
            auto pad_vector3 = [&](std::vector<double>& buf) {
                buf.resize(total_gp * 3, 0.0);
            };
            auto pad_voigt = [&](std::vector<double>& buf) {
                buf.resize(total_gp * num_components, 0.0);
            };

            if (has_plastic_strain) pad_voigt(eps_p_buf);
            if (has_eps_bar_p)      pad_scalar(eps_bar_p_buf);
            if (has_damage)         pad_scalar(damage_buf);
            if (has_cracks) {
                pad_scalar(num_cracks_buf);
                pad_vector3(crack_normal_1_buf);
                pad_vector3(crack_normal_2_buf);
                pad_vector3(crack_normal_3_buf);
                pad_scalar(crack_strain_1_buf);
                pad_scalar(crack_strain_2_buf);
                pad_scalar(crack_strain_3_buf);
                // A point without a crack record counts as closed.
                crack_closed_1_buf.resize(total_gp, 1.0);
                crack_closed_2_buf.resize(total_gp, 1.0);
                crack_closed_3_buf.resize(total_gp, 1.0);
            }
            if (fracture_history.any()) {
                fracture_history.pad(total_gp);
            }

            // ── Register the cloud fields ────────────────────────────

            // Registers a tensor field and its views, as in the material-point path.
            auto register_gauss_strain_tensor =
                [&](std::string raw_name, std::vector<double>&& data) {
                    gauss_fields_.reserve(
                        gauss_fields_.size() + 2 * num_components + 8);
                    push_field_buffer(
                        gauss_fields_, std::move(raw_name),
                        std::move(data), num_components);
                    append_strain_field_views(
                        gauss_fields_,
                        field_prefix_from_raw_name(
                            gauss_fields_.back().name),
                        gauss_fields_.back().data);
                };

            auto register_gauss_stress_tensor =
                [&](std::string raw_name, std::vector<double>&& data) {
                    gauss_fields_.reserve(
                        gauss_fields_.size() + 2 * num_components + 16);
                    push_field_buffer(
                        gauss_fields_, std::move(raw_name),
                        std::move(data), num_components);
                    append_stress_field_views(
                        gauss_fields_,
                        field_prefix_from_raw_name(
                            gauss_fields_.back().name),
                        gauss_fields_.back().data);
                };

            register_gauss_strain_tensor(
                "qp_strain_voigt", std::move(strain_buf));
            register_gauss_stress_tensor(
                "qp_stress_voigt", std::move(stress_buf));

            if (has_plastic_strain)
                register_gauss_strain_tensor(
                    "qp_plastic_strain_voigt", std::move(eps_p_buf));
            if (has_eps_bar_p)
                push_field_buffer(gauss_fields_,
                    "qp_equivalent_plastic_strain",
                    std::move(eps_bar_p_buf), 1);
            if (has_damage)
                push_scalar_field_buffer(gauss_fields_,
                    "qp_damage", std::move(damage_buf));

            if (has_cracks) {
                push_scalar_field_buffer(gauss_fields_,
                    "qp_num_cracks", std::move(num_cracks_buf));
                push_field_buffer(gauss_fields_,
                    "qp_crack_normal_1",
                    std::move(crack_normal_1_buf), 3);
                push_field_buffer(gauss_fields_,
                    "qp_crack_normal_2",
                    std::move(crack_normal_2_buf), 3);
                push_field_buffer(gauss_fields_,
                    "qp_crack_normal_3",
                    std::move(crack_normal_3_buf), 3);
                push_scalar_field_buffer(gauss_fields_,
                    "qp_crack_strain_1",
                    std::move(crack_strain_1_buf));
                push_scalar_field_buffer(gauss_fields_,
                    "qp_crack_strain_2",
                    std::move(crack_strain_2_buf));
                push_scalar_field_buffer(gauss_fields_,
                    "qp_crack_strain_3",
                    std::move(crack_strain_3_buf));
                push_scalar_field_buffer(gauss_fields_,
                    "qp_crack_closed_1",
                    std::move(crack_closed_1_buf));
                push_scalar_field_buffer(gauss_fields_,
                    "qp_crack_closed_2",
                    std::move(crack_closed_2_buf));
                push_scalar_field_buffer(gauss_fields_,
                    "qp_crack_closed_3",
                    std::move(crack_closed_3_buf));
            }
            fracture_history.move_into(gauss_fields_);

            // ── Project the tensors and the two projectable scalars ──
            //
            //  The cells come from the domain, since a type-erased element
            //  gives no access to its cell. The volume average is the only
            //  method here: it needs element measures and connectivity only,
            //  and its weights are positive for any rule that integrates the
            //  measure exactly.
            //

            std::vector<std::pair<std::string, std::size_t>>
                projected_raw_fields;

            for (const auto& gf : gauss_fields_) {
                const bool is_raw_tensor = gf.name.ends_with("_voigt");
                const bool is_projectable_scalar =
                    gf.name == "qp_equivalent_plastic_strain" ||
                    gf.name == "qp_damage";

                if (!is_raw_tensor && !is_projectable_scalar) {
                    continue;
                }

                const auto target_name = nodal_name_for(gf.name);
                spr_average_to_nodes_via_domain(
                    target_name, gf.data, gf.num_components);

                if (!nodal_fields_.empty() && is_raw_tensor) {
                    projected_raw_fields.push_back(
                        {target_name, nodal_fields_.size() - 1});
                }
            }

            for (const auto& [name, field_index] : projected_raw_fields) {
                if (field_index >= nodal_fields_.size()) continue;

                if (name == "nodal_stress_voigt") {
                    nodal_fields_.reserve(
                        nodal_fields_.size() + 2 * num_components + 16);
                    const auto& field = nodal_fields_[field_index];
                    append_stress_field_views(
                        nodal_fields_,
                        field_prefix_from_raw_name(name),
                        field.data);
                } else if (name == "nodal_strain_voigt" ||
                           name == "nodal_plastic_strain_voigt") {
                    nodal_fields_.reserve(
                        nodal_fields_.size() + 2 * num_components + 8);
                    const auto& field = nodal_fields_[field_index];
                    append_strain_field_views(
                        nodal_fields_,
                        field_prefix_from_raw_name(name),
                        field.data);
                }
            }
        }
    }

    /// compute_material_fields with Projection::lumped_l2.
    void compute_material_fields_l2() {
        compute_material_fields(Projection::lumped_l2);
    }

    /// compute_material_fields with Projection::patch_recovery.
    void compute_material_fields_patch() {
        compute_material_fields(Projection::patch_recovery);
    }

    /// compute_material_fields with Projection::volume_average.
    ///
    /// The volume average is the most diffusive of the three methods and the only one with
    /// positive weights for every rule. The name says spr, but the method fits no polynomial
    /// (see spr_average_to_nodes).
    void compute_material_fields_spr() {
        compute_material_fields(Projection::volume_average);
    }

    /// Projection that compute_material_fields() would choose without a request.
    ///
    /// \return the automatic choice of resolve_material_field_projection
    [[nodiscard]] Projection
    recommended_material_field_projection() const
    {
        return resolve_material_field_projection(std::nullopt);
    }

    /// Projection applied by the last compute_material_fields on the material-point path.
    ///
    /// \return the projection, or empty before the first call and for type-erased elements,
    ///         whose path does not record it
    [[nodiscard]] std::optional<Projection>
    last_material_field_projection() const noexcept
    {
        return last_material_field_projection_;
    }

    /// Writes the mesh file: the cells with the nodal and cell fields.
    ///
    /// It builds the mesh on the first call, replaces the arrays of a previous write with the
    /// current nodal fields and local axes, sets the active arrays and the field data
    /// "schema" = model_schema_id, and writes `filename` (write_grid). With current
    /// coordinates the "displacement" array is written as zeros.
    ///
    /// \param filename  path of the .vtu file; an existing file is replaced
    void write_mesh(const std::string& filename) {
        ensure_mesh_loaded();
        detach_mesh_exported_arrays();
        detach_mesh_cell_arrays();

        for (const auto& field : nodal_fields_) {
            // With current coordinates the points already carry u: write zeros.
            if (current_point_coordinates_ && field.name == "displacement") {
                FieldBuffer residual = field;
                std::ranges::fill(residual.data, 0.0);
                attach_point_field(mesh_grid_, residual);
                attached_mesh_point_field_names_.push_back(residual.name);
                continue;
            }
            attach_point_field(mesh_grid_, field);
            attached_mesh_point_field_names_.push_back(field.name);
        }

        for (const auto& field : cell_fields_) {
            attach_cell_field(mesh_grid_, field);
            attached_mesh_cell_field_names_.push_back(field.name);
        }

        set_active_mesh_point_fields(mesh_grid_);
        add_schema(mesh_grid_->GetFieldData(), model_schema_id);
        write_grid(mesh_grid_, filename);
    }

    /// Writes the cloud file: one vertex per integration point with the point fields.
    ///
    /// It builds the cloud on the first call and replaces the arrays of a previous write with:
    /// the metadata arrays gauss_id (the point id), element_id (the id of its cell),
    /// material_id, site_id and parent_element_id (set_gauss_metadata); "displacement", the
    /// nodal displacement interpolated at the points (zeros with current coordinates, absent
    /// without a nodal displacement), so a Warp By Vector filter works on the cloud; and the
    /// cloud fields that point_fields() selects. It then sets the active arrays and the field
    /// data "schema" = model_schema_id, and writes `filename` (write_grid).
    ///
    /// \param filename  path of the .vtu file; an existing file is replaced
    void write_gauss_points(const std::string& filename) {
        ensure_gauss_loaded();
        detach_gauss_exported_arrays();

        if (gauss_metadata_enabled_) {
            const auto n_gp = model_->domain().num_integration_points();
            std::vector<double> gauss_id(n_gp, 0.0);
            std::vector<double> element_id(n_gp, 0.0);
            std::vector<double> material_id(n_gp, gauss_material_id_);
            std::vector<double> site_id(n_gp, gauss_site_id_);
            std::vector<double> parent_element_id(
                n_gp, gauss_parent_element_id_);

            for (const auto& elem : model_->domain().cells()) {
                for (const auto& gp : elem.integration_points()) {
                    const auto id = static_cast<std::size_t>(gp.id());
                    if (id >= n_gp) {
                        continue;
                    }
                    gauss_id[id] = static_cast<double>(id);
                    element_id[id] = static_cast<double>(elem.id());
                }
            }

            std::vector<FieldBuffer> metadata_fields;
            metadata_fields.reserve(5);
            metadata_fields.push_back(
                FieldBuffer{"gauss_id", std::move(gauss_id), 1});
            metadata_fields.push_back(
                FieldBuffer{"element_id", std::move(element_id), 1});
            metadata_fields.push_back(
                FieldBuffer{"material_id", std::move(material_id), 1});
            metadata_fields.push_back(
                FieldBuffer{"site_id", std::move(site_id), 1});
            metadata_fields.push_back(FieldBuffer{
                "parent_element_id", std::move(parent_element_id), 1});

            for (const auto& field : metadata_fields) {
                attach_point_field(gauss_grid_, field);
                attached_gauss_point_field_names_.push_back(field.name);
            }
        }

        FieldBuffer displacement;
        displacement.name = "displacement";
        displacement.num_components = static_cast<int>(dim);
        displacement.data = interpolate_gauss_displacement_field();
        if (current_point_coordinates_) {
            std::ranges::fill(displacement.data, 0.0);
        }
        if (!displacement.data.empty()) {
            attach_point_field(gauss_grid_, displacement);
            attached_gauss_point_field_names_.push_back(displacement.name);
        }

        for (const auto& field : gauss_fields_) {
            if (!should_write_gauss_field_(field.name)) {
                continue;
            }
            attach_point_field(gauss_grid_, field);
            attached_gauss_point_field_names_.push_back(field.name);
        }

        set_active_gauss_point_fields(gauss_grid_);
        add_schema(gauss_grid_->GetFieldData(), model_schema_id);
        write_grid(gauss_grid_, filename);
    }

    /// Drops every field (displacement, nodal, cloud and cell fields) and detaches their arrays.
    ///
    /// The mesh and the cloud, with their point positions, and the settings (transform,
    /// offset, current coordinates, field selection, metadata) are kept, so the exporter can
    /// write another state of the same model at reference positions without rebuilding the
    /// grids.
    void clear_fields() {
        detach_mesh_exported_arrays();
        detach_mesh_cell_arrays();
        detach_gauss_exported_arrays();
        gauss_fields_.clear();
        nodal_fields_.clear();
        cell_fields_.clear();
    }
};

}  // namespace fall_n::io::vtk
