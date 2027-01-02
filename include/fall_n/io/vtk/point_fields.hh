// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::vtk::write_point_fields, which writes the constitutive state of every integration point
/// of a model (stress, strain, principal values, damage, first smeared crack and the fields
/// that its laws write under names of their own) to an ASCII VTK XML unstructured grid of
/// vertex cells [vtkBook]; and point_schema_id, the schema id of that file. The writer does
/// not use the VTK library.

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/elem/PointSnapshot.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/detail/element_reads.hh>
#include <fall_n/io/detail/output_file.hh>
#include <fall_n/io/vtk/PvdWriter.hh>
#include <fall_n/petsc/Scope.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/solve/capabilities.hh>
#include <fall_n/solve/detail/demand_ranks.hh>

namespace fall_n::io::vtk {

namespace detail {

/// Point snapshots of an element of a model, a handle or of its own type.
template <typename E>
[[nodiscard]] std::vector<elem::PointSnapshot> snapshots_of(const E& element, petsc::DofField u)
{
    if constexpr (elem::detail::SnapshotReporting<const E>) {
        return element.point_snapshots(u);
    } else {
        return elem::detail::read_point_snapshots(element, u);
    }
}

} // namespace detail

/// Schema id of the file of write_point_fields. It equals model_schema_id of
/// fall_n/io/vtk/legend.hh because the array names follow the quadrature-point cloud of
/// io::vtk::ModelExporter; it is spelled here so that this header does not need the VTK
/// library.
inline constexpr std::string_view point_schema_id{"fall_n.vtk.model/1"};

/// Writes one vertex per integration point of the model, with its constitutive state, to an
/// ASCII .vtu file.
///
/// The points are the elem::PointSnapshot of each element at model.displacement(),
/// element by element in the order of model.elements(); an element that exposes no material
/// points adds none. Every vertex is its own VTK_VERTEX cell and carries the point data
///
/// - qp_damage: scalar damage d [-]; written only when some point reports a damage, and 0 at a
///   point that does not;
/// - qp_num_cracks: number of smeared cracks, 0 to 3;
/// - qp_crack_closed_1: 1 when the first crack is closed or the law reports no closure flag;
/// - qp_crack_strain_1 and qp_crack_strain_max_1: opening strain of the first crack and the
///   largest one it has reached [-];
/// - qp_stress_principal_max and qp_stress_principal_min: extreme principal stresses [F/L²];
/// - qp_strain_principal_max and qp_strain_principal_min: extreme principal strains [-];
/// - element_id: position of the element in model.elements(). On several ranks it is the
///   position in the whole model, as Model::global_element_index gives it;
/// - qp_crack_normal_1: unit normal of the first crack, zero without a crack;
/// - qp_stress_voigt: σ in the Voigt order (σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy) [F/L²];
/// - qp_strain_voigt: ε in the same order, with engineering shear [-];
/// - qp_ and the name of every field that a law writes into its mat::FieldSink under a name
///   that the named record does not have, with the components of the field; 0 at a point
///   that does not write it. They are read from the records of fields(u) of an element
///   that gives one per point snapshot, as the elements of the library do.
///
/// The field data holds the string "schema" with point_schema_id. Only the first of the
/// three crack slots of a point is written. The model is not modified. A point of a plane
/// element lies in the plane z = 0 and fills the in-plane Voigt entries
/// (elem::PointSnapshot).
///
/// \tparam ModelType  model type with elements() and displacement(), as fall_n::Model
/// \param path     path of the .vtu file; its directory is created when missing
/// \param model    the model, read only
/// \param scope    on several ranks, all_ranks makes each rank write its points beside `path`
///                 (part_filename) and rank 0 the .pvd of the same stem that lists the files;
///                 this_rank writes the points of the calling rank at `path`
/// \throws fall_n::Error of kind usage when a field that a law names has no components, has
///         another number of them at another point, or would take the name of an array of
///         the list above, and of kind io when the file cannot be written
template <typename ModelType>
void write_point_fields(const std::string& path,
                        const ModelType& model,
                        petsc::Scope scope = petsc::Scope::all_ranks)
{
    /// State of one integration point, as written.
    struct Row {
        Eigen::Vector3d position;           ///< position x of the point [L]
        Eigen::Matrix<double, 6, 1> stress; ///< σ in Voigt order [F/L²]
        Eigen::Matrix<double, 6, 1> strain; ///< ε in Voigt order, engineering shear [-]
        Eigen::Vector3d crack_normal;       ///< unit normal of the first crack
        double damage;                      ///< scalar damage d [-]
        double crack_strain;                ///< opening strain of the first crack [-]
        double crack_strain_max;            ///< largest opening strain of the first crack [-]
        double stress_max;                  ///< largest principal stress [F/L²]
        double stress_min;                  ///< smallest principal stress [F/L²]
        double strain_max;                  ///< largest principal strain [-]
        double strain_min;                  ///< smallest principal strain [-]
        int num_cracks;                     ///< number of smeared cracks, 0 to 3
        int crack_closed;                   ///< 1 when the first crack is closed, else 0
        int damage_available;               ///< 1 when the law reports a damage, else 0
        int element_id;                     ///< position of the element in model.elements()
    };

    // Smallest and largest eigenvalue of the symmetric tensor of a Voigt vector v in the order
    // (xx, yy, zz, yz, xz, xy):
    //     [[v₀, f v₅, f v₄], [f v₅, v₁, f v₃], [f v₄, f v₃, v₂]]
    // with f = 1 for the stress and f = 1/2 for the strain, whose Voigt vector carries the
    // engineering shear γ = 2 ε_ij. Returns (min, max).
    const auto principal_range = [](const Eigen::Matrix<double, 6, 1>& v, double shear_factor) {
        Eigen::Matrix3d tensor;
        // clang-format off: one matrix row per line
        tensor << v[0], shear_factor * v[5], shear_factor * v[4],
                  shear_factor * v[5], v[1], shear_factor * v[3],
                  shear_factor * v[4], shear_factor * v[3], v[2];
        // clang-format on
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver{tensor, Eigen::EigenvaluesOnly};
        return std::pair<double, double>{solver.eigenvalues()(0), solver.eigenvalues()(2)};
    };

    /// Array of one field that the laws write under a name outside the named record.
    struct OpenArray {
        std::string name;         ///< name of the array: qp_ and the name of the field
        std::size_t width;        ///< components per point [-]
        std::vector<double> data; ///< values point by point; 0 where a point has no field
    };
    // Arrays that this writer names itself: a law may not take one of them.
    constexpr std::array<std::string_view, 12> fixed_names{"qp_damage",
                                                           "qp_num_cracks",
                                                           "qp_crack_closed_1",
                                                           "qp_crack_strain_1",
                                                           "qp_crack_strain_max_1",
                                                           "qp_stress_principal_max",
                                                           "qp_stress_principal_min",
                                                           "qp_strain_principal_max",
                                                           "qp_strain_principal_min",
                                                           "qp_crack_normal_1",
                                                           "qp_stress_voigt",
                                                           "qp_strain_voigt"};

    std::vector<Row> rows;
    std::vector<OpenArray> open_arrays;
    // Stores the open fields of the point that takes the position `row`.
    const auto store_open = [&open_arrays, &fixed_names](std::size_t row, const auto& sink) {
        for (std::size_t i = 0; i < sink.num_fields(); ++i) {
            const auto entry = sink.field(i);
            const std::string name = std::format("qp_{}", entry.name);
            auto array = std::ranges::find(open_arrays, name, &OpenArray::name);
            if (array == open_arrays.end()) {
                if (entry.values.empty()) {
                    throw Error{ErrorKind::usage,
                                std::format("fall_n::io::vtk::write_point_fields: the field "
                                            "'{}' of a material point has no components",
                                            entry.name)};
                }
                if (std::ranges::find(fixed_names, name) != fixed_names.end()) {
                    throw Error{ErrorKind::usage,
                                std::format("fall_n::io::vtk::write_point_fields: a law writes "
                                            "a field that would take the name of the array "
                                            "'{}', which the writer already writes",
                                            name)};
                }
                open_arrays.push_back(
                    OpenArray{.name = name, .width = entry.values.size(), .data = {}});
                array = std::prev(open_arrays.end());
            }
            if (array->width != entry.values.size()) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::io::vtk::write_point_fields: the field '{}' "
                                        "has {} components at one material point and {} at "
                                        "another",
                                        entry.name, array->width, entry.values.size())};
            }
            array->data.resize((row + 1) * array->width, 0.0);
            std::ranges::copy(entry.values, array->data.begin() +
                                                static_cast<std::ptrdiff_t>(row * array->width));
        }
    };

    std::size_t position = 0;
    for (const auto& element : model.elements()) {
        const auto element_id = static_cast<int>(solve::detail::element_place(model, position++));
        const auto snapshots = detail::snapshots_of(element, model.displacement());
        // The open fields come in the records of the element, one per point in the order of
        // the snapshots. An element without them, or with another count, adds none.
        if constexpr (elem::FieldReporting<std::remove_reference_t<decltype(element)>>) {
            const auto records = element.fields(model.displacement());
            if (records.size() == snapshots.size()) {
                for (std::size_t p = 0; p < records.size(); ++p) {
                    store_open(rows.size() + p, records[p].extra);
                }
            }
        }
        for (const auto& gp : snapshots) {
            const auto stress_range = principal_range(gp.stress, 1.0);
            const auto strain_range = principal_range(gp.strain, 0.5);
            rows.push_back(Row{.position = gp.position,
                               .stress = gp.stress,
                               .strain = gp.strain,
                               .crack_normal = gp.crack_normals[0],
                               .damage = gp.damage,
                               .crack_strain = gp.crack_openings[0],
                               .crack_strain_max = gp.crack_opening_max[0],
                               .stress_max = stress_range.second,
                               .stress_min = stress_range.first,
                               .strain_max = strain_range.second,
                               .strain_min = strain_range.first,
                               .num_cracks = gp.num_cracks,
                               .crack_closed = gp.crack_closed[0] ? 1 : 0,
                               .damage_available = gp.has_damage ? 1 : 0,
                               .element_id = element_id});
        }
    }

    constexpr std::string_view caller{"fall_n::io::vtk::write_point_fields"};
    const std::string own_path = scope == petsc::Scope::this_rank
                                     ? path
                                     : detail::open_part(path, solve::detail::comm_of(model));
    std::ofstream out = io::detail::open_text(own_path, caller);
    out << std::setprecision(9);
    const std::size_t n = rows.size();
    for (OpenArray& array : open_arrays) {
        array.data.resize(n * array.width, 0.0);
    }

    // Writes one DataArray with one value per row.
    const auto scalar = [&](const char* name, const char* type, auto getter) {
        out << "        <DataArray type=\"" << type << "\" Name=\"" << name
            << "\" format=\"ascii\">\n";
        for (const auto& row : rows) {
            out << getter(row) << '\n';
        }
        out << "        </DataArray>\n";
    };
    // Writes one Float64 DataArray with the given number of components per row.
    const auto vector = [&](const char* name, int components, auto getter) {
        out << "        <DataArray type=\"Float64\" Name=\"" << name << "\" NumberOfComponents=\""
            << components << "\" format=\"ascii\">\n";
        for (const auto& row : rows) {
            const auto& value = getter(row);
            for (int c = 0; c < components; ++c) {
                out << value[c] << (c + 1 < components ? ' ' : '\n');
            }
        }
        out << "        </DataArray>\n";
    };

    // The damage array is written only when some point has a damage scalar;
    // a file without it has no damage scalar at any point.
    const bool any_damage =
        std::ranges::any_of(rows, [](const Row& r) { return r.damage_available != 0; });

    // VTK XML ASCII string array: the bytes of each string as integers, each
    // string closed by 0.
    std::string schema_bytes;
    for (const char c : point_schema_id) {
        schema_bytes += std::to_string(static_cast<int>(static_cast<unsigned char>(c))) + ' ';
    }
    schema_bytes += '0';

    out << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
           "byte_order=\"LittleEndian\">\n"
        << "  <UnstructuredGrid>\n"
        << "    <FieldData>\n"
        << "      <Array type=\"String\" Name=\"schema\" "
           "NumberOfTuples=\"1\" format=\"ascii\">\n"
        << "        " << schema_bytes << '\n'
        << "      </Array>\n"
        << "    </FieldData>\n"
        << "    <Piece NumberOfPoints=\"" << n << "\" NumberOfCells=\"" << n << "\">\n"
        << (any_damage ? "      <PointData Scalars=\"qp_damage\">\n" : "      <PointData>\n");
    if (any_damage) {
        scalar("qp_damage", "Float64", [](const Row& r) { return r.damage; });
    }
    scalar("qp_num_cracks", "Int32", [](const Row& r) { return r.num_cracks; });
    scalar("qp_crack_closed_1", "Int32", [](const Row& r) { return r.crack_closed; });
    scalar("qp_crack_strain_1", "Float64", [](const Row& r) { return r.crack_strain; });
    scalar("qp_crack_strain_max_1", "Float64", [](const Row& r) { return r.crack_strain_max; });
    scalar("qp_stress_principal_max", "Float64", [](const Row& r) { return r.stress_max; });
    scalar("qp_stress_principal_min", "Float64", [](const Row& r) { return r.stress_min; });
    scalar("qp_strain_principal_max", "Float64", [](const Row& r) { return r.strain_max; });
    scalar("qp_strain_principal_min", "Float64", [](const Row& r) { return r.strain_min; });
    scalar("element_id", "Int32", [](const Row& r) { return r.element_id; });
    vector("qp_crack_normal_1", 3,
           [](const Row& r) -> const Eigen::Vector3d& { return r.crack_normal; });
    vector("qp_stress_voigt", 6,
           [](const Row& r) -> const Eigen::Matrix<double, 6, 1>& { return r.stress; });
    vector("qp_strain_voigt", 6,
           [](const Row& r) -> const Eigen::Matrix<double, 6, 1>& { return r.strain; });
    for (const OpenArray& array : open_arrays) {
        out << "        <DataArray type=\"Float64\" Name=\"" << array.name
            << "\" NumberOfComponents=\"" << array.width << "\" format=\"ascii\">\n";
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t c = 0; c < array.width; ++c) {
                out << array.data[row * array.width + c] << (c + 1 < array.width ? ' ' : '\n');
            }
        }
        out << "        </DataArray>\n";
    }
    out << "      </PointData>\n"
        << "      <Points>\n";
    vector("Points", 3, [](const Row& r) -> const Eigen::Vector3d& { return r.position; });
    // One VTK_VERTEX cell (type 1) per point.
    out << "      </Points>\n"
        << "      <Cells>\n"
        << "        <DataArray type=\"Int64\" Name=\"connectivity\" "
           "format=\"ascii\">\n";
    for (std::size_t i = 0; i < n; ++i) {
        out << i << '\n';
    }
    out << "        </DataArray>\n"
        << "        <DataArray type=\"Int64\" Name=\"offsets\" "
           "format=\"ascii\">\n";
    for (std::size_t i = 0; i < n; ++i) {
        out << i + 1 << '\n';
    }
    out << "        </DataArray>\n"
        << "        <DataArray type=\"UInt8\" Name=\"types\" "
           "format=\"ascii\">\n";
    for (std::size_t i = 0; i < n; ++i) {
        out << 1 << '\n';
    }
    out << "        </DataArray>\n"
        << "      </Cells>\n"
        << "    </Piece>\n"
        << "  </UnstructuredGrid>\n"
        << "</VTKFile>\n";
    io::detail::close_text(out, own_path, caller);
}

} // namespace fall_n::io::vtk
