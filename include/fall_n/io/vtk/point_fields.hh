// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// io::vtk::write_point_fields, which writes the constitutive state of every integration point
/// of a model (stress, strain, principal values, damage and first smeared crack) to an ASCII
/// VTK XML unstructured grid of vertex cells [vtkBook]; and point_schema_id, the schema
/// id of that file. The writer does not use the VTK library.

#include <Eigen/Dense>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <string>
#include <string_view>
#include <vector>

namespace fall_n::io::vtk {

/// Schema id of the file of write_point_fields. It equals model_schema_id of
/// fall_n/io/vtk/legend.hh because the array names follow the quadrature-point cloud of
/// io::vtk::ModelExporter; it is spelled here so that this header does not need the VTK
/// library.
inline constexpr std::string_view point_schema_id{"fall_n.vtk.model/1"};

/// Writes one vertex per integration point of the model, with its constitutive state, to an
/// ASCII .vtu file.
///
/// The points are the elem::PointSnapshot of Element::point_snapshots(model.displacement()),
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
/// - element_id: position of the element in model.elements();
/// - qp_crack_normal_1: unit normal of the first crack, zero without a crack;
/// - qp_stress_voigt: σ in the Voigt order (σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy) [F/L²];
/// - qp_strain_voigt: ε in the same order, with engineering shear [-].
///
/// The field data holds the string "schema" with point_schema_id. Only the first of the
/// three crack slots of a point is written. The model is not modified. A point of a plane
/// element lies in the plane z = 0 and fills the in-plane Voigt entries
/// (elem::PointSnapshot).
///
/// \tparam ModelType  model type with elements() whose entries have point_snapshots(Vec), and
///                 with displacement(), as fall_n::Model
/// \param path     path of the .vtu file; its directory must exist
/// \param model    the model, read only
/// \return true when the file was opened and every write succeeded, false otherwise
template <typename ModelType>
bool write_point_fields(const std::string& path, const ModelType& model)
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

    std::vector<Row> rows;
    int element_id = 0;
    for (const auto& element : model.elements()) {
        for (const auto& gp : element.point_snapshots(model.displacement())) {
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
        ++element_id;
    }

    std::ofstream out(path);
    if (!out) {
        return false;
    }
    out << std::setprecision(9);
    const std::size_t n = rows.size();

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
    return static_cast<bool>(out);
}

} // namespace fall_n::io::vtk
