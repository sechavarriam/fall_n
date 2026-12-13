#ifndef FALL_N_VTK_GAUSS_STATE_VTU_WRITER_HH
#define FALL_N_VTK_GAUSS_STATE_VTU_WRITER_HH

// =============================================================================
//  Constitutive state per quadrature point in a .vtu of vertices
// =============================================================================
//
//  Writes, per quadrature point, the full stress and strain in Voigt order,
//  their extreme principal values, the scalar damage and the state of the
//  first smeared crack (normal, crack strain and its largest value). Array
//  names follow the quadrature-point cloud of VTKModelExporter (qp_ prefix)
//  and the file carries the same schema id, fall_n.vtk.model/1.
//
//  The file is ASCII and does not use the VTK library. The state comes from
//  FEM_Element::gauss_point_snapshots, so only elements that expose their
//  material points appear. The model is not modified.
//
// =============================================================================

#include <Eigen/Dense>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <string>
#include <string_view>
#include <vector>

namespace fall_n::vtk {

// Same id as model_schema_id in VTKLabelArrays.hh; spelled here so this
// writer stays free of the VTK library.
inline constexpr std::string_view gauss_state_schema_id{"fall_n.vtk.model/1"};

template <typename ModelT>
bool write_gauss_state_vtu(const std::string& path, const ModelT& model)
{
    struct Row {
        Eigen::Vector3d position;
        Eigen::Matrix<double, 6, 1> stress;
        Eigen::Matrix<double, 6, 1> strain;
        Eigen::Vector3d crack_normal;
        double damage;
        double crack_strain;
        double crack_strain_max;
        double stress_max;
        double stress_min;
        double strain_max;
        double strain_min;
        int num_cracks;
        int crack_closed;
        int damage_available;
        int element_id;
    };

    // Voigt order (xx, yy, zz, yz, xz, xy). The strain carries engineering
    // shear, hence the factor 1/2 off the diagonal.
    const auto principal_range = [](const Eigen::Matrix<double, 6, 1>& v,
                                    double shear_factor) {
        Eigen::Matrix3d tensor;
        tensor << v[0], shear_factor * v[5], shear_factor * v[4],
                  shear_factor * v[5], v[1], shear_factor * v[3],
                  shear_factor * v[4], shear_factor * v[3], v[2];
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver{
            tensor, Eigen::EigenvaluesOnly};
        return std::pair<double, double>{solver.eigenvalues()(0),
                                         solver.eigenvalues()(2)};
    };

    std::vector<Row> rows;
    int element_id = 0;
    for (const auto& element : model.elements()) {
        for (const auto& gp :
             element.gauss_point_snapshots(model.state_vector())) {
            const auto stress_range = principal_range(gp.stress, 1.0);
            const auto strain_range = principal_range(gp.strain, 0.5);
            rows.push_back(Row{
                .position = gp.position,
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
                .damage_available = gp.damage_scalar_available ? 1 : 0,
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

    const auto scalar = [&](const char* name, const char* type, auto getter) {
        out << "        <DataArray type=\"" << type << "\" Name=\"" << name
            << "\" format=\"ascii\">\n";
        for (const auto& row : rows) {
            out << getter(row) << '\n';
        }
        out << "        </DataArray>\n";
    };
    const auto vector = [&](const char* name, int components, auto getter) {
        out << "        <DataArray type=\"Float64\" Name=\"" << name
            << "\" NumberOfComponents=\"" << components
            << "\" format=\"ascii\">\n";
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
    const bool any_damage = std::ranges::any_of(
        rows, [](const Row& r) { return r.damage_available != 0; });

    // VTK XML ASCII string array: the bytes of each string as integers, each
    // string closed by 0.
    std::string schema_bytes;
    for (const char c : gauss_state_schema_id) {
        schema_bytes += std::to_string(static_cast<int>(
                            static_cast<unsigned char>(c))) + ' ';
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
        << "    <Piece NumberOfPoints=\"" << n << "\" NumberOfCells=\"" << n
        << "\">\n"
        << (any_damage ? "      <PointData Scalars=\"qp_damage\">\n"
                       : "      <PointData>\n");
    if (any_damage) {
        scalar("qp_damage", "Float64", [](const Row& r) { return r.damage; });
    }
    scalar("qp_num_cracks", "Int32",
           [](const Row& r) { return r.num_cracks; });
    scalar("qp_crack_closed_1", "Int32",
           [](const Row& r) { return r.crack_closed; });
    scalar("qp_crack_strain_1", "Float64",
           [](const Row& r) { return r.crack_strain; });
    scalar("qp_crack_strain_max_1", "Float64",
           [](const Row& r) { return r.crack_strain_max; });
    scalar("qp_stress_principal_max", "Float64",
           [](const Row& r) { return r.stress_max; });
    scalar("qp_stress_principal_min", "Float64",
           [](const Row& r) { return r.stress_min; });
    scalar("qp_strain_principal_max", "Float64",
           [](const Row& r) { return r.strain_max; });
    scalar("qp_strain_principal_min", "Float64",
           [](const Row& r) { return r.strain_min; });
    scalar("element_id", "Int32", [](const Row& r) { return r.element_id; });
    vector("qp_crack_normal_1", 3,
           [](const Row& r) -> const Eigen::Vector3d& {
               return r.crack_normal;
           });
    vector("qp_stress_voigt", 6,
           [](const Row& r) -> const Eigen::Matrix<double, 6, 1>& {
               return r.stress;
           });
    vector("qp_strain_voigt", 6,
           [](const Row& r) -> const Eigen::Matrix<double, 6, 1>& {
               return r.strain;
           });
    out << "      </PointData>\n"
        << "      <Points>\n";
    vector("Points", 3,
           [](const Row& r) -> const Eigen::Vector3d& { return r.position; });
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

} // namespace fall_n::vtk

#endif // FALL_N_VTK_GAUSS_STATE_VTU_WRITER_HH
