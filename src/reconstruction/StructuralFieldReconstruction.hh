#ifndef FALL_N_STRUCTURAL_FIELD_RECONSTRUCTION_HH
#define FALL_N_STRUCTURAL_FIELD_RECONSTRUCTION_HH

#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include "../elements/ShellElement.hh"
#include <fall_n/elem/Shell.hh>
#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n::io::vtk::detail {

inline constexpr double missing() noexcept {
    return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace fall_n::io::vtk::detail

namespace fall_n::io::vtk {

template <typename StateT, typename ResultantT>
struct SectionSample {
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    Eigen::Matrix3d frame              = Eigen::Matrix3d::Identity();
    StateT          strain{};
    ResultantT      resultants{};
    mat::SectionSnapshot section{};
    std::size_t     point_id{0};
    double          weight{0.0};
};

struct BeamPoint {
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    double          y{0.0};
    double          z{0.0};
    double          strain_xx{detail::missing()};
    double          gamma_xy{detail::missing()};
    double          gamma_xz{detail::missing()};
    double          stress_xx{detail::missing()};
    double          stress_xy{detail::missing()};
    double          stress_xz{detail::missing()};
};

struct FiberPoint {
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    double          y{0.0};
    double          z{0.0};
    double          area{0.0};
    double          strain_xx{detail::missing()};
    double          stress_xx{detail::missing()};
};

struct ShellPoint {
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    double          offset{0.0};
    double          strain_xx{detail::missing()};
    double          strain_yy{detail::missing()};
    double          gamma_xy{detail::missing()};
    double          gamma_xz{detail::missing()};
    double          gamma_yz{detail::missing()};
    double          stress_xx{detail::missing()};
    double          stress_yy{detail::missing()};
    double          stress_xy{detail::missing()};
    double          stress_xz{detail::missing()};
    double          stress_yz{detail::missing()};
};

template <typename ElementT>
struct Reduction;

template <typename BeamPolicy, typename AsmPolicy>
struct Reduction<elem::Beam<BeamPolicy, 3, AsmPolicy>> {
    using element_type      = elem::Beam<BeamPolicy, 3, AsmPolicy>;
    using strain_type        = typename BeamPolicy::StateVariableT;
    using resultants_type    = typename BeamPolicy::stress_type;
    using dofs_type   = Eigen::Vector<double, 12>;
    using sample_type   = SectionSample<strain_type, resultants_type>;

    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    static sample_type sample(const element_type& element,
                                     const dofs_type& u_loc,
                                     std::size_t gp)
    {
        sample_type sample;
        const auto& geom = element.geometry();
        const auto xi = geom.xi(gp);
        const auto& R = element.rotation();

        sample.reference_position = Eigen::Map<const Eigen::Vector3d>(
            geom.position(xi).data());
        sample.displacement = to_global(
            R, element.local_translation(xi[0], u_loc));
        sample.frame = R.transpose();
        sample.strain = element.point_strain(gp, u_loc);
        sample.resultants = element.point_resultants(gp, u_loc);
        sample.section = element.sections()[gp].snapshot();
        sample.point_id = gp;
        sample.weight = geom.weight(gp);
        return sample;
    }

    static BeamPoint section_point(
        const element_type& element,
        const dofs_type& u_loc,
        const sample_type& site,
        double y,
        double z)
    {
        BeamPoint out;
        const auto& R = element.rotation();
        const Eigen::Vector3d offset_local{0.0, y, z};
        const auto theta = element.local_rotation(
            element.geometry().xi(site.point_id)[0], u_loc);
        //  Tipo EXPLICITO, no auto. Con auto, u_local era una expresion de
        //  Eigen (CwiseBinaryOp) que guardaba referencias a dos temporales,
        //  el vector devuelto por sample_centerline_translation_local y el
        //  producto cruz, que mueren al terminar esta sentencia. La expresion
        //  se evaluaba despues en to_global, sobre memoria ya liberada. GCC
        //  lo marcaba con -Wdangling-pointer en test_structural_reconstruction.
        const Eigen::Vector3d u_local =
            element.local_translation(
                element.geometry().xi(site.point_id)[0], u_loc)
            + theta.cross(offset_local);

        out.reference_position = site.reference_position + to_global(R, offset_local);
        out.displacement = to_global(R, u_local);
        out.y = y;
        out.z = z;

        const auto& e = site.strain;
        out.strain_xx = e[0] - z * e[1] + y * e[2];
        out.gamma_xy = e[3];
        out.gamma_xz = e[4];

        if (site.section.has_beam()) {
            const auto& sec = *site.section.beam;
            out.stress_xx = sec.young_modulus * out.strain_xx;

            if (sec.shear_modulus > 0.0) {
                out.stress_xy = sec.shear_modulus * out.gamma_xy;
                out.stress_xz = sec.shear_modulus * out.gamma_xz;
            } else {
                if (sec.shear_factor_y > 0.0 && sec.area > 0.0) {
                    out.stress_xy = site.resultants[3] / (sec.shear_factor_y * sec.area);
                }
                if (sec.shear_factor_z > 0.0 && sec.area > 0.0) {
                    out.stress_xz = site.resultants[4] / (sec.shear_factor_z * sec.area);
                }
            }
        }

        return out;
    }
};

template <std::size_t N, typename BeamPolicy, typename AsmPolicy>
struct Reduction<elem::TimoshenkoBeam<N, BeamPolicy, AsmPolicy>> {
    using element_type      = elem::TimoshenkoBeam<N, BeamPolicy, AsmPolicy>;
    using strain_type        = typename BeamPolicy::StateVariableT;
    using resultants_type    = typename BeamPolicy::stress_type;
    using dofs_type   = Eigen::Vector<double, 6 * N>;
    using sample_type   = SectionSample<strain_type, resultants_type>;

    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    static sample_type sample(const element_type& element,
                                     const dofs_type& u_loc,
                                     std::size_t gp)
    {
        sample_type sample;
        const auto& geom = element.geometry();
        const auto xi = geom.xi(gp);
        const auto& R = element.rotation();

        sample.reference_position = Eigen::Map<const Eigen::Vector3d>(
            geom.position(xi).data());
        sample.displacement = to_global(
            R, element.local_translation(xi[0], u_loc));
        sample.frame = R.transpose();
        sample.strain = element.point_strain(gp, u_loc);
        sample.resultants = element.point_resultants(gp, u_loc);
        sample.section = element.sections()[gp].snapshot();
        sample.point_id = gp;
        sample.weight = geom.weight(gp);
        return sample;
    }

    static BeamPoint section_point(
        const element_type& element,
        const dofs_type& u_loc,
        const sample_type& site,
        double y,
        double z)
    {
        BeamPoint out;
        const auto& R = element.rotation();
        const auto xi = element.geometry().xi(site.site_index);
        const Eigen::Vector3d offset_local{0.0, y, z};
        const auto theta = element.local_rotation(xi[0], u_loc);
        const Eigen::Vector3d u_local =
            element.local_translation(xi[0], u_loc)
            + theta.cross(offset_local);

        out.reference_position = site.reference_position + to_global(R, offset_local);
        out.displacement = to_global(R, u_local);
        out.y = y;
        out.z = z;

        const auto& e = site.generalized_strain;
        out.strain_xx = e[0] - z * e[1] + y * e[2];
        out.gamma_xy = e[3];
        out.gamma_xz = e[4];

        if (site.section_snapshot.has_beam()) {
            const auto& sec = *site.section_snapshot.beam;
            out.stress_xx = sec.young_modulus * out.strain_xx;

            if (sec.shear_modulus > 0.0) {
                out.stress_xy = sec.shear_modulus * out.gamma_xy;
                out.stress_xz = sec.shear_modulus * out.gamma_xz;
            } else {
                if (sec.shear_factor_y > 0.0 && sec.area > 0.0) {
                    out.stress_xy = site.resultants[3] / (sec.shear_factor_y * sec.area);
                }
                if (sec.shear_factor_z > 0.0 && sec.area > 0.0) {
                    out.stress_xz = site.resultants[4] / (sec.shear_factor_z * sec.area);
                }
            }
        }

        return out;
    }

    static FiberPoint fiber_point(
        const element_type& element,
        const dofs_type& u_loc,
        const sample_type& site,
        const mat::FiberSample& fiber)
    {
        FiberPoint out;
        const auto& R = element.rotation();
        const auto xi = element.geometry().xi(site.site_index);
        const Eigen::Vector3d offset_local{0.0, fiber.y, fiber.z};
        const auto theta = element.local_rotation(xi[0], u_loc);
        const Eigen::Vector3d u_local =
            element.local_translation(xi[0], u_loc)
            + theta.cross(offset_local);

        out.reference_position = site.reference_position + to_global(R, offset_local);
        out.displacement = to_global(R, u_local);
        out.y = fiber.y;
        out.z = fiber.z;
        out.area = fiber.area;

        const auto& e = site.generalized_strain;
        out.strain_xx = e[0] - fiber.z * e[1] + fiber.y * e[2];
        return out;
    }
};

template <typename ShellPolicy, typename AsmPolicy>
struct Reduction<ShellElement<ShellPolicy, AsmPolicy>> {
    using element_type      = ShellElement<ShellPolicy, AsmPolicy>;
    using strain_type        = typename ShellPolicy::StateVariableT;
    using resultants_type    = typename ShellPolicy::stress_type;
    using dofs_type   = Eigen::Vector<double, 24>;
    using sample_type   = SectionSample<strain_type, resultants_type>;

    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    static sample_type sample(const element_type& element,
                                     const dofs_type& u_loc,
                                     std::size_t gp)
    {
        sample_type sample;
        const auto& geom = element.geometry();
        const auto xi = geom.xi(gp);
        const auto& R = element.rotation();

        sample.reference_position = Eigen::Map<const Eigen::Vector3d>(
            geom.position(xi).data());
        sample.displacement = to_global(
            R, element.local_translation({xi[0], xi[1]}, u_loc));
        sample.frame = R.transpose();
        sample.strain = element.point_strain(gp, u_loc);
        sample.resultants = element.point_resultants(gp, u_loc);
        sample.section = element.sections()[gp].snapshot();
        sample.point_id = gp;
        sample.weight = geom.weight(gp);
        return sample;
    }

    static ShellPoint thickness_point(
        const element_type& element,
        const dofs_type& u_loc,
        const std::array<double, 2>& xi,
        double thickness_factor)
    {
        ShellPoint out;
        const auto& geom = element.geometry();
        const auto& R = element.rotation();

        out.reference_position = Eigen::Map<const Eigen::Vector3d>(
            geom.position(xi).data());
        auto mid_u = element.local_translation(xi, u_loc);
        const auto theta = element.local_rotation(xi, u_loc);
        const auto membrane = element.strain_at(xi, u_loc);

        double thickness = 0.0;
        double E = 0.0;
        double nu = 0.0;
        double G = 0.0;
        if (!element.sections().empty()) {
            const auto snapshot = element.sections().front().snapshot();
            if (snapshot.has_shell()) {
                thickness = snapshot.shell->thickness;
                E = snapshot.shell->young_modulus;
                nu = snapshot.shell->poisson_ratio;
                G = snapshot.shell->shear_modulus;
            }
        }

        const double z = thickness_factor * thickness;
        const Eigen::Vector3d offset_local{0.0, 0.0, z};
        out.reference_position += to_global(R, offset_local);
        out.displacement = to_global(R, mid_u + theta.cross(offset_local));
        out.offset = z;

        out.strain_xx = membrane[0] + z * membrane[3];
        out.strain_yy = membrane[1] + z * membrane[4];
        out.gamma_xy = membrane[2] + z * membrane[5];
        out.gamma_xz = membrane[6];
        out.gamma_yz = membrane[7];

        if (thickness > 0.0 && E > 0.0) {
            const double coeff = E / (1.0 - nu * nu);
            out.stress_xx = coeff * (out.strain_xx + nu * out.strain_yy);
            out.stress_yy = coeff * (nu * out.strain_xx + out.strain_yy);
            out.stress_xy = G * out.gamma_xy;
            out.stress_xz = G * out.gamma_xz;
            out.stress_yz = G * out.gamma_yz;
        }

        return out;
    }

    static ShellPoint reconstruct_thickness_point_at_material_site(
        const element_type& element,
        const dofs_type& u_loc,
        const sample_type& site,
        double thickness_factor)
    {
        const auto xi = element.geometry().xi(site.point_id);
        return thickness_point(element, u_loc, {xi[0], xi[1]}, thickness_factor);
    }
};

// ── MITCShellElement specialization ──────────────────────────────────────

template <std::size_t NNodes, typename ShellPolicy, typename MITCPolicy,
          typename KinematicPolicy, typename AsmPolicy>
struct Reduction<
    elem::Shell<NNodes, ShellPolicy, MITCPolicy, KinematicPolicy, AsmPolicy>>
{
    using element_type      = elem::Shell<NNodes, ShellPolicy, MITCPolicy, KinematicPolicy, AsmPolicy>;
    using strain_type        = typename ShellPolicy::StateVariableT;
    using resultants_type    = typename ShellPolicy::stress_type;
    using dofs_type   = Eigen::Vector<double, 6 * NNodes>;
    using sample_type   = SectionSample<strain_type, resultants_type>;

    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    static sample_type sample(const element_type& element,
                                     const dofs_type& u_loc,
                                     std::size_t gp)
    {
        sample_type sample;
        const auto& geom = element.geometry();
        const auto xi = geom.xi(gp);
        const auto& R = element.rotation();

        sample.reference_position = Eigen::Map<const Eigen::Vector3d>(
            geom.position(xi).data());
        sample.displacement = to_global(
            R, element.local_translation({xi[0], xi[1]}, u_loc));
        sample.frame = R.transpose();
        sample.strain = element.point_strain(gp, u_loc);
        sample.resultants = element.point_resultants(gp, u_loc);
        sample.section = element.sections()[gp].snapshot();
        sample.point_id = gp;
        sample.weight = geom.weight(gp);
        return sample;
    }

    static ShellPoint thickness_point(
        const element_type& element,
        const dofs_type& u_loc,
        const std::array<double, 2>& xi,
        double thickness_factor)
    {
        ShellPoint out;
        const auto& geom = element.geometry();
        const auto& R = element.rotation();

        out.reference_position = Eigen::Map<const Eigen::Vector3d>(
            geom.position(xi).data());
        auto mid_u = element.local_translation(xi, u_loc);
        const auto theta = element.local_rotation(xi, u_loc);
        const auto membrane = element.strain_at(xi, u_loc);

        double thickness = 0.0;
        double E = 0.0;
        double nu = 0.0;
        double G = 0.0;
        if (!element.sections().empty()) {
            const auto snapshot = element.sections().front().snapshot();
            if (snapshot.has_shell()) {
                thickness = snapshot.shell->thickness;
                E = snapshot.shell->young_modulus;
                nu = snapshot.shell->poisson_ratio;
                G = snapshot.shell->shear_modulus;
            }
        }

        const double z = thickness_factor * thickness;
        const Eigen::Vector3d offset_local{0.0, 0.0, z};
        out.reference_position += to_global(R, offset_local);
        out.displacement = to_global(R, mid_u + theta.cross(offset_local));
        out.offset = z;

        out.strain_xx = membrane[0] + z * membrane[3];
        out.strain_yy = membrane[1] + z * membrane[4];
        out.gamma_xy = membrane[2] + z * membrane[5];
        out.gamma_xz = membrane[6];
        out.gamma_yz = membrane[7];

        if (thickness > 0.0 && E > 0.0) {
            const double coeff = E / (1.0 - nu * nu);
            out.stress_xx = coeff * (out.strain_xx + nu * out.strain_yy);
            out.stress_yy = coeff * (nu * out.strain_xx + out.strain_yy);
            out.stress_xy = G * out.gamma_xy;
            out.stress_xz = G * out.gamma_xz;
            out.stress_yz = G * out.gamma_yz;
        }

        return out;
    }

    static ShellPoint reconstruct_thickness_point_at_material_site(
        const element_type& element,
        const dofs_type& u_loc,
        const sample_type& site,
        double thickness_factor)
    {
        const auto xi = element.geometry().xi(site.point_id);
        return thickness_point(element, u_loc, {xi[0], xi[1]}, thickness_factor);
    }
};

}  // namespace fall_n::io::vtk

#endif // FALL_N_STRUCTURAL_FIELD_RECONSTRUCTION_HH
