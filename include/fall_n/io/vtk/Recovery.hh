#pragma once

/// \file
/// Recovery of point fields of beams and shells for FrameExporter: the state of an integration
/// point (SectionSample), the fields at a point of a beam cross-section (BeamPoint), at a fiber
/// (FiberPoint) and through a shell thickness (ShellPoint), and Reduction, which computes them
/// per element family from the local DOFs with rigid-section and Mindlin–Reissner kinematics
/// [Timoshenko1921], [Spacone1996_FibreBeamColumnModel], [zienkiewicz2].

#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/elem/Beam.hh>
#include <fall_n/elem/TimoshenkoBeam.hh>
#include "src/elements/ShellElement.hh"
#include <fall_n/elem/Shell.hh>
#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n::io::vtk::detail {

/// Value written for a field that a point does not have: a quiet NaN, which VTK readers show
/// as a gap.
inline constexpr double missing() noexcept {
    return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace fall_n::io::vtk::detail

namespace fall_n::io::vtk {

/// State of one integration point of a beam or shell element, read for export.
///
/// Reduction::sample fills it from the local DOFs u_loc of the element. The strain and the
/// resultants are in the local axes of the element frame; positions and displacement are in
/// global components.
///
/// \tparam StateT      generalized strain type of the section law (mat::BeamStrain or
///                     mat::ShellStrain)
/// \tparam ResultantT  resultant type of the section law (mat::BeamResultants or
///                     mat::ShellResultants)
template <typename StateT, typename ResultantT>
struct SectionSample {
    /// Position x₀ of the integration point on the reference axis or mid-surface, global
    /// components [L].
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    /// Translation Rᵀ u_c(ξ_g) of the axis or mid-surface at the integration point, interpolated
    /// from the local DOFs, global components [L]. For a corotational element the local DOFs
    /// exclude the rigid motion, so it holds only the deformational part.
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    /// Element frame Rᵀ: column i is the local axis e_i in global components [-].
    Eigen::Matrix3d frame              = Eigen::Matrix3d::Identity();
    /// Generalized strain B(ξ_g) u_loc of the section in the local axes, in section order
    /// [-, 1/L].
    StateT          strain{};
    /// Resultants of the section law at that strain with its committed internal variables, in
    /// the local axes and in section order: [F, F·L] for a beam, per unit length for a shell.
    ResultantT      resultants{};
    /// Elastic properties of the section and the state of its fibers.
    mat::SectionSnapshot section{};
    /// Index g of the integration point in the integration rule of the element.
    std::size_t     point_id{0};
    /// Weight w_g of the integration point in natural coordinates [-].
    double          weight{0.0};
};

/// Fields at a point (y, z) of a beam cross-section, recovered with the rigid-section
/// kinematics of the Timoshenko beam [Timoshenko1921].
///
/// With r = (0, y, z) the offset in the local axes, u_c and θ the translation and rotation of
/// the axis, and (ε, κ_y, κ_z, γ_y, γ_z) the section strain,
///
///     u(r) = u_c + θ × r,    ε_xx = ε − z κ_y + y κ_z    [Spacone1996_FibreBeamColumnModel].
///
/// The cross product is the linearized rotation of the section. A field that the filling
/// function cannot compute stays NaN (detail::missing()).
struct BeamPoint {
    /// Reference position x₀ + Rᵀ r of the point, global components [L].
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    /// Displacement of the point, global components [L].
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    double          y{0.0};  ///< coordinate y of the point on the local y axis of the section [L]
    double          z{0.0};  ///< coordinate z of the point on the local z axis of the section [L]
    double          strain_xx{detail::missing()};  ///< axial strain ε_xx [-]
    /// Engineering shear strain γ_xy, the section value γ_y, uniform over the section [-].
    double          gamma_xy{detail::missing()};
    /// Engineering shear strain γ_xz, the section value γ_z, uniform over the section [-].
    double          gamma_xz{detail::missing()};
    /// Elastic estimate E ε_xx of the axial stress, with the modulus E of the section snapshot
    /// [F/L²]. For a fiber section E is the area-weighted initial modulus, so this is not the
    /// stress of a fiber.
    double          stress_xx{detail::missing()};
    /// Elastic estimate of the shear stress τ_xy [F/L²].
    double          stress_xy{detail::missing()};
    /// Elastic estimate of the shear stress τ_xz [F/L²].
    double          stress_xz{detail::missing()};
};

/// Fields at the centroid of one fiber of a fiber section, with the kinematics of BeamPoint.
struct FiberPoint {
    /// Reference position x₀ + Rᵀ (0, y, z) of the fiber centroid, global components [L].
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    /// Displacement Rᵀ (u_c + θ × (0, y, z)) of the fiber centroid, global components [L].
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    double          y{0.0};     ///< centroid coordinate on the local y axis of the section [L]
    double          z{0.0};     ///< centroid coordinate on the local z axis of the section [L]
    double          area{0.0};  ///< fiber area [L²]
    /// Axial strain ε − z κ_y + y κ_z of the fiber from the section strain [-].
    double          strain_xx{detail::missing()};
    /// Axial stress of the fiber [F/L²]; Reduction::fiber_point leaves it NaN.
    double          stress_xx{detail::missing()};
};

/// Fields at a point of a shell at the signed distance z from the mid-surface, recovered with
/// the Mindlin–Reissner kinematics [zienkiewicz2].
///
/// With (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃) the generalized strain of the shell, the in-plane
/// strains vary linearly through the thickness and the transverse shear strains are uniform:
///
///     ε_xx = ε₁₁ + z κ₁₁,   ε_yy = ε₂₂ + z κ₂₂,   γ_xy = γ₁₂ + z κ₁₂,   γ_xz = γ₁₃,   γ_yz = γ₂₃.
///
/// The stresses are elastic estimates of the isotropic plane-stress law with E, ν and G of the
/// shell section, without a shear correction factor. Components are in the local axes of the
/// element frame; a field that cannot be computed stays NaN.
struct ShellPoint {
    /// Reference position x₀ + Rᵀ (0, 0, z) of the point, global components [L].
    Eigen::Vector3d reference_position = Eigen::Vector3d::Zero();
    /// Displacement Rᵀ (u_m + θ × (0, 0, z)) of the point, with u_m and θ the translation and
    /// rotation of the mid-surface, global components [L].
    Eigen::Vector3d displacement       = Eigen::Vector3d::Zero();
    /// Signed distance z = ζ t from the mid-surface along the local normal e₃ [L].
    double          offset{0.0};
    double          strain_xx{detail::missing()};  ///< in-plane strain ε_xx [-]
    double          strain_yy{detail::missing()};  ///< in-plane strain ε_yy [-]
    double          gamma_xy{detail::missing()};   ///< engineering in-plane shear strain γ_xy [-]
    double          gamma_xz{detail::missing()};   ///< engineering transverse shear strain γ_xz [-]
    double          gamma_yz{detail::missing()};   ///< engineering transverse shear strain γ_yz [-]
    /// Normal stress σ_xx = E / (1 − ν²) (ε_xx + ν ε_yy) [F/L²].
    double          stress_xx{detail::missing()};
    /// Normal stress σ_yy = E / (1 − ν²) (ν ε_xx + ε_yy) [F/L²].
    double          stress_yy{detail::missing()};
    double          stress_xy{detail::missing()};  ///< shear stress τ_xy = G γ_xy [F/L²]
    double          stress_xz{detail::missing()};  ///< shear stress τ_xz = G γ_xz [F/L²]
    double          stress_yz{detail::missing()};  ///< shear stress τ_yz = G γ_yz [F/L²]
};

/// Recovery of the point fields of element type ElementT for export.
///
/// Declared only: the specializations below cover elem::Beam in 3D, elem::TimoshenkoBeam,
/// ShellElement and elem::Shell, and an element type without one cannot be exported. Each
/// provides the aliases element_type, strain_type, resultants_type, dofs_type and sample_type
/// and the static functions to_global, local_state and sample; the beams add section_point
/// (elem::TimoshenkoBeam also fiber_point) and the shells thickness_point and
/// reconstruct_thickness_point_at_material_site.
///
/// \tparam ElementT  element type
template <typename ElementT>
struct Reduction;

/// Recovery for the two-node 3D beam elem::Beam.
///
/// \tparam BeamPolicy  section law space of the beam (a mat::BeamSpace)
/// \tparam AsmPolicy   binds the third argument of elem::Beam, its kinematic policy
///                     (kin::beam::SmallRotation or kin::beam::Corotational); the fourth, the
///                     assembly policy, takes its default
template <typename BeamPolicy, typename AsmPolicy>
struct Reduction<elem::Beam<BeamPolicy, 3, AsmPolicy>> {
    /// Element type.
    using element_type      = elem::Beam<BeamPolicy, 3, AsmPolicy>;
    /// Generalized strain of the section, (ε, κ_y, κ_z, γ_y, γ_z, θ').
    using strain_type        = typename BeamPolicy::StateVariableT;
    /// Section resultants, (N, M_y, M_z, V_y, V_z, T).
    using resultants_type    = typename BeamPolicy::stress_type;
    /// Local DOFs u_loc of the element, (u_x, u_y, u_z, θ_x, θ_y, θ_z) per node [L, rad].
    using dofs_type   = Eigen::Vector<double, 12>;
    /// State of one integration point.
    using sample_type   = SectionSample<strain_type, resultants_type>;

    /// Rotates v_local from the element frame to global components, Rᵀ v_local.
    ///
    /// \param R        element frame; row i is the local axis e_i in global components [-]
    /// \param v_local  vector in local components
    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    /// Local DOFs u_loc of the element for the configuration in state; for the corotational
    /// policy they are the deformational DOFs in the corotated frame.
    ///
    /// \param state  local PETSc vector of the model DOFs, not owned
    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    /// State of integration point gp for the local DOFs u_loc.
    ///
    /// The strain is B(ξ_g) u_loc; the section law evaluates the resultants at it with its
    /// committed internal variables, and nothing changes in the section.
    ///
    /// \param element  element to read
    /// \param u_loc    local DOFs of the element [L, rad]
    /// \param gp       index of the integration point
    /// \pre gp < element.num_points() (not checked)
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

    /// Fields at the point (y, z) of the cross-section of the integration point of site.
    ///
    /// Position, displacement and strain as in BeamPoint, with the frame R of the last
    /// evaluation of the element. With beam properties in the snapshot of site the stresses
    /// are elastic estimates: σ_xx = E ε_xx, and τ_xy = G γ_xy, τ_xz = G γ_xz when G > 0, else
    /// the averages V_y / (k_y A) and V_z / (k_z A) over the shear areas when k A > 0. Without
    /// beam properties the stresses stay NaN.
    ///
    /// \param element  element of site
    /// \param u_loc    local DOFs from which site was sampled [L, rad]
    /// \param site     state of the integration point
    /// \param y        coordinate of the point on the local y axis of the section [L]
    /// \param z        coordinate of the point on the local z axis of the section [L]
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
        // u_local has its type written: with auto it would be an Eigen expression that refers
        // to the vector returned by local_translation and to the cross product, both destroyed
        // at the end of this statement, and to_global would read freed memory.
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

/// Recovery for the N-node Timoshenko beam elem::TimoshenkoBeam, whose integration points are
/// its N − 1 stations.
///
/// \tparam N           number of nodes
/// \tparam BeamPolicy  section law space of the beam (a mat::BeamSpace)
/// \tparam AsmPolicy   assembly policy of the element
template <std::size_t N, typename BeamPolicy, typename AsmPolicy>
struct Reduction<elem::TimoshenkoBeam<N, BeamPolicy, AsmPolicy>> {
    /// Element type.
    using element_type      = elem::TimoshenkoBeam<N, BeamPolicy, AsmPolicy>;
    /// Generalized strain of the section, (ε, κ_y, κ_z, γ_y, γ_z, θ').
    using strain_type        = typename BeamPolicy::StateVariableT;
    /// Section resultants, (N, M_y, M_z, V_y, V_z, T).
    using resultants_type    = typename BeamPolicy::stress_type;
    /// Local DOFs u_loc of the element, (u_x, u_y, u_z, θ_x, θ_y, θ_z) per node [L, rad].
    using dofs_type   = Eigen::Vector<double, 6 * N>;
    /// State of one station.
    using sample_type   = SectionSample<strain_type, resultants_type>;

    /// Rotates v_local from the element frame to global components, Rᵀ v_local.
    ///
    /// \param R        element frame; row i is the local axis e_i in global components [-]
    /// \param v_local  vector in local components
    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    /// Local DOFs u_loc = T u_e of the element for the configuration in state.
    ///
    /// \param state  local PETSc vector of the model DOFs, not owned
    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    /// State of station gp for the local DOFs u_loc, as Reduction<elem::Beam>::sample.
    ///
    /// \pre gp < element.num_points() (not checked)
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

    /// Fields at the point (y, z) of the cross-section of the station of site, as
    /// Reduction<elem::Beam>::section_point.
    ///
    /// Known limitation: the body names members that SectionSample does not declare, so an
    /// instantiation does not compile. No caller instantiates it; FrameExporter recovers these
    /// points with detail::reconstruct_beam_point.
    ///
    /// \param y  coordinate of the point on the local y axis of the section [L]
    /// \param z  coordinate of the point on the local z axis of the section [L]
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

    /// Fields at the centroid of fiber of the section of site.
    ///
    /// Position and displacement as section_point with r = (0, y_f, z_f), and the strain
    /// ε − z_f κ_y + y_f κ_z from the section strain of site; the stress stays NaN.
    ///
    /// Known limitation: as section_point, an instantiation does not compile.
    ///
    /// \param fiber  sample of the fiber in the section snapshot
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

/// Recovery for the four-node flat shell ShellElement.
///
/// \tparam ShellPolicy  section law space of the shell (a mat::ShellSpace)
/// \tparam AsmPolicy    assembly policy of the element
template <typename ShellPolicy, typename AsmPolicy>
struct Reduction<ShellElement<ShellPolicy, AsmPolicy>> {
    /// Element type.
    using element_type      = ShellElement<ShellPolicy, AsmPolicy>;
    /// Generalized strain of the shell, (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃).
    using strain_type        = typename ShellPolicy::StateVariableT;
    /// Shell resultants per unit length, (N₁₁, N₂₂, N₁₂, M₁₁, M₂₂, M₁₂, Q₁, Q₂).
    using resultants_type    = typename ShellPolicy::stress_type;
    /// Local DOFs u_loc of the element, (u_x, u_y, u_z, θ_x, θ_y, θ_z) for each of its four
    /// nodes [L, rad].
    using dofs_type   = Eigen::Vector<double, 24>;
    /// State of one integration point.
    using sample_type   = SectionSample<strain_type, resultants_type>;

    /// Rotates v_local from the element frame to global components, Rᵀ v_local.
    ///
    /// \param R        element frame; row i is the local axis e_i in global components [-]
    /// \param v_local  vector in local components
    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    /// Local DOFs u_loc = T u_e of the element for the configuration in state.
    ///
    /// \param state  local PETSc vector of the model DOFs, not owned
    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    /// State of integration point gp for the local DOFs u_loc, as Reduction<elem::Beam>::sample
    /// with the translation of the mid-surface at (ξ_g, η_g).
    ///
    /// \pre gp < element.num_points() (not checked)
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

    /// Fields at the natural coordinates xi of the mid-surface and the fraction
    /// thickness_factor of the thickness, see ShellPoint.
    ///
    /// The thickness t and the moduli E, ν, G come from the snapshot of the section at the
    /// first integration point and serve every point of the element. Without shell properties
    /// t = 0, so the point lies on the mid-surface and the stresses stay NaN.
    ///
    /// \param element           element to read
    /// \param u_loc             local DOFs of the element [L, rad]
    /// \param xi                natural coordinates (ξ, η) of the mid-surface point [-]
    /// \param thickness_factor  fraction ζ of the thickness, −½ bottom face, ½ top face [-]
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

    /// thickness_point at the natural coordinates of the integration point of site.
    ///
    /// \param thickness_factor  fraction ζ of the thickness, −½ bottom face, ½ top face [-]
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

/// Recovery for the MITC shell elem::Shell (MITC4, MITC9, MITC16), small-rotation or
/// corotational.
///
/// \tparam NNodes           number of nodes (4, 9 or 16)
/// \tparam ShellPolicy      section law space of the shell (a mat::ShellSpace)
/// \tparam MITCPolicy       assumed-strain interpolation of the transverse shear
/// \tparam KinematicPolicy  kinematic policy of the shell
/// \tparam AsmPolicy        assembly policy of the element
template <std::size_t NNodes, typename ShellPolicy, typename MITCPolicy,
          typename KinematicPolicy, typename AsmPolicy>
struct Reduction<
    elem::Shell<NNodes, ShellPolicy, MITCPolicy, KinematicPolicy, AsmPolicy>>
{
    /// Element type.
    using element_type      = elem::Shell<NNodes, ShellPolicy, MITCPolicy, KinematicPolicy, AsmPolicy>;
    /// Generalized strain of the shell, (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃).
    using strain_type        = typename ShellPolicy::StateVariableT;
    /// Shell resultants per unit length, (N₁₁, N₂₂, N₁₂, M₁₁, M₂₂, M₁₂, Q₁, Q₂).
    using resultants_type    = typename ShellPolicy::stress_type;
    /// Local DOFs u_loc of the element, (u_x, u_y, u_z, θ_x, θ_y, θ_z) per node [L, rad].
    using dofs_type   = Eigen::Vector<double, 6 * NNodes>;
    /// State of one integration point.
    using sample_type   = SectionSample<strain_type, resultants_type>;

    /// Rotates v_local from the element frame to global components, Rᵀ v_local.
    ///
    /// \param R        element frame; row i is the local axis e_i in global components [-]
    /// \param v_local  vector in local components
    static Eigen::Vector3d to_global(const Eigen::Matrix3d& R,
                                     const Eigen::Vector3d& v_local) {
        return R.transpose() * v_local;
    }

    /// Local DOFs u_loc of the element for the configuration in state, extracted with the
    /// frame of the last evaluation; the corotational policy removes the rigid motion.
    ///
    /// \param state  local PETSc vector of the model DOFs, not owned
    static dofs_type local_state(const element_type& element, Vec state) {
        return element.local_dofs(state);
    }

    /// State of integration point gp for the local DOFs u_loc, as Reduction<elem::Beam>::sample
    /// with the translation of the mid-surface at (ξ_g, η_g).
    ///
    /// \pre gp < element.num_points() (not checked)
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

    /// Fields at the natural coordinates xi of the mid-surface and the fraction
    /// thickness_factor of the thickness, as Reduction<ShellElement>::thickness_point.
    ///
    /// The thickness and the moduli come from the section at the first integration point. The
    /// displacement is built from the local DOFs, so for the corotational policy it lacks the
    /// rigid motion; FrameExporter replaces it on the surface block.
    ///
    /// \param xi                natural coordinates (ξ, η) of the mid-surface point [-]
    /// \param thickness_factor  fraction ζ of the thickness, −½ bottom face, ½ top face [-]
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

    /// thickness_point at the natural coordinates of the integration point of site.
    ///
    /// \param thickness_factor  fraction ζ of the thickness, −½ bottom face, ½ top face [-]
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
