#pragma once

/// \file
/// Kinematic transfer from a station of a 3D Timoshenko beam to a continuum local block:
/// fe2::SectionKinematics (state of a section at a station), fe2::sample_section, the section
/// fields fe2::displacement_at, strain_at, stress_at and reconstruct_3d_*, the face map
/// fe2::boundary_values, and fe2::LocalSpec with fe2::build_beam_submodel. Timoshenko kinematics
/// [Timoshenko1921], fiber strain [Spacone1996_FibreBeamColumnModel], FE² [FeyelChaboche2000_FE2].

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <petsc.h>

#include <fall_n/rc/reinforced_box.hh>
#include <fall_n/mat/FiberSection.hh>
#include <fall_n/mat/Strain.hh>


namespace fall_n::fe2 {


/// Beam element from which sample_section can read the state of a section at a station ξ.
///
/// B must provide, for local DOFs u of type U and ξ ∈ [−1, 1]: geometry().position({ξ}), the
/// reference position of the axis; rotation(), the matrix R with R v_global = v_local;
/// local_translation(ξ, u) and local_rotation(ξ, u), the axis translation and rotation vector
/// in local components; strain_at(ξ, u), the generalized strain; and sections(), the section
/// laws. elem::BeamElement with the 3D Timoshenko policy models it.
///
/// \tparam B  beam element type
/// \tparam U  type of the local DOF vector of the element
template <typename B, typename U>
concept BeamInterpolable =
    requires(const B& beam, const U& u_loc, double xi,
             const std::array<double, 1>& xi_arr)
    {
        // Geometry: map parametric coordinate to physical space
        beam.geometry().position(xi_arr);
        // Frame: local-to-global rotation matrix
        { beam.rotation() };
        // Kinematic sampling at ξ ∈ [−1, 1]
        beam.local_translation(xi, u_loc);
        beam.local_rotation(xi, u_loc);
        beam.strain_at(xi, u_loc);
        // Section constitutive data (for E/G extraction)
        beam.sections();
    };


/// State of a beam section at one station: position, frame, rigid motion, generalized strain
/// and elastic moduli.
///
/// Frame. Local axis x runs along the beam from the station ξ = −1 to ξ = +1, and y, z span the
/// section; R has the local axes as rows, so R v_global = v_local.
///
/// Generalized strain, in the order and with the signs of the 3D Timoshenko element
/// (derivatives along the arc length s, θ right-handed about the local axes):
///   ε₀ = u_x′,  κ_y = θ_y′,  κ_z = θ_z′,  γ_y = u_y′ − θ_z,  γ_z = u_z′ + θ_y,  twist = θ_x′.
/// The section laws read the axial strain of the point (y, z) as
///   ε(y, z) = ε₀ − z κ_y + y κ_z  [Spacone1996_FibreBeamColumnModel],
/// and strain_at, stress_at and reconstruct_3d_* use that convention.
///
/// Map to the local block. The section moves as a rigid plane (displacement_at):
///   u(y, z) = Rᵀ [u_c + θ × (0, y, z)],
/// that is, in local components u_x = u_c,x + θ_y z − θ_z y, u_y = u_c,y − θ_x z,
/// u_z = u_c,z + θ_x y. FaceWriter imposes this field of the station ξ = −1 on the face face_a
/// (z_min) of the block and that of ξ = +1 on face_b (z_max), so the block receives the relative
/// motion of the two end sections and resolves the strain inside by its own solve. The axial
/// gradient of the rigid field gives ε₀ + z θ_y′ − y θ_z′, so with κ = θ′ the bending terms have
/// the opposite sign of ε(y, z) above; the two agree only for sections symmetric under
/// (y, z) → (−y, −z).
struct SectionKinematics {
    /// Reference position x_c of the axis at the station, global components [L].
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    /// Translation u_c of the axis, local components [L].
    Eigen::Vector3d u_local  = Eigen::Vector3d::Zero();
    /// Rotation vector θ of the section, local components [rad].
    Eigen::Vector3d theta_local = Eigen::Vector3d::Zero();
    /// Rotation with R v_global = v_local; its rows are the local axes in global components [-].
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();

    double eps_0{0};     ///< axial strain ε₀ = u_x′ [-]
    double kappa_y{0};   ///< curvature κ_y = θ_y′ about local y [1/L]
    double kappa_z{0};   ///< curvature κ_z = θ_z′ about local z [1/L]
    double gamma_y{0};   ///< shear strain γ_y = u_y′ − θ_z [-]
    double gamma_z{0};   ///< shear strain γ_z = u_z′ + θ_y [-]
    double twist{0};     ///< rate of twist θ_x′ [rad/L]

    double E{0};    ///< Young's modulus of the section law [F/L²]; area average for a fiber section
    double nu{0};   ///< Poisson's ratio; zero from a fiber section, which does not define one
    double G{0};    ///< shear modulus of the section law [F/L²]
};


/// State of the section of a beam element at the natural coordinate ξ.
///
/// The centroid is the reference position of the axis, R the rotation of the last evaluated
/// configuration of the element, u_c and θ the interpolated local nodal translations and
/// rotations, and the strains B(ξ) u_loc. E and G come from the first section of the element,
/// whatever ξ, when its snapshot has beam data, and ν = E/(2G) − 1 when the section is not a
/// fiber section and E, G > 0; otherwise they stay zero.
///
/// \tparam BeamElementT  beam element, models BeamInterpolable
/// \tparam LocalStateT   local DOF vector of the element
/// \param element  beam element
/// \param u_loc    local DOFs of the element [L, rad]
/// \param xi       natural coordinate ξ of the station [-], in [−1, 1]
/// \return the state of the section at ξ
/// \pre the generalized strain of the element has six components (3D) (not checked)
template <typename BeamElementT, typename LocalStateT>
    requires BeamInterpolable<BeamElementT, LocalStateT>
SectionKinematics sample_section(
    const BeamElementT& element,
    const LocalStateT& u_loc,
    double xi)
{
    SectionKinematics kin;

    // Reference centroid position (global)
    const std::array<double, 1> xi_arr{xi};
    auto x_ref = element.geometry().position(xi_arr);
    kin.centroid = Eigen::Map<const Eigen::Vector3d>(x_ref.data());

    // Rotation matrix
    kin.R = element.rotation();

    // Centerline displacement and rotation in local frame
    kin.u_local     = element.local_translation(xi, u_loc);
    kin.theta_local = element.local_rotation(xi, u_loc);

    // Generalized strains
    const auto e = element.strain_at(xi, u_loc);
    kin.eps_0   = e[0];
    kin.kappa_y = e[1];
    kin.kappa_z = e[2];
    kin.gamma_y = e[3];
    kin.gamma_z = e[4];
    kin.twist   = e[5];

    // Moduli of the first section of the element, whatever ξ.
    if (!element.sections().empty()) {
        const auto snapshot = element.sections().front().snapshot();
        if (snapshot.has_beam()) {
            kin.E  = snapshot.beam->young_modulus;
            kin.G  = snapshot.beam->shear_modulus;
            // ν = E/(2G) − 1 needs E and G of one isotropic material. A fiber section gives the
            // area-averaged E of its materials and the G of its shear closure, so ν stays zero
            // and the caller sets the value of the material it models.
            kin.nu = (!snapshot.has_fibers() && kin.E > 0 && kin.G > 0)
                   ? (kin.E / (2.0 * kin.G) - 1.0) : 0.0;
        }
    }

    return kin;
}


/// Global displacement of the point (y, z) of a section that moves as a rigid plane.
///
///   u = Rᵀ [u_c + θ × (0, y, z)]  (Timoshenko kinematics [Timoshenko1921])
///
/// The rotation enters linearly, so the field is the small-rotation one.
///
/// \param kin  state of the section
/// \param y    local y coordinate of the point from the centroid [L]
/// \param z    local z coordinate of the point from the centroid [L]
/// \return the displacement in global components [L]
inline Eigen::Vector3d displacement_at(
    const SectionKinematics& kin, double y, double z)
{
    const Eigen::Vector3d offset_local{0.0, y, z};
    const Eigen::Vector3d u_local = kin.u_local
                                  + kin.theta_local.cross(offset_local);
    return kin.R.transpose() * u_local;
}


/// Global displacement of a point given by its global position, for a rigid section.
///
/// The offset P − x_c is rotated to local components, its axial component is dropped and the
/// transverse ones (y, z) go to displacement_at(kin, y, z); a point off the section plane gets
/// the displacement of its projection on the plane.
///
/// \param kin       state of the section
/// \param P_global  reference position of the point, global [L]
/// \return the displacement in global components [L]
inline Eigen::Vector3d displacement_at(
    const SectionKinematics& kin, const Eigen::Vector3d& P_global)
{
    const Eigen::Vector3d offset_global = P_global - kin.centroid;
    const Eigen::Vector3d offset_local  = kin.R * offset_global;
    return displacement_at(kin, offset_local[1], offset_local[2]);
}


/// Elastic stress of the point (y, z) of the section, beam frame.
///
///   σ_xx = E (ε₀ − z κ_y + y κ_z),  τ_xy = G γ_y,  τ_xz = G γ_z,  σ_yy = σ_zz = τ_yz = 0
///
/// The order of the result is [σ_xx, σ_yy, σ_zz, τ_xy, τ_xz, τ_yz]: indices 3 and 5 hold xy and
/// yz, the reverse of the Voigt order [xx, yy, zz, yz, xz, xy] of the material points and of
/// rotate_stress. Torsion does not enter.
///
/// \param kin  state of the section, with E and G
/// \param y    local y coordinate of the point [L]
/// \param z    local z coordinate of the point [L]
/// \return the stress [F/L²]
inline Eigen::Vector<double, 6> stress_at(
    const SectionKinematics& kin, double y, double z)
{
    Eigen::Vector<double, 6> sig = Eigen::Vector<double, 6>::Zero();

    const double eps_xx = kin.eps_0 - z * kin.kappa_y + y * kin.kappa_z;
    sig[0] = kin.E * eps_xx;     // σ_xx
    sig[3] = kin.G * kin.gamma_y; // τ_xy
    sig[4] = kin.G * kin.gamma_z; // τ_xz
    // σ_yy, σ_zz, τ_yz = 0 (beam theory)

    return sig;
}


/// Strain of the point (y, z) of the section from beam theory, beam frame.
///
///   ε_xx = ε₀ − z κ_y + y κ_z,  γ_xy = γ_y,  γ_xz = γ_z,  the other components 0
///
/// Shear strains are engineering strains; the order is that of stress_at.
///
/// \param kin  state of the section
/// \param y    local y coordinate of the point [L]
/// \param z    local z coordinate of the point [L]
/// \return the strain [-]
inline Eigen::Vector<double, 6> strain_at(
    const SectionKinematics& kin, double y, double z)
{
    Eigen::Vector<double, 6> eps = Eigen::Vector<double, 6>::Zero();

    eps[0] = kin.eps_0 - z * kin.kappa_y + y * kin.kappa_z;  // ε_xx
    eps[3] = kin.gamma_y;   // γ_xy
    eps[4] = kin.gamma_z;   // γ_xz

    return eps;
}


/// Strain of the point (y, z) as strain_at, with the lateral Poisson strains added.
///
///   ε_yy = ε_zz = −ν ε_xx
///
/// Beam theory leaves the section free to contract; this field adds the uniaxial-stress
/// contraction. With ν = 0 (a fiber section) it equals strain_at. Order of stress_at.
///
/// \param kin  state of the section, with ν
/// \param y    local y coordinate of the point [L]
/// \param z    local z coordinate of the point [L]
/// \return the strain [-]
inline Eigen::Vector<double, 6> reconstruct_3d_strain(
    const SectionKinematics& kin, double y, double z)
{
    Eigen::Vector<double, 6> eps = Eigen::Vector<double, 6>::Zero();

    const double eps_xx = kin.eps_0 - z * kin.kappa_y + y * kin.kappa_z;
    eps[0] = eps_xx;                  // ε_xx
    eps[1] = -kin.nu * eps_xx;        // ε_yy  (Poisson effect)
    eps[2] = -kin.nu * eps_xx;        // ε_zz  (Poisson effect)
    eps[3] = kin.gamma_y;             // γ_xy  (Timoshenko)
    eps[4] = kin.gamma_z;             // γ_xz  (Timoshenko)
    // γ_yz = 0 (no coupling in beam theory)

    return eps;
}


/// Stress of the point (y, z) with the axial component from the fiber nearest to the point.
///
/// σ_xx is the trial stress of the law of the nearest fiber (squared distance in section
/// coordinates) at the strain of the point, ε = ε₀ − z κ_y + y κ_z, evaluated from the committed
/// history of that fiber; it is E ε when the section has no fibers. τ_xy = G γ_y and τ_xz = G γ_z
/// stay elastic and σ_yy = σ_zz = τ_yz = 0. Order of stress_at. The section response at the
/// generalized strain is evaluated too and discarded; the call refreshes the section's report.
/// Known limitation: a two-dimensional section receives κ = κ_y while the point strain uses
/// y κ_z.
///
/// \tparam BeamPolicy  beam policy of the fiber section, with 6 or 3 strain components
/// \param kin      state of the section, with E and G
/// \param section  fiber section of the station; its fiber histories do not change
/// \param y        local y coordinate of the point [L]
/// \param z        local z coordinate of the point [L]
/// \return the stress [F/L²]
template <typename BeamPolicy>
Eigen::Vector<double, 6> reconstruct_3d_stress(
    const SectionKinematics& kin,
    const mat::FiberSection<BeamPolicy>& section,
    double y, double z)
{
    Eigen::Vector<double, 6> sig = Eigen::Vector<double, 6>::Zero();

    // Build the beam generalized strain vector for the FiberSection
    using StrainT = typename mat::FiberSection<BeamPolicy>::strain_type;
    StrainT beam_strain{};

    if constexpr (StrainT::num_components == 6) {
        // TimoshenkoBeam3D: [ε₀, κ_y, κ_z, γ_y, γ_z, twist]
        beam_strain[0] = kin.eps_0;
        beam_strain[1] = kin.kappa_y;
        beam_strain[2] = kin.kappa_z;
        beam_strain[3] = kin.gamma_y;
        beam_strain[4] = kin.gamma_z;
        beam_strain[5] = kin.twist;
    } else if constexpr (StrainT::num_components == 3) {
        // TimoshenkoBeam2D: [ε₀, κ, γ]
        beam_strain[0] = kin.eps_0;
        beam_strain[1] = kin.kappa_y;
        beam_strain[2] = kin.gamma_y;
    }

    // Section resultants [N, M_y, M_z, V_y, V_z, T] at the generalized strain; not used below.
    auto section_stress = section.stress(beam_strain);

    // Axial strain of the point: ε = ε₀ − z κ_y + y κ_z.
    const double eps_fiber = kin.eps_0 - z * kin.kappa_y + y * kin.kappa_z;

    // The law of the nearest fiber gives σ_xx; E ε when there are no fibers.
    const auto& fibers = section.fibers();
    double best_dist = std::numeric_limits<double>::max();
    double sigma_xx = kin.E * eps_fiber;  // elastic fallback

    for (const auto& f : fibers) {
        double dy = f.y - y;
        double dz = f.z - z;
        double dist = dy * dy + dz * dz;
        if (dist < best_dist) {
            best_dist = dist;
            // Trial stress of this fiber's law at the strain of the point.
            mat::Strain<1> fiber_strain(eps_fiber);
            auto fiber_stress = f.material.stress(fiber_strain);
            sigma_xx = fiber_stress[0];
        }
    }

    sig[0] = sigma_xx;                    // σ_xx (nonlinear from fiber)
    sig[3] = kin.G * kin.gamma_y;         // τ_xy (elastic, beam theory)
    sig[4] = kin.G * kin.gamma_z;         // τ_xz (elastic, beam theory)
    // σ_yy, σ_zz, τ_yz = 0 (beam theory assumptions)

    return sig;
}


/// Displacements that a rigid section imposes on a set of nodes of a continuum domain.
///
/// Each node receives displacement_at(kin, X) at its reference position X, so the node set is
/// expected to lie in the plane of the section (an end face of the block). This is the face map
/// of the downscaling: FaceWriter calls it with face_a and face_b and their cached face nodes,
/// and interior planes use it with the kinematics of interior stations.
///
/// \tparam DomainT  domain with num_nodes() and node(id).coord(d)
/// \param kin                state of the section
/// \param domain             continuum domain that owns the nodes
/// \param boundary_node_ids  ids of the nodes in the domain [-]
/// \return pairs (node id, displacement in global components [L]) in the order of the ids
/// \throws std::runtime_error  when there are more ids than nodes in the domain, or an id is
///                             negative or not below num_nodes()
template <typename DomainT>
std::vector<std::pair<std::size_t, Eigen::Vector3d>>
boundary_values(
    const SectionKinematics& kin,
    const DomainT& domain,
    const std::vector<PetscInt>& boundary_node_ids)
{
    const std::size_t num_nodes = domain.num_nodes();
    if (boundary_node_ids.size() > num_nodes) {
        throw std::runtime_error(
            "compute_boundary_displacements: boundary-node cache exceeds the "
            "domain node count. This indicates an invalid sub-model "
            "lifetime or a corrupted face-node cache.");
    }

    std::vector<std::pair<std::size_t, Eigen::Vector3d>> result;
    result.reserve(boundary_node_ids.size());

    for (const auto nid : boundary_node_ids) {
        if (nid < 0 || static_cast<std::size_t>(nid) >= num_nodes) {
            throw std::runtime_error(
                "compute_boundary_displacements: boundary-node id is outside "
                "the owning domain.");
        }
        const auto& node = domain.node(static_cast<std::size_t>(nid));
        const Eigen::Vector3d pos(node.coord(0), node.coord(1), node.coord(2));
        const auto u_global = displacement_at(kin, pos);
        result.emplace_back(static_cast<std::size_t>(nid), u_global);
    }

    return result;
}


/// Prismatic block of a beam element with the displacements of its two end faces
/// (build_beam_submodel).
struct SubModelResult {
    /// Continuum domain of the block.
    Domain<3>          domain;
    /// Structured grid of the block, with its face node lists.
    mesh::BoxGrid      grid{};
    /// State of the section at ξ = −1, imposed on the face z_min (block z = 0).
    SectionKinematics  kin_min_z;
    /// State of the section at ξ = +1, imposed on the face z_max (block z = L).
    SectionKinematics  kin_max_z;

    /// Displacements of the nodes of face z_min: pairs (node id, u global [L]).
    std::vector<std::pair<std::size_t, Eigen::Vector3d>> bc_min_z;

    /// Displacements of the nodes of face z_max: pairs (node id, u global [L]).
    std::vector<std::pair<std::size_t, Eigen::Vector3d>> bc_max_z;
};


/// Physical description of the continuum block of a two-scale site.
///
/// The block is placed by mesh::BoxSpec::along on the beam axis with the beam y axis as
/// reference direction: block z runs along the beam from ξ = −1 to ξ = +1, block y (height) along
/// beam y, and block x (width) along up × axis, the beam −z direction. It spans
/// [−width/2, width/2] × [−height/2, height/2] across the section. The reinforcement and steel
/// fields describe the bars of a reinforced block; fe2::Coordinator reads the geometry and the
/// bars, and the steel law reaches the local model through its own setter.
struct LocalSpec {
    double width;            ///< extent of the block along its x axis (beam z) [L]
    double height;           ///< extent of the block along its y axis (beam y) [L]
    int    nx, ny, nz;       ///< number of cells along block x, y and z [-], positive
    /// Kind of hexahedral cell; it also sets the number of nodes of the bar cells.
    mesh::Hex hex_order = mesh::Hex::hex8;
    /// Exponent p of the grading of the cell levels along the axis [-]; 1 gives uniform cells
    /// (see mesh::bias_axis).
    double bias_power = 1.0;
    /// End of the axis toward which the levels cluster when bias_power > 1.
    mesh::BiasEnd bias_end =
        mesh::BiasEnd::z_min;

    /// One longitudinal reinforcing bar of the block, at a fixed position of the section.
    ///
    /// The coordinates are those of rc::Bar: y along the block x axis (width) and z along the
    /// block y axis (height), measured from the axis of the block.
    struct Bar {
        double y{0};          ///< section coordinate along the block x axis (width) [L]
        double z{0};          ///< section coordinate along the block y axis (height) [L]
        double area{0};       ///< cross-sectional area of the bar [L²]
        double diameter{0};   ///< bar diameter [L], used for the tubes of the VTK output
    };

    /// Longitudinal bars of the section; empty gives a plain concrete block without bar cells.
    std::vector<Bar> bars{};

    /// Young's modulus E_s of the bar steel [F/L²]; the default 2·10⁵ is in MPa.
    double rebar_E{200000.0};

    /// Yield stress f_y of the bar steel [F/L²], Menegotto–Pinto law
    /// [MenegottoPinto1973_SteelHysteresis]; the default 420 is in MPa.
    double rebar_fy{420.0};

    /// Hardening ratio b = E_h/E_s of the bar steel [-].
    double rebar_b{0.01};

    /// Spacing of the transverse ties along the axis [L]; 0 for none. Carried for drivers:
    /// neither fe2::Coordinator nor build_beam_submodel reads it, and no tie cells are built.
    double tie_spacing{0.0};

    /// Cross-sectional area of a tie bar [L²]. Carried for drivers, not read by the builders.
    double tie_area{0.0};

    /// Whether the block has longitudinal bars.
    ///
    /// \return true when bars is not empty
    [[nodiscard]] bool has_rebar() const noexcept {
        return !bars.empty();
    }
};

/// Prismatic hexahedral block of a beam element with the displacements of its two end faces.
///
/// The block lies on the axis between the reference positions of ξ = −1 and ξ = +1, placed as
/// LocalSpec describes, with spec.width, spec.height, spec.nx, spec.ny, spec.nz, spec.bias_power
/// and spec.bias_end. Each end face receives boundary_values of the section state at its station.
/// The block is plain hexahedra: spec.hex_order and spec.bars are not read (fe2::Coordinator
/// builds reinforced blocks).
///
/// \tparam BeamElementT  beam element, models BeamInterpolable
/// \tparam LocalStateT   local DOF vector of the element
/// \param element  beam element
/// \param u_loc    local DOFs of the element [L, rad]
/// \param spec     description of the block
/// \return the block, the two section states and the face displacements
/// \throws std::invalid_argument  from mesh::BoxSpec::along or mesh::make_box for a degenerate
///                                axis or an invalid spec
template <typename BeamElementT, typename LocalStateT>
SubModelResult build_beam_submodel(
    const BeamElementT& element,
    const LocalStateT& u_loc,
    const LocalSpec& spec)
{
    SubModelResult result;

    // Get beam endpoints in global coordinates
    const auto x_A = element.geometry().position({-1.0});
    const auto x_B = element.geometry().position({+1.0});

    std::array<double, 3> A{x_A[0], x_A[1], x_A[2]};
    std::array<double, 3> B{x_B[0], x_B[1], x_B[2]};

    // Reference direction: the local y axis in global components, row 1 of R.
    const auto& R = element.rotation();
    std::array<double, 3> up{R(1, 0), R(1, 1), R(1, 2)};

    // Build prismatic mesh
    auto pspec = mesh::BoxSpec::along(
        A, B, up,
        {.width = spec.width,
         .height = spec.height,
         .num_cells_x = spec.nx, .num_cells_y = spec.ny, .num_cells_z = spec.nz,
         .longitudinal_bias_power = spec.bias_power,
         .longitudinal_bias_location = spec.bias_end});
    auto [domain, grid] = mesh::make_box(pspec);

    // Extract section kinematics at both ends
    result.kin_min_z = sample_section(element, u_loc, -1.0);
    result.kin_max_z = sample_section(element, u_loc, +1.0);

    // Compute boundary displacements
    auto face_min = grid.face_nodes(mesh::BoxFace::z_min);
    auto face_max = grid.face_nodes(mesh::BoxFace::z_max);

    result.bc_min_z = boundary_values(
        result.kin_min_z, domain, face_min);
    result.bc_max_z = boundary_values(
        result.kin_max_z, domain, face_max);

    result.domain = std::move(domain);
    result.grid   = std::move(grid);

    return result;
}


}  // namespace fall_n::fe2
