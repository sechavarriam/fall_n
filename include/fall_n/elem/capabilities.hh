// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Optional capabilities of an element type beyond the protocol of fall_n::FiniteElement: the
/// local kernel of the parallel assembly, mass, output records, material points, sections and
/// the global displacement of frame elements, and the element types whose formulation is
/// experimental. The handle fall_n::Element forwards a member when the held element models the
/// concept that names it, Model calls it on the elements that have it, and the exporters and
/// step triggers read it.
///
/// Each concept tests a mutable lvalue of E. A caller that holds a const element passes the
/// const-qualified type, so that the concept sees the overloads the caller can call:
/// elem::Inertial<const T> for a density read on a const element.

#include <array>
#include <concepts>
#include <cstddef>
#include <string_view>

#include <petsc.h>

#include <Eigen/Core>

#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/RotaryInertia.hh>
#include <fall_n/kin/Corotational.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem {

/// Element type that declares the dimension of its space publicly, a static member dim
/// convertible to std::size_t.
///
/// Model takes its spatial dimension from such an element type and from its constitutive space
/// otherwise; elem::Truss, whose law works in the one-dimensional mat::Uniaxial, declares it.
///
/// \tparam E  element type
template <typename E>
concept Dimensional = requires {
    { E::dim } -> std::convertible_to<std::size_t>;
};

namespace detail {

/// Element type whose space_type gives the spatial dimension: a public static member dim that
/// converts to std::size_t.
///
/// \tparam E  element type
template <typename E>
concept SpaceDimensional = requires {
    { E::space_type::dim } -> std::convertible_to<std::size_t>;
};

/// Dimension of the space of an element type [-]: its member dim when it declares it publicly,
/// the one of its space_type otherwise, and 0 when it declares neither. Model and the handle
/// fall_n::Element read it.
///
/// \tparam E  element type
template <typename E>
inline constexpr std::size_t element_dim = [] {
    if constexpr (Dimensional<E>) {
        return static_cast<std::size_t>(E::dim);
    } else if constexpr (SpaceDimensional<E>) {
        return static_cast<std::size_t>(E::space_type::dim);
    } else {
        return std::size_t{0};
    }
}();

} // namespace detail

/// Element type whose kinematic formulation fall_n 0.1 ships as experimental: a continuum
/// element, elem::Continuum or xfem::Continuum, whose kinematics_type is the corotational
/// formulation kin::detail::Corotational, the type that kin::Corotational names (known
/// limitation).
///
/// Model::setup logs one warning for a model that holds such an element.
///
/// \tparam E  element type
template <typename E>
concept Experimental = std::same_as<typename E::kinematics_type, fall_n::kin::detail::Corotational>;

/// Whether element uses a kinematic formulation that fall_n 0.1 ships as experimental:
/// Experimental<E>, the same for every element of the type. fall_n::Element has an overload
/// that asks the element it holds.
///
/// \tparam E  element type
template <typename E>
[[nodiscard]] constexpr bool experimental(const E& /*element*/) noexcept
{
    return Experimental<E>;
}

/// Element that reads its displacements u_e from a local vector of the DM through
/// gather(u_local).
///
/// The handles forward gather when the held element models it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept Gathering = requires(E& e, petsc::detail::AsDofField u_local) { e.gather(u_local); };

/// Element that computes its internal force f_e from its displacements u_e through
/// internal_force(u_e), without writing to PETSc.
///
/// The handles forward internal_force when the held element models it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept ForceEvaluating = requires(E& e, const Eigen::VectorXd& u_e) { e.internal_force(u_e); };

/// Element that computes its tangent stiffness K_e from its displacements u_e through
/// K_T(u_e), without writing to PETSc.
///
/// The handles forward K_T when the held element models it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept TangentEvaluating = requires(E& e, const Eigen::VectorXd& u_e) { e.K_T(u_e); };

/// Element that lists the local indices of its degrees of freedom, the rows of u_e, through
/// dofs(), a const member.
///
/// The handles forward dofs when the held element models it. Model::make_matrix takes the
/// nonzero pattern of the matrices from these lists.
///
/// \tparam E  element type
template <typename E>
concept DofIndexed = requires(const E& e) { e.dofs(); };

/// Element that takes the committed history of another element of its type through
/// take_history(other), which returns false when that history cannot pass to it and then
/// changes nothing.
///
/// The two elements may stand on cells of two domains, so the element keeps its cell, its
/// unknowns and its data, and takes the history alone. transfer_state uses it.
///
/// The handles forward take_history when the two of them hold elements of one type that models
/// it, and return false otherwise.
///
/// \tparam E  element type
template <typename E>
concept HistoryTaking = requires(E& e, const E& other) {
    { e.take_history(other) } -> std::same_as<bool>;
};

/// Element with the whole local kernel of the parallel assembly: gather(u_local) and
/// internal_force(u_e) return an Eigen::VectorXd, K_T(u_e) an Eigen::MatrixXd, and dofs()
/// lists the indices.
///
/// NonlinearAnalysis evaluates the elements of such a type in parallel and adds their
/// contributions afterwards; otherwise it calls add_internal_force and add_K_T one element
/// after the other. elem::Continuum and the handles model it. A handle models it whatever it
/// holds, so the analyses ask evaluates_kernel of each element and add an element whose kernel
/// is missing through add_internal_force and add_K_T.
///
/// \tparam E  element type
template <typename E>
concept KernelEvaluating =
    requires(E& e, petsc::detail::AsDofField u_local, const Eigen::VectorXd& u_e) {
        { e.gather(u_local) } -> std::same_as<Eigen::VectorXd>;
        { e.internal_force(u_e) } -> std::same_as<Eigen::VectorXd>;
        { e.K_T(u_e) } -> std::same_as<Eigen::MatrixXd>;
    } && DofIndexed<E>;

/// Whether element has the local kernel of the parallel assembly: KernelEvaluating<E>, the same
/// for every element of the type. fall_n::Element has an overload that asks the element it holds.
///
/// \tparam E  element type
template <typename E>
[[nodiscard]] constexpr bool evaluates_kernel(const E& /*element*/) noexcept
{
    return KernelEvaluating<E>;
}

/// Element with a mass density ρ [M/L³], read through density().
///
/// The handles forward density when the held element models it and report 0 otherwise.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept Inertial = requires(E& e) { e.density(); };

/// Element whose mass density ρ [M/L³] is set through set_density(rho).
///
/// Model::set_density and the handles set it on the elements that model it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept DensitySettable = requires(E& e, double rho) { e.set_density(rho); };

/// Element that adds its mass matrix M_e into a global matrix through add_mass(M).
///
/// Model::assemble_M and the handles call it on the elements that model it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept MassAssembling = requires(E& e, Mat M) { e.add_mass(M); };

/// Element that adds its lumped mass, one diagonal entry per degree of freedom, into a field
/// of the degrees of freedom through add_lumped_mass(m).
///
/// The mass is the one that an explicit analysis divides by, so every entry that the element
/// adds is positive for a positive density. It does not depend on set_lumping, which chooses
/// the form of the matrix of add_mass. Model::lumped_mass and the handles call it on the
/// elements that model it.
///
/// \tparam E  element type
template <typename E>
concept MassLumping = requires(E& e, petsc::detail::AsDofField m) { e.add_lumped_mass(m); };

/// Element that adds its geometric stiffness K_σ into a global matrix through
/// add_K_sigma(u, K): the initial-stress stiffness of the linear stress of the displacement u,
/// on the reference configuration [bathe2014_FiniteElementProcedures].
///
/// K_σ is proportional to u, and the element evaluates no material point for it, so its
/// committed and trial states do not change. Model::assemble_K_sigma and the handles call it
/// on the elements that model it.
///
/// \tparam E  element type
template <typename E>
concept GeometricAssembling =
    requires(E& e, petsc::detail::AsDofField u, Mat K) { e.add_K_sigma(u, K); };

/// Element that adds the consistent nodal forces of a uniform force per volume b, in global
/// axes, into a field of the degrees of freedom through add_body_force(b, f).
///
/// The volume is that of the reference configuration, with the area of the section of a bar
/// or of a beam and the thickness of a shell. A plane element uses the first two components
/// of b and takes a unit thickness. Model::add_body_force and Model::add_self_weight call it.
///
/// \tparam E  element type
template <typename E>
concept BodyLoadable = requires(E& e, const std::array<double, 3>& b, petsc::detail::AsDofField f) {
    e.add_body_force(b, f);
};

/// Element whose form of the mass matrix is chosen through set_lumping(policy), an
/// elem::Lumping.
///
/// Model::set_lumping and the handles set it on the elements that model it. The others keep
/// the consistent mass, and Model::set_lumping logs a warning with their number.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept LumpingSettable = requires(E& e, Lumping policy) { e.set_lumping(policy); };

/// Element whose rotations have an inertia that is chosen through set_rotary_inertia(policy), an
/// elem::RotaryInertia, in its lumped mass.
///
/// Model::set_rotary_inertia and the handles set it on the elements that model it. The others
/// have no rotations and nothing to choose.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept InertiaSettable = requires(E& e, RotaryInertia policy) { e.set_rotary_inertia(policy); };

/// Element that reports the form of its mass matrix through lumping().
///
/// The handles forward lumping when the held element models it and report
/// Lumping::consistent otherwise.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept LumpingReadable = requires(E& e) { e.lumping(); };

/// Element that writes one output record per integration point through fields(u_local), u_local
/// a local vector of the DM.
///
/// fall_n::Element forwards fields, and the VTK model exporter reads the integration-point
/// fields of an element without material points through it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept FieldReporting = requires(E& e, petsc::detail::AsDofField u_local) { e.fields(u_local); };

/// Element whose material points are read at a displacement: material_points(u_local) gives
/// a range of views with the strain of each point at that displacement, and points() the
/// set that keeps their internal variables. Such an element keeps no strain in its points.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept DisplacementPointed = requires(E& e, petsc::detail::AsDofField u_local) {
    e.material_points(u_local);
    e.points();
};

/// Element that exposes its material points, through material_points() when the points keep
/// their strain or through material_points(u_local) when they are read at a displacement.
///
/// fall_n::Element builds its field and point snapshots from them, Model::snapshot copies
/// their strain and stress, and the VTK model exporter projects their fields. A reader asks
/// for them through hosted_points.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept MaterialPointed = requires(E& e) { e.material_points(); } || DisplacementPointed<E>;

namespace detail {

/// Element with an optional member that takes a raw `Vec` where the library passes a local
/// field: gather, fields, material_points, sections or section_snapshots with the signature of
/// fall_n 0.2.
///
/// The concepts of this header ask for petsc::DofField, so they do not see such a member,
/// and the element would lose the capability without a diagnostic. fall_n::Model rejects the
/// element with a message instead. A member that accepts both, such as a template, is not
/// counted.
///
/// \tparam E  element type
template <typename E>
concept RawVecMembered =
    (requires(E& e, petsc::detail::AsRawVec u) { e.gather(u); } &&
     !requires(E& e, petsc::detail::AsDofField u) { e.gather(u); }) ||
    (requires(E& e, petsc::detail::AsRawVec u) { e.fields(u); } &&
     !requires(E& e, petsc::detail::AsDofField u) { e.fields(u); }) ||
    (requires(E& e, petsc::detail::AsRawVec u) { e.material_points(u); } &&
     !requires(E& e, petsc::detail::AsDofField u) { e.material_points(u); }) ||
    (requires(E& e, petsc::detail::AsRawVec u) { e.sections(u); } &&
     !requires(E& e, petsc::detail::AsDofField u) { e.sections(u); }) ||
    (requires(E& e, petsc::detail::AsRawVec u) { e.section_snapshots(u); } &&
     !requires(E& e, petsc::detail::AsDofField u) { e.section_snapshots(u); });

} // namespace detail

/// The material points of an element for a reader that has the displacement of the model:
/// those at that displacement when the element reads them so, and its own ones otherwise.
///
/// \param element  the element
/// \param u_local  local displacement vector of the model
/// \return  a range of points with size(), in the order of the quadrature rule
template <typename E>
    requires MaterialPointed<const E>
[[nodiscard]] decltype(auto) hosted_points(const E& element,
                                           [[maybe_unused]] petsc::DofField u_local)
{
    if constexpr (DisplacementPointed<const E>) {
        return element.material_points(u_local);
    } else {
        return element.material_points();
    }
}

/// Element bound to a mesh cell, returned as a pointer through cell().
///
/// fall_n::Element places the point snapshots at the integration points of the cell, and the
/// VTK model exporter checks that every element has one.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept CellBound = requires(E& e) { e.cell(); };

/// Element that reports the stress paired with the strain of a material point,
/// reported_stress(gp, u_e), from its displacements u_e.
///
/// elem::Continuum models it; its updated Lagrangian form reports σ in the current
/// configuration this way. Model, fall_n::Element and the VTK model exporter read the stress
/// through it; for the other elements they evaluate the law at the strain of the point.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept StressReporting =
    requires(E& e, const Eigen::VectorXd& u_e) { e.reported_stress(std::size_t{0}, u_e); };

/// Element whose sections are read at a displacement, through sections(u_local).
///
/// An element that keeps its sections in one set models it: the strain of a section is the
/// kinematics of the element, and the set does not store it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept HostedSectioned =
    requires(E& e, petsc::detail::AsDofField u_local) { e.sections(u_local); };

/// Element that exposes its material sections, through sections() when each section stores its
/// strain or through sections(u_local) when they are read at a displacement.
///
/// fall_n::Element builds its section snapshots from them. A reader asks for them
/// through hosted_sections.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept Sectioned = requires(E& e) { e.sections(); } || HostedSectioned<E>;

/// The sections of an element for a reader that has the displacement of the model: those at
/// that displacement when the element reads them so, and its own ones otherwise.
///
/// \param element  the element
/// \param u_local  local displacement vector of the model
/// \return  a range of sections with size(), in the order of the stations
template <typename E>
    requires Sectioned<const E>
[[nodiscard]] decltype(auto) hosted_sections(const E& element,
                                             [[maybe_unused]] petsc::DofField u_local)
{
    if constexpr (HostedSectioned<const E>) {
        return element.sections(u_local);
    } else {
        return element.sections();
    }
}

namespace detail {

/// An element that reads a section at the strain of given local DOFs,
/// section_at(gp, point_strain(gp, u_loc)).
template <typename E, typename Dofs>
concept StrainSectioned = requires(const E& element, std::size_t gp, const Dofs& u_loc) {
    element.section_at(gp, element.point_strain(gp, u_loc));
};

} // namespace detail

/// The snapshot of the section at station gp of an element for a reader that has its local DOFs:
/// at the strain of those DOFs when the element reads its sections at a strain, and at the
/// strain that the section stores otherwise.
///
/// \param element  the element
/// \param gp       index of the station
/// \param u_loc    local DOFs of the element
template <typename E, typename Dofs>
[[nodiscard]] fall_n::mat::SectionSnapshot
section_snapshot(const E& element, std::size_t gp, [[maybe_unused]] const Dofs& u_loc)
{
    if constexpr (detail::StrainSectioned<E, Dofs>) {
        return element.section_at(gp, element.point_strain(gp, u_loc)).snapshot();
    } else {
        return element.sections()[gp].snapshot();
    }
}

/// Element that reports a mat::SectionSnapshot per section through section_snapshots(u_local).
///
/// fall_n::Element models it and gives no snapshot for an element without sections.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept SectionReporting =
    requires(E& e, petsc::detail::AsDofField u_local) { e.section_snapshots(u_local); };

namespace detail {

/// Element that reports the stress and the strain of each material point itself, through
/// point_snapshots(u_local), as the type-erased fall_n::Element does for the element it holds.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept SnapshotReporting =
    requires(E& e, petsc::detail::AsDofField u_local) { e.point_snapshots(u_local); };

/// Element that keeps its material points in a set that gives the demand of each one:
/// points().demand(i) and points().demand_name(i), the members of mat::DemandPoints.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept DemandHosting = requires(E& e, std::size_t i) {
    { e.points().demand(i) } -> std::convertible_to<double>;
    { e.points().demand_name(i) } -> std::convertible_to<std::string_view>;
};

/// Element that gives the demand of each of its material points itself, demand(i) and
/// demand_name(i), as the type-erased fall_n::Element does for the element it holds.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept DemandForwarding = requires(E& e, std::size_t i) {
    { e.demand(i) } -> std::convertible_to<double>;
    { e.demand_name(i) } -> std::convertible_to<std::string_view>;
};

} // namespace detail

/// Element whose material points give a demand: at each of its num_points() points, the demand
/// of the criteria of the material at the last accepted increment, 1 at the limit, and the name
/// of the criterion that gives it.
///
/// The element gives them through its set of points, points().demand(i) and
/// points().demand_name(i), or itself, demand(i) and demand_name(i). elem::Continuum,
/// elem::Truss, elem::Beam and elem::Shell model it when their points are the type-erased
/// mat::Block or carry a criterion, and fall_n::Element forwards the demand of the element it
/// holds. solve::PointDemand gathers the demand of an element that models it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept DemandReporting = requires(E& e) {
    { e.num_points() } -> std::convertible_to<std::size_t>;
} && (detail::DemandHosting<E> || detail::DemandForwarding<E>);

namespace detail {

/// Demand of material point i of an element that models DemandReporting [-].
template <typename E>
    requires DemandReporting<const E>
[[nodiscard]] double point_demand(const E& element, std::size_t i)
{
    if constexpr (DemandHosting<const E>) {
        return element.points().demand(i);
    } else {
        return element.demand(i);
    }
}

/// Name of the criterion that gives point_demand(element, i), empty when it declares none.
template <typename E>
    requires DemandReporting<const E>
[[nodiscard]] std::string_view point_demand_name(const E& element, std::size_t i)
{
    if constexpr (DemandHosting<const E>) {
        return element.points().demand_name(i);
    } else {
        return element.demand_name(i);
    }
}

} // namespace detail

/// Element that interpolates its total displacement in global axes at a natural coordinate xi
/// of type Xi, global_displacement(xi, u_local), from a local vector of the DM.
///
/// The VTK frame exporter warps beams (Xi = double) and shells (Xi = std::array<double, 2>)
/// with it, so that the corotational rigid motion is kept, and reads the local degrees of
/// freedom otherwise. elem::Beam and elem::Shell model it.
///
/// \tparam E   element type, const-qualified for a const element
/// \tparam Xi  natural coordinate type
template <typename E, typename Xi>
concept DisplacementSource = requires(E& e, const Xi& xi, petsc::detail::AsDofField u_local) {
    e.global_displacement(xi, u_local);
};

/// Element that names the physical group of its cell through group().
///
/// Model::set_density reads the density of an element from the group when the element models
/// it, and refuses a density map for an element type that does not. elem::Continuum,
/// elem::Truss and elem::Beam model it.
///
/// \tparam E  element type, const-qualified for a const element
template <typename E>
concept Grouped = requires(E& e) { e.group(); };

} // namespace fall_n::elem
