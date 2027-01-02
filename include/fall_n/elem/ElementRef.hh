// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::ElementRef, a reference to an element whose type is one of a list fixed at compile time.
/// It serves a model as fall_n::Element does, without a virtual call and without owning the element.

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <petsc.h>

#include <Eigen/Core>

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/elem/PointSnapshot.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/detail/element_reads.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem {

namespace detail {

/// Whether the types of a list are all different.
template <typename First, typename... Others>
inline constexpr bool are_distinct = [] {
    if constexpr (sizeof...(Others) == 0) {
        return true;
    } else {
        return (!std::same_as<First, Others> && ...) && are_distinct<Others...>;
    }
}();

/// Whether the types of a list have the same spatial dimension, and say it.
template <typename First, typename... Others>
inline constexpr bool share_dim =
    element_dim<First> > 0 && ((element_dim<Others> == element_dim<First>) && ...);

/// Something that gives back an element by its concrete type E, or a null pointer.
template <typename Source, typename E>
concept Unwrapping = requires(const Source& source) {
    { source.template as<E>() } -> std::same_as<const E*>;
};

} // namespace detail

/// Reference to an element whose type is one of Es, the element of a model of several types.
///
/// Model<E1, E2> keeps its elements in an elem::ElementBlocks, one contiguous block per type,
/// and hands out one ElementRef per element. The list is closed, so the compiler sees every
/// type: a member selects the type with one comparison per call and calls the element
/// directly, with no virtual function and no allocation. The handle fall_n::Element<dim> serves
/// a list that is only known at run time, with the same members for a model and its readers.
///
/// Capabilities. A member that a model needs from every element exists when every type of the
/// list has it: add_mass, add_lumped_mass, add_K_sigma, add_body_force and group. A model of a
/// list with one type that lacks it does not compile with the analysis that asks for it, where a
/// model of handles stops at run time. The members that report, such as fields and
/// section_snapshots, are always there and give an empty result for an element without them, as
/// those of the handle. The two that choose a form, set_lumping and set_rotary_inertia, are
/// always there too, and an element with one form keeps it.
///
/// Constness. The members that change the element are not const, and ElementRef<const E1,
/// const E2>, the reference of a const container, has none of them. A reference converts to that
/// one.
///
/// \code
/// for (auto&& element : model.elements()) {       // elem::ElementRef<Beam, Solid>
///     element.section_snapshots(u);               // empty for a solid
///     if (const auto* beam = element.as<Beam>()) {
///         // the beam, by its own type
///     }
/// }
/// \endcode
///
/// The reference holds one address and does not own the element: it is valid while its container
/// neither grows nor dies, as an iterator is.
///
/// \tparam Es  the element types, distinct, of the same spatial dimension; all const or none
template <typename... Es>
class ElementRef {
    static_assert(sizeof...(Es) > 0, "elem::ElementRef needs at least one element type");
    static_assert(detail::are_distinct<Es...>, "an element type appears twice in the list");
    static_assert(detail::share_dim<std::remove_const_t<Es>...>,
                  "the element types of a list have the same spatial dimension, which each one "
                  "declares with a member dim or through its space_type");
    static_assert((FiniteElement<std::remove_const_t<Es>> && ...),
                  "every type of the list is a fall_n::FiniteElement");

    std::variant<Es*...> element_; ///< address of the element, by its type; never null

    /// True when the reference may change its element.
    static constexpr bool is_mutable = (!std::is_const_v<Es> && ...);

public:
    /// Dimension of the space of the elements, the one that their types share.
    static constexpr std::size_t dim = detail::element_dim<
        std::remove_const_t<std::variant_alternative_t<0, std::variant<Es...>>>>;

    /// Refers to an element of one of the types.
    template <typename E>
        requires(std::same_as<E, Es> || ...)
    explicit ElementRef(E& element) noexcept
        : element_(std::in_place_type<E*>, std::addressof(element))
    {
    }

    /// The same element, read only.
    operator ElementRef<const Es...>() const noexcept
        requires is_mutable
    {
        return visit([](const auto& element) { return ElementRef<const Es...>{element}; });
    }

    /// Calls f with the element by its concrete type and gives back what f returns, which is
    /// the same type for every element type.
    ///
    /// \code
    /// element.visit([](auto& concrete) { concrete.revert(); });
    /// \endcode
    template <typename F>
    decltype(auto) visit(F&& f)
    {
        return std::visit([&f](auto* element) -> decltype(auto) { return f(*element); }, element_);
    }
    /// Calls f with the element by its concrete type, read only.
    template <typename F>
    decltype(auto) visit(F&& f) const
    {
        return std::visit([&f](const auto* element) -> decltype(auto) { return f(*element); },
                          element_);
    }

    /// The element by its concrete type; a null pointer when it has another type.
    ///
    /// \tparam E  an exact type, of the list or not; one outside the list always gives null
    template <typename E>
    [[nodiscard]] const E* as() const noexcept
    {
        return visit([](const auto& element) -> const E* {
            if constexpr (std::same_as<std::remove_cvref_t<decltype(element)>, E>) {
                return std::addressof(element);
            } else {
                return nullptr;
            }
        });
    }
    /// The element by its concrete type, to change it; see the const overload.
    template <typename E>
    [[nodiscard]] E* as() noexcept
        requires is_mutable
    {
        return visit([](auto& element) -> E* {
            if constexpr (std::same_as<std::remove_cvref_t<decltype(element)>, E>) {
                return std::addressof(element);
            } else {
                return nullptr;
            }
        });
    }

    /// Declares the fields that the element uses on its nodes; see fall_n::FiniteElement.
    void declare_dofs(DofMap& map)
        requires is_mutable
    {
        visit([&map](auto& element) { element.declare_dofs(map); });
    }
    /// Reads the local indices of the unknowns of the element from the map of the model.
    void index_dofs(const DofMap& map)
        requires is_mutable
    {
        visit([&map](auto& element) { element.index_dofs(map); });
    }
    /// Appends the accepted state of the element to a saved state; see SavedState.
    void save_state(SavedState& out) const
    {
        visit([&out](const auto& element) { out.save(element); });
    }
    /// Gives the element its accepted state from a saved state, and discards its trial.
    void load_state(StateReader& in)
        requires is_mutable
    {
        visit([&in](auto& element) { in.load(element); });
    }
    /// Adds the element stiffness K_e into K (ADD_VALUES), without assembling K.
    void add_K(Mat K)
        requires is_mutable
    {
        visit([&K](auto& element) { element.add_K(K); });
    }
    /// Adds the element internal force at the displacement u into f (ADD_VALUES).
    void add_internal_force(petsc::DofField u, petsc::DofField f)
        requires is_mutable
    {
        visit([u, f](auto& element) { element.add_internal_force(u, f); });
    }
    /// Adds the element tangent stiffness K_T at the displacement u into K (ADD_VALUES).
    void add_K_T(petsc::DofField u, Mat K)
        requires is_mutable
    {
        visit([u, K](auto& element) { element.add_K_T(u, K); });
    }
    /// Commits the state of every integration point at the converged displacement u.
    void commit(petsc::DofField u)
        requires is_mutable
    {
        visit([u](auto& element) { element.commit(u); });
    }
    /// Returns every integration point to its last committed state.
    void revert()
        requires is_mutable
    {
        visit([](auto& element) { element.revert(); });
    }

    /// Number of nodes of the element.
    [[nodiscard]] std::size_t num_nodes() const
    {
        return visit([](const auto& element) -> std::size_t { return element.num_nodes(); });
    }
    /// Number of integration points of the element (material points or section stations).
    [[nodiscard]] std::size_t num_points() const
    {
        return visit([](const auto& element) -> std::size_t { return element.num_points(); });
    }
    /// DMPlex point id of the cell of the element.
    [[nodiscard]] PetscInt plex_id() const
    {
        return visit([](const auto& element) -> PetscInt { return element.plex_id(); });
    }
    /// Demand of the criteria of material point i at its last accepted increment [-], 1 at the
    /// limit; 0 when the element gives no demand. See elem::DemandReporting.
    [[nodiscard]] double demand(std::size_t i) const
    {
        return visit([i](const auto& element) -> double {
            if constexpr (DemandReporting<decltype(element)>) {
                return detail::point_demand(element, i);
            } else {
                return 0.0;
            }
        });
    }
    /// Name of the criterion that gives demand(i); empty when it declares none.
    [[nodiscard]] std::string_view demand_name(std::size_t i) const
    {
        return visit([i](const auto& element) -> std::string_view {
            if constexpr (DemandReporting<decltype(element)>) {
                return detail::point_demand_name(element, i);
            } else {
                return {};
            }
        });
    }
    /// Whether the element uses a kinematic formulation that fall_n ships as experimental.
    [[nodiscard]] bool experimental() const noexcept
    {
        return visit([](const auto& element) { return elem::experimental(element); });
    }
    /// Whether the element has the local kernel of the parallel assembly, gather,
    /// internal_force, K_T and dofs. The reference offers the four members whatever it refers
    /// to, and they give an empty result for an element without the kernel.
    [[nodiscard]] bool evaluates_kernel() const noexcept
    {
        return visit([](const auto& element) { return elem::evaluates_kernel(element); });
    }

    /// Element displacement vector u_e read from a local vector of the DM, in the order of
    /// dofs().
    [[nodiscard]] Eigen::VectorXd gather(petsc::DofField u_local) const
    {
        return visit([u_local](const auto& element) -> Eigen::VectorXd {
            if constexpr (Gathering<decltype(element)>) {
                return element.gather(u_local);
            } else {
                return {};
            }
        });
    }
    /// Element internal force for the element displacements u_e, without writing to PETSc.
    [[nodiscard]] Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
        requires is_mutable
    {
        return visit([&u_e](auto& element) -> Eigen::VectorXd {
            if constexpr (ForceEvaluating<std::remove_cvref_t<decltype(element)>>) {
                return element.internal_force(u_e);
            } else {
                return {};
            }
        });
    }
    /// Element tangent stiffness for the element displacements u_e, without writing to PETSc.
    [[nodiscard]] Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
        requires is_mutable
    {
        return visit([&u_e](auto& element) -> Eigen::MatrixXd {
            if constexpr (TangentEvaluating<std::remove_cvref_t<decltype(element)>>) {
                return element.K_T(u_e);
            } else {
                return {};
            }
        });
    }
    /// Local indices of the element degrees of freedom, node by node, the rows of u_e.
    [[nodiscard]] const std::vector<PetscInt>& dofs() const
    {
        return visit([](const auto& element) -> const std::vector<PetscInt>& {
            if constexpr (DofIndexed<std::remove_cvref_t<decltype(element)>>) {
                return element.dofs();
            } else {
                static const std::vector<PetscInt> empty;
                return empty;
            }
        });
    }

    /// Mass density ρ of the element [M/L³]; 0 for an element without mass.
    [[nodiscard]] double density() const
    {
        return visit([](const auto& element) -> double {
            if constexpr (Inertial<decltype(element)>) {
                return element.density();
            } else {
                return 0.0;
            }
        });
    }
    /// Sets the mass density ρ [M/L³].
    void set_density(double rho)
        requires(is_mutable && (DensitySettable<Es> && ...))
    {
        visit([rho](auto& element) { element.set_density(rho); });
    }
    /// Adds the element mass matrix, in the form that lumping() gives, into M (ADD_VALUES).
    void add_mass(Mat M)
        requires(is_mutable && (MassAssembling<Es> && ...))
    {
        visit([M](auto& element) { element.add_mass(M); });
    }
    /// Adds the lumped mass of the element into m, a field of the degrees of freedom.
    void add_lumped_mass(petsc::DofField m)
        requires(is_mutable && (MassLumping<Es> && ...))
    {
        visit([m](auto& element) { element.add_lumped_mass(m); });
    }
    /// Adds the consistent nodal forces of a uniform force per volume b, in global axes [F/L³],
    /// into f, a field of the degrees of freedom.
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f)
        requires(is_mutable && (BodyLoadable<Es> && ...))
    {
        visit([&b, f](auto& element) { element.add_body_force(b, f); });
    }
    /// Adds the geometric stiffness of the linear stress of u into K.
    void add_K_sigma(petsc::DofField u, Mat K)
        requires(is_mutable && (GeometricAssembling<Es> && ...))
    {
        visit([u, K](auto& element) { element.add_K_sigma(u, K); });
    }
    /// Selects the form of the element mass matrix. An element with the consistent mass alone
    /// keeps it, as lumping() then tells.
    void set_lumping(Lumping policy)
        requires is_mutable
    {
        visit([policy](auto& element) {
            if constexpr (LumpingSettable<decltype(element)>) {
                element.set_lumping(policy);
            }
        });
    }
    /// Selects the inertia of the rotations in the lumped mass; no effect on an element without
    /// rotations.
    void set_rotary_inertia(RotaryInertia policy)
        requires is_mutable
    {
        visit([policy](auto& element) {
            if constexpr (InertiaSettable<decltype(element)>) {
                element.set_rotary_inertia(policy);
            }
        });
    }
    /// Form of the element mass matrix; Lumping::consistent when the element has one form.
    [[nodiscard]] Lumping lumping() const
    {
        return visit([](const auto& element) -> Lumping {
            if constexpr (LumpingReadable<decltype(element)>) {
                return element.lumping();
            } else {
                return Lumping::consistent;
            }
        });
    }

    /// Whether the cell of the element belongs to a physical group.
    [[nodiscard]] bool has_group() const
        requires(Grouped<Es> && ...)
    {
        return visit([](const auto& element) -> bool { return element.has_group(); });
    }
    /// Name of the physical group of the cell of the element.
    [[nodiscard]] decltype(auto) group() const
        requires(Grouped<Es> && ...)
    {
        return visit([](const auto& element) -> decltype(auto) { return element.group(); });
    }

    /// Output record of every integration point; empty when the element provides none.
    [[nodiscard]] std::vector<PointRecord> fields(petsc::DofField u_local) const
    {
        return visit(
            [u_local](const auto& element) { return detail::read_fields(element, u_local); });
    }
    /// Crack and damage state of every material point; empty for an element without material
    /// points.
    [[nodiscard]] std::vector<PointSnapshot> point_snapshots(petsc::DofField u_local) const
    {
        return visit([u_local](const auto& element) {
            return detail::read_point_snapshots(element, u_local);
        });
    }
    /// Internal fields of every material point, read without recomputing the stress; empty for
    /// an element without material points.
    [[nodiscard]] std::vector<mat::FieldSnapshot> field_snapshots() const
    {
        return visit([](const auto& element) { return detail::read_field_snapshots(element); });
    }
    /// Snapshot of every section of the element at the displacement u_local, one per station;
    /// empty when the element has no sections.
    [[nodiscard]] std::vector<mat::SectionSnapshot> section_snapshots(petsc::DofField u_local) const
    {
        return visit([u_local](const auto& element) {
            return detail::read_section_snapshots(element, u_local);
        });
    }
};

/// Whether the element of the reference uses a kinematic formulation that fall_n ships as
/// experimental, ElementRef::experimental.
template <typename... Es>
[[nodiscard]] bool experimental(const ElementRef<Es...>& element) noexcept
{
    return element.experimental();
}

/// Whether the element of the reference has the local kernel of the parallel assembly,
/// ElementRef::evaluates_kernel.
template <typename... Es>
[[nodiscard]] bool evaluates_kernel(const ElementRef<Es...>& element) noexcept
{
    return element.evaluates_kernel();
}

namespace detail {

/// Whether a type is an elem::ElementRef.
template <typename T>
inline constexpr bool is_element_ref = false;
template <typename... Es>
inline constexpr bool is_element_ref<ElementRef<Es...>> = true;

} // namespace detail

} // namespace fall_n::elem
