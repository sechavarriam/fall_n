// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::Model, the discrete model: the elements on a Domain, their constraints and loads,
/// and the PETSc section and vectors on the DMPlex of the domain that the analyses solve with
/// [PETScUsersManual2026], [KnepleyKarpeev2009_DMPlex]. The matrices belong to the analyses. Also ModelCheckpoint, a
/// PETSc copy of the state that a failed step rolls back to, and ModelState, a copy of the
/// solved state without PETSc handles.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <utility>
#include <variant>

#include <fall_n/Error.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/detail/FieldPair.hh>
#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/petsc/detail/vec_bytes.hh>
#include <fall_n/petsc/DMLocalVector.hh>
#include <fall_n/petsc/OwnedHandle.hh>
#include <fall_n/petsc/Sparsity.hh>
#include <array>
#include <limits>
#include <vector>
#include <concepts>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <type_traits>
#include <numeric>
#include <string>
#include <fall_n/DofMap.hh>
#include <fall_n/Domain.hh>
#include <fall_n/Node.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/LawMaterial.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/elem/Continuum.hh>
#include <fall_n/elem/Truss.hh>
#include <fall_n/Element.hh>
#include <fall_n/bc/LoadCombination.hh>
#include <fall_n/bc/Pattern.hh>
#include <fall_n/bc/traction.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/elem/ElementBlocks.hh>
#include <fall_n/elem/ElementRef.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/elem/Term.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/fields.hh>
#include <fall_n/petsc/element_matrix.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/bytes.hh>
#include <fall_n/util/parallel_for.hh>
#include <fall_n/kin.hh>
#include <fall_n/bc/selector.hh>
#include <fall_n/util/log.hh>

namespace fall_n {

/// Accepted state of a Model, made by Model::checkpoint and put back by Model::restore.
///
/// The analyses take one before a step and restore it when the step fails. Every member is an
/// owned copy, independent of the model once checkpoint returns. Each vector member is empty
/// when the model had not created that vector yet (before Model::setup). Of the elements and the
/// terms it holds the state that they list (elem::StateListing), and a copy of those that list
/// none.
///
/// \tparam dim  spatial dimension of the model; it ties the type to the model and does not
///              change the layout
template <std::size_t dim>
struct ModelCheckpoint {
    /// Copy of Model::displacement(), the local displacement vector u of the DM.
    fall_n::petsc::OwnedDofField displacement{};
    /// Copy of Model::prescribed(), the local vector of prescribed values.
    fall_n::petsc::OwnedDofField prescribed{};
    /// Copy of Model::loads(), the local vector of nodal loads.
    fall_n::petsc::OwnedDofField loads{};
    /// Copy of Model::load_factor(), the accepted load factor λ [-].
    double load_factor{0.0};
    /// Copy of Model::time(), the accepted time of the actions [T].
    double time{0.0};
    /// Copy of the loads of every named load case with its accepted load factor, in the order
    /// of Model::load_cases().
    std::vector<std::pair<fall_n::petsc::OwnedDofField, double>> load_cases{};
    /// Accepted state of the elements, in the order of Model::elements(). Model::restore leaves
    /// the elements as they are when it is empty.
    fall_n::elem::SavedState elements{};
    /// Accepted state of the terms registered with Model::add_term, in their order.
    fall_n::elem::SavedState terms{};

    /// True when the displacement and prescribed copies exist, that is, when the model had been
    /// set up. The loads copy is not tested.
    [[nodiscard]] bool valid() const noexcept
    {
        return static_cast<bool>(displacement) && static_cast<bool>(prescribed);
    }

    /// Name of a type of the state that has no form as bytes, so that write would throw; empty
    /// when there is none (elem::SavedState::unwritable_type).
    [[nodiscard]] std::string_view unwritable_type() const
    {
        const std::string_view name = elements.unwritable_type();
        return name.empty() ? terms.unwritable_type() : name;
    }

    /// Appends the bytes of the state, those of this rank in a model on several.
    ///
    /// \param out  writer that receives them
    /// \throws fall_n::Error of kind usage when unwritable_type() is not empty, with its name
    void write(util::ByteWriter& out) const
    {
        petsc::detail::write_vec(out, displacement);
        petsc::detail::write_vec(out, prescribed);
        petsc::detail::write_vec(out, loads);
        out.write(load_factor);
        out.write(time);
        out.write(std::uint64_t{load_cases.size()});
        for (const auto& [case_loads, factor] : load_cases) {
            petsc::detail::write_vec(out, case_loads);
            out.write(factor);
        }
        elements.write(out);
        terms.write(out);
    }

    /// Replaces the state with that of the bytes that write appended.
    ///
    /// \param in  reader at the first byte of the state
    /// \pre this checkpoint was just taken from the model that will take the state, set up with the
    ///      same mesh, elements, terms and load cases as the one that wrote it
    /// \throws fall_n::Error of kind io when the bytes are of another model or end early, and of
    ///         kind usage when unwritable_type() is not empty. The state is then unspecified.
    void read(util::ByteReader& in)
    {
        petsc::detail::read_vec(in, displacement);
        petsc::detail::read_vec(in, prescribed);
        petsc::detail::read_vec(in, loads);
        in.read(load_factor);
        in.read(time);
        std::uint64_t num_cases = 0;
        in.read(num_cases);
        if (num_cases != std::uint64_t{load_cases.size()}) {
            throw Error{ErrorKind::io,
                        std::format("fall_n::ModelCheckpoint: the bytes hold {} load cases and the "
                                    "model has {}",
                                    num_cases, load_cases.size())};
        }
        for (auto& [case_loads, factor] : load_cases) {
            petsc::detail::read_vec(in, case_loads);
            in.read(factor);
        }
        elements.read(in);
        terms.read(in);
    }
};

} // namespace fall_n

namespace fall_n {

/// Copy of the solved state of a model without PETSc handles or Eigen types.
///
/// Model::snapshot fills it: the displacement of every node and the stress and strain of
/// every material point, in Voigt order. It is a plain value, copyable and movable, and it
/// does not depend on the material or kinematic policy of the model, so a ModelState<3> taken
/// from one model can be read by code that builds another. No member of Model reads it back.
///
/// \tparam dim  spatial dimension of the model [-]
template <std::size_t dim>
struct ModelState {

    /// Number of Voigt components of a symmetric tensor of dimension dim: 6 in 3D, 3 in 2D.
    static constexpr std::size_t num_components = dim * (dim + 1) / 2;

    /// Values at one node.
    struct NodeValues {
        /// User id of the node, the key of Domain::node(id).
        std::size_t node{};
        /// The first dim displacement components of the node, its translations [L].
        std::array<double, dim> displacement{};
    };

    /// Values at one integration point.
    struct PointValues {
        std::array<double, num_components> stress{}; ///< stress in Voigt order [F/L²]
        std::array<double, num_components>
            strain{}; ///< strain in Voigt order, engineering shear [-]
    };

    /// Values at the integration points of one element.
    struct ElementValues {
        /// Position of the element in Model::elements().
        std::size_t element{};
        /// One entry per material point, in the order of the element.
        std::vector<PointValues> points;
    };

    /// One entry per node, in the order of Domain::nodes().
    std::vector<NodeValues> nodes;
    /// One entry per element with material points, in the order of Model::elements(); empty
    /// when the elements have none.
    std::vector<ElementValues> elements;

    /// True when the state holds neither nodes nor elements.
    [[nodiscard]] bool empty() const noexcept { return nodes.empty() && elements.empty(); }

    /// True when the state holds integration-point data.
    [[nodiscard]] bool has_elements() const noexcept { return !elements.empty(); }

    /// Number of nodes in the state.
    [[nodiscard]] std::size_t num_nodes() const noexcept { return nodes.size(); }

    /// Number of elements in the state.
    [[nodiscard]] std::size_t num_elements() const noexcept { return elements.size(); }
};

} // namespace fall_n

namespace fall_n {

namespace detail {

/// Constitutive space of an element type and the material handle of that space. For an element
/// type that names no space_type the space is void, and the handle is this empty structure, from
/// which no element is built. Model takes its space_type and its material_type from it.
///
/// \tparam E  element type
template <typename E>
struct ElementSpace {
    using type = void;                  ///< no space
    using material_type = ElementSpace; ///< no material
};

/// The space that the element type names, and its material handle.
template <typename E>
    requires requires { typename E::space_type; }
struct ElementSpace<E> {
    using type = typename E::space_type;          ///< E::space_type
    using material_type = fall_n::Material<type>; ///< handle of a material of that space
};

/// How a model keeps its elements: those of several types in an elem::ElementBlocks.
///
/// \tparam Es  element types of the model
template <typename... Es>
struct ElementStore {
    using container_type = elem::ElementBlocks<Es...>; ///< one block per type
    using element_type = elem::ElementRef<Es...>;      ///< what stands for one element
};

/// The elements of one type, in a std::vector.
template <typename E>
struct ElementStore<E> {
    using container_type = std::vector<E>; ///< the elements by value
    using element_type = E;                ///< the element itself
};

} // namespace detail

/// Discrete model: the elements on a Domain, with their constraints, loads and PETSc storage.
///
/// Life cycle. A constructor takes a built domain (Domain::build), makes one element per cell of
/// the domain (or takes pre-built elements) and has every element declare the fields of its
/// nodes in the map of the model (dof_map(), a DofMap). The caller then fixes and prescribes
/// degrees of freedom, and may declare further fields in the map. setup() numbers the degrees of
/// freedom with these constraints, gives every element and every term the indices of its own,
/// creates the vectors and writes the prescribed values. It runs once: a later call does
/// nothing, and the analyses call it before they first use the model. After it the constrained
/// degrees of freedom are final and only their values may change: a call that would constrain
/// another one throws fall_n::Error of kind usage. Nodal loads and surface tractions added
/// before setup() wait for it and enter loads() in call order, and after it they enter at once.
/// Constrained degrees of freedom are absent from the global vectors of the DM; the local
/// vectors keep them, and the analyses add prescribed() to the local displacement before they
/// evaluate the elements [PETScUsersManual2026].
///
/// Vocabulary, as in namespace bc: fixing sets a degree of freedom to zero, prescribing sets it
/// to a value, add_load adds a nodal force; loads() and prescribed() hold them. The stiffness
/// operators keep their symbols: K (linear), K_T (tangent).
///
/// The element type fixes the model. It says the dimension, through its member dim or through
/// that of its space_type, it carries its own kinematic formulation (kinematics_type), and it
/// declares the fields of its nodes, so that each node of a model has the unknowns that its own
/// elements use.
///
/// A model mixes element types in one of two ways. Model<E1, E2> lists its types: it keeps each
/// type in its own block (elem::ElementBlocks), calls the elements directly, and an analysis that
/// asks for what one type lacks does not compile. Model<Element<dim>> stores the type-erased
/// handle fall_n::Element<dim> for types that only the run knows, and FrameModel<dim> is the
/// name of that model for frames and shells. Both assemble the elements in the order in which
/// they came, so the same elements give the same numbers in both. A model that lists its types may
/// assemble them one type after the other instead (set_assembly_order).
///
/// \code
/// elem::ElementBlocks<Beam, Solid> elements;
/// elements.emplace_back<Beam>(&beam_cell, section);
/// elements.emplace_back<Solid>(&wall_cell, concrete);
/// Model wall{domain, std::move(elements)};          // Model<Beam, Solid>
///
/// for (auto&& element : wall.elements()) { ... }    // elem::ElementRef<Beam, Solid>
/// wall.elements().block<Beam>();                    // std::span<Beam>
/// \endcode
///
/// The model keeps a pointer to the domain, which must outlive it. The degrees of freedom are
/// those of the model and not of the domain: dm() is a clone of the DMPlex of the domain with
/// the section of the model.
///
/// Several ranks. On a distributed domain (Domain::is_distributed) every rank makes a model of
/// its own cells, and all of them make the same calls with the ids of the whole mesh. A call for
/// a node of another rank has no effect, a node that two ranks share has the same constraints on
/// both, and its owner alone adds its nodal loads (Domain::owns_vertex). elements(), nodes() and
/// constraints() are those of this rank. A term is added on one rank, the one that has its nodes.
///
/// \tparam ElementType  element of the model, a FiniteElement stored by value
/// \tparam OtherTypes   the other element types of a model of several, all of the same dimension
template <typename ElementType, typename... OtherTypes>
class Model {
    static_assert(elem::detail::element_dim<ElementType> > 0,
                  "fall_n::Model reads its dimension from the element type, which declares a "
                  "member dim or a space_type with one");
    static_assert(!elem::detail::RawVecMembered<ElementType> &&
                      (!elem::detail::RawVecMembered<OtherTypes> && ...),
                  "a member of the element takes a raw Vec where fall_n 0.3 passes a "
                  "petsc::DofField: gather, fields, material_points, sections or "
                  "section_snapshots");

    using Store = detail::ElementStore<ElementType, OtherTypes...>; ///< how it keeps the elements

public:
    /// What stands for one element of the model: ElementType, or the elem::ElementRef of the list
    /// in a model of several types.
    using element_type = typename Store::element_type;
    /// Container of the elements: a std::vector of ElementType, or the elem::ElementBlocks of the
    /// list in a model of several types. Both are random access ranges with size().
    using container_type = typename Store::container_type;
    /// Constitutive space of the elements, element_type::space_type; void for an element type that
    /// names none, such as the handle, and for a model of several types.
    using space_type = typename detail::ElementSpace<element_type>::type;
    /// Material handle that the generating constructors copy into each element,
    /// Material<space_type>; an empty type when the element type names no space.
    using material_type = typename detail::ElementSpace<element_type>::material_type;
    /// Constraints by node: id of the node → (positions among the degrees of freedom of the
    /// node in increasing order, prescribed values), the value at place k belonging to the
    /// position at place k.
    using constraints_type =
        std::map<std::size_t, std::pair<std::vector<PetscInt>, std::vector<PetscScalar>>>;

    /// Spatial dimension [-]: ElementType::dim when the element declares it publicly (the truss,
    /// whose law works in the one-dimensional mat::Uniaxial), space_type::dim otherwise.
    static constexpr std::size_t dim = elem::detail::element_dim<ElementType>;
    /// Copy made by checkpoint() and put back by restore().
    using checkpoint_type = ModelCheckpoint<dim>;

    /// Not copyable: the model owns PETSc objects and its elements point into the domain.
    Model(const Model&) = delete;
    /// Not copyable.
    Model& operator=(const Model&) = delete;
    /// Moves the PETSc objects and the elements; the source must not be used afterwards.
    Model(Model&&) = default;
    /// Moves the PETSc objects and the elements; the source must not be used afterwards.
    Model& operator=(Model&&) = default;

private:
    fall_n::Domain<dim>* domain_;  ///< the domain, not owned; it must outlive the model
    DofMap map_;                   ///< fields of the nodes and indices of the degrees of freedom
    constraints_type constraints_; ///< fixed and prescribed degrees of freedom by node

    container_type elements_; ///< the elements; one per cell, in cell order, when generated
    /// Order in which the contributions of elements of several types are added.
    elem::AssemblyOrder assembly_order_{elem::AssemblyOrder::arrival};
    /// Residual terms that are not elements, in the order of add_term.
    std::vector<elem::Term> terms_{};

    // Scratch per element of add_internal_force and add_K_T, resized on first use. The
    // capacity is kept across calls, so a Newton loop does not reallocate.
    std::vector<Eigen::VectorXd> kernel_u_{}; ///< element displacements u_e
    std::vector<Eigen::VectorXd> kernel_f_{}; ///< element internal forces f_e
    std::vector<Eigen::MatrixXd> kernel_K_{}; ///< element tangents K_T,e

    fall_n::petsc::OwnedDofField loads_{};      ///< nodal loads, see loads()
    fall_n::petsc::OwnedDofField prescribed_{}; ///< prescribed values, see prescribed()
    /// The two slots of the displacement: the accepted one in front, see displacement(), and
    /// the trial one behind, see trial_displacement(). A commit exchanges them.
    fall_n::petsc::detail::FieldPair slots_{};
    fall_n::petsc::OwnedDofField force_{}; ///< work field of the internal force [F]
    bool has_trial_{false}; ///< true from a trial displacement to its commit or revert

    double load_factor_{0.0};       ///< accepted load factor λ [-], see load_factor()
    double trial_load_factor_{0.0}; ///< trial load factor [-], see trial_load_factor()
    /// External force λ f_ref at the trial load factor, in the unknowns [F].
    fall_n::petsc::OwnedUnknowns external_force_{};
    bool force_current_{false}; ///< true while external_force_ holds the trial load factor

    double time_{0.0};       ///< accepted time of the actions [T], see time()
    double trial_time_{0.0}; ///< trial time of the actions [T], see trial_time()
    /// Pattern of the actions in time: loads, prescribed values and base excitations.
    std::optional<fall_n::bc::Pattern<dim>> pattern_{};
    std::function<void(double, fall_n::petsc::Unknowns)>
        force_function_{};                              ///< see set_force_function
    std::function<void(double)> prescribed_function_{}; ///< see set_prescribed_function
    std::function<void(Mat, Mat, Mat)> damping_{};      ///< see set_damping
    /// One uniform base excitation of the pattern, with its influence vector M ĝ.
    struct Excitation {
        std::size_t axis{0}; ///< degree of freedom of each node: 0 = x, 1 = y, 2 = z
        fall_n::bc::TimeFunction acceleration;  ///< ground acceleration a_g(t) [L/T²]
        fall_n::petsc::OwnedUnknowns influence; ///< M ĝ of the axis, see prepare_excitation
    };
    std::vector<Excitation> excitations_{}; ///< base excitations of the pattern, in its order
    /// What couples the unknowns with the constrained degrees of freedom that move: the columns
    /// of the mass and of the damping at them, built by prepare_excitation.
    struct Motion {
        std::vector<PetscInt> dofs{};           ///< local indices of the constrained DOFs
        fall_n::petsc::OwnedMat mass{};         ///< columns of M, one row per local DOF
        fall_n::petsc::OwnedMat damping{};      ///< columns of C; null without a damping
        fall_n::petsc::OwnedVec velocity{};     ///< u̇_D at dofs [L/T]
        fall_n::petsc::OwnedVec acceleration{}; ///< ü_D at dofs [L/T²]
    };
    Motion motion_{};       ///< imposed motion; empty without prescribed values in time
    double rate_step_{0.0}; ///< step of the differences of the imposed histories [T]
    /// Work vector of the forces of the pattern at the trial time, in the unknowns [F].
    fall_n::petsc::OwnedUnknowns action_force_{};

    /// A load case with a name: its loads and its load factor, in the two slots of the state.
    struct NamedCase {
        std::string name;                     ///< name of the case, never empty
        fall_n::petsc::OwnedDofField loads{}; ///< loads of the case; null before setup()
        double factor{0.0};                   ///< accepted load factor [-]
        double trial_factor{0.0};             ///< trial load factor [-]
    };
    std::vector<NamedCase> cases_{}; ///< load cases with a name, in order of creation
    /// Work vector of the loads of one named case, in the unknowns [F].
    fall_n::petsc::OwnedUnknowns case_force_{};

    /// True once setup() has run: the section holds the constraints and the vectors exist.
    bool is_set_up_{false};

    /// A nodal load added before setup().
    struct QueuedNodalLoad {
        std::size_t node;               ///< user id of the node
        std::vector<PetscScalar> force; ///< one component per degree of freedom of the node
        std::size_t slot;               ///< load case: 0 the default one, k the k-th named one
    };
    /// A surface traction applied before setup().
    struct QueuedTraction {
        std::string group;                ///< physical group of the faces
        std::array<double, dim> traction; ///< the dim components of t̄ in global axes
        std::size_t slot;                 ///< load case: 0 the default one, k the k-th named one
    };
    /// A body force or a self weight added before setup().
    struct QueuedBodyForce {
        std::array<double, 3> b; ///< force per volume, or acceleration when by_density
        bool by_density;         ///< true to multiply by the density of each element
        std::size_t slot;        ///< load case: 0 the default one, k the k-th named one
    };
    /// Nodal loads, surface tractions and body forces added before setup(), in call order.
    /// setup() adds them into loads() and empties the list.
    std::vector<std::variant<QueuedNodalLoad, QueuedTraction, QueuedBodyForce>> queued_loads_{};

    /// Duplicates src into the empty owner dst (VecDuplicate, then VecCopy); no effect when src
    /// is null.
    ///
    /// \pre dst is empty (not checked); a filled dst leaks its vector, see
    ///      petsc::OwnedHandle::ptr
    static void clone(fall_n::petsc::DofField src, fall_n::petsc::OwnedDofField& dst)
    {
        if (src) {
            FALL_N_PETSC_CHECK(VecDuplicate(src, dst.ptr()));
            FALL_N_PETSC_CHECK(VecCopy(src, dst));
        }
    }
    /// Gathers the displacements of the elements that have the local kernel into kernel_u_, one
    /// after the other, and then calls evaluate(element, e) for each of them in parallel, with
    /// e its position among the elements.
    ///
    /// It goes block by block (elem::detail::for_each_block), so in a model of several types
    /// the loop calls the elements of one type side by side. A handle offers the kernel whatever
    /// it holds, and one that holds an element without it is left out here.
    ///
    /// \param u_local   local displacement vector of the DM; borrowed
    /// \param evaluate  what to compute of an element; it writes only what belongs to e
    template <typename Evaluate>
    void evaluate_kernels(fall_n::petsc::DofField u_local, const Evaluate& evaluate)
    {
        kernel_u_.resize(elements_.size());
        elem::detail::for_each_block(elements_, [&](auto block, auto position) {
            if constexpr (elem::KernelEvaluating<typename decltype(block)::element_type>) {
                for (std::size_t i = 0; i < block.size(); ++i) {
                    kernel_u_[position(i)] = elem::evaluates_kernel(block[i])
                                                 ? block[i].gather(u_local)
                                                 : Eigen::VectorXd{};
                }
                util::parallel_for(block.size(), [&](std::size_t i) {
                    if (elem::evaluates_kernel(block[i]))
                        evaluate(block[i], position(i));
                });
            }
        });
    }
    /// Calls add(element, e) for every element, with e its position among the elements, in the
    /// order of assembly_order(). Every sum of the contributions of the elements goes through it.
    template <typename Add>
    void for_each_element(const Add& add)
    {
        if constexpr (sizeof...(OtherTypes) > 0) {
            if (assembly_order_ == elem::AssemblyOrder::by_type) {
                elem::detail::for_each_block(elements_, [&](auto block, auto position) {
                    for (std::size_t i = 0; i < block.size(); ++i) {
                        add(block[i], position(i));
                    }
                });
                return;
            }
        }
        for (std::size_t e = 0; e < elements_.size(); ++e) {
            auto&& element = elements_[e];
            add(element, e);
        }
    }
    /// Copies the values of src into the existing vector dst; no effect when either is null.
    static void copy_into(fall_n::petsc::DofField src, fall_n::petsc::DofField dst)
    {
        if (src && dst) {
            FALL_N_PETSC_CHECK(VecCopy(src, dst));
        }
    }

public:
    /// The elements, read only; in cell order for the generating constructors. In a model of
    /// several types they come in the order in which they were added, each one as an
    /// elem::ElementRef.
    const container_type& elements() const noexcept { return elements_; }
    /// The elements; in cell order for the generating constructors. A loop that also serves a
    /// model of several types binds them with auto&&.
    container_type& elements() noexcept { return elements_; }

    /// Number of elements, those of this rank.
    std::size_t num_elements() const noexcept { return elements_.size(); }

    /// Place in the whole model of an element of this rank, which the readings of all the ranks
    /// report: that of its cell in the whole mesh, in the order of Domain::add_cell. On one rank
    /// it is i. The two agree when the elements come in the order of the cells, as those that the
    /// model builds do, and not in a model that is given its elements in another order.
    ///
    /// \param i  index into elements()
    /// \pre i < num_elements() (not checked)
    [[nodiscard]] std::size_t global_element_index(std::size_t i) const
    {
        return domain_->is_distributed()
                   ? domain_->global_cell_index(static_cast<std::size_t>(elements_[i].plex_id()))
                   : i;
    }

    /// Chooses the order in which the contributions of elements of several types are added to a
    /// global vector or matrix (elem::AssemblyOrder); arrival unless it is called.
    ///
    /// It has no effect in a model of one element type. A checkpoint does not carry it.
    void set_assembly_order(elem::AssemblyOrder order) noexcept { assembly_order_ = order; }
    /// The order in which the contributions of elements of several types are added.
    [[nodiscard]] elem::AssemblyOrder assembly_order() const noexcept { return assembly_order_; }

    /// The accepted displacement u of the model, constrained entries included: translations [L]
    /// and rotations [rad]. Only commit() and restore() write it, so a step that an analysis
    /// has not accepted never shows in it. Null before setup(); the model keeps ownership, and
    /// the handle stays the same vector for the life of the model.
    fall_n::petsc::DofField displacement() const noexcept { return slots_.front(); }
    /// The trial displacement of the model: the field at which it was evaluated last through
    /// the unknowns, or the one that set_trial() left. A commit accepts it and a revert
    /// discards it, and without a trial it is displacement(). An analysis that converged and
    /// has not committed leaves its solution here. Null before setup().
    fall_n::petsc::DofField trial_displacement() const noexcept
    {
        return has_trial_ ? slots_.back() : slots_.front();
    }
    /// Local vector of prescribed values: the value at every prescribed degree of freedom and
    /// zero elsewhere. Null before setup(); the model keeps ownership.
    fall_n::petsc::DofField prescribed() const noexcept { return prescribed_; }
    /// Local vector of nodal loads: forces [F] at translations and moments [F·L] at rotations.
    /// Null before setup(); the model keeps ownership.
    fall_n::petsc::DofField loads() const noexcept { return loads_; }
    /// Loads of the load case `name`, as loads() of the default case; the empty name is the
    /// default case. Null before setup(); the model keeps ownership.
    ///
    /// \throws fall_n::Error of kind usage when the model has no load case of that name
    fall_n::petsc::DofField loads(std::string_view name) const
    {
        return load_vector(find_case("loads", name));
    }
    /// The domain of the model.
    auto& domain() { return *domain_; }
    /// The domain of the model, read only.
    const auto& domain() const { return *domain_; }
    /// One node of the model: a vertex of the domain with its unknowns in this model.
    ///
    /// \param id  user id of the node, the tag of Domain::add_node
    /// \return a view of the node, valid while the model stays at its address
    /// \throws fall_n::Error of kind usage when the domain has no node with the id
    [[nodiscard]] fall_n::Node<dim> node(std::size_t id) const
    {
        static_cast<void>(map_.plex_id(id));
        return fall_n::Node<dim>{std::as_const(*domain_).vertex(id), map_};
    }

    /// True when this rank has the node, always on one rank.
    ///
    /// \param id  user id of the node
    /// \throws fall_n::Error of kind usage when the mesh has no node with the id
    [[nodiscard]] bool has_node(std::size_t id) const { return map_.has_node(id); }

    /// True when this rank owns the node: of the ranks that have it, the one that counts it in a
    /// sum over the model.
    ///
    /// \param id  user id of the node
    /// \throws fall_n::Error of kind usage when the mesh has no node with the id
    [[nodiscard]] bool owns_node(std::size_t id) const
    {
        return map_.has_node(id) && domain_->owns_vertex(id);
    }

    /// The nodes of the model, one per vertex of the domain in the order of Domain::vertices().
    ///
    /// \return a random-access range of Node<dim>, valid while the model stays at its address
    [[nodiscard]] auto nodes() const
    {
        return std::as_const(*domain_).vertices() |
               std::views::transform([map = std::addressof(map_)](const auto& vertex) {
                   return fall_n::Node<dim>{vertex, *map};
               });
    }

    /// The DM of the degrees of freedom of the model, a clone of the DMPlex of the domain; the
    /// model keeps ownership. It has a local section after setup().
    [[nodiscard]] DM dm() const { return map_.dm(); }

    /// Communicator of the model, that of its domain. The vectors, the matrices and the solvers
    /// of its analyses live on it.
    [[nodiscard]] MPI_Comm comm() const noexcept { return domain_->comm(); }

    /// The degrees of freedom of the model: which fields each node carries and their indices.
    [[nodiscard]] const DofMap& dof_map() const noexcept { return map_; }

    /// The degrees of freedom of the model, to declare a field that no element declares.
    ///
    /// The elements have declared theirs when the constructor returns. A program that needs
    /// another field on a node declares it here before setup(), and before it constrains the
    /// node by position.
    ///
    /// \code
    /// model.dof_map().declare<elem::Rotation<3>>(12);
    /// \endcode
    [[nodiscard]] DofMap& dof_map() noexcept { return map_; }

    /// Copy of the accepted state of the model: the three vectors, the load factors, the time and
    /// the state that the elements and the terms list (elem::StateListing). An element without a
    /// list is copied whole.
    ///
    /// A vector that does not exist yet (before setup()) stays empty in the copy, and then
    /// checkpoint_type::valid() is false.
    ///
    /// \return the copy, which owns its values
    [[nodiscard]] checkpoint_type checkpoint() const
    {
        checkpoint_type checkpoint;

        clone(slots_.front(), checkpoint.displacement);
        clone(prescribed_, checkpoint.prescribed);
        clone(loads_, checkpoint.loads);
        checkpoint.load_factor = load_factor_;
        checkpoint.time = time_;
        for (const auto& named : cases_) {
            auto& kept = checkpoint.load_cases.emplace_back();
            clone(named.loads, kept.first);
            kept.second = named.factor;
        }

        checkpoint.elements.reserve(elements_.size());
        for (const auto& element : elements_) {
            checkpoint.elements.save(element);
        }
        for (const auto& term : terms_) {
            checkpoint.terms.save(term);
        }

        return checkpoint;
    }

    /// Puts back a state made by checkpoint().
    ///
    /// It gives the elements and the terms the state of the copy when the copy holds one, discards
    /// their trial, and copies the vectors of the copy into the existing vectors of the model,
    /// skipping any pair with an empty side. The laws, the density and the other data of an
    /// element stay as they are. The material points keep no strain, so nothing is recomputed: a
    /// reader asks for them at displacement(). A term registered after the copy keeps the state
    /// that it has.
    ///
    /// \param checkpoint  copy taken from this model, or from one with the same DM layout (not
    ///                    checked) and the same elements and terms in the same order
    /// \throws fall_n::Error of kind usage when the copy is of other elements or terms; the state
    ///         of the model is then unspecified, except that a copy with another number of them
    ///         changes nothing
    void restore(const checkpoint_type& checkpoint)
    {
        const std::size_t num_terms = checkpoint.terms.num_objects();
        if (!checkpoint.elements.empty() &&
            (checkpoint.elements.num_objects() != elements_.size() || num_terms > terms_.size())) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::Model::restore: the checkpoint holds the state of {} "
                                    "elements and {} terms, and the model has {} and {}",
                                    checkpoint.elements.num_objects(), num_terms, elements_.size(),
                                    terms_.size())};
        }
        if (!checkpoint.elements.empty()) {
            elem::StateReader element_reader{checkpoint.elements};
            for (auto&& element : elements_) {
                element_reader.load(element);
            }
            elem::StateReader term_reader{checkpoint.terms};
            for (std::size_t t = 0; t < num_terms; ++t) {
                term_reader.load(terms_[t]);
            }
            // A copy of a whole element brings the indices that it had.
            if (is_set_up_ && (checkpoint.elements.has_copies() || checkpoint.terms.has_copies())) {
                index_dofs();
            }
        }

        copy_into(checkpoint.displacement, slots_.front());
        copy_into(checkpoint.prescribed, prescribed_);
        copy_into(checkpoint.loads, loads_);
        load_factor_ = checkpoint.load_factor;
        trial_load_factor_ = checkpoint.load_factor;
        time_ = checkpoint.time;
        trial_time_ = checkpoint.time;
        // A case created after the copy keeps its loads and goes back to factor 0.
        for (std::size_t k = 0; k < cases_.size(); ++k) {
            const bool kept = k < checkpoint.load_cases.size();
            if (kept) {
                copy_into(checkpoint.load_cases[k].first, cases_[k].loads);
            }
            cases_[k].factor = kept ? checkpoint.load_cases[k].second : 0.0;
            cases_[k].trial_factor = cases_[k].factor;
        }
        force_current_ = false;
        has_trial_ = false;
    }

    /// Leaves u as the trial displacement of the model, without evaluating anything.
    ///
    /// The trial field is u passed to the degrees of freedom plus the prescribed values that
    /// the model holds. The trial history of the points does not change: each element knows by
    /// the displacement it was evaluated at whether its trial state belongs to this field. An
    /// analysis calls it for a solution that it does not commit, and before it reports a failed
    /// iterate.
    ///
    /// Every call lifts u, also when the trial field already holds the lift of the same
    /// unknowns: the model keeps no record of the vector it lifted, and the lift is three
    /// passes over one field, far below one evaluation of the elements.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad]; borrowed
    void set_trial(fall_n::petsc::Unknowns u)
    {
        const fall_n::petsc::DofField trial = slots_.back();
        FALL_N_PETSC_CHECK(VecSet(trial, 0.0));
        fall_n::petsc::to_dof_field(map_.dm(), u, INSERT_VALUES, trial);
        FALL_N_PETSC_CHECK(VecAXPY(trial, 1.0, prescribed_));
        has_trial_ = true;
    }

    /// Writes the accepted unknowns of the model into u: displacement() on the free degrees
    /// of freedom.
    ///
    /// An analysis that starts from the state of the model reads it here.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad], overwritten; borrowed
    /// \pre setup() has run (not checked)
    void unknowns(fall_n::petsc::Unknowns u) const
    {
        fall_n::petsc::to_unknowns(map_.dm(), displacement(), INSERT_VALUES, u);
    }

    /// Accepts the field u_field as the state of the model: the history of every element and
    /// of every term is committed at it, and it becomes displacement().
    ///
    /// Each element advances its material history to the state at u_field (commit(u_field) of
    /// the element), and each term registered with add_term does the same. The displacement,
    /// the history and the trial load factor are accepted together, and the trial displacement
    /// is gone. This is the
    /// commit of elem::ResidualTerm, on a field that the caller built; an analysis commits the
    /// unknowns with commit(petsc::Unknowns).
    ///
    /// \param u_field  DOF field of the DM with the total displacement, prescribed values
    ///                 included; borrowed. It may be displacement() or trial_displacement()
    void commit(fall_n::petsc::DofField u_field)
    {
        petsc::detail::run_on_ranks(comm(), [&] {
            for (auto&& element : elements_) {
                element.commit(u_field);
            }
            for (auto& term : terms_) {
                term.commit(u_field);
            }
        });
        // The trial field becomes the accepted one by an exchange of the two slots, which
        // copies nothing. A field of the caller is copied into the accepted slot.
        if (u_field.get() == slots_.back().get()) {
            slots_.exchange();
        } else if (u_field.get() != slots_.front().get()) {
            FALL_N_PETSC_CHECK(VecCopy(u_field, slots_.front()));
        }
        load_factor_ = trial_load_factor_;
        for (auto& named : cases_) {
            named.factor = named.trial_factor;
        }
        time_ = trial_time_;
        has_trial_ = false;
    }

    /// Accepts the unknowns u as the state of the model, whatever state was evaluated last.
    ///
    /// u becomes the trial displacement (set_trial) and that field is committed: the history
    /// of the elements and of the terms and the displacement are accepted together. An element
    /// whose trial state was computed at another displacement evaluates this one first.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad]; borrowed
    void commit(fall_n::petsc::Unknowns u)
    {
        set_trial(u);
        commit(slots_.back());
    }

    /// Discards the trial state of the model: the trial displacement, the trial history of
    /// every element and of every term (revert() of each), and the trial load factor, which
    /// goes back to the accepted one. It does not undo a commit. The prescribed values are data
    /// of the problem, as loads() is, and stay as they were set, except those that depend on the
    /// time of the model, which return to their values at the accepted time.
    void revert()
    {
        for (auto&& element : elements_) {
            element.revert();
        }
        for (auto& term : terms_) {
            term.revert();
        }
        trial_load_factor_ = load_factor_;
        for (auto& named : cases_) {
            named.trial_factor = named.factor;
        }
        if (trial_time_ != time_) {
            set_time(time_);
        }
        force_current_ = false;
        has_trial_ = false;
    }

private:
    /// Has every element declare the fields of its nodes in the map.
    void declare_dofs()
    {
        for (auto&& element : elements_) {
            element.declare_dofs(map_);
        }
        map_.synchronize();
    }

    /// Gives a node of several ranks the constraints that any of them set on it.
    ///
    /// A face is on one rank, so a program that constrains the nodes of the faces of a group
    /// reaches a shared node on one of its ranks alone.
    ///
    /// \throws fall_n::Error of kind usage when two ranks prescribe one degree of freedom to
    ///         different values
    void merge_constraints()
    {
        /// One constrained degree of freedom of a shared node.
        struct Held {
            std::size_t node;
            PetscInt position;
            PetscScalar value;
        };
        std::vector<Held> own;
        for (const std::size_t node : map_.shared_nodes()) {
            const auto it = constraints_.find(node);
            if (it == constraints_.end()) {
                continue;
            }
            const auto& [positions, values] = it->second;
            for (std::size_t i = 0; i < positions.size(); ++i) {
                own.push_back(Held{.node = node, .position = positions[i], .value = values[i]});
            }
        }
        const auto all = fall_n::petsc::detail::gather_ranks(comm(), std::span<const Held>{own});

        std::map<std::pair<std::size_t, PetscInt>, PetscScalar> merged;
        for (const Held& held : all.values) {
            const auto at = merged.try_emplace({held.node, held.position}, held.value).first;
            if (at->second != held.value) {
                throw Error{ErrorKind::usage,
                            std::format("fall_n::Model::setup: two ranks prescribe the degree of "
                                        "freedom {} of node {} to {} and to {}",
                                        held.position, held.node, at->second, held.value)};
            }
        }
        for (const auto& [key, value] : merged) {
            if (map_.has_node(key.first)) {
                store_constraint(key.first, key.second, value);
            }
        }
    }

    /// Checks that a nodal load which waits for setup() reached every rank that has its node.
    ///
    /// The owner of the node adds it, so a load given on another rank alone would be lost.
    ///
    /// \throws fall_n::Error of kind usage, on every rank, when the ranks of a node hold
    ///         different loads
    void check_shared_loads() const
    {
        /// The loads of one case on a shared node.
        struct Share {
            std::size_t node;
            std::size_t slot;
            std::size_t count;
            PetscScalar sum;
        };
        const auto shared = map_.shared_nodes();
        std::map<std::pair<std::size_t, std::size_t>, Share> own;
        for (const auto& queued : queued_loads_) {
            const auto* load = std::get_if<QueuedNodalLoad>(&queued);
            if (load == nullptr || !std::ranges::binary_search(shared, load->node)) {
                continue;
            }
            Share& share =
                own.try_emplace(
                       {load->node, load->slot},
                       Share{.node = load->node, .slot = load->slot, .count = 0, .sum = 0.0})
                    .first->second;
            ++share.count;
            share.sum += std::accumulate(load->force.begin(), load->force.end(), PetscScalar{0.0});
        }
        std::vector<Share> list;
        list.reserve(own.size());
        for (const auto& [key, share] : own) {
            list.push_back(share);
        }
        const auto all = fall_n::petsc::detail::gather_ranks(comm(), std::span<const Share>{list});

        long long wrong = -1; // a node whose ranks differ
        for (const Share& share : all.values) {
            if (!map_.has_node(share.node)) {
                continue;
            }
            const auto it = own.find({share.node, share.slot});
            if (it == own.end() || it->second.count != share.count || it->second.sum != share.sum) {
                wrong = static_cast<long long>(share.node);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &wrong, 1, MPI_LONG_LONG, MPI_MAX, comm());
        if (wrong >= 0) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::Model::setup: the ranks that share node {} do not "
                                    "hold the same nodal loads; call add_load on every rank",
                                    wrong)};
        }
    }

    /// Adds the block of every element to a nonzero pattern.
    ///
    /// \param pattern  pattern over the map of the model
    /// \return false when an element lists no degree of freedom, and the pattern is incomplete
    [[nodiscard]] bool couple_elements(fall_n::petsc::Sparsity& pattern) const
    {
        if constexpr (elem::DofIndexed<element_type>) {
            for (const auto& element : elements_) {
                const auto& dofs = element.dofs();
                if (dofs.empty()) {
                    return false;
                }
                pattern.couple(dofs);
            }
            return true;
        } else {
            return false;
        }
    }

    /// Gives every element and every term the indices of its degrees of freedom.
    /// \pre the map is set up
    void index_dofs()
    {
        for (auto&& element : elements_) {
            element.index_dofs(std::as_const(map_));
        }
        for (auto& term : terms_) {
            term.index_dofs(map_);
        }
    }

    /// Numbers the degrees of freedom with the constraints, and gives the elements and the terms
    /// their indices. setup() calls it once.
    ///
    /// First it drops every constrained position that is not below the DOF count of its node, and
    /// a node left without constrained positions loses its entry. The indices follow the DMPlex chart;
    /// no bandwidth-reducing renumbering (such as Cuthill–McKee) is applied.
    void setup_constraints()
    {
        map_.synchronize();
        for (auto it = constraints_.begin(); it != constraints_.end();) {
            const auto count = static_cast<PetscInt>(map_.num_dofs(it->first));

            auto& [dof_indices, values] = it->second;
            std::vector<PetscInt> filtered_dofs;
            std::vector<PetscScalar> filtered_values;
            filtered_dofs.reserve(dof_indices.size());
            filtered_values.reserve(values.size());
            for (std::size_t i = 0; i < dof_indices.size(); ++i) {
                if (dof_indices[i] >= 0 && dof_indices[i] < count) {
                    filtered_dofs.push_back(dof_indices[i]);
                    filtered_values.push_back(i < values.size() ? values[i] : PetscScalar{0.0});
                }
            }

            if (filtered_dofs.empty()) {
                it = constraints_.erase(it);
            } else {
                dof_indices = std::move(filtered_dofs);
                values = std::move(filtered_values);
                ++it;
            }
        }

        if (domain_->is_distributed()) {
            merge_constraints();
        }
        for (const auto& [node, held] : constraints_) {
            map_.constrain(node, held.first);
        }
        map_.set_up();
        index_dofs();
    }

    /// Creates the load and prescribed-value fields, the accepted and the trial displacement
    /// and the work field of the internal force as DOF fields of the DM, all zero.
    void create_vectors()
    {
        loads_ = fall_n::petsc::make_dof_field(map_.dm());
        for (auto& named : cases_) {
            named.loads = fall_n::petsc::make_dof_field(map_.dm());
        }
        prescribed_ = fall_n::petsc::make_dof_field(map_.dm());
        slots_ = fall_n::petsc::detail::FieldPair{prescribed_};
        force_ = fall_n::petsc::duplicate(prescribed_);
        FALL_N_PETSC_CHECK(VecSet(force_.get(), 0.0));
        has_trial_ = false;
    };

    /// Writes the nonzero prescribed values of the constraints into prescribed() and assembles
    /// it.
    ///
    /// Fixed degrees of freedom stay zero, so a model with fixed degrees of freedom only leaves
    /// the vector untouched. NonlinearAnalysis and DynamicAnalysis evaluate the internal forces
    /// with the full u, prescribed values included; LinearAnalysis moves the coupling K_fc u_c
    /// to its right-hand side. setup() calls it after setup_constraints and create_vectors.
    void fill_prescribed()
    {
        bool has_nonzero = false;

        for (const auto& [node, held] : constraints_) {
            const auto& [dof_indices, values] = held;
            const mesh::DofRange dofs = map_.dofs(node);
            for (std::size_t i = 0; i < dof_indices.size(); ++i) {
                if (values[i] != 0.0) {
                    FALL_N_PETSC_CHECK(VecSetValueLocal(prescribed_.get(), dofs[dof_indices[i]],
                                                        values[i], INSERT_VALUES));
                    has_nonzero = true;
                }
            }
        }

        if (has_nonzero) {
            FALL_N_PETSC_CHECK(VecAssemblyBegin(prescribed_.get()));
            FALL_N_PETSC_CHECK(VecAssemblyEnd(prescribed_.get()));
        }
    }

    /// Adds one load into loads() at the degrees of freedom of its node and assembles the
    /// vector, on the rank that owns the node.
    ///
    /// \param node_idx  user id of the node
    /// \param force     one component per degree of freedom of the node
    /// \throws fall_n::Error of kind usage when the number of components differs from the DOF count
    ///         of the node
    void add_load_now(std::size_t slot, std::size_t node_idx, std::span<const PetscScalar> force)
    {
        const fall_n::petsc::DofField target = load_vector(slot);
        const mesh::DofRange range = map_.dofs(node_idx);
        if (force.size() != range.size())
            throw Error{ErrorKind::usage,
                        "fall_n::Model::add_load: Force components size mismatch."};
        if (!owns_node(node_idx)) {
            return;
        }

        const std::vector<PetscInt> dofs(range.begin(), range.end());
        FALL_N_PETSC_CHECK(VecSetValuesLocal(target, static_cast<PetscInt>(dofs.size()),
                                             dofs.data(), force.data(), ADD_VALUES));

        FALL_N_PETSC_CHECK(VecAssemblyBegin(target));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(target));
    }

    /// Adds the nodal forces of a uniform force per volume on every element into the loads of
    /// a case, or keeps the request until setup().
    ///
    /// \throws fall_n::Error of kind usage for a self weight when no element has a density
    void add_volume_load(const QueuedBodyForce& load)
        requires elem::BodyLoadable<element_type>
    {
        if (!is_set_up_) {
            queued_loads_.emplace_back(load);
            return;
        }
        // The forces are summed apart, so an element that refuses leaves the case as it was.
        const fall_n::petsc::DofField target = load_vector(load.slot);
        const fall_n::petsc::OwnedDofField share = fall_n::petsc::duplicate(target);
        FALL_N_PETSC_CHECK(VecSet(share, 0.0));
        bool loaded = !load.by_density;
        for_each_element([&](auto& element, std::size_t /*e*/) {
            std::array<double, 3> b = load.b;
            if (load.by_density) {
                double rho = 0.0;
                if constexpr (elem::Inertial<std::remove_cvref_t<decltype(element)>>) {
                    rho = element.density();
                }
                if (!(rho > 0.0)) {
                    return;
                }
                loaded = true;
                for (double& component : b) {
                    component *= rho;
                }
            }
            element.add_body_force(b, share);
        });
        if (!loaded) {
            throw Error{ErrorKind::usage,
                        "fall_n::Model::add_self_weight: no element has a density; call "
                        "Model::set_density before it"};
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(share));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(share));
        FALL_N_PETSC_CHECK(VecAXPY(target, 1.0, share));
        force_current_ = false;
    }

    /// Loads of the case in a slot: 0 the default case, k the k-th named one.
    [[nodiscard]] fall_n::petsc::DofField load_vector(std::size_t slot) const
    {
        return slot == 0 ? fall_n::petsc::DofField{loads_}
                         : fall_n::petsc::DofField{cases_[slot - 1].loads};
    }

    /// Slot of the load case `name`; the empty name is the default case.
    ///
    /// \param call  name of the member that asks, for the message
    /// \throws fall_n::Error of kind usage when the model has no load case of that name
    [[nodiscard]] std::size_t find_case(std::string_view call, std::string_view name) const
    {
        if (name.empty()) {
            return 0;
        }
        for (std::size_t k = 0; k < cases_.size(); ++k) {
            if (cases_[k].name == name) {
                return k + 1;
            }
        }
        throw Error{ErrorKind::usage,
                    std::format("fall_n::Model::{}: the model has no load case named '{}'; "
                                "Model::load_case creates one",
                                call, name)};
    }

    /// Forms the external force Σ λ_c f_c of the trial load factors, in the unknowns.
    ///
    /// The default case comes first, as its loads passed to the unknowns and scaled, and each
    /// named case with a load factor other than 0 is added to it.
    void form_external_force()
    {
        if (!external_force_) {
            external_force_ = make_vector();
        }
        reference_force(external_force_);
        FALL_N_PETSC_CHECK(VecScale(external_force_, trial_load_factor_));
        for (const auto& named : cases_) {
            if (named.trial_factor == 0.0) {
                continue;
            }
            if (!case_force_) {
                case_force_ = make_vector();
            }
            FALL_N_PETSC_CHECK(VecSet(case_force_, 0.0));
            fall_n::petsc::to_unknowns(map_.dm(), named.loads, ADD_VALUES, case_force_);
            FALL_N_PETSC_CHECK(VecAXPY(external_force_, named.trial_factor, case_force_));
        }
        force_current_ = true;
    }

    /// Throws fall_n::Error of kind usage naming call when setup() has run and the degree of
    /// freedom is not constrained.
    void
    require_constrained(std::string_view call, std::size_t node_idx, std::size_t local_dof) const
    {
        if (is_set_up_ && !is_constrained(node_idx, local_dof)) {
            throw Error{
                ErrorKind::usage,
                std::format(
                    "fall_n::Model::{}: degree of freedom {} of node {} is not constrained, and "
                    "setup() has already laid out the degrees of freedom; fix or prescribe it "
                    "before Model::setup(), and after it change only its value (set_prescribed)",
                    call, local_dof, node_idx)};
        }
    }

    /// True when the model prescribes a value in time: a pattern with prescribed histories, or
    /// set_prescribed_function.
    [[nodiscard]] bool moves_in_time() const noexcept
    {
        return prescribed_function_ || (pattern_ && pattern_->has_prescribed());
    }

    /// Builds motion_ for the mass matrix M of the caller, or leaves it empty: when no value is
    /// prescribed in time and the pattern has no base excitation, and when M is diagonal, which
    /// couples no two degrees of freedom. The damping enters with the values in time alone.
    void build_motion(Mat M)
    {
        motion_ = {};
        PetscBool diagonal = PETSC_FALSE;
        FALL_N_PETSC_CHECK(
            PetscObjectTypeCompare(reinterpret_cast<PetscObject>(M), MATDIAGONAL, &diagonal));
        const bool in_time = moves_in_time();
        if ((!in_time && excitations_.empty()) || diagonal == PETSC_TRUE) {
            return;
        }
        for (const auto& node : nodes()) {
            const mesh::DofRange dofs = node.dofs();
            for (std::size_t d = 0; d < dofs.size(); ++d) {
                if (is_constrained(node.id(), d)) {
                    motion_.dofs.push_back(dofs[static_cast<PetscInt>(d)]);
                }
            }
        }
        if constexpr (elem::MassAssembling<element_type>) {
            // The matrices of the elements over every local degree of freedom, the constrained
            // ones included: the local indices of the elements are their rows and columns.
            PetscInt n = 0;
            FALL_N_PETSC_CHECK(VecGetSize(prescribed_, &n));
            IS every = nullptr;
            FALL_N_PETSC_CHECK(ISCreateStride(PETSC_COMM_SELF, n, 0, 1, &every));
            const fall_n::petsc::OwnedHandle<IS, ISDestroy> rows{every};
            ISLocalToGlobalMapping same = nullptr;
            FALL_N_PETSC_CHECK(ISLocalToGlobalMappingCreateIS(every, &same));
            const fall_n::petsc::OwnedHandle<ISLocalToGlobalMapping, ISLocalToGlobalMappingDestroy>
                numbering{same};
            const auto make_whole = [&] {
                Mat A = nullptr;
                FALL_N_PETSC_CHECK(MatCreate(PETSC_COMM_SELF, &A));
                fall_n::petsc::OwnedMat owner{A};
                FALL_N_PETSC_CHECK(MatSetSizes(A, n, n, n, n));
                FALL_N_PETSC_CHECK(MatSetType(A, MATSEQAIJ));
                FALL_N_PETSC_CHECK(MatSetLocalToGlobalMapping(A, same, same));
                FALL_N_PETSC_CHECK(MatSetUp(A));
                return owner;
            };
            const auto finish = [](Mat A) {
                FALL_N_PETSC_CHECK(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
                FALL_N_PETSC_CHECK(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
            };
            IS moving = nullptr;
            FALL_N_PETSC_CHECK(ISCreateGeneral(PETSC_COMM_SELF,
                                               static_cast<PetscInt>(motion_.dofs.size()),
                                               motion_.dofs.data(), PETSC_COPY_VALUES, &moving));
            const fall_n::petsc::OwnedHandle<IS, ISDestroy> columns{moving};

            fall_n::petsc::OwnedMat mass = make_whole();
            if (damping_ && in_time) {
                // The damping reads K_0 and M in one pattern, that of K_0.
                fall_n::petsc::OwnedMat K_0 = make_whole();
                Mat stiffness = K_0.get();
                for_each_element(
                    [&](auto& element, std::size_t /*e*/) { element.add_K(stiffness); });
                finish(stiffness);
                mass.reset();
                FALL_N_PETSC_CHECK(MatDuplicate(stiffness, MAT_DO_NOT_COPY_VALUES, mass.ptr()));
                fall_n::petsc::OwnedMat C;
                FALL_N_PETSC_CHECK(MatDuplicate(stiffness, MAT_DO_NOT_COPY_VALUES, C.ptr()));
                for_each_element(
                    [&](auto& element, std::size_t /*e*/) { element.add_mass(mass.get()); });
                finish(mass.get());
                damping_(mass.get(), stiffness, C.get());
                FALL_N_PETSC_CHECK(MatCreateSubMatrix(C.get(), every, moving, MAT_INITIAL_MATRIX,
                                                      motion_.damping.ptr()));
            } else {
                for_each_element(
                    [&](auto& element, std::size_t /*e*/) { element.add_mass(mass.get()); });
                finish(mass.get());
            }
            FALL_N_PETSC_CHECK(MatCreateSubMatrix(mass.get(), every, moving, MAT_INITIAL_MATRIX,
                                                  motion_.mass.ptr()));
            FALL_N_PETSC_CHECK(
                MatCreateVecs(motion_.mass.get(), motion_.acceleration.ptr(), nullptr));
            FALL_N_PETSC_CHECK(VecDuplicate(motion_.acceleration.get(), motion_.velocity.ptr()));
        }
    }

    /// Adds M_fc ĝ_c into f, a vector of unknowns: the mass that couples the unknowns with the
    /// constrained degrees of freedom, times the rigid translation of these along axis.
    /// \pre motion_.mass is built
    void add_base_mass(std::size_t axis, fall_n::petsc::Unknowns f) const
    {
        DM dm = map_.dm();
        fall_n::petsc::DMLocalVector g_lease{dm};
        const fall_n::petsc::DofField g_local = g_lease;
        write_translation(axis, g_local);
        const auto count = static_cast<PetscInt>(motion_.dofs.size());
        std::vector<PetscScalar> values(motion_.dofs.size(), 0.0);
        FALL_N_PETSC_CHECK(VecGetValues(g_local, count, motion_.dofs.data(), values.data()));
        fall_n::petsc::OwnedVec g_c;
        FALL_N_PETSC_CHECK(VecDuplicate(motion_.acceleration.get(), g_c.ptr()));
        for (PetscInt i = 0; i < count; ++i) {
            FALL_N_PETSC_CHECK(
                VecSetValue(g_c.get(), i, values[static_cast<std::size_t>(i)], INSERT_VALUES));
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(g_c.get()));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(g_c.get()));
        fall_n::petsc::DMLocalVector lease{dm};
        const fall_n::petsc::DofField pull = lease;
        FALL_N_PETSC_CHECK(MatMult(motion_.mass.get(), g_c.get(), pull));
        fall_n::petsc::to_unknowns(dm, pull, ADD_VALUES, f);
    }

    /// Writes the unit rigid translation along axis into g, constrained entries included.
    void write_translation(std::size_t axis, fall_n::petsc::DofField g) const
    {
        FALL_N_PETSC_CHECK(VecSet(g, 0.0));
        for (const auto& node : nodes()) {
            const mesh::DofRange dofs = node.dofs();
            if (dofs.size() > axis) {
                FALL_N_PETSC_CHECK(
                    VecSetValueLocal(g, dofs[static_cast<PetscInt>(axis)], 1.0, INSERT_VALUES));
            }
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(g));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(g));
    }

    /// Mean of the coordinates of the nodes [L], the same on every rank. It is the center of the
    /// rotations of rigid_motions, which keeps their entries of the size of the mesh.
    [[nodiscard]] std::array<double, dim> center() const
    {
        std::array<double, dim + 1> sum{};
        for (const auto& node : nodes()) {
            for (std::size_t i = 0; i < dim; ++i) {
                sum[i] += node.coord(i);
            }
            sum[dim] += 1.0;
        }
        FALL_N_PETSC_CHECK(MPI_Allreduce(MPI_IN_PLACE, sum.data(), static_cast<int>(dim + 1),
                                         MPI_DOUBLE, MPI_SUM, comm()));
        std::array<double, dim> out{};
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] = sum[i] / std::max(sum[dim], 1.0);
        }
        return out;
    }

    /// Writes the unit rotation that takes the axis i to the axis j into g: u_i = −(x_j − c_j) and
    /// u_j = x_i − c_i at every node, and 1 at the component `about` of its rotation if it has one.
    void write_rotation(std::size_t i,
                        std::size_t j,
                        std::size_t about,
                        const std::array<double, dim>& c,
                        fall_n::petsc::DofField g) const
        requires(dim == 2 || dim == 3)
    {
        FALL_N_PETSC_CHECK(VecSet(g, 0.0));
        const auto write = [&](PetscInt dof, double value) {
            FALL_N_PETSC_CHECK(VecSetValueLocal(g, dof, value, INSERT_VALUES));
        };
        for (const auto& node : nodes()) {
            const mesh::DofRange dofs = node.dofs();
            if (dofs.size() >= dim) {
                write(dofs[static_cast<PetscInt>(i)], -(node.coord(j) - c[j]));
                write(dofs[static_cast<PetscInt>(j)], node.coord(i) - c[i]);
            }
            const mesh::DofRange spins = node.template dofs<elem::Rotation<dim>>();
            if (spins.size() > about) {
                write(spins[static_cast<PetscInt>(about)], 1.0);
            }
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(g));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(g));
    }

    /// Number of unknowns of a node when it is the same for every node, with the unknowns of a
    /// node all free or all constrained; 1 otherwise. The same on every rank.
    [[nodiscard]] PetscInt node_block() const
    {
        PetscSection section = nullptr;
        FALL_N_PETSC_CHECK(DMGetGlobalSection(map_.dm(), &section));
        PetscInt first = 0;
        PetscInt last = 0;
        FALL_N_PETSC_CHECK(PetscSectionGetChart(section, &first, &last));
        // The largest number of unknowns of a node, and minus the smallest.
        std::array<PetscInt, 2> bounds{0, -std::numeric_limits<PetscInt>::max()};
        for (PetscInt point = first; point < last; ++point) {
            PetscInt count = 0;
            PetscInt fixed = 0;
            FALL_N_PETSC_CHECK(PetscSectionGetDof(section, point, &count));
            FALL_N_PETSC_CHECK(PetscSectionGetConstraintDof(section, point, &fixed));
            if (count <= 0 || fixed == count) {
                continue; // of another rank, without unknowns, or constrained whole
            }
            const PetscInt size = fixed == 0 ? count : 1;
            bounds = {std::max(bounds[0], size), std::max(bounds[1], -size)};
        }
        FALL_N_PETSC_CHECK(
            MPI_Allreduce(MPI_IN_PLACE, bounds.data(), 2, MPIU_INT, MPI_MAX, comm()));
        return bounds[0] == -bounds[1] ? bounds[0] : 1;
    }

    /// Writes u̇_D and ü_D of the constrained degrees of freedom at the trial time into motion_.
    void evaluate_motion()
    {
        const auto count = static_cast<PetscInt>(motion_.dofs.size());
        std::vector<PetscScalar> v(motion_.dofs.size(), 0.0);
        std::vector<PetscScalar> a(motion_.dofs.size(), 0.0);
        const auto read = [&](Vec field, std::vector<PetscScalar>& out) {
            FALL_N_PETSC_CHECK(VecGetValues(field, count, motion_.dofs.data(), out.data()));
        };
        const double h = rate_step_;
        if (!prescribed_function_) {
            DM dm = map_.dm();
            fall_n::petsc::DMLocalVector v_lease{dm};
            fall_n::petsc::DMLocalVector a_lease{dm};
            const fall_n::petsc::DofField v_local = v_lease;
            const fall_n::petsc::DofField a_local = a_lease;
            pattern_->evaluate_rates(trial_time_, h, v_local, a_local, *this);
            read(v_local, v);
            read(a_local, a);
        } else if (h > 0.0) {
            // The callable writes values alone: central differences of three calls, the last one
            // at the trial time, which leaves its values in prescribed().
            std::vector<PetscScalar> before(motion_.dofs.size());
            std::vector<PetscScalar> after(motion_.dofs.size());
            std::vector<PetscScalar> here(motion_.dofs.size());
            prescribed_function_(trial_time_ - h);
            read(prescribed_, before);
            prescribed_function_(trial_time_ + h);
            read(prescribed_, after);
            prescribed_function_(trial_time_);
            read(prescribed_, here);
            for (std::size_t i = 0; i < here.size(); ++i) {
                v[i] = (after[i] - before[i]) / (2.0 * h);
                a[i] = (after[i] - 2.0 * here[i] + before[i]) / (h * h);
            }
        }
        for (PetscInt i = 0; i < count; ++i) {
            const auto k = static_cast<std::size_t>(i);
            FALL_N_PETSC_CHECK(VecSetValue(motion_.velocity.get(), i, v[k], INSERT_VALUES));
            FALL_N_PETSC_CHECK(VecSetValue(motion_.acceleration.get(), i, a[k], INSERT_VALUES));
        }
        for (Vec rate : {motion_.velocity.get(), motion_.acceleration.get()}) {
            FALL_N_PETSC_CHECK(VecAssemblyBegin(rate));
            FALL_N_PETSC_CHECK(VecAssemblyEnd(rate));
        }
    }

    /// Throws fall_n::Error of kind usage naming call when setup() has run and the constrained
    /// positions of the node differ from dofs, so that the call would change the section.
    void require_same_constraints(std::string_view call,
                                  std::size_t node_idx,
                                  const std::vector<PetscInt>& dofs) const
    {
        if (!is_set_up_)
            return;
        const auto it = constraints_.find(node_idx);
        if (it == constraints_.end() || it->second.first != dofs) {
            throw Error{
                ErrorKind::usage,
                std::format(
                    "fall_n::Model::{}: the call changes which degrees of freedom of node {} are "
                    "constrained, and setup() has already laid them out; fix or prescribe them "
                    "before Model::setup(), and after it change only their values (set_prescribed)",
                    call, node_idx)};
        }
    }

    /// Stores value for one degree of freedom of a node in the constraints: it replaces the
    /// value of a constrained one and inserts a new one, keeping the indices in increasing
    /// order.
    void store_constraint(std::size_t node_idx, PetscInt dof, double value)
    {
        auto& [dof_indices, values] = constraints_[node_idx];

        // Keep the indices in increasing order.
        auto it = std::lower_bound(dof_indices.begin(), dof_indices.end(), dof);
        if (it != dof_indices.end() && *it == dof) {
            // Already constrained: replace the value.
            auto idx = static_cast<std::size_t>(std::distance(dof_indices.begin(), it));
            values[idx] = static_cast<PetscScalar>(value);
        } else {
            // Insert the index and its value at the same position.
            auto idx = static_cast<std::size_t>(std::distance(dof_indices.begin(), it));
            dof_indices.insert(it, dof);
            values.insert(values.begin() + static_cast<std::ptrdiff_t>(idx),
                          static_cast<PetscScalar>(value));
        }
    }

    /// Changes the value of a constrained degree of freedom in the constraints and writes it
    /// into prescribed() without assembling the vector.
    ///
    /// \throws fall_n::Error of kind usage naming call before setup(), or when the degree of
    ///         freedom is not constrained
    void queue_prescribed_value(std::string_view call,
                                std::size_t node_idx,
                                std::size_t local_dof,
                                double value)
    {
        if (!is_set_up_) {
            throw Error{
                ErrorKind::usage,
                std::format(
                    "fall_n::Model::{}: called before setup(), which creates prescribed(); give the "
                    "value with prescribe before Model::setup(), or call setup() first",
                    call)};
        }
        if (!has_node(node_idx)) {
            return;
        }
        require_constrained(call, node_idx, local_dof);

        store_constraint(node_idx, static_cast<PetscInt>(local_dof), value);

        const PetscInt dof = map_.dofs(node_idx)[static_cast<PetscInt>(local_dof)];
        FALL_N_PETSC_CHECK(VecSetValueLocal(prescribed_.get(), dof, static_cast<PetscScalar>(value),
                                            INSERT_VALUES));
    }

    /// One element per cell of a built domain, in cell order, all from the same material and
    /// the same arguments after it.
    template <class MaterialType, class... Others>
    static container_type
    elements_of(fall_n::Domain<dim>& domain, const MaterialType& material, const Others&... others)
    {
        container_type elements;
        elements.reserve(domain.num_cells());
        for (auto& cell : domain.cells())
            elements.emplace_back(std::addressof(cell), material, others...);
        return elements;
    }

    /// The domain, after a check that Domain::build has run on it.
    ///
    /// \throws fall_n::Error of kind usage when Domain::is_built() is false
    static fall_n::Domain<dim>* require_built(fall_n::Domain<dim>& domain)
    {
        if (!domain.is_built()) {
            throw Error{
                ErrorKind::usage,
                "fall_n::Model: the domain is not built; call Domain::build() after its last "
                "add_node and add_cell, before the Model is constructed"};
        }
        return std::addressof(domain);
    }

    /// Logs one warning through util::warning when an element of the model uses a kinematic
    /// formulation that is experimental (elem::experimental): the corotational continuum
    /// formulation, known limitation. util::set_level(util::Level::error) silences it.
    void warn_experimental() const
    {
        const bool found = std::ranges::any_of(
            elements_, [](const auto& element) { return elem::experimental(element); });
        if (found) {
            util::warning("Model", "the corotational continuum formulation (kin::Corotational) is "
                                   "experimental and not verified (see Known limitations in the "
                                   "documentation); use kin::SmallStrain, kin::TotalLagrangian or "
                                   "kin::UpdatedLagrangian for verified results");
        }
    }

public:
    /// Completes the model once its constraints are set: the numbering of the degrees of
    /// freedom, the vectors and the prescribed values, then the nodal loads, surface tractions
    /// and body forces added before it, in call order.
    ///
    /// The first call does the work and a later call does nothing. LinearAnalysis,
    /// NonlinearAnalysis, DynamicAnalysis and solve::ArcLength call it before they first use
    /// the model, so a model whose caller did not set it up is set up there. When an element
    /// uses the experimental corotational continuum formulation, the first call logs one warning
    /// (warn_experimental).
    ///
    /// \post displacement(), prescribed() and loads() exist, dof_map() gives the indices of the
    ///       degrees of freedom, and the constrained degrees of freedom are final: fix and
    ///       prescribe may change only their values
    void setup()
    {
        if (is_set_up_)
            return;

        warn_experimental();
        if (domain_->is_distributed()) {
            check_shared_loads();
        }
        setup_constraints();
        create_vectors();
        fill_prescribed();
        is_set_up_ = true;

        for (const auto& queued : queued_loads_) {
            if (const auto* load = std::get_if<QueuedNodalLoad>(&queued)) {
                add_load_now(load->slot, load->node, load->force);
            } else if (const auto* traction = std::get_if<QueuedTraction>(&queued)) {
                fall_n::bc::apply_traction<dim>(domain_->faces(traction->group), traction->traction,
                                                map_, load_vector(traction->slot));
            } else if constexpr (elem::BodyLoadable<element_type>) {
                add_volume_load(std::get<QueuedBodyForce>(queued));
            }
        }
        queued_loads_.clear();
    };

    // Constraints on one node. The constrained local indices of a node are kept in increasing
    // order, as PetscSectionSetConstraintIndices requires.

    /// Prescribes one degree of freedom of a node to value; with the default value 0 it fixes
    /// it.
    ///
    /// A second call for the same node and degree of freedom replaces the value.
    ///
    /// After setup() it changes only the stored value of a constrained degree of freedom, and
    /// set_prescribed also writes it into prescribed().
    ///
    /// \param node_idx   user id of the node, the key of Domain::node(id)
    /// \param local_dof  index of the degree of freedom within the node; setup() drops an index
    ///                   that is not below the DOF count of the node
    /// \param value      prescribed value, [L] for a translation, [rad] for a rotation
    /// \throws fall_n::Error of kind usage when setup() has run and the degree of freedom is not
    ///         constrained, since setup() lays out the section once
    void prescribe(std::size_t node_idx, std::size_t local_dof, double value = 0.0)
    {
        if (!has_node(node_idx)) {
            return;
        }
        require_constrained("prescribe", node_idx, local_dof);
        store_constraint(node_idx, static_cast<PetscInt>(local_dof), value);
    }

    /// Prescribes one component of a field of a node.
    ///
    /// \code
    /// model.prescribe<elem::Rotation<3>>(12, 2, 0.01);  // θ_z = 0.01 rad at node 12
    /// \endcode
    ///
    /// \tparam F         the field, a model of mesh::Field
    /// \param node_idx   user id of the node
    /// \param component  component of the field, from 0
    /// \param value      prescribed value, in the unit of the field
    /// \param tag        tag of the field, such as the id of a crack plane
    /// \throws fall_n::Error of kind usage when the node does not carry the field, when the field
    ///         has no such component, and as prescribe(node_idx, local_dof, value)
    template <mesh::Field F>
    void prescribe(std::size_t node_idx, std::size_t component, double value = 0.0, int tag = 0)
    {
        if (component >= F::num_components) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::Model::prescribe: the field '{}' has {} components "
                                    "and the call names component {}",
                                    std::string_view{F::name}, F::num_components, component)};
        }
        if (has_node(node_idx)) {
            prescribe(node_idx, map_.position<F>(node_idx, tag) + component, value);
        }
    }

    /// Changes the value of a constrained degree of freedom, in the constraints and in
    /// prescribed(), and assembles the vector.
    ///
    /// For one edit inside a stepping loop: queue_prescribed followed by flush_prescribed. It
    /// never changes the section.
    ///
    /// \param node_idx   user id of the node
    /// \param local_dof  index of the degree of freedom within the node
    /// \param value      prescribed value, [L] for a translation, [rad] for a rotation
    /// \throws fall_n::Error of kind usage before setup(), or when the degree of freedom was not
    ///         fixed or prescribed before setup()
    void set_prescribed(std::size_t node_idx, std::size_t local_dof, double value)
    {
        queue_prescribed_value("set_prescribed", node_idx, local_dof, value);
        flush_prescribed();
    }

    /// Changes the value of a constrained degree of freedom without assembling prescribed().
    /// Call flush_prescribed once after the last edit.
    ///
    /// For incremental control that moves several constrained degrees of freedom in one step.
    ///
    /// \param node_idx   user id of the node
    /// \param local_dof  index of the degree of freedom within the node
    /// \param value      prescribed value, [L] for a translation, [rad] for a rotation
    /// \throws fall_n::Error of kind usage as set_prescribed
    void queue_prescribed(std::size_t node_idx, std::size_t local_dof, double value)
    {
        queue_prescribed_value("queue_prescribed", node_idx, local_dof, value);
    }

    /// Assembles prescribed() after queued edits, so that the residual and Jacobian callbacks
    /// read a finished vector; no effect before setup().
    ///
    /// \throws petsc::Error when the assembly fails
    void flush_prescribed()
    {
        if (!prescribed_) {
            return;
        }
        FALL_N_PETSC_CHECK(VecAssemblyBegin(prescribed_.get()));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(prescribed_.get()));
    }

    /// Fixes every degree of freedom of a node, replacing any earlier constraint on it.
    ///
    /// \param node_idx  user id of the node
    /// \throws fall_n::Error of kind usage when setup() has run and a degree of freedom of the node
    ///         is not constrained; with every one constrained, it sets their values to zero
    void fix(std::size_t node_idx)
    {
        if (!has_node(node_idx)) {
            return;
        }
        const std::size_t num_dofs = map_.num_dofs(node_idx);

        auto dofs_idx = std::vector<PetscInt>(num_dofs);
        std::iota(dofs_idx.begin(), dofs_idx.end(), 0);
        require_same_constraints("fix", node_idx, dofs_idx);

        constraints_[node_idx] = {std::move(dofs_idx), std::vector<PetscScalar>(num_dofs, 0.0)};
    }

    /// Fixes every component of one field of a node, and leaves its other fields as they are.
    ///
    /// \code
    /// model.fix<elem::Displacement<3>>(12);  // a pinned support: the rotations stay free
    /// \endcode
    ///
    /// \tparam F        the field, a model of mesh::Field
    /// \param node_idx  user id of the node
    /// \param tag       tag of the field, such as the id of a crack plane
    /// \throws fall_n::Error of kind usage when the node does not carry the field, and when setup()
    ///         has run and one of the components is not constrained
    template <mesh::Field F>
    void fix(std::size_t node_idx, int tag = 0)
    {
        for (std::size_t c = 0; c < F::num_components; ++c) {
            prescribe<F>(node_idx, c, 0.0, tag);
        }
    }

    /// Prescribes the first degrees of freedom of a node, one per value, in the order of its
    /// fields. The constraints on the other degrees of freedom of the node stay.
    ///
    /// \code
    /// model.prescribe(12, {0.0, 0.0, 0.01});                 // u_x, u_y, u_z
    /// model.prescribe(12, {0.0, 0.0, 0.01, 0.0, 0.0, 0.0});  // and the rotations of a frame node
    /// \endcode
    ///
    /// \param node_idx  user id of the node
    /// \param values    from one value to as many as the node has degrees of freedom, [L] for
    ///                  translations and [rad] for rotations
    /// \throws fall_n::Error of kind usage when the node has fewer degrees of freedom than values,
    ///         when there is no value, and as prescribe(node_idx, local_dof, value)
    void prescribe(std::size_t node_idx, std::span<const double> values)
    {
        if (!has_node(node_idx)) {
            return;
        }
        const std::size_t count = map_.num_dofs(node_idx);
        if (values.empty() || values.size() > count) {
            throw Error{
                ErrorKind::usage,
                std::format("fall_n::Model::prescribe: node {} has {} unknowns and the call "
                            "gives {} values; give from 1 to {}",
                            node_idx, count, values.size(), count)};
        }
        for (std::size_t c = 0; c < values.size(); ++c) {
            require_constrained("prescribe", node_idx, c);
        }
        for (std::size_t c = 0; c < values.size(); ++c) {
            store_constraint(node_idx, static_cast<PetscInt>(c), values[c]);
        }
    }

    /// Prescribes the first degrees of freedom of a node from a braced list; see the overload
    /// that takes a span.
    void prescribe(std::size_t node_idx, std::initializer_list<double> values)
    {
        prescribe(node_idx, std::span<const double>{values.begin(), values.size()});
    }

    /// Prescribes every component of one field of a node, and leaves its other fields as they
    /// are. A number of values other than F::num_components does not compile.
    ///
    /// \code
    /// model.prescribe<elem::Displacement<3>>(12, {0.0, 0.0, 0.01});
    /// \endcode
    ///
    /// \tparam F         the field, a model of mesh::Field
    /// \param node_idx   user id of the node
    /// \param values     one value per component, in the unit of the field: a braced list or an
    ///                   array
    /// \param tag        tag of the field, such as the id of a crack plane
    /// \throws fall_n::Error of kind usage when the node does not carry the field, and as
    ///         prescribe(node_idx, local_dof, value)
    template <mesh::Field F, std::size_t count>
        requires(count == F::num_components)
    void prescribe(std::size_t node_idx, const double (&values)[count], int tag = 0)
    {
        prescribe<F>(node_idx, std::to_array(values), tag);
    }

    /// Prescribes every component of one field of a node from a std::array; see the overload
    /// that takes a braced list.
    template <mesh::Field F, std::size_t count>
        requires(count == F::num_components)
    void prescribe(std::size_t node_idx, const std::array<double, count>& values, int tag = 0)
    {
        for (std::size_t c = 0; c < count; ++c) {
            prescribe<F>(node_idx, c, values[c], tag);
        }
    }

    // Constraints on every node that a predicate accepts: any callable on const Node<dim>&
    // that returns bool. bc/selector.hh provides planes, boxes, spheres, id lists and their
    // combinations. Like the overloads above, they constrain degrees of freedom before
    // setup() and throw fall_n::Error of kind usage after it unless only values change; the nodes
    // before the one that throws keep their new constraints. The constraint on Predicate keeps
    // these templates out of overload resolution when the first argument is a node id.

    /// Prescribes one degree of freedom of every node that the predicate accepts; with the
    /// default value 0 it fixes it.
    ///
    /// \param where      predicate on const Node<dim>&, called once per node
    /// \param local_dof  index of the degree of freedom within each node
    /// \param value      prescribed value, [L] for a translation, [rad] for a rotation
    template <typename Predicate>
        requires std::predicate<Predicate&, const fall_n::Node<dim>&>
    void prescribe(Predicate&& where, std::size_t local_dof, double value = 0.0)
    {
        for (const auto& node : nodes()) {
            if (where(node)) {
                prescribe(node.id(), local_dof, value);
            }
        }
    }

    /// Fixes every degree of freedom of every node that the predicate accepts, as fix(node)
    /// does: the translations and, on frame and shell nodes, the rotations.
    ///
    /// \code
    /// model.fix(fall_n::bc::OnPlane{.axis = 0, .at = 0.0});  // clamp the plane x = 0
    /// \endcode
    ///
    /// \param where  predicate on const Node<dim>&, called once per node
    template <typename Predicate>
        requires std::predicate<Predicate&, const fall_n::Node<dim>&>
    void fix(Predicate&& where)
    {
        for (const auto& node : nodes()) {
            if (where(node)) {
                fix(node.id());
            }
        }
    }

    /// Fixes every component of one field on every node that the predicate accepts and that
    /// carries the field.
    ///
    /// \code
    /// model.fix<elem::Displacement<3>>(fall_n::bc::OnPlane{.axis = 2, .at = 0.0});
    /// \endcode
    ///
    /// \tparam F     the field, a model of mesh::Field
    /// \param where  predicate on const Node<dim>&, called once per node
    /// \param tag    tag of the field, such as the id of a crack plane
    template <mesh::Field F, typename Predicate>
        requires std::predicate<Predicate&, const fall_n::Node<dim>&>
    void fix(Predicate&& where, int tag = 0)
    {
        for (const auto& node : nodes()) {
            if (where(node) && node.template has<F>(tag)) {
                fix<F>(node.id(), tag);
            }
        }
    }

    /// Prescribes the first degrees of freedom of every node that the predicate accepts, one per
    /// value, as prescribe(node, values) does.
    ///
    /// \param where   predicate on const Node<dim>&, called once per node
    /// \param values  from one value to as many as each accepted node has degrees of freedom
    template <typename Predicate>
        requires std::predicate<Predicate&, const fall_n::Node<dim>&>
    void prescribe(Predicate&& where, std::span<const double> values)
    {
        for (const auto& node : nodes()) {
            if (where(node)) {
                prescribe(node.id(), values);
            }
        }
    }

    /// Prescribes the first degrees of freedom of every node that the predicate accepts from a
    /// braced list; see the overload that takes a span.
    template <typename Predicate>
        requires std::predicate<Predicate&, const fall_n::Node<dim>&>
    void prescribe(Predicate&& where, std::initializer_list<double> values)
    {
        prescribe(where, std::span<const double>{values.begin(), values.size()});
    }

    /// Prescribes every component of one field on every node that the predicate accepts and that
    /// carries the field. A number of values other than F::num_components does not compile.
    ///
    /// \code
    /// const fall_n::bc::OnPlane top{.axis = 2, .at = 3.0};
    /// model.prescribe<elem::Displacement<3>>(top, {0.0, 0.0, 0.01});
    /// \endcode
    ///
    /// \tparam F      the field, a model of mesh::Field
    /// \param where   predicate on const Node<dim>&, called once per node
    /// \param values  one value per component, in the unit of the field
    /// \param tag     tag of the field, such as the id of a crack plane
    template <mesh::Field F, typename Predicate, std::size_t count>
        requires(count == F::num_components) && std::predicate<Predicate&, const fall_n::Node<dim>&>
    void prescribe(Predicate&& where, const double (&values)[count], int tag = 0)
    {
        prescribe<F>(where, std::to_array(values), tag);
    }

    /// Prescribes every component of one field on the nodes that the predicate accepts from a
    /// std::array; see the overload that takes a braced list.
    template <mesh::Field F, typename Predicate, std::size_t count>
        requires(count == F::num_components) && std::predicate<Predicate&, const fall_n::Node<dim>&>
    void prescribe(Predicate&& where, const std::array<double, count>& values, int tag = 0)
    {
        for (const auto& node : nodes()) {
            if (where(node) && node.template has<F>(tag)) {
                prescribe<F>(node.id(), values, tag);
            }
        }
    }

    /// A load case of the model: the handle through which loads enter one of its cases.
    ///
    /// Model::load_case gives it. Its add_load, apply_surface_traction, add_body_force and
    /// add_self_weight are those of the model, and add into the loads of the case. The handle
    /// keeps the address of the model: it is valid while the model lives at that address.
    class LoadCase {
        Model* model_;     ///< model of the case; not owned, never null
        std::size_t slot_; ///< 0 for the default case, k for the k-th named case

        friend Model;
        LoadCase(Model& model, std::size_t slot) noexcept
            : model_{std::addressof(model)}, slot_{slot}
        {
        }

    public:
        /// Name of the case; empty for the default case.
        [[nodiscard]] std::string_view name() const noexcept
        {
            return slot_ == 0 ? std::string_view{}
                              : std::string_view{model_->cases_[slot_ - 1].name};
        }

        /// Loads of the case, a field of the degrees of freedom; null before Model::setup().
        [[nodiscard]] fall_n::petsc::DofField loads() const { return model_->load_vector(slot_); }

        /// Adds a nodal load to the case; see Model::add_load.
        ///
        /// \param node_idx          user id of the node
        /// \param force_components  one component per degree of freedom of the node
        /// \throws fall_n::Error of kind usage when the number of components differs from the DOF
        ///         count of the node
        void add_load(std::size_t node_idx, auto... force_components) const
            requires(std::is_convertible_v<decltype(force_components), PetscScalar> && ...)
        {
            // The external force is formed again on every rank, whichever one has the node.
            model_->force_current_ = false;
            if (!model_->has_node(node_idx)) {
                return;
            }
            const PetscScalar force[] = {static_cast<PetscScalar>(force_components)...};

            if (!model_->is_set_up_) {
                // The map holds the DOF count of every node since the constructor.
                if (sizeof...(force_components) != model_->map_.num_dofs(node_idx))
                    throw Error{ErrorKind::usage,
                                "fall_n::Model::add_load: Force components size mismatch."};

                model_->queued_loads_.emplace_back(QueuedNodalLoad{
                    node_idx, std::vector<PetscScalar>(std::begin(force), std::end(force)), slot_});
                return;
            }

            model_->add_load_now(slot_, node_idx, force);
        }

        /// Adds to the case the consistent nodal forces of a uniform traction on a group of
        /// faces; see Model::apply_surface_traction.
        ///
        /// \param group_name           physical group of the faces
        /// \param traction_components  the dim components of the traction in global axes [F/L²]
        void apply_surface_traction(const std::string& group_name,
                                    auto... traction_components) const
            requires(sizeof...(traction_components) == dim &&
                     (std::is_convertible_v<decltype(traction_components), double> && ...))
        {
            auto surf_elems = model_->domain_->faces(group_name);
            model_->force_current_ = false;
            const bool is_elsewhere =
                model_->domain_->is_distributed() && model_->domain_->has_faces(group_name);
            if (surf_elems.empty() && is_elsewhere) {
                return; // the faces of the group are on other ranks
            }
            if (surf_elems.empty()) {
                util::warning("Model", "No boundary elements found for group '{}'", group_name);
                return;
            }

            const std::array<double, dim> traction = {static_cast<double>(traction_components)...};
            if (!model_->is_set_up_) {
                model_->queued_loads_.emplace_back(QueuedTraction{group_name, traction, slot_});
                return;
            }
            fall_n::bc::apply_traction<dim>(surf_elems, traction, model_->map_,
                                            model_->load_vector(slot_));
        }

        /// Adds to the case a uniform force per volume; see Model::add_body_force.
        ///
        /// \param components  the dim components of the force in global axes [F/L³]
        void add_body_force(auto... components) const
            requires(elem::BodyLoadable<element_type> && sizeof...(components) == dim &&
                     (std::is_convertible_v<decltype(components), double> && ...))
        {
            model_->add_volume_load(
                QueuedBodyForce{{static_cast<double>(components)...}, false, slot_});
        }

        /// Adds to the case the weight of the elements; see Model::add_self_weight.
        ///
        /// \param gravity  the dim components of the acceleration in global axes [L/T²]
        /// \throws fall_n::Error of kind usage when no element has a density
        void add_self_weight(auto... gravity) const
            requires(elem::BodyLoadable<element_type> && sizeof...(gravity) == dim &&
                     (std::is_convertible_v<decltype(gravity), double> && ...))
        {
            model_->add_volume_load(
                QueuedBodyForce{{static_cast<double>(gravity)...}, true, slot_});
        }
    };

    /// Adds a nodal load into loads(), one component per degree of freedom of the node.
    ///
    /// The components add (ADD_VALUES) to what the vector holds, so loads on one node sum.
    /// After setup() the load enters loads() at once and the vector is assembled. Before it
    /// the load waits, and setup() adds the waiting loads in call order, so loads() holds the
    /// sum that the same calls made after setup() give.
    ///
    /// \param node_idx          user id of the node
    /// \param force_components  one value per degree of freedom of the node, in its order:
    ///                          forces [F] at translations, moments [F·L] at rotations
    /// \throws fall_n::Error of kind usage when the number of components differs from the DOF count
    ///         of the node
    void add_load(std::size_t node_idx, auto... force_components)
        requires(std::is_convertible_v<decltype(force_components), PetscScalar> && ...)
    {
        LoadCase{*this, 0}.add_load(node_idx, force_components...);
    }

    /// Adds into loads() the consistent nodal forces of a uniform traction t̄ on a group of
    /// boundary faces, f_a = ∫_Γ N_a t̄ dA [Hughes2000_FEMlinearStaticDynamic].
    ///
    /// It calls bc::apply_traction on Domain::faces(group_name), which integrates with the rule
    /// of each face, adds the forces at the translations of its nodes and assembles the vector.
    /// A group that does not exist or has no faces logs a warning (util::Level::warning) and
    /// adds nothing. After setup() the forces enter loads() at once. Before it the traction
    /// waits with the nodal loads of add_load, and setup() adds it in call order to the faces
    /// that the group holds then, so loads() holds the sum that the same calls made after
    /// setup() give.
    ///
    /// \param group_name           physical group of the faces, as in the mesh file ("Load",
    ///                             for example)
    /// \param traction_components  the dim components of t̄ in global axes, [F/L²] on a
    ///                             surface and [F/L] on a line
    void apply_surface_traction(const std::string& group_name, auto... traction_components)
        requires(sizeof...(traction_components) == dim &&
                 (std::is_convertible_v<decltype(traction_components), double> && ...))
    {
        LoadCase{*this, 0}.apply_surface_traction(group_name, traction_components...);
    }

    /// Adds into loads() the consistent nodal forces of a uniform force per volume b on every
    /// element, f_a = ∫ N_a b dV [Hughes2000_FEMlinearStaticDynamic].
    ///
    /// The volume is that of the reference configuration, with the area of the section of a
    /// bar or of a beam and the thickness of a shell, so the force does not follow a finite
    /// deformation. The member exists for an element type that takes a body force
    /// (elem::BodyLoadable). Before setup() the force waits with the other loads, and enters
    /// in call order.
    ///
    /// \param components  the dim components of b in global axes [F/L³]
    /// \throws fall_n::Error of kind usage when a type-erased element holds one that takes no
    ///         body force, or a section reports no area or no thickness; at setup() when the
    ///         force waited for it
    void add_body_force(auto... components)
        requires(elem::BodyLoadable<element_type> && sizeof...(components) == dim &&
                 (std::is_convertible_v<decltype(components), double> && ...))
    {
        LoadCase{*this, 0}.add_body_force(components...);
    }

    /// Adds into loads() the weight of the elements in a field of gravity g: the body force
    /// b = ρ g with the density ρ of each element, see add_body_force.
    ///
    /// An element without a density has no weight. The densities are read when the forces enter
    /// loads(): at once after setup(), and at setup() for a call before it. A later
    /// set_density does not change them.
    ///
    /// \param gravity  the dim components of g in global axes [L/T²], (0, 0, −9.81) for a
    ///                 vertical z axis in SI
    /// \throws fall_n::Error of kind usage when no element has a density, and as
    ///         add_body_force
    void add_self_weight(auto... gravity)
        requires(elem::BodyLoadable<element_type> && sizeof...(gravity) == dim &&
                 (std::is_convertible_v<decltype(gravity), double> && ...))
    {
        LoadCase{*this, 0}.add_self_weight(gravity...);
    }

    /// Copy of the solved state without PETSc handles: nodal displacements and the stress and
    /// strain of every integration point.
    ///
    /// For every node it copies the first dim entries of displacement() at its degrees of
    /// freedom. When element_type gives its material points it copies, for every one of them,
    /// its strain at displacement() and a stress: the one the element reports through
    /// reported_stress when it has it (the updated Lagrangian continuum reports σ in the
    /// current configuration), otherwise the material response at that strain. A model of
    /// fall_n::Element<dim> reads the same values through Element::point_snapshots, for every
    /// element whose held type has material points. Between setup() and the first solve the
    /// displacement is zero.
    ///
    /// \return the state; its element list is empty for elements without material points
    /// \throws fall_n::Error of kind usage before setup(), which creates displacement()
    [[nodiscard]] ModelState<dim> snapshot() const
    {
        if (!is_set_up_) {
            throw Error{ErrorKind::usage,
                        "fall_n::Model::snapshot: called before setup(), which creates "
                        "displacement(); call setup() first"};
        }

        ModelState<dim> state;

        // Nodal displacements.
        const PetscScalar* u_arr;
        FALL_N_PETSC_CHECK(VecGetArrayRead(slots_.front(), &u_arr));

        state.nodes.reserve(domain_->num_nodes());
        for (const auto& node : nodes()) {
            typename ModelState<dim>::NodeValues nd;
            nd.node = node.id();
            const mesh::DofRange dofs = node.dofs();
            for (std::size_t d = 0; d < dim && d < dofs.size(); ++d)
                nd.displacement[d] = u_arr[dofs[static_cast<PetscInt>(d)]];
            state.nodes.push_back(nd);
        }

        FALL_N_PETSC_CHECK(VecRestoreArrayRead(slots_.front(), &u_arr));

        // Stress and strain at the material points.
        if constexpr (elem::MaterialPointed<const element_type>) {
            state.elements.reserve(elements_.size());
            for (std::size_t e = 0; e < elements_.size(); ++e) {
                typename ModelState<dim>::ElementValues ed;
                ed.element = e;
                const auto& mps = elem::hosted_points(elements_[e], displacement());
                ed.points.reserve(mps.size());
                // Elements that know their reported stress (the updated Lagrangian
                // continuum reports σ from the current configuration) read it from the
                // element displacements; the others evaluate the law at the strain of the point.
                constexpr bool reports = elem::StressReporting<const element_type>;
                Eigen::VectorXd u_e;
                if constexpr (reports)
                    u_e = elements_[e].reported_stress_input(displacement());
                std::size_t gp = 0;
                for (const auto& mp : mps) {
                    typename ModelState<dim>::PointValues gpd;
                    const auto& strain_state = mp.strain();
                    // Copy the strain in Voigt order; num_components is a compile-time
                    // constant.
                    constexpr std::size_t nc =
                        std::remove_cvref_t<decltype(strain_state)>::num_components;
                    for (std::size_t v = 0; v < ModelState<dim>::num_components && v < nc; ++v)
                        gpd.strain[v] = strain_state[v];
                    // Copy the stress.
                    auto copy_stress = [&gpd](const auto& stress) {
                        constexpr std::size_t sc =
                            std::remove_cvref_t<decltype(stress)>::num_components;
                        for (std::size_t v = 0; v < ModelState<dim>::num_components && v < sc; ++v)
                            gpd.stress[v] = stress[v];
                    };
                    if constexpr (reports)
                        copy_stress(elements_[e].reported_stress(gp, u_e));
                    else
                        copy_stress(mp.stress(strain_state));
                    ++gp;
                    ed.points.push_back(gpd);
                }
                state.elements.push_back(std::move(ed));
            }
        } else if constexpr (fall_n::elem::detail::SnapshotReporting<const element_type>) {
            // A type-erased handle gives the same values in the three-dimensional Voigt order,
            // where a plane point keeps its shear in entry 5.
            for (std::size_t e = 0; e < elements_.size(); ++e) {
                const auto snaps = elements_[e].point_snapshots(displacement());
                if (snaps.empty())
                    continue;
                typename ModelState<dim>::ElementValues ed;
                ed.element = e;
                ed.points.reserve(snaps.size());
                for (const auto& snap : snaps) {
                    typename ModelState<dim>::PointValues gpd;
                    for (std::size_t v = 0; v < ModelState<dim>::num_components; ++v) {
                        const auto entry =
                            (dim == 2 && v == 2) ? Eigen::Index{5} : static_cast<Eigen::Index>(v);
                        gpd.strain[v] = snap.strain[entry];
                        gpd.stress[v] = snap.stress[entry];
                    }
                    ed.points.push_back(gpd);
                }
                state.elements.push_back(std::move(ed));
            }
        }

        return state;
    }

    /// Number of constrained degrees of freedom, fixed or prescribed, over the nodes of this
    /// rank. Before setup() it also counts indices that setup() will drop.
    [[nodiscard]] std::size_t num_constraints() const noexcept
    {
        std::size_t n = 0;
        for (const auto& [node, info] : constraints_)
            n += info.first.size();
        return n;
    }

    /// True when at least one degree of freedom of the node is fixed or prescribed.
    ///
    /// \param node_idx  user id of the node
    [[nodiscard]] bool is_constrained(std::size_t node_idx) const
    {
        static_cast<void>(map_.plex_id(node_idx));
        return constraints_.contains(node_idx);
    }

    /// True when the given degree of freedom of the node is fixed or prescribed.
    ///
    /// \param node_idx   user id of the node
    /// \param local_dof  index of the degree of freedom within the node
    [[nodiscard]] bool is_constrained(std::size_t node_idx, std::size_t local_dof) const
    {
        static_cast<void>(map_.plex_id(node_idx));
        auto it = constraints_.find(node_idx);
        if (it == constraints_.end())
            return false;
        auto dof = static_cast<PetscInt>(local_dof);
        return std::binary_search(it->second.first.begin(), it->second.first.end(), dof);
    }

    /// Prescribed value of a degree of freedom as the constraints hold it, [L] or [rad]; 0 for
    /// a free or fixed one.
    ///
    /// \param node_idx   user id of the node
    /// \param local_dof  index of the degree of freedom within the node
    [[nodiscard]] double prescribed_value(std::size_t node_idx, std::size_t local_dof) const
    {
        static_cast<void>(map_.plex_id(node_idx));
        auto it = constraints_.find(node_idx);
        if (it == constraints_.end())
            return 0.0;
        const auto& [dof_indices, values] = it->second;
        auto dof = static_cast<PetscInt>(local_dof);
        auto dit = std::lower_bound(dof_indices.begin(), dof_indices.end(), dof);
        if (dit != dof_indices.end() && *dit == dof) {
            auto idx = static_cast<std::size_t>(std::distance(dof_indices.begin(), dit));
            return static_cast<double>(values[idx]);
        }
        return 0.0;
    }

    /// Adds the stiffness K_e of every element, and the linear stiffness of every term, into K.
    ///
    /// It does not zero the matrix and does not assemble it, as add_K_T and as a term:
    /// assemble_K does both, and delivers the finished K.
    ///
    /// \param K  matrix with the layout of the DM of the model; not owned
    void add_K(Mat K)
    {
        for_each_element([&](auto& element, std::size_t /*e*/) { element.add_K(K); });
        for (auto& term : terms_)
            term.add_K(K);
    }

    /// Adds the internal force of every element and of every term at u_local into f_local.
    ///
    /// f_int(u) = Σ_e f_e(u_e) + Σ_τ f_τ(u). When the element type offers the local kernel
    /// (elem::KernelEvaluating), the elements are evaluated in three passes: their
    /// displacements u_e are gathered one after the other, the forces f_e = internal_force(u_e)
    /// are evaluated in parallel (util::parallel_for), and they are added into f_local one after
    /// the other, in assembly_order(). The sum is the same for any number of threads. An element
    /// without the kernel, which a type-erased handle may hold, is added through its
    /// add_internal_force in the last pass. The terms follow the elements, in the order of
    /// add_term. The evaluation writes the trial state of the elements and of the terms and
    /// never their committed state.
    ///
    /// The function adds with ADD_VALUES and assembles nothing: it does not zero f_local, and
    /// the caller scatters it to a global vector. With commit and revert, add_K and add_K_T it
    /// makes Model an elem::ResidualTerm: the model is the sum of its terms.
    ///
    /// \param u_local  local displacement vector of the DM, prescribed values included; borrowed
    /// \param f_local  local force vector of the DM; the model adds into it
    /// \throws DomainError or any other exception of an element or a term, raised again on the
    ///         calling thread after the parallel pass
    void add_internal_force(fall_n::petsc::DofField u_local, fall_n::petsc::DofField f_local)
    {
        if constexpr (elem::KernelEvaluating<element_type>) {
            kernel_f_.resize(elements_.size());
            evaluate_kernels(u_local, [this](auto& element, std::size_t e) {
                kernel_f_[e] = element.internal_force(kernel_u_[e]);
            });

            for_each_element([&](auto& element, std::size_t e) {
                if (!elem::evaluates_kernel(element)) {
                    element.add_internal_force(u_local, f_local);
                    return;
                }
                const auto& dofs = element.dofs();
                FALL_N_PETSC_CHECK(VecSetValues(f_local, static_cast<PetscInt>(dofs.size()),
                                                dofs.data(), kernel_f_[e].data(), ADD_VALUES));
            });
        } else {
            // Element types without the local kernel: one element after the other.
            for_each_element([&](auto& element, std::size_t /*e*/) {
                element.add_internal_force(u_local, f_local);
            });
        }

        for (auto& term : terms_) {
            term.add_internal_force(u_local, f_local);
        }
    }

    /// Adds the tangent stiffness of every element and of every term at u_local into K.
    ///
    /// K_T(u) = Σ_e K_T,e(u_e) + Σ_τ ∂f_τ/∂u, in the three passes of add_internal_force: gather
    /// one after the other, K_T,e = K_T(u_e) in parallel, and the sum into K in assembly_order().
    /// The terms follow the elements. The function does not zero K and does not assemble it:
    /// the caller does, after it has added what else its Jacobian holds.
    ///
    /// \param u_local  local displacement vector of the DM, prescribed values included; borrowed
    /// \param K        matrix with the layout of the DM of the model; not owned
    /// \throws DomainError or any other exception of an element or a term
    void add_K_T(fall_n::petsc::DofField u_local, Mat K)
    {
        if constexpr (elem::KernelEvaluating<element_type>) {
            kernel_K_.resize(elements_.size());
            evaluate_kernels(u_local, [this](auto& element, std::size_t e) {
                kernel_K_[e] = element.K_T(kernel_u_[e]);
            });

            for_each_element([&](auto& element, std::size_t e) {
                if (!elem::evaluates_kernel(element)) {
                    element.add_K_T(u_local, K);
                    return;
                }
                const auto& dofs = element.dofs();
                FALL_N_PETSC_CHECK(petsc::add_matrix(K, dofs, kernel_K_[e]));
            });
        } else {
            for_each_element(
                [&](auto& element, std::size_t /*e*/) { element.add_K_T(u_local, K); });
        }

        for (auto& term : terms_) {
            term.add_K_T(u_local, K);
        }
    }

    /// Adds the internal force of the model at the unknowns u into f, a vector of unknowns.
    ///
    /// u becomes the trial displacement of the model (set_trial), the elements and the terms
    /// add their forces at that field, which writes their trial state, and the sum passes to
    /// the unknowns, where the constrained entries drop out. The function does not zero f.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad]; borrowed
    /// \param f  vector of unknowns [F], added to; borrowed
    /// \throws DomainError or any other exception of an element or a term
    void add_internal_force(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns f)
    {
        set_trial(u);
        FALL_N_PETSC_CHECK(VecSet(force_, 0.0));
        petsc::detail::run_on_ranks(
            comm(), [this] { add_internal_force(slots_.back(), fall_n::petsc::DofField{force_}); });
        fall_n::petsc::to_unknowns(map_.dm(), force_, ADD_VALUES, f);
    }

    /// Adds the tangent stiffness of the model at the unknowns u into K.
    ///
    /// u becomes the trial displacement of the model (set_trial) and the elements and the terms
    /// add their tangents at that field. The function does not zero K and does not assemble it.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad]; borrowed
    /// \param K  matrix with the layout of the DM of the model; not owned
    /// \throws DomainError or any other exception of an element or a term
    void add_K_T(fall_n::petsc::Unknowns u, Mat K)
    {
        set_trial(u);
        petsc::detail::run_on_ranks(comm(), [&] { add_K_T(slots_.back(), K); });
    }

    /// Vector in the layout of the unknowns of the model, set to zero.
    ///
    /// One entry per free degree of freedom, the layout of the global vectors of the DM. The
    /// unknowns u live in it, and so do a residual, an increment and an external force.
    ///
    /// \pre setup() has run, so the DM has its section (not checked)
    [[nodiscard]] fall_n::petsc::OwnedUnknowns make_vector() const
    {
        return fall_n::petsc::make_unknowns(map_.dm());
    }

    /// Matrix with the layout of K, K_T and M, not assembled.
    ///
    /// Its nonzero pattern is the union of the blocks that the elements and the terms write: the
    /// lists dofs() of the elements (elem::DofIndexed) and those of the couplings of the terms
    /// (elem::DofCoupling), with the diagonal. K, K_T, M and C share it, so an assembly
    /// allocates nothing. The matrix also takes entries outside the pattern, which a term
    /// without lists writes, at the cost of an allocation each. If an element lists nothing, the
    /// pattern of the elements is the one that the DM derives from the cells of the mesh.
    ///
    /// \pre setup() has run, so the DM has its section (not checked)
    [[nodiscard]] fall_n::petsc::OwnedMat make_matrix() const
    {
        fall_n::petsc::Sparsity pattern{map_.dm()};
        int is_listed = couple_elements(pattern) ? 1 : 0;
        if (domain_->is_distributed()) { // the ranks create one matrix in one way
            MPI_Allreduce(MPI_IN_PLACE, &is_listed, 1, MPI_INT, MPI_MIN, comm());
        }
        if (is_listed == 0) {
            fall_n::petsc::OwnedMat out;
            FALL_N_PETSC_CHECK(DMCreateMatrix(map_.dm(), out.ptr()));
            FALL_N_PETSC_CHECK(MatSetOption(out, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
            return out;
        }
        for (const auto& term : terms_) {
            for (std::size_t i = 0; i < term.num_couplings(); ++i) {
                pattern.couple(term.dofs(i));
            }
        }
        return pattern.make_matrix();
    }

    /// Writes the finished linear stiffness K of the model into K.
    ///
    /// K is zeroed, every element and every term adds its linear stiffness (add_K), and K is
    /// assembled. It is the stiffness of the virgin model at u = 0: no history and no geometric
    /// stiffness enter it.
    ///
    /// \param K  matrix of make_matrix(); not owned
    void assemble_K(Mat K)
    {
        FALL_N_PETSC_CHECK(MatZeroEntries(K));
        petsc::detail::run_on_ranks(comm(), [&] { add_K(K); });
        FALL_N_PETSC_CHECK(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY));
    }

    /// Writes the finished tangent stiffness K_T(u) of the model into K.
    ///
    /// K is zeroed, u becomes the trial displacement of the model (set_trial), every element
    /// and every term adds its tangent at that field (add_K_T), and K is assembled.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad]; borrowed
    /// \param K  matrix of make_matrix(); not owned
    /// \throws DomainError or any other exception of an element or a term. K is then zeroed
    ///         or half filled, and not assembled.
    void assemble_K_T(fall_n::petsc::Unknowns u, Mat K)
    {
        FALL_N_PETSC_CHECK(MatZeroEntries(K));
        add_K_T(u, K);
        FALL_N_PETSC_CHECK(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY));
    }

    /// Sets the trial load factor λ of the model [-].
    ///
    /// The loads of the model, loads(), are its reference force f_ref, and the external force
    /// of a residual is λ f_ref. The load factor is part of the state of the model, in two
    /// slots: this call writes the trial one, a commit accepts it with the displacement and
    /// the history, and a revert returns to the accepted one. A model starts with both at 0.
    /// A control law of a static path calls it (solve::LoadControl sets λ = p).
    ///
    /// This form sets the factor of the default case, the one of the loads added without a
    /// case. The external force Σ λ_c f_c is formed at the next residual, from the loads that
    /// the model holds then.
    ///
    /// \param lambda  load factor λ [-]
    void set_load_factor(double lambda)
    {
        trial_load_factor_ = lambda;
        force_current_ = false;
    }

    /// Sets the trial load factor of the load case `name` [-]; the empty name is the default
    /// case.
    ///
    /// \param name    name of a load case of the model
    /// \param lambda  load factor λ of the case [-]
    /// \throws fall_n::Error of kind usage when the model has no load case of that name
    void set_load_factor(std::string_view name, double lambda)
    {
        const std::size_t slot = find_case("set_load_factor", name);
        if (slot == 0) {
            trial_load_factor_ = lambda;
        } else {
            cases_[slot - 1].trial_factor = lambda;
        }
        force_current_ = false;
    }

    /// Sets the trial load factor of every case of a combination to p times its coefficient,
    /// and leaves the cases that the combination does not name as they are.
    ///
    /// \param combination  load cases of the model with their coefficients
    /// \param p            level of the combination [-], 1 by default
    /// \throws fall_n::Error of kind usage when the combination names a case that the model
    ///         does not have
    void set_load_factors(const fall_n::bc::LoadCombination& combination, double p = 1.0)
    {
        for (const auto& [name, coefficient] : combination.factors) {
            set_load_factor(std::string_view{name}, p * coefficient);
        }
    }

    /// The load case `name` of the model, created when the model has none of that name.
    ///
    /// A model keeps one vector of loads and one load factor per load case, and its external
    /// force is Σ λ_c f_c. The loads added through the model itself (add_load,
    /// apply_surface_traction) enter the default case, which the empty name gives. A case
    /// starts with its two load factors at 0.
    ///
    /// \param name  name of the case; empty for the default case
    /// \return the handle of the case, valid while the model lives at its address. A call that
    ///         only creates the case may drop it
    LoadCase load_case(std::string_view name)
    {
        if (name.empty()) {
            return LoadCase{*this, 0};
        }
        for (std::size_t k = 0; k < cases_.size(); ++k) {
            if (cases_[k].name == name) {
                return LoadCase{*this, k + 1};
            }
        }
        auto& created = cases_.emplace_back();
        created.name = std::string{name};
        if (is_set_up_) {
            created.loads = fall_n::petsc::make_dof_field(map_.dm());
        }
        return LoadCase{*this, cases_.size()};
    }

    /// Names of the load cases created with load_case, in the order of creation. The default
    /// case has no name and is not listed.
    [[nodiscard]] std::vector<std::string_view> load_cases() const
    {
        std::vector<std::string_view> names;
        names.reserve(cases_.size());
        for (const auto& named : cases_) {
            names.emplace_back(named.name);
        }
        return names;
    }

    /// True when the model has a load case of that name; the empty name is the default case.
    [[nodiscard]] bool has_load_case(std::string_view name) const noexcept
    {
        if (name.empty()) {
            return true;
        }
        for (const auto& named : cases_) {
            if (named.name == name) {
                return true;
            }
        }
        return false;
    }

    /// Accepted load factor of the load case `name` [-].
    ///
    /// \throws fall_n::Error of kind usage when the model has no load case of that name
    [[nodiscard]] double load_factor(std::string_view name) const
    {
        const std::size_t slot = find_case("load_factor", name);
        return slot == 0 ? load_factor_ : cases_[slot - 1].factor;
    }

    /// Trial load factor of the load case `name` [-].
    ///
    /// \throws fall_n::Error of kind usage when the model has no load case of that name
    [[nodiscard]] double trial_load_factor(std::string_view name) const
    {
        const std::size_t slot = find_case("trial_load_factor", name);
        return slot == 0 ? trial_load_factor_ : cases_[slot - 1].trial_factor;
    }

    /// Writes the external force Σ λ_c f_c of the model at its trial load factors into f, a
    /// vector of unknowns.
    ///
    /// It is the force of the load cases alone: the forces of the pattern in time and the base
    /// excitations enter the residual (assemble_residual) and not this vector.
    ///
    /// \param f  vector of unknowns [F], overwritten; borrowed
    void external_force(fall_n::petsc::Unknowns f)
    {
        if (!force_current_) {
            form_external_force();
        }
        FALL_N_PETSC_CHECK(VecCopy(external_force_, f));
    }

    /// Accepted load factor λ [-]: the one of the last commit, 0 for a model without one.
    [[nodiscard]] double load_factor() const noexcept { return load_factor_; }

    /// Trial load factor [-]: the one that set_load_factor left, or the accepted one after a
    /// commit or a revert.
    [[nodiscard]] double trial_load_factor() const noexcept { return trial_load_factor_; }

    /// Writes the reference force f_ref of the model into f, a vector of unknowns.
    ///
    /// f_ref is loads() passed to the unknowns: the nodal loads and the surface tractions of
    /// the model on its free degrees of freedom. The external force of a residual is λ f_ref.
    ///
    /// \param f  vector of unknowns [F], overwritten; borrowed
    void reference_force(fall_n::petsc::Unknowns f) const
    {
        FALL_N_PETSC_CHECK(VecSet(f, 0.0));
        fall_n::petsc::to_unknowns(map_.dm(), loads_, ADD_VALUES, f);
    }

    /// Writes the finished residual r(u) = f_int(u) − λ f_ref of the model into r, with λ the
    /// trial load factor.
    ///
    /// r is zeroed, u becomes the trial displacement of the model, every element and every
    /// term adds its internal force at that field (add_internal_force), r is assembled and
    /// the external force is subtracted.
    ///
    /// \param u  vector of unknowns of the DM of the model [L], [rad]; borrowed
    /// \param r  vector of unknowns [F], overwritten; borrowed
    /// \throws DomainError or any other exception of an element or a term
    void assemble_residual(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns r)
    {
        if (!force_current_) {
            form_external_force();
        }
        FALL_N_PETSC_CHECK(VecSet(r, 0.0));
        add_internal_force(u, r);
        FALL_N_PETSC_CHECK(VecAssemblyBegin(r));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(r));
        FALL_N_PETSC_CHECK(VecAXPY(r, -1.0, external_force_));

        // The actions in time: the forces of the callable or of the pattern at the trial time.
        const bool pattern_forces = pattern_ && !pattern_->loads().empty();
        if (force_function_ || pattern_forces) {
            if (!action_force_) {
                action_force_ = make_vector();
            }
            FALL_N_PETSC_CHECK(VecSet(action_force_, 0.0));
            if (force_function_) {
                force_function_(trial_time_, action_force_);
            } else {
                fall_n::petsc::DMLocalVector f_lease{map_.dm()};
                const fall_n::petsc::DofField f_local = f_lease;
                pattern_->evaluate_forces(trial_time_, f_local, *this);
                fall_n::petsc::to_unknowns(map_.dm(), f_local, ADD_VALUES, action_force_);
            }
            FALL_N_PETSC_CHECK(VecAXPY(r, -1.0, action_force_));
        }

        // The base excitations: the load −a_g(t) M ĝ, on the left side.
        for (const auto& excitation : excitations_) {
            if (!excitation.influence) {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::Model::assemble_residual: the pattern has a base excitation and "
                    "prepare_excitation(M) has not run; an analysis with a mass matrix "
                    "calls it"};
            }
            const double a_g = excitation.acceleration(trial_time_);
            FALL_N_PETSC_CHECK(VecAXPY(r, a_g, excitation.influence));
        }

        // The imposed motion: M_fc ü_D + C_fc u̇_D, on the left side.
        if (motion_.mass) {
            evaluate_motion();
            DM dm = map_.dm();
            fall_n::petsc::DMLocalVector lease{dm};
            const fall_n::petsc::DofField drag = lease;
            FALL_N_PETSC_CHECK(MatMult(motion_.mass.get(), motion_.acceleration.get(), drag));
            if (motion_.damping) {
                FALL_N_PETSC_CHECK(
                    MatMultAdd(motion_.damping.get(), motion_.velocity.get(), drag, drag));
            }
            fall_n::petsc::to_unknowns(dm, drag, ADD_VALUES, r);
        }
    }

    /// Sets the pattern of the actions in time of the model: loads with a history, prescribed
    /// values and uniform base excitations.
    ///
    /// The model keeps a copy. A pattern with loads replaces the force of
    /// set_force_function, and one with prescribed values replaces set_prescribed_function, so
    /// the last one set is the one evaluated. A second pattern replaces the first, its
    /// excitations included. The influence vectors of the excitations are built by
    /// prepare_excitation.
    ///
    /// \param pattern  the pattern; copied
    void set_pattern(fall_n::bc::Pattern<dim> pattern)
    {
        if (!pattern.loads().empty()) {
            force_function_ = {};
        }
        if (pattern.has_prescribed()) {
            prescribed_function_ = {};
        }
        excitations_.clear();
        for (const auto& excitation : pattern.excitations()) {
            excitations_.push_back({excitation.axis, excitation.acceleration, {}});
        }
        pattern_ = std::move(pattern);
    }

    /// Writes the initial state of the actions of the model into u and v, two vectors of
    /// unknowns: the displacement and the velocity of the initial conditions of its pattern,
    /// and zero at every other degree of freedom.
    ///
    /// The values are written in fields of the degrees of freedom and passed to the unknowns,
    /// so a value at a constrained degree of freedom drops out. A dynamic analysis calls it
    /// in its setup for the vectors that the program did not set.
    ///
    /// \param u  initial displacement [L], [rad], overwritten; borrowed
    /// \param v  initial velocity [L/T], [rad/T], overwritten; borrowed
    /// \pre setup() has run (not checked)
    void initial_state(fall_n::petsc::Unknowns u, fall_n::petsc::Unknowns v)
    {
        FALL_N_PETSC_CHECK(VecSet(u, 0.0));
        FALL_N_PETSC_CHECK(VecSet(v, 0.0));
        if (!pattern_ || pattern_->initial_conditions().empty()) {
            return;
        }
        DM dm = map_.dm();
        fall_n::petsc::DMLocalVector u_lease{dm};
        fall_n::petsc::DMLocalVector v_lease{dm};
        const fall_n::petsc::DofField u_local = u_lease;
        const fall_n::petsc::DofField v_local = v_lease;
        FALL_N_PETSC_CHECK(VecSet(u_local, 0.0));
        FALL_N_PETSC_CHECK(VecSet(v_local, 0.0));
        pattern_->fill_initial(u_local, v_local, *this);
        fall_n::petsc::to_unknowns(dm, u_local, INSERT_VALUES, u);
        fall_n::petsc::to_unknowns(dm, v_local, INSERT_VALUES, v);
    }

    /// Sets the external force in time by a callable; an empty one removes it.
    ///
    /// It replaces the loads of the pattern as the force that assemble_residual subtracts.
    ///
    /// \param function  function(t, f) that adds f_ext(t) [F] into f, a zeroed vector of unknowns
    void set_force_function(std::function<void(double t, fall_n::petsc::Unknowns f)> function)
    {
        force_function_ = std::move(function);
    }

    /// Sets the prescribed values in time by a callable; an empty one removes it.
    ///
    /// It replaces the prescribed values of the pattern as what set_time evaluates.
    ///
    /// \param function  function(t) that writes u_D(t) into prescribed()
    void set_prescribed_function(std::function<void(double t)> function)
    {
        prescribed_function_ = std::move(function);
    }

    /// Sets the trial time t of the actions of the model [T] and evaluates its prescribed
    /// values at it.
    ///
    /// The time is part of the state of the model, in two slots as the load factor: this call
    /// writes the trial one, a commit accepts it, and a revert returns to the accepted one and
    /// evaluates the prescribed values at it. The forces of the pattern and the base
    /// excitations are evaluated at the trial time by assemble_residual. An analysis calls it
    /// before it evaluates the model and before it commits a step.
    ///
    /// \param t  time [T], or the pseudo-time of a static path [-]
    void set_time(double t)
    {
        trial_time_ = t;
        if (prescribed_function_) {
            prescribed_function_(t);
        } else if (pattern_ && pattern_->has_prescribed()) {
            pattern_->evaluate_prescribed(t, prescribed_, *this);
        }
    }

    /// Sets the trial time t as set_time(t), and the step with which the model derives the
    /// velocity and the acceleration of a prescribed value that comes without them.
    ///
    /// \param t     time [T]
    /// \param step  step of the central differences [T], the time step of the analysis
    void set_time(double t, double step)
    {
        rate_step_ = step;
        set_time(t);
    }

    /// Accepted time of the actions [T]: the one of the last commit, 0 for a model without one.
    [[nodiscard]] double time() const noexcept { return time_; }

    /// Trial time of the actions [T]: the one that set_time left, or the accepted one after a
    /// commit or a revert.
    [[nodiscard]] double trial_time() const noexcept { return trial_time_; }

    /// Writes the unit rigid translation ĝ along a global axis into g, a vector of unknowns: 1
    /// at the degree of freedom `axis` of every node that has more than `axis` degrees of
    /// freedom, and 0 elsewhere.
    ///
    /// \param axis  global axis, 0 to dim − 1
    /// \param g     vector of unknowns [-], overwritten; borrowed
    /// \pre setup() has run (not checked)
    /// \throws fall_n::Error of kind usage when axis is not below dim
    void rigid_translation(std::size_t axis, fall_n::petsc::Unknowns g) const
    {
        if (axis >= dim) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::Model::rigid_translation: axis {} of a model in {} "
                                    "dimensions",
                                    axis, dim)};
        }
        DM dm = map_.dm();
        fall_n::petsc::DMLocalVector lease{dm};
        const fall_n::petsc::DofField g_local = lease;
        write_translation(axis, g_local);
        FALL_N_PETSC_CHECK(VecSet(g, 0.0));
        fall_n::petsc::to_unknowns(dm, g_local, INSERT_VALUES, g);
    }

    /// The rigid motions of the model as vectors of unknowns: a unit translation per axis, then
    /// the unit rotations about the center of the nodes, one in the plane and three in space.
    ///
    /// A motion moves every node as if nothing held it, so the supports show only in the
    /// unknowns that they take away. The rotations of the nodes of a frame or a shell turn with
    /// it. The motions of a structure with a single straight line of nodes are not independent.
    /// An analysis with algebraic multigrid asks for them (solve::RigidMotionListing).
    ///
    /// \return dim translations and the rotations, each a new vector [-], [L] in the
    ///         displacements of a rotation. Their block size is the number of unknowns of a node
    ///         when every node has the same number, and 1 otherwise
    /// \pre setup() has run (not checked). Every rank calls it
    [[nodiscard]] std::vector<fall_n::petsc::OwnedUnknowns> rigid_motions() const
    {
        std::vector<fall_n::petsc::OwnedUnknowns> out;
        for (std::size_t axis = 0; axis < dim; ++axis) {
            rigid_translation(axis, out.emplace_back(make_vector()));
        }
        if constexpr (dim == 2 || dim == 3) {
            DM dm = map_.dm();
            const std::array<double, dim> c = center();
            constexpr std::size_t num_turns = dim == 2 ? 1 : 3;
            for (std::size_t turn = 0; turn < num_turns; ++turn) {
                const std::size_t i = dim == 2 ? 0 : (turn + 1) % 3;
                const std::size_t j = dim == 2 ? 1 : (turn + 2) % 3;
                fall_n::petsc::DMLocalVector lease{dm};
                const fall_n::petsc::DofField g_local = lease;
                write_rotation(i, j, turn, c, g_local);
                fall_n::petsc::to_unknowns(dm, g_local, INSERT_VALUES,
                                           out.emplace_back(make_vector()));
            }
        }
        const PetscInt block = node_block();
        if (block > 1) {
            for (const auto& motion : out) {
                FALL_N_PETSC_CHECK(VecSetBlockSize(motion, block));
            }
        }
        return out;
    }

    /// Builds the influence vector of every base excitation of the pattern, and what the
    /// imposed values in time need, from the mass matrix that the caller assembled.
    ///
    /// The influence vector is M ĝ over the unknowns, with ĝ the rigid translation along the
    /// axis of the excitation (rigid_translation), plus M_fc ĝ_c: the supports move with the
    /// base, and a consistent mass couples them with the unknowns next to them. The second part
    /// comes from the masses of the elements, and a lumped mass has none. An analysis lends its
    /// M once it has assembled it, and again when the mass changes. Without excitations and
    /// without values in time the call does nothing.
    ///
    /// \param M  assembled mass matrix of the model (assemble_M); borrowed for the call
    void prepare_excitation(Mat M)
    {
        build_motion(M);
        for (auto& excitation : excitations_) {
            const fall_n::petsc::OwnedUnknowns g = make_vector();
            rigid_translation(excitation.axis, g);
            excitation.influence = make_vector();
            FALL_N_PETSC_CHECK(MatMult(M, g, excitation.influence));
            if (motion_.mass) {
                add_base_mass(excitation.axis, excitation.influence);
            }
        }
        if (!moves_in_time()) {
            motion_ = {};
        }
    }

    /// Sets the physical damping of the model; an empty callable removes it.
    ///
    /// \param damping  damping(M, K_0, C) that writes the damping matrix C from the mass M and
    ///                 the initial stiffness K_0, for example a solve::Rayleigh
    void set_damping(std::function<void(Mat M, Mat K_0, Mat C)> damping)
    {
        damping_ = std::move(damping);
    }

    /// True when the model has a physical damping (set_damping with a callable).
    [[nodiscard]] bool has_damping() const noexcept { return static_cast<bool>(damping_); }

    /// True when the load cases are the only action of the model: no prescribed value other
    /// than zero, no force in time (a pattern with loads, set_force_function), no base
    /// excitation and no term, which may have a force at zero displacement.
    ///
    /// The residual at zero unknowns is then minus external_force(f), so an analysis that
    /// needs that residual takes the force and does not evaluate the elements, as
    /// LinearAnalysis does. The largest prescribed value is reduced over the communicator of
    /// the DM, so every rank gets the same answer.
    ///
    /// \pre setup() has run (not checked)
    [[nodiscard]] bool load_driven() const
    {
        const bool forced_in_time = force_function_ || (pattern_ && !pattern_->loads().empty());
        if (forced_in_time || !excitations_.empty()) {
            return false;
        }
        // The terms and the prescribed values of this rank may be on no other one.
        PetscReal local_max = 0.0;
        FALL_N_PETSC_CHECK(VecNorm(prescribed_, NORM_INFINITY, &local_max));
        if (!terms_.empty()) {
            local_max = 1.0;
        }
        const PetscReal local_range[2] = {local_max, local_max};
        PetscReal global_range[2] = {0.0, 0.0};
        FALL_N_PETSC_CHECK(PetscGlobalMinMaxReal(
            PetscObjectComm(reinterpret_cast<PetscObject>(map_.dm())), local_range, global_range));
        return !(global_range[1] > 0.0);
    }

    /// Writes the finished damping matrix C of the model into C, from the mass M and the
    /// initial stiffness K_0 that the caller assembled.
    ///
    /// C is zeroed and the damping of set_damping fills it. An analysis that has M and K_0
    /// lends them, so nothing is assembled twice.
    ///
    /// \param M    assembled mass matrix of the model (assemble_M); borrowed
    /// \param K_0  assembled initial stiffness of the model (assemble_K); borrowed
    /// \param C    matrix of make_matrix(); not owned
    /// \throws fall_n::Error of kind usage when the model has no damping (checked)
    void assemble_C(Mat M, Mat K_0, Mat C)
    {
        if (!damping_) {
            throw Error{ErrorKind::usage,
                        "fall_n::Model::assemble_C: the model has no damping; set one with "
                        "set_damping"};
        }
        FALL_N_PETSC_CHECK(MatZeroEntries(C));
        damping_(M, K_0, C);
    }

    /// Writes the finished damping matrix C of the model into C.
    ///
    /// The model assembles a mass matrix and an initial stiffness of its own for the call
    /// and releases them. A caller that has them uses assemble_C(M, K_0, C). The member
    /// exists for an element type that assembles a mass, as assemble_M.
    ///
    /// \param C  matrix of make_matrix(); not owned
    /// \throws fall_n::Error of kind usage when the model has no damping (checked)
    void assemble_C(Mat C)
        requires elem::MassAssembling<element_type>
    {
        const fall_n::petsc::OwnedMat M = make_matrix();
        assemble_M(M);
        const fall_n::petsc::OwnedMat K_0 = make_matrix();
        assemble_K(K_0);
        assemble_C(M, K_0, C);
    }

    /// Registers a residual term that is not an element: a tie between two bodies, a weak
    /// boundary condition, a penalty.
    ///
    /// The model keeps a copy of the term in an elem::Term. From then on add_K,
    /// add_internal_force and add_K_T add its share after the elements, commit and revert reach
    /// it, and a checkpoint keeps its state. A term decides by itself which degrees of freedom
    /// it touches. One that models elem::DofIndexing reads their indices from dof_map(): at
    /// setup(), or in this call when setup() has run. A term may couple degrees of freedom that
    /// no element couples. One that lists them (elem::DofCoupling) has room in the matrices made
    /// after this call (make_matrix), and the entries of the others are allocated one by one.
    ///
    /// \tparam T    term type, a copy-constructible elem::ResidualTerm
    /// \param term  the term; the model keeps it by value
    template <elem::ResidualTerm T>
        requires std::copy_constructible<T>
    void add_term(T term)
    {
        terms_.emplace_back(std::move(term));
        if (is_set_up_) {
            terms_.back().index_dofs(map_);
        }
    }

    /// The terms registered with add_term, in the order of registration.
    [[nodiscard]] std::span<const elem::Term> terms() const noexcept { return terms_; }

    /// Number of terms registered with add_term [-].
    [[nodiscard]] std::size_t num_terms() const noexcept { return terms_.size(); }

    /// Writes the finished mass matrix M = Σ_e M_e of the model into M.
    ///
    /// The member exists for an element type that assembles a mass (elem::MassAssembling).
    /// A model of an element without add_mass does not model solve::MassAssembling, and an
    /// analysis that needs a mass does not compile with it.
    ///
    /// It zeroes M first and assembles it at the end. Each element builds M_e in the form that
    /// its lumping() selects (elem::Lumping::consistent unless set_lumping changed it), so M is
    /// a consistent mass only when every element uses the consistent form. An element with zero
    /// density adds nothing.
    ///
    /// \param M  matrix of make_matrix(); not owned
    /// \pre the densities are set with set_density (not checked)
    void assemble_M(Mat M)
        requires elem::MassAssembling<element_type>
    {
        FALL_N_PETSC_CHECK(MatZeroEntries(M));
        petsc::detail::run_on_ranks(comm(), [&] {
            for_each_element([&](auto& element, std::size_t /*e*/) { element.add_mass(M); });
        });
        FALL_N_PETSC_CHECK(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY));
    }

    /// Writes the finished geometric stiffness K_σ of the model into K: that of the linear
    /// stress of the displacement u, on the reference configuration.
    ///
    /// The member exists for an element type that gives its geometric stiffness
    /// (elem::GeometricAssembling). It zeroes K first and assembles it at the end. u becomes the
    /// trial displacement of the model, with the prescribed values added, and no material
    /// point is evaluated. The terms that are not elements have no share.
    ///
    /// \param u  vector of unknowns [L], [rad]; borrowed
    /// \param K  matrix of make_matrix(); not owned
    /// \throws fall_n::Error of kind usage when a type-erased element holds one without a
    ///         geometric stiffness
    void assemble_K_sigma(fall_n::petsc::Unknowns u, Mat K)
        requires elem::GeometricAssembling<element_type>
    {
        set_trial(u);
        FALL_N_PETSC_CHECK(MatZeroEntries(K));
        petsc::detail::run_on_ranks(comm(), [&] {
            for_each_element([&](auto& element, std::size_t /*e*/) {
                element.add_K_sigma(trial_displacement(), K);
            });
        });
        FALL_N_PETSC_CHECK(MatAssemblyBegin(K, MAT_FINAL_ASSEMBLY));
        FALL_N_PETSC_CHECK(MatAssemblyEnd(K, MAT_FINAL_ASSEMBLY));
    }

    /// Writes the lumped mass of the model into m, a vector of unknowns: one diagonal mass per
    /// unknown, the sum of the lumped masses of the elements.
    ///
    /// The member exists for an element type that lumps its mass (elem::MassLumping), so a
    /// model of another element type does not model solve::MassLumping and an explicit
    /// analysis does not compile with it. Each element adds its diagonal mass into a field of
    /// the degrees of freedom, which is passed to the unknowns. No matrix is formed.
    ///
    /// \param m  vector of unknowns [M], overwritten; borrowed
    /// \pre setup() has run and the densities are set (not checked)
    void lumped_mass(fall_n::petsc::Unknowns m)
        requires elem::MassLumping<element_type>
    {
        DM dm = map_.dm();
        fall_n::petsc::DMLocalVector lease{dm};
        const fall_n::petsc::DofField m_local = lease;
        FALL_N_PETSC_CHECK(VecSet(m_local, 0.0));
        petsc::detail::run_on_ranks(comm(), [&] {
            for_each_element(
                [&](auto& element, std::size_t /*e*/) { element.add_lumped_mass(m_local); });
        });
        FALL_N_PETSC_CHECK(VecAssemblyBegin(m_local));
        FALL_N_PETSC_CHECK(VecAssemblyEnd(m_local));
        FALL_N_PETSC_CHECK(VecSet(m, 0.0));
        fall_n::petsc::to_unknowns(dm, m_local, ADD_VALUES, m);
    }

    /// Sets the mass density ρ [M/L³] of every element that has one.
    void set_density(double rho)
    {
        for (auto&& element : elements_) {
            if constexpr (elem::DensitySettable<element_type>) {
                element.set_density(rho);
            }
        }
    }

    /// Sets the mass density of every element from the physical group of its cell.
    ///
    /// An element whose group is not in the map, or that has no group, gets default_density.
    /// The element type must name the group of its cell (elem::Grouped) for the map to reach
    /// it; for one that does not, such as the type-erased handles, a map with entries is a
    /// usage error, and an empty map sets default_density everywhere.
    ///
    /// \param density_map      group name → ρ [M/L³]
    /// \param default_density  ρ of the other elements [M/L³], 0 by default
    /// \throws fall_n::Error of kind usage when density_map has entries and element_type does
    ///         not model elem::Grouped
    void set_density(const std::map<std::string, double>& density_map, double default_density = 0.0)
    {
        if constexpr (!elem::Grouped<element_type>) {
            if (!density_map.empty()) {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::Model::set_density: the elements of this model do not name the "
                    "physical group of their cell (elem::Grouped), so a density map cannot reach "
                    "them; set the density of each element with its set_density"};
            }
        }
        for (auto&& element : elements_) {
            double rho = default_density;
            if constexpr (elem::Grouped<element_type>) {
                if (element.has_group()) {
                    auto it = density_map.find(element.group());
                    if (it != density_map.end())
                        rho = it->second;
                }
            }
            if constexpr (elem::DensitySettable<element_type>) {
                element.set_density(rho);
            }
        }
    }

    /// Selects the form of the mass matrix of every element (elem::Lumping).
    ///
    /// It is the form of assemble_M. lumped_mass(m) gives the diagonal mass of an explicit
    /// analysis whatever the form. An element with the consistent mass alone keeps it, and a
    /// lumped form then logs one warning through util::warning with the number of such elements,
    /// since the matrix of the model is then diagonal in a part of its unknowns only. Every
    /// element of the library takes a lumped form.
    void set_lumping(elem::Lumping policy)
    {
        std::size_t unchanged = 0;
        for (auto&& element : elements_) {
            if constexpr (elem::LumpingSettable<element_type>) {
                element.set_lumping(policy);
            }
            if constexpr (elem::LumpingReadable<element_type>) {
                unchanged += (element.lumping() != policy) ? 1 : 0;
            } else if constexpr (!elem::LumpingSettable<element_type>) {
                ++unchanged;
            }
        }
        if (elem::is_lumped(policy) && unchanged > 0) {
            util::warning("Model",
                          "set_lumping({}): {} of {} elements have the consistent mass alone and "
                          "keep it",
                          elem::to_string(policy), unchanged, elements_.size());
        }
    }

    /// Selects the inertia that the rotations of beams and shells have in lumped_mass(m)
    /// (elem::RotaryInertia): the one of their sections, the default, or a larger one that keeps
    /// the stable step of an explicit analysis from falling with the thickness.
    ///
    /// Elements without rotations have nothing to choose, and the matrix of assemble_M does not
    /// depend on it. Call it before the setup of the analysis, which reads the mass once.
    void set_rotary_inertia(elem::RotaryInertia policy)
    {
        for (auto&& element : elements_) {
            if constexpr (elem::InertiaSettable<element_type>) {
                element.set_rotary_inertia(policy);
            }
        }
    }

    /// Makes one element_type per cell of the domain, all with the same material, and lays
    /// out the degrees of freedom.
    ///
    /// The elements then declare the fields of their nodes in dof_map().
    ///
    /// \param domain           the domain; the model and the elements keep pointers into it
    /// \param default_mat      material of every element, copied into each
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    Model(fall_n::Domain<dim>& domain, material_type default_mat)
        requires(std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, material_type>)
        : domain_(require_built(domain)), map_(*domain_)
    {
        elements_.reserve(domain_->num_cells());

        // One element per cell, in cell order, all with the same material.
        for (auto& element : domain_->cells()) {
            elements_.emplace_back(element_type{std::addressof(element), default_mat});
        }

        declare_dofs();
    }

    /// Makes one element_type per cell of the domain from a law, wrapped once in a
    /// material_type (Material(L)), and
    /// lays out the degrees of freedom as the first constructor does. It serves a model that
    /// names an element with the default points:
    ///
    /// \code
    /// using SolidModel = Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>>;
    /// SolidModel model{domain, mat::LinearElastic3D{200.0e3, 0.3}};
    /// \endcode
    ///
    /// \tparam L  law type modeling mat::ConstitutiveLaw from which material_type is
    ///            constructible, a law whose space_type is that of the model
    /// \param domain           the domain; the model and the elements keep pointers into it
    /// \param law              law of every element, moved into the material
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    template <mat::ConstitutiveLaw L>
        requires(std::constructible_from<material_type, L> &&
                 std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, material_type>)
    Model(fall_n::Domain<dim>& domain, L law) : Model(domain, material_type{std::move(law)})
    {
    }

    /// Makes one element_type per cell of the domain from a material that makes the points of
    /// the element, and lays out the degrees of freedom as the first constructor does.
    ///
    /// It serves the elements whose points are typed by their law, which a Material does not
    /// make: elem::Continuum<Space, KinematicPolicy, mat::PointBlock<L>> takes a
    /// mat::LawMaterial<L>, with its source and its criteria when it has them.
    ///
    /// \tparam MaterialType  a mat::TypedMaterial other than material_type, from which and a
    ///                       cell element_type is constructible
    /// \param domain           the domain; the model and the elements keep pointers into it
    /// \param material         material of every element, which takes its points from it
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    template <mat::TypedMaterial MaterialType>
        requires(
            !std::same_as<MaterialType, material_type> &&
            std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, const MaterialType&>)
    Model(fall_n::Domain<dim>& domain, const MaterialType& material)
        : Model(domain, elements_of(*require_built(domain), material))
    {
    }

    /// Makes one element_type per cell of the domain from a material and the arguments that the
    /// element takes after its cell and its material, and lays out the degrees of freedom as
    /// the first constructor does.
    ///
    /// It serves the elements that need more than a cell and a material, such as a bar and its
    /// area. The deduction guide of Model gives a model of elem::Truss for a uniaxial material
    /// and an area, and another formulation of the bar names the element type.
    ///
    /// \code
    /// Model dome{domain, steel, 1.0e-3};  // Model<elem::Truss<3>>, one bar per line cell
    /// Model<elem::Truss<3, 2, kin::truss::Corotational>> net{domain, steel, 1.0e-3};
    /// \endcode
    ///
    /// \tparam MaterialType  a mat::TypedMaterial
    /// \tparam Extra         type of the first argument of the element after its material
    /// \tparam Others        types of the arguments that follow it
    /// \param domain    the domain; the model and the elements keep pointers into it
    /// \param material  material of every element, which takes its points from it
    /// \param extra     first argument of every element after its material
    /// \param others    the arguments that follow it
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    template <mat::TypedMaterial MaterialType, class Extra, class... Others>
        requires(std::constructible_from<element_type,
                                         fall_n::mesh::Cell<dim>*,
                                         const MaterialType&,
                                         const Extra&,
                                         const Others&...>)
    Model(fall_n::Domain<dim>& domain,
          const MaterialType& material,
          const Extra& extra,
          const Others&... others)
        : Model(domain, elements_of(*require_built(domain), material, extra, others...))
    {
    }

    /// Makes one element_type per cell of the domain from a law, for an element whose points
    /// are typed by that law, and lays out the degrees of freedom as the first constructor does.
    ///
    /// The law is shared by the points of each element and its response is called without type
    /// erasure. The deduction guide of Model picks this element for a law given without a source.
    ///
    /// \code
    /// Model model{domain, mat::KoBathe3D{30.0}};
    /// // Model<elem::Continuum<mat::Solid3D, kin::SmallStrain, mat::PointBlock<mat::KoBathe3D>>>
    /// \endcode
    ///
    /// \tparam L  a mat::ConstitutiveLaw whose mat::LawMaterial makes the points of element_type.
    ///            One that reads a host context gets its neutral one at every point
    /// \param domain           the domain; the model and the elements keep pointers into it
    /// \param law              law of every element, moved into the material
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    template <mat::detail::PointsLaw<element_type, fall_n::mesh::Cell<dim>*> L>
        requires(!std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, material_type>)
    Model(fall_n::Domain<dim>& domain, L law) : Model(domain, mat::LawMaterial<L>{std::move(law)})
    {
    }

    /// Takes pre-built elements and lays out the degrees of freedom as the first constructor
    /// does.
    ///
    /// For element types not built from (cell, material), such as the handles that
    /// elem::FrameBuilder makes for a FrameModel, or a truss that also takes an area.
    ///
    /// \param domain           the domain; the model keeps a pointer to it
    /// \param pre_built        the elements, moved in; their cells belong to domain (not checked)
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    Model(fall_n::Domain<dim>& domain, container_type pre_built)
        : domain_(require_built(domain)), map_(*domain_), elements_(std::move(pre_built))
    {
        declare_dofs();
    }

    /// Makes one element_type per cell of the domain with the material of the physical group of
    /// the cell, and lays out the degrees of freedom as the first constructor does.
    ///
    /// \code
    /// using SolidModel = Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>>;
    /// std::map<std::string, SolidModel::material_type> materials{
    ///     {"Steel", steel}, {"Concrete", concrete}};
    /// SolidModel model{domain, materials};
    /// \endcode
    ///
    /// No deduction guide covers this constructor, so the model type is written out.
    ///
    /// \param domain           the domain; the model and the elements keep pointers into it
    /// \param material_map     physical group name → material, copied into each element
    /// \param default_mat      material of the cells whose group is not in the map (a cell
    ///                         without a group included); none by default
    /// \throws fall_n::Error of kind usage when the domain is not built (Domain::build)
    /// \throws fall_n::Error of kind input when a cell's group is not in the map and default_mat is
    ///         empty
    Model(fall_n::Domain<dim>& domain,
          const std::map<std::string, material_type>& material_map,
          std::optional<material_type> default_mat = std::nullopt)
        requires(std::constructible_from<element_type, fall_n::mesh::Cell<dim>*, material_type>)
        : domain_(require_built(domain)), map_(*domain_)
    {
        elements_.reserve(domain_->num_cells());

        for (auto& geom : domain_->cells()) {
            const auto& group = geom.group();

            if (auto it = material_map.find(group); it != material_map.end()) {
                elements_.emplace_back(element_type{std::addressof(geom), it->second});
            } else if (default_mat.has_value()) {
                elements_.emplace_back(element_type{std::addressof(geom), *default_mat});
            } else {
                throw Error{ErrorKind::input, "fall_n::Model: no material for physical group '" +
                                                  group + "' and no default material provided."};
            }
        }

        declare_dofs();
    }

    /// No model without a domain.
    Model() = delete;

    /// Releases the DM and the vectors through their petsc::OwnedHandle owners; the
    /// domain is not touched.
    ~Model() = default;
};

/// Model of frame and shell elements behind the type-erased handle, as elem::FrameBuilder makes
/// them.
///
/// It is Model<Element<dim>>, so it also takes solids and bars, and each node has the unknowns
/// that its own elements use. fe2::BeamBridge reads its beams through Element::as.
///
/// \tparam dim  spatial dimension of the model
template <std::size_t dim>
using FrameModel = Model<Element<dim>>;

/// Deduces a model of small-strain continuum elements from a domain and a material of a
/// continuum space with the dimension of the domain.
///
/// \code
/// Model model{domain, steel};  // Model<elem::Continuum<mat::Solid3D, kin::SmallStrain>>
/// \endcode
///
/// Beam and shell spaces are not continuum spaces, so a model of beams or shells names its
/// element type.
///
/// \tparam d  spatial dimension of the domain
/// \tparam S  constitutive space of the material, with S::is_continuum and S::dim == d
template <std::size_t d, typename S>
    requires(S::is_continuum && S::dim == d)
Model(Domain<d>&, const Material<S>&) -> Model<elem::Continuum<S, kin::SmallStrain>>;

/// Deduces a model of small-strain continuum elements whose points are typed by the law, from
/// a domain and a law of a continuum space with the dimension of the domain.
///
/// The elements keep their points in a mat::PointBlock of the law: the points of an element
/// share the law and its response is called without type erasure. A model with several
/// materials, or one that other code names by its element type, takes a Material instead.
///
/// \code
/// Model model{domain, mat::LinearElastic3D{200.0e3, 0.3}};
/// // Model<elem::Continuum<mat::Solid3D, kin::SmallStrain, mat::PointBlock<mat::LinearElastic3D>>>
/// \endcode
///
/// \tparam d  spatial dimension of the domain
/// \tparam L  a mat::ConstitutiveLaw whose space_type is a continuum space of dimension d
template <std::size_t d, mat::ConstitutiveLaw L>
    requires(L::space_type::is_continuum && L::space_type::dim == d)
Model(Domain<d>&, L) -> Model<
    elem::Continuum<typename L::space_type, kin::SmallStrain, mat::PointsOf<mat::LawMaterial<L>>>>;

/// Deduces a model of the element type of pre-built elements.
///
/// \code
/// Model model{domain, std::move(elements)};  // Model<E>
/// \endcode
///
/// \tparam d  spatial dimension of the domain
/// \tparam E  element type of dimension d, a concrete element or the handle fall_n::Element<d>
template <std::size_t d, typename E>
    requires(elem::detail::element_dim<E> == d)
Model(Domain<d>&, std::vector<E>) -> Model<E>;

/// Deduces a model of several element types from their blocks.
///
/// \code
/// Model model{domain, std::move(blocks)};  // Model<E1, E2> for elem::ElementBlocks<E1, E2>
/// \endcode
///
/// \tparam d   spatial dimension of the domain
/// \tparam Es  the element types, two or more; one type goes in a std::vector
template <std::size_t d, typename... Es>
    requires(sizeof...(Es) > 1 && elem::ElementBlocks<Es...>::dim == d)
Model(Domain<d>&, elem::ElementBlocks<Es...>) -> Model<Es...>;

/// Deduces a model of bars from a domain of line cells, a uniaxial material and the area of the
/// bars.
///
/// \code
/// const Material steel{mat::LinearElastic1D{200000.0}};
/// Model truss{domain, steel, 1.0e-3};  // Model<elem::Truss<3>>
/// \endcode
///
/// The bars have two nodes, the small strain and the law erased. Another node count, kinematic
/// formulation or set of points names the element type.
///
/// \tparam d  spatial dimension of the domain, 2 or 3
template <std::size_t d>
Model(Domain<d>&, const Material<mat::Uniaxial>&, double) -> Model<elem::Truss<d>>;

} // namespace fall_n
