// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::Element, the type-erased handle that holds any fall_n::FiniteElement of one spatial
/// dimension for models that mix element types. The handle keeps the element by value and models
/// FiniteElement. External polymorphism [Cleeland1997_ExternalPolymorphism] as value-semantic type erasure
/// [Iglberger2023_DesignPrinciplesCpp].

#include <memory>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <petsc.h>

#include <Eigen/Core>

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/PointRecord.hh>
#include <fall_n/elem/PointSnapshot.hh>
#include <fall_n/elem/SavedState.hh>
#include <fall_n/elem/detail/element_reads.hh>
#include <typeinfo>
#include <array>
#include <concepts>
#include <Eigen/Dense>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n {

/// Value-semantic handle that holds any FiniteElement of a spatial dimension behind a virtual
/// interface.
///
/// Model<Element<dim>> stores a std::vector of handles, so one model can mix element types: a
/// solid wall with coupling beams, or a continuum with embedded bars. The constructor is
/// explicit, so the code shows where an element enters a handle.
///
/// \code
/// std::vector<Element<3>> elements;
/// elements.emplace_back(elem::Beam<mat::Timoshenko3D, 3>{&beam_cell, section});
/// elements.emplace_back(elem::Continuum<mat::Solid3D>{&wall_cell, concrete});
/// Model model{domain, std::move(elements)};  // Model<Element<3>>
/// \endcode
///
/// The handle owns one Holder<T> on the heap through impl_ and pays one virtual dispatch per
/// call. Copying deep-copies the element, material state included, through Interface::clone;
/// moving transfers the holder. The members of FiniteElement are pure virtual in Interface. The
/// other members (local-vector assembly, mass, output) forward to the element when it provides
/// them and otherwise return the empty or zero defaults of Interface; evaluates_kernel() says
/// whether the held element has the local kernel, so that the analyses add one without it
/// through add_internal_force and add_K_T. as<T>() gives back the held element by its concrete
/// type, for a reader that needs what the interface leaves out, such as the polylines that
/// io::vtk::FrameExporter draws or the end states that fe2::BeamBridge reads. When every element
/// has the same type, a Model of that type stores it directly and avoids the dispatch.
///
/// A moved-from handle holds no element and must not be called (not checked).
///
/// \tparam Dim  dimension of the space of the elements, the one of their domain
template <std::size_t Dim>
class Element {

    /// Virtual interface that every Holder implements: the element protocol in type-erased form.
    ///
    /// It is a virtual base class, not a C++ concept. The pure virtual members are the
    /// FiniteElement protocol; the others have defaults that stand for an element without the
    /// capability: an empty vector, zero density, consistent mass, no operation.
    struct Interface {
        /// Destroys the held element through the base.
        virtual ~Interface() = default;
        /// Polymorphic deep copy: another Holder with a copy of the element.
        virtual std::unique_ptr<Interface> clone() const = 0;

        /// Sets the number of degrees of freedom of every node of the element (FiniteElement).
        virtual void declare_dofs(DofMap& map) = 0;
        /// Reads the indices of the unknowns of the element (FiniteElement).
        virtual void index_dofs(const DofMap& map) = 0;
        /// Adds the element stiffness K_e into the global matrix K (FiniteElement).
        virtual void add_K(Mat K) = 0;
        /// Adds the element internal force at the displacement u into the vector f (FiniteElement).
        virtual void add_internal_force(petsc::DofField u, petsc::DofField f) = 0;
        /// Adds the element tangent stiffness K_T at the displacement u into K (FiniteElement).
        virtual void add_K_T(petsc::DofField u, Mat K) = 0;
        /// Commits the material state at the converged displacement u (FiniteElement).
        virtual void commit(petsc::DofField u) = 0;
        /// Returns the material state to the last committed state (FiniteElement).
        virtual void revert() = 0;

        /// Number of nodes of the element.
        virtual std::size_t num_nodes() const = 0;
        /// Number of integration points of the element.
        virtual std::size_t num_points() const = 0;
        /// Demand of the criteria of material point i at its last accepted increment [-]; 0
        /// by default, for an element whose points give none.
        virtual double demand(std::size_t /*i*/) const { return 0.0; }
        /// Name of the criterion that gives demand(i); empty by default.
        virtual std::string_view demand_name(std::size_t /*i*/) const { return {}; }
        /// DMPlex point id of the cell of the element.
        virtual PetscInt plex_id() const = 0;
        /// Whether the element models Experimental.
        virtual bool experimental() const noexcept = 0;
        /// Whether the element models elem::KernelEvaluating.
        virtual bool evaluates_kernel() const noexcept = 0;

        /// Element displacement vector u_e read from a local vector; empty by default.
        virtual Eigen::VectorXd gather(petsc::DofField /*u_local*/) const { return {}; }
        /// Element internal force for the element displacements u_e; empty by default.
        virtual Eigen::VectorXd internal_force(const Eigen::VectorXd& /*u_e*/) { return {}; }
        /// Element tangent stiffness K_T for the element displacements u_e; empty by default.
        virtual Eigen::MatrixXd K_T(const Eigen::VectorXd& /*u_e*/) { return {}; }
        /// Appends the accepted state of the element to a saved state.
        virtual void save_state(elem::SavedState& out) const = 0;
        /// Takes the accepted state of the element from a saved state.
        virtual void load_state(elem::StateReader& in) = 0;
        /// Takes the history of the element behind another interface; false by default.
        [[nodiscard]] virtual bool take_history(const Interface& /*other*/) { return false; }
        /// Local indices of the element degrees of freedom, the rows of u_e; empty by default.
        [[nodiscard]] virtual const std::vector<PetscInt>& dofs() const
        {
            static const std::vector<PetscInt> empty;
            return empty;
        }

        /// Mass density ρ [M/L³]; 0 by default, an element without mass.
        virtual double density() const { return 0.0; }
        /// Sets the mass density; no operation by default.
        virtual void set_density(double /*rho*/) {}
        /// Adds the element mass matrix into M; no operation by default.
        virtual void add_mass(Mat /*M*/) {}
        /// Adds the lumped mass of the element into m; no operation by default.
        virtual void add_lumped_mass(petsc::DofField /*m*/) {}
        /// Adds the consistent nodal forces of a uniform force per volume b into f.
        virtual void add_body_force(const std::array<double, 3>& b, petsc::DofField f) = 0;
        /// Adds the geometric stiffness of the linear stress of u into K.
        virtual void add_K_sigma(petsc::DofField u, Mat K) = 0;
        /// Selects the form of the element mass matrix.
        virtual void set_lumping(elem::Lumping policy) = 0;
        /// Selects the inertia of the rotations in the lumped mass.
        virtual void set_rotary_inertia(elem::RotaryInertia policy) = 0;
        /// Form of the element mass matrix; Lumping::consistent by default.
        virtual elem::Lumping lumping() const { return elem::Lumping::consistent; }

        /// Output record of every integration point, for VTK export; empty by default.
        virtual std::vector<elem::PointRecord> fields(petsc::DofField /*u_local*/) const
        {
            return {};
        }

        /// Internal fields of every material point, read without recomputing the stress;
        /// empty by default.
        virtual std::vector<fall_n::mat::FieldSnapshot> field_snapshots() const { return {}; }

        /// Crack and damage state of every material point; empty by default.
        virtual std::vector<elem::PointSnapshot> point_snapshots(petsc::DofField /*u_local*/) const
        {
            return {};
        }

        /// Snapshot of every material section of the element at the displacement u_local;
        /// empty by default.
        virtual std::vector<fall_n::mat::SectionSnapshot>
        section_snapshots(petsc::DofField /*u_local*/) const
        {
            return {};
        }

        /// Dynamic type of the held element, typeid(T). It serves output and reconstruction
        /// and stays out of the FiniteElement protocol that the solvers use.
        virtual const std::type_info& concrete_type() const noexcept = 0;
        /// Address of the held element, read only; Element::as casts it.
        virtual const void* raw_ptr() const noexcept = 0;
        /// Address of the held element; Element::as casts it.
        virtual void* raw_ptr() noexcept = 0;
    };

    /// Implementation of Interface for one element type T: holds the element by value and
    /// forwards every call to it.
    ///
    /// For an optional member, the concept of elem/capabilities.hh that names it tests whether
    /// T provides it, and the default of Interface applies otherwise. field_snapshots and
    /// point_snapshots are built here from T::material_points() when T has it, and
    /// section_snapshots from its sections.
    ///
    /// \tparam T  concrete element type, a model of FiniteElement
    template <FiniteElement T>
    struct Holder final : Interface {
    private:
        T element_; ///< the held element, owned by value

    public:
        /// Takes ownership of elem.
        explicit Holder(T elem) : element_(std::move(elem)) {}

        /// Copies this holder and its element.
        std::unique_ptr<Interface> clone() const override
        {
            return std::make_unique<Holder>(*this);
        }

        /// Forwards to T::declare_dofs.
        void declare_dofs(DofMap& map) override { element_.declare_dofs(map); }
        /// Forwards to T::index_dofs.
        void index_dofs(const DofMap& map) override { element_.index_dofs(map); }
        /// Forwards to T::add_K.
        void add_K(Mat K) override { element_.add_K(K); }
        /// Forwards to T::add_internal_force.
        void add_internal_force(petsc::DofField u, petsc::DofField f) override
        {
            element_.add_internal_force(u, f);
        }
        /// Forwards to T::add_K_T.
        void add_K_T(petsc::DofField u, Mat K) override { element_.add_K_T(u, K); }
        /// Forwards to T::commit.
        void commit(petsc::DofField u) override { element_.commit(u); }
        /// Forwards to T::revert.
        void revert() override { element_.revert(); }

        /// Forwards to T::num_nodes.
        std::size_t num_nodes() const override { return element_.num_nodes(); }
        /// Forwards to T::num_points.
        std::size_t num_points() const override { return element_.num_points(); }
        /// The demand of point i of T when T models elem::DemandReporting; 0 otherwise.
        double demand([[maybe_unused]] std::size_t i) const override
        {
            if constexpr (elem::DemandReporting<const T>) {
                return elem::detail::point_demand(element_, i);
            } else {
                return 0.0;
            }
        }
        /// The name of the criterion that gives demand(i) when T models
        /// elem::DemandReporting; empty otherwise.
        std::string_view demand_name([[maybe_unused]] std::size_t i) const override
        {
            if constexpr (elem::DemandReporting<const T>) {
                return elem::detail::point_demand_name(element_, i);
            } else {
                return {};
            }
        }
        /// Forwards to T::plex_id.
        PetscInt plex_id() const override { return element_.plex_id(); }
        /// Experimental<T>.
        bool experimental() const noexcept override { return elem::Experimental<T>; }
        /// KernelEvaluating<T>.
        bool evaluates_kernel() const noexcept override { return elem::KernelEvaluating<T>; }

        /// Forwards to T::gather when T has it; empty otherwise.
        Eigen::VectorXd gather(petsc::DofField u_local) const override
        {
            static_assert(elem::Gathering<const T> || !elem::Gathering<T>,
                          "gather(u_local) of an element must be a const member");
            if constexpr (elem::Gathering<const T>)
                return element_.gather(u_local);
            else
                return {};
        }
        /// Forwards to T::internal_force when T has it; empty otherwise.
        Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) override
        {
            if constexpr (elem::ForceEvaluating<T>)
                return element_.internal_force(u_e);
            else
                return {};
        }
        /// Forwards to T::K_T when T has it; empty otherwise.
        Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e) override
        {
            if constexpr (elem::TangentEvaluating<T>)
                return element_.K_T(u_e);
            else
                return {};
        }
        void save_state(elem::SavedState& out) const override { out.save(element_); }
        void load_state(elem::StateReader& in) override { in.load(element_); }
        /// Forwards to T::take_history when T has it and other holds a T; false otherwise.
        [[nodiscard]] bool take_history([[maybe_unused]] const Interface& other) override
        {
            if constexpr (elem::HistoryTaking<T>) {
                return other.concrete_type() == typeid(T) &&
                       element_.take_history(static_cast<const Holder&>(other).element_);
            } else {
                return false;
            }
        }
        /// Forwards to T::dofs when T has it; a static empty vector otherwise.
        [[nodiscard]] const std::vector<PetscInt>& dofs() const override
        {
            static_assert(
                elem::DofIndexed<T> || !requires(T& element) { element.dofs(); },
                "dofs() of an element must be a const member");
            if constexpr (elem::DofIndexed<T>)
                return element_.dofs();
            else {
                static const std::vector<PetscInt> empty;
                return empty;
            }
        }

        /// Forwards to T::density when T has it; 0 otherwise.
        double density() const override
        {
            if constexpr (elem::Inertial<const T>)
                return element_.density();
            else
                return 0.0;
        }
        /// Forwards to T::set_density when T has it; no operation otherwise.
        void set_density(double rho) override
        {
            if constexpr (elem::DensitySettable<T>)
                element_.set_density(rho);
        }
        /// Forwards to T::add_mass when T has it; no operation otherwise.
        void add_mass(Mat M) override
        {
            if constexpr (elem::MassAssembling<T>)
                element_.add_mass(M);
        }
        /// Forwards to T::add_lumped_mass when T has it; no operation otherwise.
        void add_lumped_mass(petsc::DofField m) override
        {
            if constexpr (elem::MassLumping<T>)
                element_.add_lumped_mass(m);
        }
        /// Forwards to T::add_body_force when T has it, and refuses otherwise.
        void add_body_force(const std::array<double, 3>& b, petsc::DofField f) override
        {
            if constexpr (elem::BodyLoadable<T>) {
                element_.add_body_force(b, f);
            } else {
                throw Error{ErrorKind::usage, "fall_n::Element::add_body_force: the held element "
                                              "takes no body force"};
            }
        }
        /// Forwards to T::add_K_sigma when T has it, and refuses otherwise.
        void add_K_sigma(petsc::DofField u, Mat K) override
        {
            if constexpr (elem::GeometricAssembling<T>) {
                element_.add_K_sigma(u, K);
            } else {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::Element::add_K_sigma: the held element has no geometric stiffness"};
            }
        }
        /// Forwards to T::set_lumping when T has it; no operation otherwise.
        void set_lumping([[maybe_unused]] elem::Lumping policy) override
        {
            if constexpr (elem::LumpingSettable<T>) {
                element_.set_lumping(policy);
            }
        }
        /// Forwards to T::set_rotary_inertia when T has it; no operation otherwise.
        void set_rotary_inertia([[maybe_unused]] elem::RotaryInertia policy) override
        {
            if constexpr (elem::InertiaSettable<T>) {
                element_.set_rotary_inertia(policy);
            }
        }
        /// Forwards to T::lumping when T has it; Lumping::consistent otherwise.
        elem::Lumping lumping() const override
        {
            if constexpr (elem::LumpingReadable<const T>)
                return element_.lumping();
            else
                return elem::Lumping::consistent;
        }

        /// See elem::detail::read_fields.
        std::vector<elem::PointRecord> fields(petsc::DofField u_local) const override
        {
            return elem::detail::read_fields(element_, u_local);
        }

        /// See elem::detail::read_field_snapshots.
        std::vector<fall_n::mat::FieldSnapshot> field_snapshots() const override
        {
            return elem::detail::read_field_snapshots(element_);
        }

        /// See elem::detail::read_point_snapshots.
        std::vector<elem::PointSnapshot> point_snapshots(petsc::DofField u_local) const override
        {
            return elem::detail::read_point_snapshots(element_, u_local);
        }

        /// See elem::detail::read_section_snapshots.
        std::vector<fall_n::mat::SectionSnapshot>
        section_snapshots(petsc::DofField u_local) const override
        {
            return elem::detail::read_section_snapshots(element_, u_local);
        }

        /// typeid(T).
        const std::type_info& concrete_type() const noexcept override { return typeid(T); }
        /// Address of the held element.
        const void* raw_ptr() const noexcept override { return &element_; }
        /// Address of the held element.
        void* raw_ptr() noexcept override { return &element_; }
    };

    std::unique_ptr<Interface> impl_; ///< the held element in its Holder; null only after a move

public:
    /// Dimension of the space of the elements, Dim.
    static constexpr std::size_t dim = Dim;

    /// Takes any element of the dimension of the handle by value and stores it on the heap in a
    /// Holder.
    ///
    /// The constructor is explicit, and it does not take a handle: a copy of one goes through the
    /// copy constructor. An element says its dimension through its member dim or through
    /// space_type::dim; one that says neither is taken as it is (not checked).
    ///
    /// \param element  the element, moved into the handle
    template <FiniteElement T>
        requires(!std::same_as<std::remove_cvref_t<T>, Element> &&
                 (elem::detail::element_dim<T> == Dim || elem::detail::element_dim<T> == 0))
    explicit Element(T element)
        : impl_(std::make_unique<Holder<std::remove_cvref_t<T>>>(std::move(element)))
    {
    }

    /// Deep copy: clones the element of other, material state included.
    Element(const Element& other) : impl_(other.impl_->clone()) {}

    /// Deep copy by copy-and-swap; this handle is unchanged when the copy throws.
    Element& operator=(const Element& other)
    {
        Element tmp(other);
        impl_.swap(tmp.impl_);
        return *this;
    }

    /// Takes the element of the source, which then holds none.
    Element(Element&&) noexcept = default;
    /// Takes the element of the source, which then holds none.
    Element& operator=(Element&&) noexcept = default;
    /// Destroys the held element.
    ~Element() = default;

    /// Declares the fields that the element uses on its nodes in the map of the model.
    ///
    /// Model calls it on every element when it is built.
    ///
    /// \param map  map of the model, before DofMap::set_up()
    void declare_dofs(DofMap& map) { impl_->declare_dofs(map); }

    /// Reads the local indices of the unknowns of the element from the map of the model.
    ///
    /// Model::setup() calls it once the unknowns are numbered, before any assembly.
    ///
    /// \param map  map of the model, after DofMap::set_up()
    void index_dofs(const DofMap& map) { impl_->index_dofs(map); }
    /// Adds the element stiffness K_e into K (ADD_VALUES), without assembling K.
    ///
    /// \param K  global matrix with the layout of the DM of the model; not owned
    void add_K(Mat K) { impl_->add_K(K); }
    /// Adds the element internal force at the displacement u into f (ADD_VALUES).
    ///
    /// \param u  local displacement vector of the DM, prescribed values included; only read
    /// \param f  local force vector of the DM, which receives the contribution
    void add_internal_force(petsc::DofField u, petsc::DofField f)
    {
        impl_->add_internal_force(u, f);
    }
    /// Adds the element tangent stiffness K_T at the displacement u into K (ADD_VALUES).
    ///
    /// \param u  local displacement vector of the DM, prescribed values included; only read
    /// \param K  global matrix with the layout of the DM; not owned
    void add_K_T(petsc::DofField u, Mat K) { impl_->add_K_T(u, K); }
    /// Commits the state of every integration point at the converged displacement u, so that
    /// revert returns to it.
    void commit(petsc::DofField u) { impl_->commit(u); }
    /// Returns every integration point to its last committed state.
    void revert() { impl_->revert(); }

    /// Number of nodes of the element.
    auto num_nodes() const -> std::size_t { return impl_->num_nodes(); }
    /// Number of integration points of the element (material points or section stations).
    auto num_points() const -> std::size_t { return impl_->num_points(); }
    /// Demand of the criteria of material point i at its last accepted increment [-], 1 at the
    /// limit; 0 when the held element gives no demand. See elem::DemandReporting.
    [[nodiscard]] double demand(std::size_t i) const { return impl_->demand(i); }
    /// Name of the criterion that gives demand(i); empty when it declares none.
    [[nodiscard]] std::string_view demand_name(std::size_t i) const
    {
        return impl_->demand_name(i);
    }
    /// DMPlex point id of the cell of the element.
    auto plex_id() const -> PetscInt { return impl_->plex_id(); }
    /// Whether the held element uses an experimental kinematic formulation (it models
    /// Experimental): the corotational continuum formulation, known limitation.
    [[nodiscard]] bool experimental() const noexcept { return impl_->experimental(); }
    /// Whether the held element has the local kernel of the parallel assembly, gather,
    /// internal_force, K_T and dofs (it models elem::KernelEvaluating). The handle offers the
    /// four members whatever it holds, so the analyses ask this to choose the path.
    [[nodiscard]] bool evaluates_kernel() const noexcept { return impl_->evaluates_kernel(); }

    /// Element displacement vector u_e read from a local vector of the DM, in the order of
    /// dofs(); empty when the element does not provide gather.
    ///
    /// The analyses use gather, internal_force or K_T and dofs to compute the elements whose
    /// evaluates_kernel() is true in parallel and add their contributions afterwards; they add
    /// the other elements through add_internal_force and add_K_T.
    Eigen::VectorXd gather(petsc::DofField u_local) const { return impl_->gather(u_local); }
    /// Element internal force for the element displacements u_e, computed without writing to
    /// PETSc; empty when the element does not provide it.
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    {
        return impl_->internal_force(u_e);
    }
    /// Element tangent stiffness K_T for the element displacements u_e, computed without
    /// writing to PETSc; empty when the element does not provide it.
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e) { return impl_->K_T(u_e); }
    /// Local indices of the element degrees of freedom, node by node, the rows of u_e; empty
    /// when the element does not provide them.
    [[nodiscard]] const std::vector<PetscInt>& dofs() const { return impl_->dofs(); }

    /// Appends the accepted state of the held element to a saved state; see elem::SavedState.
    void save_state(elem::SavedState& out) const { impl_->save_state(out); }
    /// Gives the held element its accepted state from a saved state, and discards its trial.
    ///
    /// \throws fall_n::Error of kind usage when the state is of an element of another type
    void load_state(elem::StateReader& in) { impl_->load_state(in); }

    /// Gives the held element the committed history of the one that other holds, and discards
    /// its trial.
    ///
    /// \return false when the two hold elements of different types or of a type without
    ///         take_history (elem::HistoryTaking), or when the element refuses the history; the
    ///         held element has then not changed
    [[nodiscard]] bool take_history(const Element& other)
    {
        return impl_->take_history(*other.impl_);
    }

    /// Mass density ρ of the element [M/L³]; 0 for an element without mass.
    auto density() const -> double { return impl_->density(); }
    /// Sets the mass density ρ [M/L³]; no effect on an element without mass.
    void set_density(double rho) { impl_->set_density(rho); }
    /// Adds the element mass matrix, in the form lumping() gives, into M (ADD_VALUES); no
    /// effect on an element without mass.
    void add_mass(Mat M) { impl_->add_mass(M); }
    /// Adds the lumped mass of the element into m, a field of the degrees of freedom; no
    /// effect on an element that does not lump its mass, whose degrees of freedom stay
    /// without mass.
    void add_lumped_mass(petsc::DofField m) { impl_->add_lumped_mass(m); }
    /// Adds the consistent nodal forces of a uniform force per volume b, in global axes
    /// [F/L³], into f, a field of the degrees of freedom.
    ///
    /// \throws fall_n::Error of kind usage when the held element takes none
    ///         (elem::BodyLoadable), since its weight would be missing from the load
    void add_body_force(const std::array<double, 3>& b, petsc::DofField f)
    {
        impl_->add_body_force(b, f);
    }
    /// Adds the geometric stiffness of the linear stress of u into K.
    ///
    /// \throws fall_n::Error of kind usage when the held element has none
    ///         (elem::GeometricAssembling): a share left out would raise the buckling load
    void add_K_sigma(petsc::DofField u, Mat K) { impl_->add_K_sigma(u, K); }
    /// Selects the form of the element mass matrix. A held element with the consistent mass
    /// alone keeps it, as lumping() then tells, and Model::set_lumping logs a warning.
    void set_lumping(elem::Lumping policy) { impl_->set_lumping(policy); }
    /// Selects the inertia of the rotations in the lumped mass; no effect on an element without
    /// rotations.
    void set_rotary_inertia(elem::RotaryInertia policy) { impl_->set_rotary_inertia(policy); }
    /// Form of the element mass matrix; Lumping::consistent when the element has one form.
    auto lumping() const -> elem::Lumping { return impl_->lumping(); }

    /// Output record of every integration point (stress, strain, internal fields), for VTK
    /// export; empty when the element provides none.
    ///
    /// \param u_local  local displacement vector of the DM, read by elements that report the
    ///                 stress from the current configuration
    auto fields(petsc::DofField u_local) const -> std::vector<elem::PointRecord>
    {
        return impl_->fields(u_local);
    }

    /// Crack and damage state of every material point; empty for an element without material
    /// points. See elem::detail::read_point_snapshots.
    auto point_snapshots(petsc::DofField u_local) const -> std::vector<elem::PointSnapshot>
    {
        return impl_->point_snapshots(u_local);
    }

    /// Internal fields of every material point, read without recomputing the stress; empty for
    /// an element without material points.
    [[nodiscard]] auto field_snapshots() const -> std::vector<fall_n::mat::FieldSnapshot>
    {
        return impl_->field_snapshots();
    }

    /// Snapshot of every material section of the element at the displacement u_local, one per
    /// section station; empty when the element has no sections (a continuum element, for
    /// example).
    ///
    /// \param u_local  local displacement vector of the model, not owned. An element that
    ///                 stores the strain of its sections does not read it
    [[nodiscard]] std::vector<fall_n::mat::SectionSnapshot>
    section_snapshots(petsc::DofField u_local) const
    {
        return impl_->section_snapshots(u_local);
    }

    /// Dynamic type of the held element, typeid of its concrete type.
    const std::type_info& concrete_type() const noexcept { return impl_->concrete_type(); }

    /// Read-only access to the held element as its concrete type.
    ///
    /// \tparam T  the exact concrete type; a base class or another type gives nullptr
    ///            (typeid equality, no conversion)
    /// \return    pointer to the held element, valid while this handle holds it, or nullptr
    template <typename T>
    [[nodiscard]] const T* as() const noexcept
    {
        if (impl_->concrete_type() != typeid(T))
            return nullptr;
        return static_cast<const T*>(impl_->raw_ptr());
    }

    /// Mutable access to the held element as its concrete type; see the const overload.
    template <typename T>
    [[nodiscard]] T* as() noexcept
    {
        if (impl_->concrete_type() != typeid(T))
            return nullptr;
        return static_cast<T*>(impl_->raw_ptr());
    }
};

} // namespace fall_n

namespace fall_n::elem {

// The handle models FiniteElement, so Model and the analyses accept it as an element type.
static_assert(FiniteElement<Element<3>> && FiniteElement<Element<2>>);

// The handle offers every optional member it forwards, so callers never probe it.
static_assert(KernelEvaluating<Element<3>>);
static_assert(Gathering<const Element<3>> && ForceEvaluating<Element<3>> &&
              TangentEvaluating<Element<3>> && DofIndexed<Element<3>>);
static_assert(Inertial<const Element<3>> && DensitySettable<Element<3>> &&
              MassAssembling<Element<3>>);
static_assert(LumpingSettable<Element<3>> && LumpingReadable<const Element<3>>);
static_assert(FieldReporting<const Element<3>> && SectionReporting<const Element<3>>);

/// Whether the element held by handle uses an experimental kinematic formulation,
/// Element::experimental. It takes the place of the template experimental, which a type-erased
/// handle does not answer.
template <std::size_t dim>
[[nodiscard]] bool experimental(const Element<dim>& handle) noexcept
{
    return handle.experimental();
}

/// Whether the element held by handle has the local kernel of the parallel assembly,
/// Element::evaluates_kernel. It takes the place of the template evaluates_kernel, which a
/// handle, a model of KernelEvaluating whatever it holds, does not answer.
template <std::size_t dim>
[[nodiscard]] bool evaluates_kernel(const Element<dim>& handle) noexcept
{
    return handle.evaluates_kernel();
}

} // namespace fall_n::elem
