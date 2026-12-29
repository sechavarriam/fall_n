// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Type-erased element handles: fall_n::Element holds any fall_n::FiniteElement for meshes
/// that mix element types, elem::StructuralElement holds frame and shell elements with section
/// snapshots and typed access, and elem::PointSnapshot copies one integration point. Both
/// handles keep the element by value and model FiniteElement. External polymorphism
/// [Cleeland1997_ExternalPolymorphism] as value-semantic type erasure
/// [Iglberger2023_DesignPrinciplesCpp].

#include <memory>
#include <cstddef>
#include <string_view>
#include <type_traits>
#include <vector>

#include <petsc.h>

#include <Eigen/Core>

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/elem/Lumping.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/detail/point_reads.hh>
#include <fall_n/elem/PointRecord.hh>
#include <typeinfo>
#include <array>
#include <concepts>
#include <Eigen/Dense>
#include <fall_n/mat/SectionSnapshot.hh>
#include <fall_n/petsc/vec.hh>

namespace fall_n::elem {

/// Read-only copy of the state of one integration point, for crack and damage queries.
///
/// Element::point_snapshots returns one per material point, so a model of type-erased
/// elements reports crack and damage data without typed access to its elements. The copy holds
/// values only and stays valid when the element changes or is destroyed. A field that the
/// material does not report keeps the default given here. The sizes are those of a
/// three-dimensional point, six Voigt components and three crack slots, and a point of a one- or
/// two-dimensional element fills the entries of its own components.
struct PointSnapshot {
    /// Position x of the integration point in global coordinates [L], as the cell placed it
    /// when it set up its integration points; the coordinates that the cell does not have, and
    /// all three when the element exposes no cell, are zero.
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    /// Stress in the Voigt order [σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy] [F/L²]. A
    /// three-dimensional point fills all six entries, a plane point (σ_xx, σ_yy, σ_xy) the
    /// entries 0, 1 and 5, and a uniaxial point σ_xx the entry 0; the other entries are zero.
    Eigen::Vector<double, 6> stress{Eigen::Vector<double, 6>::Zero()};
    /// Strain in the Voigt order of stress, with engineering shear [-], filled the same way.
    Eigen::Vector<double, 6> strain{Eigen::Vector<double, 6>::Zero()};

    /// Scalar damage d of the material [-]; 0 when the material reports none.
    double damage{0.0};
    /// True when the material reports a scalar damage, so that damage is meaningful.
    bool has_damage{false};
    /// Number of smeared cracks at the point, 0 to 3.
    int num_cracks{0};
    /// True when the material reports the fracturing history invariants peak_normal and
    /// peak_shear (mat::FieldSnapshot::has_fracture_history).
    bool has_history{false};
    /// First fracturing history invariant [F/L²], mat::FieldSnapshot::peak_normal; its
    /// peak_measure says which invariant it is. 0 when absent.
    double peak_normal{0.0};
    /// Second fracturing history invariant [F/L²], mat::FieldSnapshot::peak_shear; 0 when absent.
    double peak_shear{0.0};

    /// Unit normal of each crack, in the frame of the strain components; zero for a crack that
    /// does not exist.
    std::array<Eigen::Vector3d, 3> crack_normals{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                                                 Eigen::Vector3d::Zero()};
    /// Opening strain of each crack, normal to its faces [-]: a strain, not a displacement.
    /// Zero for a crack that does not exist.
    std::array<double, 3> crack_openings{0.0, 0.0, 0.0};
    /// Largest opening strain that each crack has reached [-]; the current opening strain when
    /// the material does not report it.
    std::array<double, 3> crack_opening_max{0.0, 0.0, 0.0};
    /// Closure state of each crack: true when closed, and also when the material reports no
    /// closure flag.
    std::array<bool, 3> crack_closed{true, true, true};
};

} // namespace fall_n::elem

namespace fall_n {

/// Value-semantic handle that holds any FiniteElement behind a virtual interface.
///
/// Model<Element, Space, ndof> stores a std::vector of Element, so one Model can mix
/// element types (a continuum with embedded trusses, for example); the handle declares no
/// space_type and no ndof, so the model names them. The handle owns one Holder<T> on the heap
/// through impl_ and pays one virtual dispatch per call. Copying deep-copies the element,
/// material state included, through Interface::clone; moving transfers the holder. The members
/// of FiniteElement are pure virtual in Interface. The other members (local-vector assembly,
/// mass, output) forward to the element when it provides them and otherwise return the empty
/// or zero defaults of Interface; evaluates_kernel() says whether the held element has the
/// local kernel, so that the analyses add one without it through add_internal_force and
/// add_K_T. When every element has the same type, a Model of that type stores it directly and
/// avoids the dispatch.
///
/// A moved-from handle holds no element and must not be called (not checked).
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
        virtual Eigen::VectorXd gather(petsc::DofField /*u_local*/) { return {}; }
        /// Element internal force for the element displacements u_e; empty by default.
        virtual Eigen::VectorXd internal_force(const Eigen::VectorXd& /*u_e*/) { return {}; }
        /// Element tangent stiffness K_T for the element displacements u_e; empty by default.
        virtual Eigen::MatrixXd K_T(const Eigen::VectorXd& /*u_e*/) { return {}; }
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
    };

    /// Implementation of Interface for one element type T: holds the element by value and
    /// forwards every call to it.
    ///
    /// For an optional member, the concept of elem/capabilities.hh that names it tests whether
    /// T provides it, and the default of Interface applies otherwise. field_snapshots and point_snapshots are built
    /// here from T::material_points() when T has it.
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
        Eigen::VectorXd gather(petsc::DofField u_local) override
        {
            if constexpr (elem::Gathering<T>)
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
        /// Forwards to T::take_history when T has it and other holds a T; false otherwise.
        [[nodiscard]] bool take_history([[maybe_unused]] const Interface& other) override
        {
            if constexpr (elem::HistoryTaking<T>) {
                const auto* const source = dynamic_cast<const Holder*>(&other);
                return source != nullptr && element_.take_history(source->element_);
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
        /// Forwards to T::set_lumping when T has it, and refuses a lumped form otherwise.
        void set_lumping(elem::Lumping policy) override
        {
            if constexpr (elem::LumpingSettable<T>) {
                element_.set_lumping(policy);
            } else if (elem::is_lumped(policy)) {
                throw Error{ErrorKind::usage,
                            "fall_n::Element::set_lumping: the held element has the consistent "
                            "mass alone"};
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

        /// Forwards to T::fields when T has it; empty otherwise.
        std::vector<elem::PointRecord> fields(petsc::DofField u_local) const override
        {
            if constexpr (elem::FieldReporting<const T>)
                return element_.fields(u_local);
            else
                return {};
        }

        /// The mat::FieldSnapshot of every material point of T, in order; empty when T has no
        /// material points. It reads the committed variables and recomputes no stress, so
        /// it needs no displacement.
        std::vector<fall_n::mat::FieldSnapshot> field_snapshots() const override
        {
            if constexpr (elem::DisplacementPointed<const T>) {
                std::vector<fall_n::mat::FieldSnapshot> out;
                const auto& points = element_.points();
                out.reserve(points.num_points());
                for (std::size_t i = 0; i < points.num_points(); ++i) {
                    out.push_back(fall_n::mat::detail::point_named_fields(points, i));
                }
                return out;
            } else if constexpr (elem::MaterialPointed<const T>) {
                std::vector<fall_n::mat::FieldSnapshot> out;
                const auto& mps = element_.material_points();
                out.reserve(mps.size());
                for (const auto& mp : mps) {
                    out.push_back(mp.snapshot());
                }
                return out;
            } else {
                return {};
            }
        }

        /// One PointSnapshot per material point of T, in order; empty when T has no
        /// material points.
        ///
        /// The position comes from the integration points of T::cell() when T has it, one
        /// coordinate per dimension of the cell. The stress is the one T reports through
        /// reported_stress when T has it (the updated Lagrangian continuum reports σ in the
        /// current configuration, from u_local); otherwise it is the material response at the
        /// strain of the point. The strain is the one of the point at u_local when T reads its
        /// points at a displacement, and the one that the point keeps otherwise. Damage and
        /// crack data come from the committed variables of the material point. The stress and strain components go to their entries of the
        /// three-dimensional Voigt order (see PointSnapshot::stress).
        ///
        /// \param u_local  local displacement vector of the DM; it may be null only for an
        ///                 element whose points keep their strain and that has no
        ///                 reported_stress
        std::vector<elem::PointSnapshot>
        point_snapshots([[maybe_unused]] petsc::DofField u_local) const override
        {
            if constexpr (elem::MaterialPointed<const T>) {
                std::vector<elem::PointSnapshot> out;
                const auto& mps = elem::hosted_points(element_, u_local);
                out.reserve(mps.size());

                constexpr bool reports = elem::StressReporting<const T>;
                Eigen::VectorXd u_e;
                if constexpr (reports)
                    u_e = element_.reported_stress_input(u_local);

                std::size_t gp_idx = 0;
                for (const auto& mp : mps) {
                    elem::PointSnapshot snap;

                    // Position x(ξ_g) stored in the integration point g of the cell, one
                    // coordinate per dimension of the cell.
                    if constexpr (elem::CellBound<const T>) {
                        const auto& gpts = element_.cell()->integration_points();
                        if (gp_idx < gpts.size()) {
                            const auto& x = gpts[gp_idx].coord();
                            for (std::size_t k = 0; k < x.size() && k < 3; ++k)
                                snap.position[static_cast<Eigen::Index>(k)] = x[k];
                        }
                    }

                    // Stress and strain of the stored material state (the updated
                    // Lagrangian continuum reports σ, see reported_stress), each component
                    // in its entry of the three-dimensional Voigt order: the plane order
                    // [xx, yy, xy] puts its shear in entry 5.
                    const auto put = [](Eigen::Vector<double, 6>& target, const auto& values) {
                        if constexpr (std::is_arithmetic_v<std::remove_cvref_t<decltype(values)>>) {
                            // A uniaxial point has one component, the axial one.
                            target[0] = values;
                        } else {
                            const auto n = static_cast<Eigen::Index>(values.size());
                            for (Eigen::Index i = 0; i < n && i < 6; ++i)
                                target[(n == 3 && i == 2) ? 5 : i] = values[i];
                        }
                    };
                    const auto& state = mp.strain();
                    if constexpr (reports) {
                        const auto sigma = element_.reported_stress(gp_idx, u_e);
                        put(snap.stress, sigma.components());
                    } else {
                        const auto sigma = mp.stress(state);
                        put(snap.stress, sigma.components());
                    }
                    put(snap.strain, state.components());

                    // Damage and crack data from the internal fields of the material point;
                    // an absent closure flag reads as closed.
                    auto ifs = mp.snapshot();
                    snap.damage = ifs.damage.value_or(0.0);
                    snap.has_damage = ifs.has_damage();
                    snap.num_cracks = ifs.num_cracks.value_or(0);
                    snap.has_history = ifs.has_fracture_history();
                    snap.peak_normal = ifs.peak_normal.value_or(0.0);
                    snap.peak_shear = ifs.peak_shear.value_or(0.0);

                    auto to_vec = [](const auto& opt) -> Eigen::Vector3d {
                        if (!opt)
                            return Eigen::Vector3d::Zero();
                        return Eigen::Vector3d{(*opt)[0], (*opt)[1], (*opt)[2]};
                    };
                    snap.crack_normals[0] = to_vec(ifs.cracks[0].normal);
                    snap.crack_normals[1] = to_vec(ifs.cracks[1].normal);
                    snap.crack_normals[2] = to_vec(ifs.cracks[2].normal);
                    snap.crack_openings[0] = ifs.cracks[0].strain.value_or(0.0);
                    snap.crack_openings[1] = ifs.cracks[1].strain.value_or(0.0);
                    snap.crack_openings[2] = ifs.cracks[2].strain.value_or(0.0);
                    snap.crack_opening_max[0] =
                        ifs.cracks[0].max_strain.value_or(snap.crack_openings[0]);
                    snap.crack_opening_max[1] =
                        ifs.cracks[1].max_strain.value_or(snap.crack_openings[1]);
                    snap.crack_opening_max[2] =
                        ifs.cracks[2].max_strain.value_or(snap.crack_openings[2]);
                    snap.crack_closed[0] = ifs.cracks[0].closed.value_or(1.0) > 0.5;
                    snap.crack_closed[1] = ifs.cracks[1].closed.value_or(1.0) > 0.5;
                    snap.crack_closed[2] = ifs.cracks[2].closed.value_or(1.0) > 0.5;

                    out.push_back(snap);
                    ++gp_idx;
                }
                return out;
            } else {
                return {};
            }
        }
    };

    std::unique_ptr<Interface> impl_; ///< the held element in its Holder; null only after a move

public:
    /// Wraps element; the conversion is implicit, so any FiniteElement converts to the handle.
    ///
    /// The constraint excludes Element itself, so a handle argument selects the copy
    /// constructor and a handle never wraps another handle.
    ///
    /// \tparam T       concrete element type, a model of FiniteElement
    /// \param element  the element, moved into the Holder that the handle allocates
    template <FiniteElement T>
        requires(!std::same_as<std::remove_cvref_t<T>, Element>)
    Element(T element) // NOLINT(google-explicit-constructor)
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
    /// Whether the held element uses a kinematic formulation that fall_n 0.1 ships as
    /// experimental (it models Experimental): the corotational continuum formulation, known
    /// limitation.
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
    Eigen::VectorXd gather(petsc::DofField u_local) { return impl_->gather(u_local); }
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
    /// Selects the form of the element mass matrix.
    ///
    /// \throws fall_n::Error of kind usage for a lumped form when the held element has the
    ///         consistent mass alone
    void set_lumping(elem::Lumping policy) { impl_->set_lumping(policy); }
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
    /// points. See Holder::point_snapshots.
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
};

} // namespace fall_n

namespace fall_n::elem {

// The handle models FiniteElement, so it stands wherever an element is expected.
static_assert(FiniteElement<Element>, "fall_n::Element must satisfy the FiniteElement concept");

// The handle offers every optional member it forwards, so callers never probe it.
static_assert(KernelEvaluating<Element>);
static_assert(Gathering<Element> && ForceEvaluating<Element> && TangentEvaluating<Element> &&
              DofIndexed<Element>);
static_assert(Inertial<const Element> && DensitySettable<Element> && MassAssembling<Element>);
static_assert(LumpingSettable<Element> && LumpingReadable<const Element>);
static_assert(FieldReporting<const Element>);

/// Whether the element held by handle uses a kinematic formulation that fall_n 0.1 ships as
/// experimental, Element::experimental. It takes the place of the template experimental,
/// which a type-erased handle does not answer.
[[nodiscard]] inline bool experimental(const Element& handle) noexcept
{
    return handle.experimental();
}

/// Whether the element held by handle has the local kernel of the parallel assembly,
/// Element::evaluates_kernel. It takes the place of the template evaluates_kernel, which a
/// handle, a model of KernelEvaluating whatever it holds, does not answer.
[[nodiscard]] inline bool evaluates_kernel(const Element& handle) noexcept
{
    return handle.evaluates_kernel();
}

} // namespace fall_n::elem

namespace fall_n::elem {

/// Value-semantic handle for frame and shell elements, with typed access to the held element.
///
/// FrameModel, Model<StructuralElement, mat::Timoshenko3D, 6>, stores the frame and shell
/// elements of a structural model in one std::vector, as FrameBuilder builds them. The handle
/// has the layout and the value semantics of Element (Interface, Holder, impl_) and adds
/// what structural output and reconstruction need: the section snapshots of the element, its
/// dynamic type and a downcast to it. It does not forward fields, point_snapshots or
/// field_snapshots, and it declares no space_type and no ndof. The constructor accepts any
/// FiniteElement, so nothing keeps a continuum element out of it; a model that mixes continuum
/// and frame elements stores Element.
///
/// A moved-from handle holds no element and must not be called (not checked).
class StructuralElement {

    /// Virtual interface that every Holder implements, as Element::Interface plus the
    /// dynamic type, the address of the element and its section snapshots.
    ///
    /// It is a virtual base class, not a C++ concept.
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
        /// Number of integration points (section stations) of the element.
        virtual std::size_t num_points() const = 0;
        /// DMPlex point id of the cell of the element.
        virtual PetscInt plex_id() const = 0;
        /// Whether the element models KernelEvaluating.
        virtual bool evaluates_kernel() const noexcept = 0;

        /// Element displacement vector u_e read from a local vector; empty by default.
        virtual Eigen::VectorXd gather(petsc::DofField /*u_local*/) const { return {}; }
        /// Element internal force for the element displacements u_e; empty by default.
        virtual Eigen::VectorXd internal_force(const Eigen::VectorXd& /*u_e*/) { return {}; }
        /// Element tangent stiffness K_T for the element displacements u_e; empty by default.
        virtual Eigen::MatrixXd K_T(const Eigen::VectorXd& /*u_e*/) { return {}; }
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
        virtual void set_lumping(Lumping policy) = 0;
        /// Form of the element mass matrix; Lumping::consistent by default.
        virtual Lumping lumping() const { return Lumping::consistent; }

        /// Dynamic type of the held element, typeid(T). It serves structural output and
        /// reconstruction and stays out of the FiniteElement protocol that the solvers use.
        virtual const std::type_info& concrete_type() const noexcept = 0;
        /// Address of the held element, read only; StructuralElement::as casts it.
        virtual const void* raw_ptr() const noexcept = 0;
        /// Address of the held element; StructuralElement::as casts it.
        virtual void* raw_ptr() noexcept = 0;

        /// Snapshot of every material section of the element at the displacement u_local;
        /// empty by default.
        virtual std::vector<fall_n::mat::SectionSnapshot>
        section_snapshots(petsc::DofField /*u_local*/) const
        {
            return {};
        }
    };

    /// Implementation of Interface for one element type T: holds the element by value and
    /// forwards every call to it, with the defaults of Interface for optional members that T
    /// lacks.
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
        /// Forwards to T::plex_id.
        PetscInt plex_id() const override { return element_.plex_id(); }
        /// KernelEvaluating<T>.
        bool evaluates_kernel() const noexcept override { return KernelEvaluating<T>; }

        /// Forwards to T::gather when T has it; empty otherwise.
        Eigen::VectorXd gather(petsc::DofField u_local) const override
        {
            if constexpr (Gathering<const T>)
                return element_.gather(u_local);
            else
                return {};
        }
        /// Forwards to T::internal_force when T has it; empty otherwise.
        Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) override
        {
            if constexpr (ForceEvaluating<T>)
                return element_.internal_force(u_e);
            else
                return {};
        }
        /// Forwards to T::K_T when T has it; empty otherwise.
        Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e) override
        {
            if constexpr (TangentEvaluating<T>)
                return element_.K_T(u_e);
            else
                return {};
        }
        /// Forwards to T::take_history when T has it and other holds a T; false otherwise.
        [[nodiscard]] bool take_history([[maybe_unused]] const Interface& other) override
        {
            if constexpr (HistoryTaking<T>) {
                const auto* const source = dynamic_cast<const Holder*>(&other);
                return source != nullptr && element_.take_history(source->element_);
            } else {
                return false;
            }
        }
        /// Forwards to T::dofs when T has it; a static empty vector otherwise.
        [[nodiscard]] const std::vector<PetscInt>& dofs() const override
        {
            static_assert(
                DofIndexed<T> || !requires(T& element) { element.dofs(); },
                "dofs() of an element must be a const member");
            if constexpr (DofIndexed<T>)
                return element_.dofs();
            else {
                static const std::vector<PetscInt> empty;
                return empty;
            }
        }

        /// Forwards to T::density when T has it; 0 otherwise.
        double density() const override
        {
            if constexpr (Inertial<const T>)
                return element_.density();
            else
                return 0.0;
        }
        /// Forwards to T::set_density when T has it; no operation otherwise.
        void set_density(double rho) override
        {
            if constexpr (DensitySettable<T>)
                element_.set_density(rho);
        }
        /// Forwards to T::add_mass when T has it; no operation otherwise.
        void add_mass(Mat M) override
        {
            if constexpr (MassAssembling<T>)
                element_.add_mass(M);
        }
        /// Forwards to T::add_lumped_mass when T has it; no operation otherwise.
        void add_lumped_mass(petsc::DofField m) override
        {
            if constexpr (MassLumping<T>)
                element_.add_lumped_mass(m);
        }
        /// Forwards to T::add_body_force when T has it, and refuses otherwise.
        void add_body_force(const std::array<double, 3>& b, petsc::DofField f) override
        {
            if constexpr (BodyLoadable<T>) {
                element_.add_body_force(b, f);
            } else {
                throw Error{ErrorKind::usage,
                            "fall_n::elem::StructuralElement::add_body_force: the held element "
                            "takes no body force"};
            }
        }
        /// Forwards to T::add_K_sigma when T has it, and refuses otherwise.
        void add_K_sigma(petsc::DofField u, Mat K) override
        {
            if constexpr (GeometricAssembling<T>) {
                element_.add_K_sigma(u, K);
            } else {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::elem::StructuralElement::add_K_sigma: the held element has no geometric stiffness"};
            }
        }
        /// Forwards to T::set_lumping when T has it, and refuses a lumped form otherwise.
        void set_lumping(Lumping policy) override
        {
            if constexpr (LumpingSettable<T>) {
                element_.set_lumping(policy);
            } else if (is_lumped(policy)) {
                throw Error{
                    ErrorKind::usage,
                    "fall_n::elem::StructuralElement::set_lumping: the held element has the consistent "
                    "mass alone"};
            }
        }
        /// Forwards to T::lumping when T has it; Lumping::consistent otherwise.
        Lumping lumping() const override
        {
            if constexpr (LumpingReadable<const T>)
                return element_.lumping();
            else
                return Lumping::consistent;
        }

        /// typeid(T).
        const std::type_info& concrete_type() const noexcept override { return typeid(T); }
        /// Address of element_, read only.
        const void* raw_ptr() const noexcept override { return &element_; }
        /// Address of element_.
        void* raw_ptr() noexcept override { return &element_; }

        /// The mat::SectionSnapshot of every section of T, in order; empty when T has no
        /// sections. An element that stores the strain of its sections does not read u_local.
        std::vector<fall_n::mat::SectionSnapshot>
        section_snapshots([[maybe_unused]] petsc::DofField u_local) const override
        {
            if constexpr (Sectioned<const T>) {
                const auto& secs = hosted_sections(element_, u_local);
                std::vector<fall_n::mat::SectionSnapshot> result;
                result.reserve(secs.size());
                for (const auto& s : secs)
                    result.push_back(s.snapshot());
                return result;
            } else {
                return {};
            }
        }
    };

    std::unique_ptr<Interface> impl_; ///< the held element in its Holder; null only after a move

public:
    /// Wraps element; the conversion is implicit, so any FiniteElement converts to the handle.
    ///
    /// The constraint excludes StructuralElement itself, so a handle argument selects the copy
    /// constructor and a handle never wraps another handle.
    ///
    /// \tparam T       concrete element type, a model of FiniteElement
    /// \param element  the element, moved into the Holder that the handle allocates
    template <FiniteElement T>
        requires(!std::same_as<std::remove_cvref_t<T>, StructuralElement>)
    StructuralElement(T element) // NOLINT(google-explicit-constructor)
        : impl_(std::make_unique<Holder<std::remove_cvref_t<T>>>(std::move(element)))
    {
    }

    /// Deep copy: clones the element of other, section state included.
    StructuralElement(const StructuralElement& other) : impl_(other.impl_->clone()) {}

    /// Deep copy by copy-and-swap; this handle is unchanged when the copy throws.
    StructuralElement& operator=(const StructuralElement& other)
    {
        StructuralElement tmp(other);
        impl_.swap(tmp.impl_);
        return *this;
    }

    /// Takes the element of the source, which then holds none.
    StructuralElement(StructuralElement&&) noexcept = default;
    /// Takes the element of the source, which then holds none.
    StructuralElement& operator=(StructuralElement&&) noexcept = default;
    /// Destroys the held element.
    ~StructuralElement() = default;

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
    /// Number of integration points (section stations) of the element.
    auto num_points() const -> std::size_t { return impl_->num_points(); }
    /// DMPlex point id of the cell of the element.
    auto plex_id() const -> PetscInt { return impl_->plex_id(); }
    /// Whether the held element has the local kernel of the parallel assembly, gather,
    /// internal_force, K_T and dofs (it models KernelEvaluating). The handle offers the four
    /// members whatever it holds, so the analyses ask this to choose the path.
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

    /// Gives the held element the committed history of the one that other holds, and discards
    /// its trial.
    ///
    /// \return false when the two hold elements of different types or of a type without
    ///         take_history (elem::HistoryTaking), or when the element refuses the history; the
    ///         held element has then not changed
    [[nodiscard]] bool take_history(const StructuralElement& other)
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
    /// Selects the form of the element mass matrix.
    ///
    /// \throws fall_n::Error of kind usage for a lumped form when the held element has the
    ///         consistent mass alone
    void set_lumping(Lumping policy) { impl_->set_lumping(policy); }
    /// Form of the element mass matrix; Lumping::consistent when the element has one form.
    auto lumping() const -> Lumping { return impl_->lumping(); }

    /// Dynamic type of the held element, typeid of its concrete type.
    const std::type_info& concrete_type() const noexcept { return impl_->concrete_type(); }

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

// The handle models FiniteElement, so Model and the analyses accept it as an element type.
static_assert(FiniteElement<StructuralElement>,
              "StructuralElement must satisfy the FiniteElement concept");

// The handle offers every optional member it forwards, so callers never probe it.
static_assert(KernelEvaluating<StructuralElement>);
static_assert(Gathering<const StructuralElement> && ForceEvaluating<StructuralElement> &&
              TangentEvaluating<StructuralElement> && DofIndexed<StructuralElement>);
static_assert(Inertial<const StructuralElement> && DensitySettable<StructuralElement> &&
              MassAssembling<StructuralElement>);
static_assert(LumpingSettable<StructuralElement> && LumpingReadable<const StructuralElement>);
static_assert(SectionReporting<const StructuralElement>);

/// Whether the element held by handle has the local kernel of the parallel assembly,
/// StructuralElement::evaluates_kernel; see evaluates_kernel(const Element&).
[[nodiscard]] inline bool evaluates_kernel(const StructuralElement& handle) noexcept
{
    return handle.evaluates_kernel();
}

} // namespace fall_n::elem
