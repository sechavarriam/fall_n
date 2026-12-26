// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// Type-erased constitutive handles. Material<Space> owns one material instance and one
/// stress update behind a virtual interface; built from a law alone (Material{law}), it deduces
/// its space and picks the update by the tier of the law. MaterialRef and MaterialConstRef view
/// a pair owned elsewhere, and mat::StateRef carries internal variables for state injection. The
/// holders of mat::detail adapt any instance and update to that interface. Implements the
/// external polymorphism pattern [Cleeland1997_ExternalPolymorphism] as value-semantic type
/// erasure [Iglberger2023_DesignPrinciplesCpp].

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mat/Block.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/HostPoint.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/Prototype.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/detail/PointInstance.hh>
#include <fall_n/mat/detail/PrototypeInstance.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/spaces.hh>
#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n {

template <class Space>
class Material;
template <class Space>
class MaterialConstRef;
template <class Space>
class MaterialRef;

namespace mat {

/// Reference to the internal variables of a law without their type, which Material::state()
/// returns and Material::set_state takes. It is mat::AnyRef: from(value) makes one, as<T>()
/// reads it and throws an Error of kind usage when the object is of another type.
using StateRef = AnyRef;

} // namespace mat

namespace mat::detail {

template <class Space>
class Interface;

/// Size in bytes of the inline buffer of MaterialRef and MaterialConstRef, three pointers
/// (vtable, instance, update). The constructors of ConstRefHolder and RefHolder check at compile
/// time that the holder fits in it and needs no more than the alignment of void*.
inline constexpr std::size_t ref_buffer_size = 3U * sizeof(void*);

/// Read-only virtual interface of the erased material, for evaluation, snapshots and cloning.
///
/// MaterialConstRef calls through it. Interface extends it for Material and MaterialRef.
/// Holder, RefHolder and ConstRefHolder implement it for one instance type and one stress
/// update. Here σ and ε are the generalized stress and strain of Space (Voigt vectors
/// for a continuum, section resultants and generalized strains for beams and shells), α the
/// internal variables and D = ∂σ/∂ε the tangent.
///
/// \tparam Space  constitutive space (ContinuumSpace, BeamSpace or ShellSpace). It
///                         supplies strain_type, stress_type and dim
template <class Space>
class ConstInterface {
    /// Strain type of the space, Space::strain_type.
    using strain_type = typename Space::strain_type;
    /// Stress type of the space.
    using stress_type = typename Space::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

public:
    /// Ends the holder. An owning holder destroys its instance and update.
    virtual ~ConstInterface() = default;

    /// Owning deep copy, a Holder with copies of the instance and the stress update.
    ///
    /// \return  the copy, owned by the caller
    virtual std::unique_ptr<Interface<Space>> clone_owned() const = 0;
    /// Builds in memory a ConstRefHolder that views the same instance and update.
    ///
    /// It cannot throw, so MaterialConstRef replaces its holder in place.
    ///
    /// \param memory  inline buffer of a MaterialConstRef, not owned. It receives the holder
    /// \pre  memory is aligned for void*, spans ref_buffer_size bytes and holds no live object
    ///       (not checked)
    virtual void clone_const_ref(void* memory) const noexcept = 0;

    /// Tangent D₀ of the virgin point, at zero strain and before any commit.
    ///
    /// It is the initial stiffness of the law (mat::initial_tangent) and does not change when the
    /// point commits. The elements assemble their linear stiffness from it, so that stiffness is
    /// the same before and after a preload. The current tangent is tangent(strain()).
    virtual tangent_type tangent() const = 0;
    /// Strain stored in the instance by the last set_strain or commit.
    virtual const strain_type& strain() const = 0;
    /// Stress σ(k) at strain k with the committed internal variables. Nothing changes.
    virtual stress_type stress(const strain_type& k) const = 0;
    /// Stress at the kinematic carrier of a continuum point. Nothing changes.
    ///
    /// The stress update routes the call. A law with a kin::Measures overload reads kin, and any
    /// other law reads make_strain<strain_type>(kin), the active Voigt strain.
    virtual stress_type stress(const fall_n::kin::Measures<Space::dim>& kin) const = 0;
    /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
    virtual tangent_type tangent(const strain_type& k) const = 0;
    /// Tangent at the kinematic carrier of a continuum point, routed as stress(kin) is.
    virtual tangent_type tangent(const fall_n::kin::Measures<Space::dim>& kin) const = 0;
    /// Internal fields of the instance for output. Empty unless a holder overrides it.
    virtual FieldSnapshot field_snapshot() const { return {}; }
    /// Committed internal variables of the instance, as a reference that set_state accepts;
    /// empty when the instance keeps none. It refers into the instance, so it stays valid until
    /// the instance commits or takes another state. Empty unless a holder overrides it.
    virtual StateRef state() const { return {}; }
    /// Section properties and fiber samples for output. Empty unless a holder overrides it.
    virtual SectionSnapshot section_snapshot() const { return {}; }

    /// Points of the state-based core with the law and the internal variables of this one, or
    /// nothing when the material is not hosted on that core.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    virtual std::optional<Block<Space>> core_points(std::size_t /*num_points*/,
                                                    AnyRef /*host*/) const
    {
        return std::nullopt;
    }
};

/// True when the instance M accepts the internal variables of its law through
/// set_state(const state_type&). A mat::Instance of a driven law, or of a law with set_state,
/// models it.
///
/// \tparam M  instance type
template <typename M>
concept StateSettable = requires {
    typename MaterialLaw<M>::state_type;
} && requires(M& m, const typename MaterialLaw<M>::state_type& a) { m.set_state(a); };

/// Mutable virtual interface of the erased material.
///
/// Adds to ConstInterface the strain setter, commit, revert and state injection. commit and
/// revert keep one meaning across laws, instances, elements and models. commit accepts a
/// converged strain and advances the internal variables from the committed ones. revert discards
/// what was not committed.
///
/// \tparam Space  constitutive space, as in ConstInterface
template <class Space>
class Interface : public ConstInterface<Space> {
    /// Strain type of the space, Space::strain_type.
    using strain_type = typename Space::strain_type;

public:
    /// Builds in memory a RefHolder that views the same instance and update.
    ///
    /// It cannot throw, so MaterialRef replaces its holder in place.
    ///
    /// \param memory  inline buffer of a MaterialRef, not owned. It receives the holder
    /// \pre  memory is aligned for void*, spans ref_buffer_size bytes and holds no live object
    ///       (not checked)
    virtual void clone_ref(void* memory) const noexcept = 0;
    /// Stores strain state in the instance. The internal variables do not change.
    virtual void set_strain(const strain_type& state) = 0;
    /// Stores strain state in the instance by move. The internal variables do not change.
    virtual void set_strain(strain_type&& state) = 0;
    /// Accepts the converged strain k. The update advances α and the instance stores k.
    virtual void commit(const strain_type& k) = 0;
    /// Accepts the converged carrier kin of a continuum point, routed as stress(kin) is.
    virtual void commit(const fall_n::kin::Measures<Space::dim>& kin) = 0;
    /// Discards what was not committed, as far as the stress update and the storage allow.
    ///
    /// InelasticUpdate and ProblemUpdate drop a pending trial strain of a TrialStrain storage.
    /// ElasticUpdate does nothing.
    virtual void revert() = 0;

    /// Replaces the internal variables with the object state refers to, for FE² state transfer.
    ///
    /// The default rejects every injection.
    ///
    /// \throws fall_n::Error of kind unsupported always, unless a holder overrides it
    virtual void set_state(StateRef /*state*/)
    {
        throw Error{ErrorKind::unsupported,
                    "fall_n::Material::set_state: the material does not accept injected internal "
                    "variables. Check can_set_state() before the call."};
    }

    /// True when set_state can inject into the concrete instance. The default is false.
    virtual bool can_set_state() const noexcept { return false; }
};

/// Reference to the committed internal variables of an instance, empty when the instance keeps
/// none (it does not model Stateful).
///
/// \tparam MaterialType  instance type
/// \param material  instance to read; the reference points into it
template <typename MaterialType>
[[nodiscard]] StateRef state_ref(const MaterialType& material)
{
    if constexpr (requires {
                      { material.variables_ref() } -> std::same_as<StateRef>;
                  }) {
        return material.variables_ref();
    } else if constexpr (Stateful<const MaterialType>) {
        return StateRef::from(material.state());
    } else {
        return {};
    }
}

/// Internal fields of an instance for output.
///
/// When the instance is Stateful and the type of material.state() models FieldSource, the state
/// writes its own fields through fields(state, snapshot).
///
/// \tparam MaterialType  instance type
/// \param material  instance to read
/// \return  the snapshot. Fields the instance does not have stay empty
template <typename MaterialType>
FieldSnapshot field_snapshot(const MaterialType& material)
{
    FieldSnapshot snap;

    if constexpr (requires {
                      { material.named_fields() } -> std::same_as<FieldSnapshot>;
                  }) {
        snap = material.named_fields();
    } else if constexpr (Stateful<const MaterialType>) {
        using Variables = std::remove_cvref_t<decltype(material.state())>;
        if constexpr (FieldSource<Variables>) {
            fields(material.state(), snap);
        }
    }

    return snap;
}

/// Section properties and fiber samples of an instance for output.
///
/// A BeamSectionLaw (young_modulus(), shear_modulus() and area()) fills the beam block.
/// Inertias, torsion constant and shear factors are read when the law has them (the concepts
/// of mat::detail in SectionSnapshot.hh), and shear_factor() fills both directions when
/// per-axis factors are missing. A ShellSectionLaw (young_modulus(), poisson_ratio() and
/// thickness()) fills the shell block. A FiberSampledLaw (fiber_field_snapshot(ε)) fills the
/// fiber view at the stored strain. That view points into a cache owned by the law and stays
/// valid until the next call on the same law or the end of the law.
///
/// \tparam MaterialType  instance type with law() and strain()
/// \param material  instance to read
/// \return  the snapshot. Blocks the law does not support stay empty
template <typename MaterialType>
SectionSnapshot law_section_snapshot(const MaterialType& material)
{
    SectionSnapshot snap;

    const auto& relation = material.law();

    if constexpr (BeamSectionLaw<decltype(relation)>) {
        BeamSnapshot beam;
        beam.young_modulus = relation.young_modulus();
        beam.shear_modulus = relation.shear_modulus();
        beam.area = relation.area();

        if constexpr (detail::InertiaY<decltype(relation)>) {
            beam.inertia_y = relation.inertia_y();
        } else if constexpr (detail::Inertia<decltype(relation)>) {
            beam.inertia_y = relation.moment_of_inertia();
        }

        if constexpr (detail::InertiaZ<decltype(relation)>) {
            beam.inertia_z = relation.inertia_z();
        }

        if constexpr (detail::TorsionConstant<decltype(relation)>) {
            beam.torsion_constant = relation.torsional_constant();
        }

        if constexpr (detail::ShearCorrectionY<decltype(relation)>) {
            beam.shear_factor_y = relation.shear_correction_y();
        } else if constexpr (detail::ShearFactor<decltype(relation)>) {
            beam.shear_factor_y = relation.shear_factor();
        }

        if constexpr (detail::ShearCorrectionZ<decltype(relation)>) {
            beam.shear_factor_z = relation.shear_correction_z();
        } else if constexpr (detail::ShearFactor<decltype(relation)>) {
            beam.shear_factor_z = relation.shear_factor();
        }

        snap.beam = beam;
    }

    if constexpr (ShellSectionLaw<decltype(relation)>) {
        ShellSnapshot shell;
        shell.young_modulus = relation.young_modulus();
        shell.poisson_ratio = relation.poisson_ratio();
        if constexpr (detail::ShearModulus<decltype(relation)>) {
            shell.shear_modulus = relation.shear_modulus();
        }
        shell.thickness = relation.thickness();
        if constexpr (detail::ShearFactor<decltype(relation)>) {
            shell.shear_factor = relation.shear_factor();
        }
        snap.shell = shell;
    }

    if constexpr (FiberSampledLaw<decltype(relation), decltype(material.strain())>) {
        const auto samples = relation.fiber_field_snapshot(material.strain());
        snap.fibers.assign(samples.begin(), samples.end());
    }

    return snap;
}

/// Section properties and fiber samples of an instance for output: those the instance gives
/// through its own section_snapshot(), and otherwise those of its law, see law_section_snapshot.
///
/// \tparam MaterialType  instance type
/// \param material  instance to read
template <typename MaterialType>
SectionSnapshot section_snapshot(const MaterialType& material)
{
    if constexpr (requires { material.section_snapshot(); }) {
        return material.section_snapshot();
    } else {
        return law_section_snapshot(material);
    }
}

template <typename MaterialType, typename UpdatePolicy>
class ConstRefHolder;

template <typename MaterialType, typename UpdatePolicy>
class RefHolder;

/// Stress at the carrier kin through integrator.
///
/// Calls the integrator's kin::Measures overload when it has one (KinematicStress). Otherwise
/// the integrator receives make_strain<StrainType>(kin). The three holders share this
/// routing.
///
/// \tparam StrainType  strain type of the instance
/// \tparam UpdatePolicy  stress update
/// \tparam MaterialType  instance type
/// \tparam Dim  spatial dimension of the carrier
/// \param integrator  stress update
/// \param material  instance to evaluate
/// \param kin  kinematic carrier of a continuum point
/// \return  the stress σ
template <typename StrainType, typename UpdatePolicy, typename MaterialType, std::size_t Dim>
auto dispatch_stress(const UpdatePolicy& integrator,
                     const MaterialType& material,
                     const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (KinematicStress<UpdatePolicy, MaterialType, Dim>) {
        return integrator.stress(material, kin);
    } else {
        return integrator.stress(material, make_strain<StrainType>(kin));
    }
}

/// Tangent at the carrier kin through integrator, routed as dispatch_stress is.
///
/// \tparam StrainType  strain type of the instance
/// \tparam UpdatePolicy  stress update
/// \tparam MaterialType  instance type
/// \tparam Dim  spatial dimension of the carrier
/// \param integrator  stress update
/// \param material  instance to evaluate
/// \param kin  kinematic carrier of a continuum point
/// \return  the tangent D
template <typename StrainType, typename UpdatePolicy, typename MaterialType, std::size_t Dim>
auto dispatch_tangent(const UpdatePolicy& integrator,
                      const MaterialType& material,
                      const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (KinematicTangent<UpdatePolicy, MaterialType, Dim>) {
        return integrator.tangent(material, kin);
    } else {
        return integrator.tangent(material, make_strain<StrainType>(kin));
    }
}

/// Commit of the carrier kin through integrator, routed as dispatch_stress is.
///
/// \tparam StrainType  strain type of the instance
/// \tparam UpdatePolicy  stress update
/// \tparam MaterialType  instance type
/// \tparam Dim  spatial dimension of the carrier
/// \param integrator  stress update
/// \param material  instance whose internal variables and stored strain advance
/// \param kin  converged kinematic carrier of a continuum point
template <typename StrainType, typename UpdatePolicy, typename MaterialType, std::size_t Dim>
void dispatch_commit(const UpdatePolicy& integrator,
                     MaterialType& material,
                     const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (KinematicCommit<UpdatePolicy, MaterialType, Dim>) {
        integrator.commit(material, kin);
    } else {
        integrator.commit(material, make_strain<StrainType>(kin));
    }
}

/// Owning holder that keeps one instance and one stress update by value.
///
/// Every call of Interface goes through the update, which reaches the law of the instance.
/// Material keeps one Holder on the heap.
///
/// \tparam MaterialType  instance type, normally mat::Instance<Law, Storage>. It provides
///                       space_type, strain(), set_strain(), initial_tangent() and law()
/// \tparam UpdatePolicy  stress update modeling StressUpdate for MaterialType
template <typename MaterialType, typename UpdatePolicy>
class Holder : public Interface<typename MaterialType::space_type> {
    /// Constitutive space of the instance.
    using space_type = typename MaterialType::space_type;
    /// Strain type of the space.
    using strain_type = typename space_type::strain_type;
    /// Stress type of the space.
    using stress_type = typename space_type::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

    /// The instance, with its law, stored strain and, for a driven law, internal variables.
    MaterialType material_;
    /// Stress update that routes stress, tangent, commit and revert to the law.
    UpdatePolicy integrator_;

public:
    /// Takes material and integrator by move.
    explicit Holder(MaterialType material, UpdatePolicy integrator)
        : material_{std::move(material)}, integrator_{std::move(integrator)}
    {
    }

    /// Initial tangent of the instance, see ConstInterface::tangent().
    tangent_type tangent() const override { return material_.initial_tangent(); }

    /// Strain stored in the instance.
    const strain_type& strain() const override { return material_.strain(); }

    /// Stores state in the instance.
    void set_strain(const strain_type& state) override { material_.set_strain(state); }

    /// Stores state in the instance by move.
    void set_strain(strain_type&& state) override { material_.set_strain(std::move(state)); }

    /// Stress of the update at strain k.
    stress_type stress(const strain_type& k) const override
    {
        return integrator_.stress(material_, k);
    }

    /// Stress of the update at the carrier kin, see dispatch_stress.
    stress_type stress(const fall_n::kin::Measures<space_type::dim>& kin) const override
    {
        return dispatch_stress<strain_type>(integrator_, material_, kin);
    }

    /// Tangent of the update at strain k.
    tangent_type tangent(const strain_type& k) const override
    {
        return integrator_.tangent(material_, k);
    }

    /// Tangent of the update at the carrier kin, see dispatch_tangent.
    tangent_type tangent(const fall_n::kin::Measures<space_type::dim>& kin) const override
    {
        return dispatch_tangent<strain_type>(integrator_, material_, kin);
    }

    /// Commit of the converged strain k through the update.
    void commit(const strain_type& k) override { integrator_.commit(material_, k); }

    /// Commit of the converged carrier kin, see dispatch_commit.
    void commit(const fall_n::kin::Measures<space_type::dim>& kin) override
    {
        dispatch_commit<strain_type>(integrator_, material_, kin);
    }

    /// Revert through the update, see Interface::revert().
    void revert() override { integrator_.revert(material_); }

    /// Replaces the internal variables with the object state refers to, through the instance's
    /// set_state (mat::Instance::set_state).
    ///
    /// \param state  reference to an object of the law's state_type, not owned
    /// \throws fall_n::Error of kind usage when state refers to another type, and of kind
    ///         unsupported when the instance has no set_state
    void set_state(StateRef state) override
    {
        if constexpr (StateSettable<MaterialType>) {
            material_.set_state(state.as<typename MaterialLaw<MaterialType>::state_type>());
        } else {
            throw Error{ErrorKind::unsupported,
                        "fall_n::Material::set_state: the instance has no "
                        "set_state(state_type). Check can_set_state() before the call."};
        }
    }

    /// True when the instance has set_state.
    bool can_set_state() const noexcept override { return StateSettable<MaterialType>; }

    /// Internal fields of the instance, see detail::field_snapshot.
    FieldSnapshot field_snapshot() const override { return detail::field_snapshot(material_); }

    /// Committed internal variables of the instance, see ConstInterface::state.
    StateRef state() const override { return detail::state_ref(material_); }

    /// Section properties of the instance, see detail::section_snapshot.
    SectionSnapshot section_snapshot() const override
    {
        return detail::section_snapshot(material_);
    }

    /// Deep copy of the instance and the update. Copying a mat::Instance also copies its law.
    std::optional<Block<space_type>> core_points([[maybe_unused]] std::size_t num_points,
                                                 [[maybe_unused]] AnyRef host) const override
    {
        if constexpr (requires { material_.host_points(num_points, host); }) {
            return material_.host_points(num_points, host);
        } else if constexpr (requires { material_.points().create(num_points); }) {
            auto points = material_.points().create(num_points);
            if constexpr (Stateful<const MaterialType>) {
                for (std::size_t i = 0; i < num_points; ++i) {
                    points.set_variables(i, material_.state());
                }
            }
            return Block<space_type>{std::move(points)};
        } else {
            return std::nullopt;
        }
    }
    std::unique_ptr<Interface<space_type>> clone_owned() const override
    {
        return std::make_unique<Holder>(*this);
    }

    /// Builds in memory a read-only view of this holder's instance and update.
    void clone_const_ref(void* memory) const noexcept override
    {
        using View = ConstRefHolder<const MaterialType, const UpdatePolicy>;
        std::construct_at(static_cast<View*>(memory), material_, integrator_);
    }

    /// Builds in memory a mutable view of this holder's instance and update.
    ///
    /// The const_cast is sound because the only caller is MaterialRef(Material&), which holds the
    /// owning Material as non-const.
    void clone_ref(void* memory) const noexcept override
    {
        using View = RefHolder<MaterialType, UpdatePolicy>;
        std::construct_at(static_cast<View*>(memory), const_cast<MaterialType&>(material_),
                          const_cast<UpdatePolicy&>(integrator_));
    }
};

/// Non-owning read-only holder with pointers to an instance and an update owned elsewhere.
///
/// It is three pointers in size (vtable, instance, update) and lives in the inline buffer of
/// MaterialConstRef.
///
/// \tparam MaterialType  instance type, const-qualified when built from a const instance
/// \tparam UpdatePolicy  stress update type, const-qualified likewise
template <typename MaterialType, typename UpdatePolicy>
class ConstRefHolder
    : public ConstInterface<typename std::remove_cvref_t<MaterialType>::space_type> {
    /// Instance type without cv and reference.
    using instance_type = std::remove_cvref_t<MaterialType>;
    /// Constitutive space of the instance.
    using space_type = typename instance_type::space_type;
    /// Strain type of the space.
    using strain_type = typename space_type::strain_type;
    /// Stress type of the space.
    using stress_type = typename space_type::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
    /// Owning holder that clone_owned builds.
    using OwningModel = Holder<std::remove_cv_t<MaterialType>, std::remove_cv_t<UpdatePolicy>>;

    /// Viewed instance, not owned. Never null after construction.
    MaterialType* material_{nullptr};
    /// Viewed stress update, not owned. Never null after construction.
    UpdatePolicy* integrator_{nullptr};

public:
    /// View of material and integrator. Both must outlive the holder (not checked).
    ConstRefHolder(MaterialType& material, UpdatePolicy& integrator) noexcept
        : material_{std::addressof(material)}, integrator_{std::addressof(integrator)}
    {
        static_assert(sizeof(ConstRefHolder) <= ref_buffer_size,
                      "ConstRefHolder does not fit in the inline buffer of MaterialConstRef");
        static_assert(
            alignof(ConstRefHolder) <= alignof(void*),
            "ConstRefHolder needs more alignment than the buffer of MaterialConstRef has");
    }

    /// Initial tangent of the viewed instance, see ConstInterface::tangent().
    tangent_type tangent() const override { return material_->initial_tangent(); }

    /// Strain stored in the viewed instance.
    const strain_type& strain() const override { return material_->strain(); }

    /// Stress of the update at strain k.
    stress_type stress(const strain_type& k) const override
    {
        return integrator_->stress(*material_, k);
    }

    /// Stress of the update at the carrier kin, see dispatch_stress.
    stress_type stress(const fall_n::kin::Measures<space_type::dim>& kin) const override
    {
        return dispatch_stress<strain_type>(*integrator_, *material_, kin);
    }

    /// Tangent of the update at strain k.
    tangent_type tangent(const strain_type& k) const override
    {
        return integrator_->tangent(*material_, k);
    }

    /// Tangent of the update at the carrier kin, see dispatch_tangent.
    tangent_type tangent(const fall_n::kin::Measures<space_type::dim>& kin) const override
    {
        return dispatch_tangent<strain_type>(*integrator_, *material_, kin);
    }

    /// Internal fields of the viewed instance, see detail::field_snapshot.
    FieldSnapshot field_snapshot() const override { return detail::field_snapshot(*material_); }

    /// Committed internal variables of the viewed instance, see ConstInterface::state.
    StateRef state() const override { return detail::state_ref(*material_); }

    /// Section properties of the viewed instance, see detail::section_snapshot.
    SectionSnapshot section_snapshot() const override
    {
        return detail::section_snapshot(*material_);
    }

    /// Owning deep copy of the viewed instance and update.
    std::unique_ptr<Interface<space_type>> clone_owned() const override
    {
        return std::make_unique<OwningModel>(*material_, *integrator_);
    }

    /// Copies this view into memory.
    void clone_const_ref(void* memory) const noexcept override
    {
        std::construct_at(static_cast<ConstRefHolder*>(memory), *this);
    }
};

/// Non-owning mutable holder with pointers to an instance and an update owned elsewhere.
///
/// It is three pointers in size (vtable, instance, update) and lives in the inline buffer of
/// MaterialRef.
///
/// \tparam MaterialType  instance type
/// \tparam UpdatePolicy  stress update type
template <typename MaterialType, typename UpdatePolicy>
class RefHolder : public Interface<typename std::remove_cvref_t<MaterialType>::space_type> {
    /// Instance type without cv and reference.
    using instance_type = std::remove_cvref_t<MaterialType>;
    /// Constitutive space of the instance.
    using space_type = typename instance_type::space_type;
    /// Strain type of the space.
    using strain_type = typename space_type::strain_type;
    /// Stress type of the space.
    using stress_type = typename space_type::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
    /// Owning holder that clone_owned builds.
    using OwningModel = Holder<std::remove_cv_t<MaterialType>, std::remove_cv_t<UpdatePolicy>>;

    /// Viewed instance, not owned. Never null after construction.
    MaterialType* material_{nullptr};
    /// Viewed stress update, not owned. Never null after construction.
    UpdatePolicy* integrator_{nullptr};

public:
    /// View of material and integrator. Both must outlive the holder (not checked).
    RefHolder(MaterialType& material, UpdatePolicy& integrator) noexcept
        : material_{std::addressof(material)}, integrator_{std::addressof(integrator)}
    {
        static_assert(sizeof(RefHolder) <= ref_buffer_size,
                      "RefHolder does not fit in the inline buffer of MaterialRef");
        static_assert(alignof(RefHolder) <= alignof(void*),
                      "RefHolder needs more alignment than the buffer of MaterialRef has");
    }

    /// Initial tangent of the viewed instance, see ConstInterface::tangent().
    tangent_type tangent() const override { return material_->initial_tangent(); }

    /// Strain stored in the viewed instance.
    const strain_type& strain() const override { return material_->strain(); }

    /// Stores state in the viewed instance.
    void set_strain(const strain_type& state) override { material_->set_strain(state); }

    /// Stores state in the viewed instance by move.
    void set_strain(strain_type&& state) override { material_->set_strain(std::move(state)); }

    /// Stress of the update at strain k.
    stress_type stress(const strain_type& k) const override
    {
        return integrator_->stress(*material_, k);
    }

    /// Stress of the update at the carrier kin, see dispatch_stress.
    stress_type stress(const fall_n::kin::Measures<space_type::dim>& kin) const override
    {
        return dispatch_stress<strain_type>(*integrator_, *material_, kin);
    }

    /// Tangent of the update at strain k.
    tangent_type tangent(const strain_type& k) const override
    {
        return integrator_->tangent(*material_, k);
    }

    /// Tangent of the update at the carrier kin, see dispatch_tangent.
    tangent_type tangent(const fall_n::kin::Measures<space_type::dim>& kin) const override
    {
        return dispatch_tangent<strain_type>(*integrator_, *material_, kin);
    }

    /// Commit of the converged strain k through the update.
    void commit(const strain_type& k) override { integrator_->commit(*material_, k); }

    /// Commit of the converged carrier kin, see dispatch_commit.
    void commit(const fall_n::kin::Measures<space_type::dim>& kin) override
    {
        dispatch_commit<strain_type>(*integrator_, *material_, kin);
    }

    /// Revert through the update, see Interface::revert().
    void revert() override { integrator_->revert(*material_); }

    /// Replaces the internal variables of the viewed instance, with the routes of
    /// Holder::set_state.
    ///
    /// \param state  reference to an object of the law's state_type, not owned
    /// \throws fall_n::Error of kind usage when state refers to another type, and of kind
    ///         unsupported when the instance has no injection route
    void set_state(StateRef state) override
    {
        using MT = std::remove_cvref_t<MaterialType>;
        if constexpr (StateSettable<MT>) {
            material_->set_state(state.as<typename MaterialLaw<MT>::state_type>());
        } else {
            throw Error{ErrorKind::unsupported,
                        "fall_n::MaterialRef::set_state: the instance has no "
                        "set_state(state_type). Check can_set_state() before the call."};
        }
    }

    /// True when the instance has set_state.
    bool can_set_state() const noexcept override
    {
        return StateSettable<std::remove_cvref_t<MaterialType>>;
    }

    /// Internal fields of the viewed instance, see detail::field_snapshot.
    FieldSnapshot field_snapshot() const override { return detail::field_snapshot(*material_); }

    /// Committed internal variables of the viewed instance, see ConstInterface::state.
    StateRef state() const override { return detail::state_ref(*material_); }

    /// Section properties of the viewed instance, see detail::section_snapshot.
    SectionSnapshot section_snapshot() const override
    {
        return detail::section_snapshot(*material_);
    }

    /// Owning deep copy of the viewed instance and update.
    std::unique_ptr<Interface<space_type>> clone_owned() const override
    {
        return std::make_unique<OwningModel>(*material_, *integrator_);
    }

    /// Builds in memory a read-only view of the same instance and update.
    void clone_const_ref(void* memory) const noexcept override
    {
        using ConstModel = ConstRefHolder<const MaterialType, const UpdatePolicy>;
        std::construct_at(static_cast<ConstModel*>(memory), *material_, *integrator_);
    }

    /// Copies this view into memory.
    void clone_ref(void* memory) const noexcept override
    {
        std::construct_at(static_cast<RefHolder*>(memory), *this);
    }
};

/// True when T is a specialization of mat::Instance, false for any other type.
///
/// \tparam T  type to classify
template <typename T>
inline constexpr bool is_instance_v = false;

/// True: Instance<R, S> is a specialization of mat::Instance.
///
/// \tparam R  law of the instance
/// \tparam S  strain storage of the instance
template <typename R, template <typename> class S>
inline constexpr bool is_instance_v<Instance<R, S>> = true;

/// Stress update that the one-argument constructor of Material pairs with a law of type L.
///
/// InelasticUpdate for a law with internal variables (InelasticLaw), whose commit advances
/// them, and ElasticUpdate for any other law, which has no state to commit.
///
/// \tparam L  law type modeling Law
template <Law L>
using DefaultUpdate = std::conditional_t<InelasticLaw<L>, InelasticUpdate, ElasticUpdate>;

/// Holder of a stateless material: one of its points, driven by PointUpdate.
///
/// \tparam Space  constitutive space of the material
/// \param material  the material, such as a fiber section
template <ConstitutiveSpace Space>
[[nodiscard]] std::unique_ptr<Interface<Space>> make_holder(Prototype<Space> material)
{
    return std::make_unique<Holder<PrototypeInstance<Space>, PointUpdate>>(
        PrototypeInstance<Space>{std::move(material)}, PointUpdate{});
}

/// Holder of a law on the state-based core: a PointInstance driven by PointUpdate.
///
/// \tparam L  a law that models mat::ConstitutiveLaw and reads no host context
/// \param law  the law, moved into the point
template <PointHosted L>
[[nodiscard]] std::unique_ptr<Interface<typename L::space_type>> make_holder(L law)
{
    return std::make_unique<Holder<PointInstance<L>, PointUpdate>>(PointInstance<L>{std::move(law)},
                                                                   PointUpdate{});
}

/// Holder of any other law: a mat::Instance with the stress update of its tier.
///
/// \tparam L  a law that does not model mat::ConstitutiveLaw
/// \param law  the law, moved into the instance
template <Law L>
    requires(!PointHosted<L>)
[[nodiscard]] std::unique_ptr<Interface<typename L::space_type>> make_holder(L law)
{
    return std::make_unique<Holder<Instance<L>, DefaultUpdate<L>>>(Instance<L>{std::move(law)},
                                                                   DefaultUpdate<L>{});
}

} // namespace mat::detail

/// Non-owning read-only handle to an instance and a stress update owned elsewhere.
///
/// Keeps a mat::detail::ConstRefHolder in an inline buffer of three pointers, so it does not
/// allocate. It is valid while the referred objects live, or while the Material it was taken
/// from lives and keeps its holder (no move from it and no assignment to it). Copies refer to
/// the same objects.
///
/// \tparam Space  constitutive space of the instance
template <class Space>
class MaterialConstRef {
    /// Strain type of the space.
    using strain_type = typename Space::strain_type;
    /// Stress type of the space.
    using stress_type = typename Space::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

    /// Inline storage of the ConstRefHolder, aligned for void*.
    alignas(void*) std::array<std::byte, mat::detail::ref_buffer_size> buffer_{};

    /// Address where the holder is built.
    void* storage() noexcept { return buffer_.data(); }

    /// The holder living in buffer_. std::launder because an assignment ends one holder and
    /// builds another, possibly of another type, at the same address.
    mat::detail::ConstInterface<Space>* pimpl() noexcept
    {
        return std::launder(reinterpret_cast<mat::detail::ConstInterface<Space>*>(buffer_.data()));
    }

    /// The holder living in buffer_, read-only.
    const mat::detail::ConstInterface<Space>* pimpl() const noexcept
    {
        return std::launder(
            reinterpret_cast<const mat::detail::ConstInterface<Space>*>(buffer_.data()));
    }

public:
    /// Constitutive space of the handle.
    using space_type = Space;

    /// Read-only view of material and integrator.
    ///
    /// \tparam MaterialType  instance type whose space_type is the handle's
    /// \tparam UpdatePolicy  stress update for MaterialType
    /// \param material  instance to view, not owned
    /// \param integrator  stress update to view, not owned
    /// \pre  material and integrator outlive the handle (not checked)
    template <typename MaterialType, typename UpdatePolicy>
    MaterialConstRef(MaterialType& material, UpdatePolicy& integrator)
    {
        using View = mat::detail::ConstRefHolder<const MaterialType, const UpdatePolicy>;
        std::construct_at(static_cast<View*>(storage()), material, integrator);
    }

    /// View of the instance and update that other owns.
    MaterialConstRef(Material<Space>& other);
    /// View of the instance and update that other owns.
    MaterialConstRef(const Material<Space>& other);
    /// View of the instance and update that other refers to. A const or temporary other is enough,
    /// because the view keeps no reference to the handle itself.
    MaterialConstRef(const MaterialRef<Space>& other);

    /// Copy of the view. Both handles refer to the same objects.
    MaterialConstRef(const MaterialConstRef& other) noexcept
    {
        other.pimpl()->clone_const_ref(storage());
    }

    /// Replaces the view with a copy of other's. Self-assignment changes nothing.
    ///
    /// Ends the holder and builds a copy of other's in the same buffer. Building a reference
    /// holder copies two pointers and cannot throw, so the handle is never left without one.
    MaterialConstRef& operator=(const MaterialConstRef& other) noexcept
    {
        if (this != &other) {
            std::destroy_at(pimpl());
            other.pimpl()->clone_const_ref(storage());
        }
        return *this;
    }

    /// Ends the holder. The referred objects are untouched.
    ~MaterialConstRef() { std::destroy_at(pimpl()); }

    /// Tangent D₀ of the virgin point, whatever the committed history. See
    /// mat::detail::ConstInterface::tangent().
    [[nodiscard]] tangent_type tangent() const { return pimpl()->tangent(); }
    /// Strain stored in the instance.
    [[nodiscard]] const strain_type& strain() const { return pimpl()->strain(); }
    /// Stress σ(k) at strain k with the committed internal variables.
    [[nodiscard]] stress_type stress(const strain_type& k) const { return pimpl()->stress(k); }
    /// Stress at the carrier kin of a continuum point.
    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<Space::dim>& kin) const
    {
        return pimpl()->stress(kin);
    }
    /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
    [[nodiscard]] tangent_type tangent(const strain_type& k) const { return pimpl()->tangent(k); }
    /// Tangent at the carrier kin of a continuum point.
    [[nodiscard]] tangent_type tangent(const fall_n::kin::Measures<Space::dim>& kin) const
    {
        return pimpl()->tangent(kin);
    }
    /// Internal fields of the instance for output.
    [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return pimpl()->field_snapshot(); }
    /// Committed internal variables of the instance, see mat::detail::ConstInterface::state.
    [[nodiscard]] mat::StateRef state() const { return pimpl()->state(); }
    /// Section properties and fiber samples of the instance for output.
    [[nodiscard]] mat::SectionSnapshot section_snapshot() const
    {
        return pimpl()->section_snapshot();
    }

    friend class Material<Space>;
    friend class MaterialRef<Space>;
};

/// Non-owning mutable handle to an instance and a stress update owned elsewhere.
///
/// Keeps a mat::detail::RefHolder in an inline buffer of three pointers, so it does not
/// allocate. It is valid while the referred objects live, or while the Material it was taken
/// from lives and keeps its holder. Copies refer to the same objects, and a commit through any
/// of them changes the shared instance.
///
/// \tparam Space  constitutive space of the instance
template <class Space>
class MaterialRef {
    /// Strain type of the space.
    using strain_type = typename Space::strain_type;
    /// Stress type of the space.
    using stress_type = typename Space::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

    /// Inline storage of the RefHolder, aligned for void*.
    alignas(void*) std::array<std::byte, mat::detail::ref_buffer_size> buffer_{};

    /// Address where the holder is built.
    void* storage() noexcept { return buffer_.data(); }

    /// The holder living in buffer_, laundered as MaterialConstRef does.
    mat::detail::Interface<Space>* pimpl() noexcept
    {
        return std::launder(reinterpret_cast<mat::detail::Interface<Space>*>(buffer_.data()));
    }

    /// The holder living in buffer_, read-only.
    const mat::detail::Interface<Space>* pimpl() const noexcept
    {
        return std::launder(reinterpret_cast<const mat::detail::Interface<Space>*>(buffer_.data()));
    }

public:
    /// Constitutive space of the handle.
    using space_type = Space;

    /// Mutable view of material and integrator.
    ///
    /// \tparam MaterialType  instance type whose space_type is the handle's
    /// \tparam UpdatePolicy  stress update modeling StressUpdate for MaterialType
    /// \param material  instance to view, not owned
    /// \param integrator  stress update to view, not owned
    /// \pre  material and integrator outlive the handle (not checked)
    template <typename MaterialType, typename UpdatePolicy>
        requires mat::StressUpdate<UpdatePolicy, MaterialType>
    MaterialRef(MaterialType& material, UpdatePolicy& integrator)
    {
        using View = mat::detail::RefHolder<MaterialType, UpdatePolicy>;
        std::construct_at(static_cast<View*>(storage()), material, integrator);
    }

    /// Mutable view of the instance and update that other owns.
    MaterialRef(Material<Space>& other);

    /// Copy of the view. Both handles refer to the same objects.
    MaterialRef(const MaterialRef& other) noexcept { other.pimpl()->clone_ref(storage()); }

    /// Replaces the view with a copy of other's, in place as MaterialConstRef does.
    /// Self-assignment changes nothing.
    MaterialRef& operator=(const MaterialRef& other) noexcept
    {
        if (this != &other) {
            std::destroy_at(pimpl());
            other.pimpl()->clone_ref(storage());
        }
        return *this;
    }

    /// Ends the holder. The referred objects are untouched.
    ~MaterialRef() { std::destroy_at(pimpl()); }

    /// Tangent D₀ of the virgin point, whatever the committed history. See
    /// mat::detail::ConstInterface::tangent().
    [[nodiscard]] tangent_type tangent() const { return pimpl()->tangent(); }
    /// Strain stored in the instance.
    [[nodiscard]] const strain_type& strain() const { return pimpl()->strain(); }
    /// Stores state in the instance. The internal variables do not change.
    void set_strain(const strain_type& state) { pimpl()->set_strain(state); }
    /// Stores state in the instance by move. The internal variables do not change.
    void set_strain(strain_type&& state) { pimpl()->set_strain(std::move(state)); }
    /// Stress σ(k) at strain k with the committed internal variables.
    [[nodiscard]] stress_type stress(const strain_type& k) const { return pimpl()->stress(k); }
    /// Stress at the carrier kin of a continuum point.
    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<Space::dim>& kin) const
    {
        return pimpl()->stress(kin);
    }
    /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
    [[nodiscard]] tangent_type tangent(const strain_type& k) const { return pimpl()->tangent(k); }
    /// Tangent at the carrier kin of a continuum point.
    [[nodiscard]] tangent_type tangent(const fall_n::kin::Measures<Space::dim>& kin) const
    {
        return pimpl()->tangent(kin);
    }
    /// Accepts the converged strain k. The update advances α and the instance stores k.
    void commit(const strain_type& k) { pimpl()->commit(k); }
    /// Accepts the converged carrier kin of a continuum point.
    void commit(const fall_n::kin::Measures<Space::dim>& kin) { pimpl()->commit(kin); }
    /// Discards what was not committed, see mat::detail::Interface::revert().
    void revert() { pimpl()->revert(); }
    /// Replaces the internal variables, see mat::detail::Holder::set_state.
    ///
    /// \throws fall_n::Error of kind usage when state refers to another type, and of kind
    ///         unsupported when the instance has no injection route
    void set_state(mat::StateRef state) { pimpl()->set_state(state); }
    /// True when set_state can inject into the instance.
    [[nodiscard]] bool can_set_state() const noexcept { return pimpl()->can_set_state(); }
    /// Internal fields of the instance for output.
    [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return pimpl()->field_snapshot(); }
    /// Committed internal variables of the instance, see mat::detail::ConstInterface::state.
    [[nodiscard]] mat::StateRef state() const { return pimpl()->state(); }
    /// Section properties and fiber samples of the instance for output.
    [[nodiscard]] mat::SectionSnapshot section_snapshot() const
    {
        return pimpl()->section_snapshot();
    }
    /// Read-only handle to the same instance and update. It stays valid after *this ends, for as
    /// long as the referred objects live.
    [[nodiscard]] MaterialConstRef<Space> cref() const { return MaterialConstRef<Space>(*this); }

    friend class Material<Space>;
    friend class MaterialConstRef<Space>;
};

/// Owning type-erased material, one instance and one stress update with value semantics.
///
/// Keeps a mat::detail::Holder through std::unique_ptr. Copies are deep, and copying a
/// mat::Instance also copies its law, so two Materials built on it never share state. A
/// moved-from Material holds nothing and accepts only assignment or destruction. Here σ and ε
/// are the generalized stress and strain of Space, α the internal variables and
/// D = ∂σ/∂ε the tangent. Rows and columns of D follow the component order of
/// Space::strain_type: the Voigt order for a continuum and the order of mat::BeamStrain for a
/// beam section, (ε, κ_y, κ_z, γ_y, γ_z, θ') in mat::Timoshenko3D, where tangent()(1, 1) is
/// ∂M_y/∂κ_y at the virgin point, the bending rigidity EI_y.
///
/// \tparam Space  constitutive space (ContinuumSpace, BeamSpace or ShellSpace)
template <class Space>
class Material {
    /// Strain type of the space.
    using strain_type = typename Space::strain_type;
    /// Stress type of the space.
    using stress_type = typename Space::stress_type;
    /// Square tangent matrix with one row and one column per strain component.
    using tangent_type =
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

    /// The owning holder. Null only after a move.
    std::unique_ptr<mat::detail::Interface<Space>> holder_;

public:
    /// Constitutive space of the handle.
    using space_type = Space;

    /// Takes ownership of material and integrator.
    ///
    /// \tparam MaterialType  instance type, normally mat::Instance<Law, Storage>. Its
    ///                       space_type must be the handle's (checked at compile time by the
    ///                       conversion of the holder pointer)
    /// \tparam UpdatePolicy  stress update modeling StressUpdate for the instance,
    ///                                  ElasticUpdate, InelasticUpdate or ProblemUpdate
    /// \param material  instance, moved into the holder
    /// \param integrator  stress update, moved into the holder
    template <typename MaterialType, typename UpdatePolicy>
        requires mat::StressUpdate<UpdatePolicy, MaterialType>
    Material(MaterialType material, UpdatePolicy integrator)
    {
        using Model = mat::detail::Holder<MaterialType, UpdatePolicy>;
        holder_ = std::make_unique<Model>(std::move(material), std::move(integrator));
    }

    /// Takes ownership of a law in one material point.
    ///
    /// A law that models mat::ConstitutiveLaw goes to a point of the state-based core
    /// (mat::PointBlock): the point keeps its committed internal variables and a trial, and a
    /// commit stores the strain in every law. Any other law goes to a mat::Instance with the
    /// default storage (mat::LastStrain) and the stress update of its tier, mat::InelasticUpdate
    /// for a law with internal variables and mat::ElasticUpdate otherwise. Another storage or
    /// update, such as mat::ProblemUpdate, goes through the two-argument constructor. The class
    /// template argument deduces from the law:
    ///
    /// \code
    /// Material steel{mat::LinearElastic3D{200.0e3, 0.3}};  // Material<mat::Solid3D>
    /// \endcode
    ///
    /// \tparam L  law type modeling mat::Law, whose space_type is Space; a mat::Instance
    ///            is not accepted, since it already names its storage
    /// \param law  the law, moved into the instance
    template <mat::Law L>
        requires(!mat::detail::is_instance_v<L> && std::same_as<typename L::space_type, Space> &&
                 mat::StressUpdate<mat::detail::DefaultUpdate<L>, mat::Instance<L>>)
    explicit Material(L law) : holder_{mat::detail::make_holder(std::move(law))}
    {
    }

    /// One point of a stateless material, such as a fiber section:
    ///
    /// \code
    /// Material column{mat::Prototype{section}};  // Material<mat::Timoshenko3D>
    /// \endcode
    ///
    /// The point starts virgin, keeps its own state and reports the strain of its last commit.
    /// While it is virgin a host takes from it the points that the material makes, which share
    /// the material.
    ///
    /// \param material  the material, shared with the points it makes
    explicit Material(mat::Prototype<Space> material)
        : holder_{mat::detail::make_holder(std::move(material))}
    {
    }

    /// Deep copy of other's instance and update.
    Material(const Material& other) : holder_(other.holder_->clone_owned()) {}

    /// Deep copy of what other refers to. Not explicit, so a view converts to a copy implicitly.
    Material(const MaterialConstRef<Space>& other) : holder_(other.pimpl()->clone_owned()) {}

    /// Deep copy of what other refers to. Not explicit, so a view converts to a copy implicitly.
    Material(const MaterialRef<Space>& other) : holder_(other.pimpl()->clone_owned()) {}

    /// Deep copy of other, by copy and swap.
    Material& operator=(const Material& other)
    {
        Material copy(other);
        holder_.swap(copy.holder_);
        return *this;
    }

    /// Tangent D₀ of the virgin point, whatever the committed history. See
    /// mat::detail::ConstInterface::tangent().
    [[nodiscard]] tangent_type tangent() const { return holder_->tangent(); }
    /// Strain stored in the instance by the last set_strain or commit.
    [[nodiscard]] const strain_type& strain() const { return holder_->strain(); }
    /// Stores state in the instance. The internal variables do not change.
    void set_strain(const strain_type& state) { holder_->set_strain(state); }
    /// Stores state in the instance by move. The internal variables do not change.
    void set_strain(strain_type&& state) { holder_->set_strain(std::move(state)); }
    /// Stress σ(k) at strain k with the committed internal variables. Nothing changes.
    [[nodiscard]] stress_type stress(const strain_type& k) const { return holder_->stress(k); }
    /// Stress at the carrier kin of a continuum point. Nothing changes.
    [[nodiscard]] stress_type stress(const fall_n::kin::Measures<Space::dim>& kin) const
    {
        return holder_->stress(kin);
    }
    /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
    [[nodiscard]] tangent_type tangent(const strain_type& k) const { return holder_->tangent(k); }
    /// Tangent at the carrier kin of a continuum point.
    [[nodiscard]] tangent_type tangent(const fall_n::kin::Measures<Space::dim>& kin) const
    {
        return holder_->tangent(kin);
    }
    /// Accepts the converged strain k. The update advances α and the instance stores k.
    void commit(const strain_type& k) { holder_->commit(k); }
    /// Accepts the converged carrier kin of a continuum point.
    void commit(const fall_n::kin::Measures<Space::dim>& kin) { holder_->commit(kin); }
    /// Discards what was not committed, see mat::detail::Interface::revert().
    void revert() { holder_->revert(); }
    /// Replaces the internal variables with the object state refers to, for FE² state transfer.
    ///
    /// \param state  reference to an object of the law's state_type, not owned
    /// \throws fall_n::Error of kind usage when state refers to another type, and of kind
    ///         unsupported when the instance has no injection route
    void set_state(mat::StateRef state) { holder_->set_state(state); }
    /// True when set_state can inject into the instance.
    [[nodiscard]] bool can_set_state() const noexcept { return holder_->can_set_state(); }
    /// Internal fields of the instance for output.
    [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return holder_->field_snapshot(); }
    /// Committed internal variables of the instance, see mat::detail::ConstInterface::state.
    [[nodiscard]] mat::StateRef state() const { return holder_->state(); }
    /// Section properties and fiber samples of the instance for output.
    [[nodiscard]] mat::SectionSnapshot section_snapshot() const
    {
        return holder_->section_snapshot();
    }
    /// Read-only view of the owned instance and update, valid while *this keeps its holder.
    [[nodiscard]] MaterialConstRef<Space> cref() const { return MaterialConstRef<Space>(*this); }
    /// Mutable view of the owned instance and update, valid while *this keeps its holder.
    [[nodiscard]] MaterialRef<Space> ref() { return MaterialRef<Space>(*this); }

    /// The points of a host made of this material, each with the internal variables that this
    /// one has now. With it a Material models mat::TypedMaterial.
    ///
    /// A law hosted on the state-based core gives one block that shares the law. Any other
    /// material gives one copy of itself per point, evaluated as this one is.
    ///
    /// \param num_points  number of points
    /// \param host        host of the points, read during the call only
    [[nodiscard]] mat::Block<Space> points(std::size_t num_points, mat::AnyRef host = {}) const;

    /// Destroys the holder, the instance and the update.
    ~Material() = default;
    /// Takes other's holder. other is left empty.
    Material(Material&&) = default;
    /// Takes other's holder and destroys the previous one. other is left empty.
    Material& operator=(Material&&) = default;

    friend class MaterialConstRef<Space>;
    friend class MaterialRef<Space>;
};

namespace mat::detail {

/// Points of a host that are one Material each, for a material outside the state-based core.
///
/// Every verb goes to the handle of its point, which evaluates from its committed variables and
/// keeps no trial, so a commit evaluates the law again.
///
/// \tparam Space  constitutive space of the points
template <class Space>
class HandlePoints {
public:
    /// Constitutive space of the points.
    using space_type = Space;
    /// Strain K.
    using strain_type = typename Space::strain_type;
    /// Stress T.
    using stress_type = typename Space::stress_type;
    /// Tangent D.
    using tangent_type = SpaceTangent<Space>;

    /// Copies of a material, one per point.
    ///
    /// \param like        material that each point copies, with its internal variables
    /// \param num_points  number of points
    HandlePoints(const Material<Space>& like, std::size_t num_points) : points_(num_points, like) {}

    /// One material per point, each with its internal variables.
    ///
    /// \param per_point  the material of each point, at least one
    /// \throws fall_n::Error of kind usage when the list is empty
    explicit HandlePoints(std::vector<Material<Space>> per_point) : points_{std::move(per_point)}
    {
        if (points_.empty()) {
            throw Error{ErrorKind::usage,
                        "fall_n::mixed_points: a host needs the material of at least one point"};
        }
    }

    /// Number of points.
    [[nodiscard]] std::size_t num_points() const noexcept { return points_.size(); }

    /// Stress and, when requested, tangent of point i at k from its committed variables.
    ///
    /// \throws fall_n::DomainError when the material has no solution at k
    LawStatus respond(std::size_t i,
                      const LawCause<Space>& k,
                      stress_type& stress,
                      tangent_type* tangent = nullptr)
    {
        stress = this->stress(i, k);
        if (tangent != nullptr) {
            *tangent = this->tangent(i, k);
        }
        return LawStatus::solved;
    }

    /// Tangent of point i at k from its committed variables.
    LawStatus linearize(std::size_t i, const LawCause<Space>& k, tangent_type& tangent)
    {
        tangent = this->tangent(i, k);
        return LawStatus::solved;
    }

    /// Accepts the converged kinematics k of point i.
    LawStatus commit(std::size_t i, const LawCause<Space>& k)
    {
        if (const auto* measures = carrier(k)) {
            points_[i].commit(*measures);
        } else {
            points_[i].commit(k.strain);
        }
        return LawStatus::solved;
    }

    /// Discards what the points did not commit.
    void revert()
    {
        for (auto& point : points_) {
            point.revert();
        }
    }

    /// Stress of point i at k from its committed variables. Nothing changes.
    [[nodiscard]] stress_type stress(std::size_t i, const LawCause<Space>& k) const
    {
        if (const auto* measures = carrier(k)) {
            return points_[i].stress(*measures);
        }
        return points_[i].stress(k.strain);
    }

    /// Tangent of point i at k from its committed variables. Nothing changes.
    [[nodiscard]] tangent_type tangent(std::size_t i, const LawCause<Space>& k) const
    {
        if (const auto* measures = carrier(k)) {
            return points_[i].tangent(*measures);
        }
        return points_[i].tangent(k.strain);
    }

    /// Tangent D₀ of the virgin material of the first point, or zero without points.
    [[nodiscard]] tangent_type initial_tangent() const
    {
        return points_.empty() ? tangent_type{tangent_type::Zero()} : points_.front().tangent();
    }

    /// Tangent D₀ of the virgin material of point i.
    [[nodiscard]] tangent_type initial_tangent(std::size_t i) const { return points_[i].tangent(); }

    /// Whether point i takes internal variables.
    [[nodiscard]] bool takes_variables(std::size_t i) const noexcept
    {
        return points_[i].can_set_state();
    }

    /// The named record of the fields of point i.
    [[nodiscard]] FieldSnapshot named_fields(std::size_t i) const
    {
        return points_[i].field_snapshot();
    }

    /// Committed internal variables of point i, empty when the material shows none.
    [[nodiscard]] AnyRef variables_ref(std::size_t i) const { return points_[i].state(); }

    /// Replaces the committed internal variables of point i.
    ///
    /// \throws fall_n::Error when alpha is of another type or the material takes no variables
    void set_variables(std::size_t i, AnyRef alpha) { points_[i].set_state(alpha); }

    /// Writes the fields that point i exports, those of its named record.
    void fields(std::size_t i, FieldSink& out) const
    {
        fall_n::mat::fields(points_[i].field_snapshot(), out);
    }

private:
    /// The kinematic measures of a cause, or null when it is a strain alone.
    [[nodiscard]] static const fall_n::kin::Measures<Space::dim>*
    carrier([[maybe_unused]] const LawCause<Space>& k) noexcept
    {
        if constexpr (Space::is_continuum) {
            return k.measures;
        } else {
            return nullptr;
        }
    }

    std::vector<Material<Space>> points_;
};

} // namespace mat::detail

/// The points of a host whose points are of different materials, one Material each.
///
/// \tparam Space  constitutive space of the points
/// \param per_point  the material of each point, with its internal variables
/// \throws fall_n::Error of kind usage when the list is empty
template <class Space>
[[nodiscard]] mat::Block<Space> mixed_points(std::vector<Material<Space>> per_point)
{
    return mat::Block<Space>{mat::detail::HandlePoints<Space>{std::move(per_point)}};
}

template <class Space>
mat::Block<Space> Material<Space>::points(std::size_t num_points, mat::AnyRef host) const
{
    if (auto core = holder_->core_points(num_points, host)) {
        return std::move(*core);
    }
    return mat::Block<Space>{mat::detail::HandlePoints<Space>{*this, num_points}};
}

/// Deduces the constitutive space of a Material built from a law: Material<L::space_type>.
///
/// \tparam L  law type modeling mat::Law with a space_type; not a mat::Instance
template <mat::Law L>
    requires(!mat::detail::is_instance_v<L>)
Material(L) -> Material<typename L::space_type>;

/// Deduces the constitutive space of a Material built from a stateless material.
///
/// \tparam Space  constitutive space of the material
template <class Space>
Material(mat::Prototype<Space>) -> Material<Space>;

template <class Space>
MaterialConstRef<Space>::MaterialConstRef(Material<Space>& other)
{
    other.holder_->clone_const_ref(storage());
}

template <class Space>
MaterialConstRef<Space>::MaterialConstRef(const Material<Space>& other)
{
    other.holder_->clone_const_ref(storage());
}

template <class Space>
MaterialConstRef<Space>::MaterialConstRef(const MaterialRef<Space>& other)
{
    other.pimpl()->clone_const_ref(storage());
}

template <class Space>
MaterialRef<Space>::MaterialRef(Material<Space>& other)
{
    other.holder_->clone_ref(storage());
}

} // namespace fall_n
