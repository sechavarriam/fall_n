#pragma once

/// \file
/// Type-erased constitutive handles. Material<MaterialPolicy> owns one material instance and one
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
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include <fall_n/Error.hh>
#include <fall_n/mat/DeformationLaw.hh>
#include <fall_n/mat/Instance.hh>
#include <fall_n/mat/Law.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/mat/ConstitutiveSpace.hh>
#include <fall_n/mat/SectionSnapshot.hh>

namespace fall_n {

template<class MaterialPolicy> class Material;
template<class MaterialPolicy> class MaterialConstRef;
template<class MaterialPolicy> class MaterialRef;

namespace mat {

/// Non-owning, type-checked reference to one internal-variable object, for state injection.
///
/// Holds the address of a constitutive state and the std::type_info of its type. as<T>() returns
/// the object only when T is exactly that type. StateRef neither owns nor copies the state, so
/// the referred object must outlive every use of the reference. Build one with
/// StateRef::from(state) and read it with as<T>().
struct StateRef {
   /// Address of the referred state. Null for an empty reference.
   const void*           data_  = nullptr;
   /// Type of the referred state. Null for an empty reference.
   const std::type_info* type_  = nullptr;

   /// Empty reference. data_ and type_ are null and operator bool is false.
   constexpr StateRef() noexcept = default;
   /// Reference to the object at d, whose type t describes.
   ///
   /// \param d  address of the state, not owned. May be null
   /// \param t  type of the object at d, not owned
   /// \pre  t describes the type of the object at d (not checked)
   constexpr StateRef(const void* d, const std::type_info* t) noexcept
      : data_{d}, type_{t} {}

   /// Reference to value, tagged with typeid(T).
   ///
   /// \tparam T  type of the internal-variable object, normally a law's state_type
   /// \param value  state to refer to, not owned
   /// \return  a reference to value
   /// \pre  value outlives the returned reference (not checked)
   template <typename T>
   static StateRef from(const T& value) noexcept {
      return StateRef{&value, &typeid(T)};
   }

   /// The referred state as a T.
   ///
   /// \tparam T  the exact type the reference was built from. No conversion or base class is
   ///            accepted
   /// \return  the referred object
   /// \throws fall_n::Error of kind usage when the reference is empty or refers to another type
   template <typename T>
   [[nodiscard]] const T& as() const {
      if (!type_ || *type_ != typeid(T))
         throw Error{ErrorKind::usage,
             "fall_n::mat::StateRef::as: type mismatch in state injection"};
      return *static_cast<const T*>(data_);
   }

   /// True when the reference points to a state.
   [[nodiscard]] constexpr explicit operator bool() const noexcept { return data_ != nullptr; }
};

}  // namespace mat

namespace mat::detail {

template<class MaterialPolicy>
class Interface;

/// Size in bytes of the inline buffer of MaterialRef and MaterialConstRef, three pointers
/// (vtable, instance, update). The constructors of ConstRefHolder and RefHolder check at compile
/// time that the holder fits in it and needs no more than the alignment of void*.
inline constexpr std::size_t ref_buffer_size = 3U * sizeof(void*);

/// Read-only virtual interface of the erased material, for evaluation, snapshots and cloning.
///
/// MaterialConstRef calls through it. Interface extends it for Material and MaterialRef.
/// Holder, RefHolder and ConstRefHolder implement it for one instance type and one stress
/// update. Here σ and ε are the generalized stress and strain of MaterialPolicy (Voigt vectors
/// for a continuum, section resultants and generalized strains for beams and shells), α the
/// internal variables and D = ∂σ/∂ε the tangent.
///
/// \tparam MaterialPolicy  constitutive space (ContinuumSpace, BeamSpace or ShellSpace). It
///                         supplies StateVariableT (the strain type), stress_type and dim
template<class MaterialPolicy>
class ConstInterface {
   /// Strain type of the space, MaterialPolicy::StateVariableT.
   using strain_type = typename MaterialPolicy::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename MaterialPolicy::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

public:
   /// Ends the holder. An owning holder destroys its instance and update.
   virtual ~ConstInterface() = default;

   /// Owning deep copy, a Holder with copies of the instance and the stress update.
   ///
   /// \return  the copy, owned by the caller
   virtual std::unique_ptr<Interface<MaterialPolicy>> clone_owned() const = 0;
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
   virtual stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const = 0;
   /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
   virtual tangent_type tangent(const strain_type& k) const = 0;
   /// Tangent at the kinematic carrier of a continuum point, routed as stress(kin) is.
    virtual tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const = 0;
   /// Internal fields of the instance for output. Empty unless a holder overrides it.
   virtual FieldSnapshot field_snapshot() const { return {}; }
   /// Section properties and fiber samples for output. Empty unless a holder overrides it.
   virtual SectionSnapshot section_snapshot() const { return {}; }
};

/// True when M accepts its internal variables directly through set_state(const M::state_type&).
///
/// \tparam M  instance or law type
template <typename M>
concept HasSetInternalState = requires(M& m, const typename M::state_type& a) {
   m.set_state(a);
};

/// True when M exposes law() and that law satisfies HasSetInternalState.
///
/// A mat::Instance of an injectable law models it. The holders write the state into the
/// instance of a driven law and pass it to law() otherwise.
///
/// \tparam M  instance type
template <typename M>
concept WrapsInjectableRelation = requires(M& m) {
   { m.law() };
} && HasSetInternalState<
   std::remove_cvref_t<decltype(std::declval<M&>().law())>>;

/// Mutable virtual interface of the erased material.
///
/// Adds to ConstInterface the strain setter, commit, revert and state injection. commit and
/// revert keep one meaning across laws, instances, elements and models. commit accepts a
/// converged strain and advances the internal variables from the committed ones. revert discards
/// what was not committed.
///
/// \tparam MaterialPolicy  constitutive space, as in ConstInterface
template<class MaterialPolicy>
class Interface : public ConstInterface<MaterialPolicy> {
   /// Strain type of the space, MaterialPolicy::StateVariableT.
   using strain_type = typename MaterialPolicy::StateVariableT;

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
   virtual void commit(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) = 0;
   /// Discards what was not committed, as far as the stress update and the storage allow.
   ///
   /// InelasticUpdate and ProblemUpdate call law.revert(α) when the law has it and drop a pending
   /// trial strain of a TrialStrain storage. ElasticUpdate does nothing.
   virtual void revert() = 0;

   /// Replaces the internal variables with the object state refers to, for FE² state transfer.
   ///
   /// The default rejects every injection.
   ///
   /// \throws fall_n::Error of kind unsupported always, unless a holder overrides it
   virtual void set_state(StateRef /*state*/) {
      throw Error{ErrorKind::unsupported,
         "fall_n::Material::set_state: the material does not accept injected internal "
         "variables. Check can_set_state() before the call."};
   }

   /// True when set_state can inject into the concrete instance. The default is false.
   virtual bool can_set_state() const noexcept { return false; }
};

/// Internal fields of an instance for output.
///
/// When the instance is Stateful and the type of material.state() models FieldSource, the state
/// writes its own fields through fields(state, snapshot).
///
/// \tparam MaterialType  instance type
/// \param material  instance to read
/// \return  the snapshot. Fields the instance does not have stay empty
template <typename MaterialType>
FieldSnapshot field_snapshot(const MaterialType& material) {
   FieldSnapshot snap;

   if constexpr (Stateful<const MaterialType>) {
      using State = std::remove_cvref_t<decltype(material.state())>;
      if constexpr (FieldSource<State>) {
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
SectionSnapshot section_snapshot(const MaterialType& material) {
   SectionSnapshot snap;

   const auto& relation = material.law();

   if constexpr (BeamSectionLaw<decltype(relation)>) {
      BeamSnapshot beam;
      beam.young_modulus = relation.young_modulus();
      beam.shear_modulus = relation.shear_modulus();
      beam.area = relation.area();

      if constexpr (detail::InertiaY<decltype(relation)>) {
         beam.inertia_y = relation.moment_of_inertia_y();
      } else if constexpr (detail::Inertia<decltype(relation)>) {
         beam.inertia_y = relation.moment_of_inertia();
      }

      if constexpr (detail::InertiaZ<decltype(relation)>) {
         beam.inertia_z = relation.moment_of_inertia_z();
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
      snap.fibers = relation.fiber_field_snapshot(material.strain());
   }

   return snap;
}

template <typename MaterialType, typename ConstitutiveIntegratorT>
class ConstRefHolder;

template <typename MaterialType, typename ConstitutiveIntegratorT>
class RefHolder;

/// Stress at the carrier kin through integrator.
///
/// Calls the integrator's kin::Measures overload when it has one (KinematicStress). Otherwise
/// the integrator receives make_strain<StateVariableT>(kin). The three holders share this
/// routing.
///
/// \tparam StateVariableT  strain type of the instance
/// \tparam IntegratorT  stress update
/// \tparam MaterialT  instance type
/// \tparam Dim  spatial dimension of the carrier
/// \param integrator  stress update
/// \param material  instance to evaluate
/// \param kin  kinematic carrier of a continuum point
/// \return  the stress σ
template <typename StateVariableT, typename IntegratorT, typename MaterialT, std::size_t Dim>
auto dispatch_stress(
    const IntegratorT& integrator,
    const MaterialT& material,
    const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (KinematicStress<IntegratorT, MaterialT, Dim>) {
        return integrator.stress(material, kin);
    } else {
        return integrator.stress(
            material,
            make_strain<StateVariableT>(kin));
    }
}

/// Tangent at the carrier kin through integrator, routed as dispatch_stress is.
///
/// \tparam StateVariableT  strain type of the instance
/// \tparam IntegratorT  stress update
/// \tparam MaterialT  instance type
/// \tparam Dim  spatial dimension of the carrier
/// \param integrator  stress update
/// \param material  instance to evaluate
/// \param kin  kinematic carrier of a continuum point
/// \return  the tangent D
template <typename StateVariableT, typename IntegratorT, typename MaterialT, std::size_t Dim>
auto dispatch_tangent(
    const IntegratorT& integrator,
    const MaterialT& material,
    const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (KinematicTangent<IntegratorT, MaterialT, Dim>) {
        return integrator.tangent(material, kin);
    } else {
        return integrator.tangent(
            material,
            make_strain<StateVariableT>(kin));
    }
}

/// Commit of the carrier kin through integrator, routed as dispatch_stress is.
///
/// \tparam StateVariableT  strain type of the instance
/// \tparam IntegratorT  stress update
/// \tparam MaterialT  instance type
/// \tparam Dim  spatial dimension of the carrier
/// \param integrator  stress update
/// \param material  instance whose internal variables and stored strain advance
/// \param kin  converged kinematic carrier of a continuum point
template <typename StateVariableT, typename IntegratorT, typename MaterialT, std::size_t Dim>
void dispatch_commit(
    const IntegratorT& integrator,
    MaterialT& material,
    const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (KinematicCommit<IntegratorT, MaterialT, Dim>) {
        integrator.commit(material, kin);
    } else {
        integrator.commit(
            material,
            make_strain<StateVariableT>(kin));
    }
}

/// Owning holder that keeps one instance and one stress update by value.
///
/// Every call of Interface goes through the update, which reaches the law of the instance.
/// Material keeps one Holder on the heap.
///
/// \tparam MaterialType  instance type, normally mat::Instance<Law, Storage>. It provides
///                       MaterialPolicy, strain(), set_strain(), initial_tangent() and law()
/// \tparam ConstitutiveIntegratorT  stress update modeling StressUpdate for MaterialType
template <typename MaterialType, typename ConstitutiveIntegratorT>
class Holder : public Interface<typename MaterialType::MaterialPolicy> {
   /// Constitutive space of the instance.
   using space_type = typename MaterialType::MaterialPolicy;
   /// Strain type of the space.
   using strain_type = typename space_type::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename space_type::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   /// The instance, with its law, stored strain and, for a driven law, internal variables.
   MaterialType material_;
   /// Stress update that routes stress, tangent, commit and revert to the law.
   ConstitutiveIntegratorT integrator_;

public:
   /// Takes material and integrator by move.
   explicit Holder(MaterialType material, ConstitutiveIntegratorT integrator)
      : material_{std::move(material)}
      , integrator_{std::move(integrator)}
   {}

   /// Initial tangent of the instance, see ConstInterface::tangent().
   tangent_type tangent() const override {
      return material_.initial_tangent();
   }

   /// Strain stored in the instance.
   const strain_type& strain() const override {
      return material_.strain();
   }

   /// Stores state in the instance.
   void set_strain(const strain_type& state) override {
      material_.set_strain(state);
   }

   /// Stores state in the instance by move.
   void set_strain(strain_type&& state) override {
      material_.set_strain(std::move(state));
   }

   /// Stress of the update at strain k.
   stress_type stress(const strain_type& k) const override {
      return integrator_.stress(material_, k);
   }

   /// Stress of the update at the carrier kin, see dispatch_stress.
   stress_type stress(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_stress<strain_type>(integrator_, material_, kin);
   }

   /// Tangent of the update at strain k.
   tangent_type tangent(const strain_type& k) const override {
      return integrator_.tangent(material_, k);
   }

   /// Tangent of the update at the carrier kin, see dispatch_tangent.
   tangent_type tangent(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_tangent<strain_type>(integrator_, material_, kin);
   }

   /// Commit of the converged strain k through the update.
   void commit(const strain_type& k) override {
      integrator_.commit(material_, k);
   }

   /// Commit of the converged carrier kin, see dispatch_commit.
   void commit(
      const fall_n::kin::Measures<space_type::dim>& kin) override {
      dispatch_commit<strain_type>(integrator_, material_, kin);
   }

   /// Revert through the update, see Interface::revert().
   void revert() override {
      integrator_.revert(material_);
   }

   /// Replaces the internal variables with the object state refers to.
   ///
   /// An instance with its own set_state(state_type) receives the object directly. An instance
   /// of a driven law keeps it in algorithmic_state(), the α the updates read. Any other instance
   /// with an injectable law passes it to law().set_state().
   ///
   /// \param state  reference to an object of the law's state_type, not owned
   /// \throws fall_n::Error of kind usage when state refers to another type, and of kind
   ///         unsupported when the instance has no injection route
   void set_state(StateRef state) override {
      if constexpr (HasSetInternalState<MaterialType>) {
         material_.set_state(
            state.as<typename MaterialType::state_type>());
      } else if constexpr (WrapsInjectableRelation<MaterialType>) {
         using RelT = std::remove_cvref_t<decltype(material_.law())>;
         const auto& s = state.as<typename RelT::state_type>();
         if constexpr (DrivenLaw<RelT>) {
            material_.algorithmic_state() = s;
         } else {
            material_.law().set_state(s);
         }
      } else {
         throw Error{ErrorKind::unsupported,
            "fall_n::Material::set_state: neither the instance nor its law has "
            "set_state(state_type). Check can_set_state() before the call."};
      }
   }

   /// True when set_state has an injection route for MaterialType.
   bool can_set_state() const noexcept override {
      return HasSetInternalState<MaterialType> || WrapsInjectableRelation<MaterialType>;
   }

   /// Internal fields of the instance, see detail::field_snapshot.
   FieldSnapshot field_snapshot() const override {
      return detail::field_snapshot(material_);
   }

   /// Section properties of the instance, see detail::section_snapshot.
   SectionSnapshot section_snapshot() const override {
      return detail::section_snapshot(material_);
   }

   /// Deep copy of the instance and the update. Copying a mat::Instance also copies its law.
   std::unique_ptr<Interface<space_type>> clone_owned() const override {
      return std::make_unique<Holder>(*this);
   }

   /// Builds in memory a read-only view of this holder's instance and update.
   void clone_const_ref(void* memory) const noexcept override {
      using Model = ConstRefHolder<const MaterialType, const ConstitutiveIntegratorT>;
      std::construct_at(static_cast<Model*>(memory), material_, integrator_);
   }

   /// Builds in memory a mutable view of this holder's instance and update.
   ///
   /// The const_cast is sound because the only caller is MaterialRef(Material&), which holds the
   /// owning Material as non-const.
   void clone_ref(void* memory) const noexcept override {
      using Model = RefHolder<MaterialType, ConstitutiveIntegratorT>;
      std::construct_at(
         static_cast<Model*>(memory),
         const_cast<MaterialType&>(material_),
         const_cast<ConstitutiveIntegratorT&>(integrator_));
   }
};

/// Non-owning read-only holder with pointers to an instance and an update owned elsewhere.
///
/// It is three pointers in size (vtable, instance, update) and lives in the inline buffer of
/// MaterialConstRef.
///
/// \tparam MaterialType  instance type, const-qualified when built from a const instance
/// \tparam ConstitutiveIntegratorT  stress update type, const-qualified likewise
template <typename MaterialType, typename ConstitutiveIntegratorT>
class ConstRefHolder
   : public ConstInterface<typename std::remove_cvref_t<MaterialType>::MaterialPolicy> {
   /// Instance type without cv and reference.
   using RawMaterialT = std::remove_cvref_t<MaterialType>;
   /// Constitutive space of the instance.
   using space_type = typename RawMaterialT::MaterialPolicy;
   /// Strain type of the space.
   using strain_type = typename space_type::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename space_type::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
   /// Owning holder that clone_owned builds.
   using OwningModel = Holder<std::remove_cv_t<MaterialType>, std::remove_cv_t<ConstitutiveIntegratorT>>;

   /// Viewed instance, not owned. Never null after construction.
   MaterialType* material_{nullptr};
   /// Viewed stress update, not owned. Never null after construction.
   ConstitutiveIntegratorT* integrator_{nullptr};

public:
   /// View of material and integrator. Both must outlive the holder (not checked).
   ConstRefHolder(MaterialType& material, ConstitutiveIntegratorT& integrator) noexcept
      : material_{std::addressof(material)}
      , integrator_{std::addressof(integrator)}
   {
      static_assert(sizeof(ConstRefHolder) <= ref_buffer_size,
                    "ConstRefHolder does not fit in the inline buffer of MaterialConstRef");
      static_assert(alignof(ConstRefHolder) <= alignof(void*),
                    "ConstRefHolder needs more alignment than the buffer of MaterialConstRef has");
   }

   /// Initial tangent of the viewed instance, see ConstInterface::tangent().
   tangent_type tangent() const override {
      return material_->initial_tangent();
   }

   /// Strain stored in the viewed instance.
   const strain_type& strain() const override {
      return material_->strain();
   }

   /// Stress of the update at strain k.
   stress_type stress(const strain_type& k) const override {
      return integrator_->stress(*material_, k);
   }

   /// Stress of the update at the carrier kin, see dispatch_stress.
   stress_type stress(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_stress<strain_type>(*integrator_, *material_, kin);
   }

   /// Tangent of the update at strain k.
   tangent_type tangent(const strain_type& k) const override {
      return integrator_->tangent(*material_, k);
   }

   /// Tangent of the update at the carrier kin, see dispatch_tangent.
   tangent_type tangent(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_tangent<strain_type>(*integrator_, *material_, kin);
   }

   /// Internal fields of the viewed instance, see detail::field_snapshot.
   FieldSnapshot field_snapshot() const override {
      return detail::field_snapshot(*material_);
   }

   /// Section properties of the viewed instance, see detail::section_snapshot.
   SectionSnapshot section_snapshot() const override {
      return detail::section_snapshot(*material_);
   }

   /// Owning deep copy of the viewed instance and update.
   std::unique_ptr<Interface<space_type>> clone_owned() const override {
      return std::make_unique<OwningModel>(*material_, *integrator_);
   }

   /// Copies this view into memory.
   void clone_const_ref(void* memory) const noexcept override {
      std::construct_at(static_cast<ConstRefHolder*>(memory), *this);
   }
};

/// Non-owning mutable holder with pointers to an instance and an update owned elsewhere.
///
/// It is three pointers in size (vtable, instance, update) and lives in the inline buffer of
/// MaterialRef.
///
/// \tparam MaterialType  instance type
/// \tparam ConstitutiveIntegratorT  stress update type
template <typename MaterialType, typename ConstitutiveIntegratorT>
class RefHolder
   : public Interface<typename std::remove_cvref_t<MaterialType>::MaterialPolicy> {
   /// Instance type without cv and reference.
   using RawMaterialT = std::remove_cvref_t<MaterialType>;
   /// Constitutive space of the instance.
   using space_type = typename RawMaterialT::MaterialPolicy;
   /// Strain type of the space.
   using strain_type = typename space_type::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename space_type::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
   /// Owning holder that clone_owned builds.
   using OwningModel = Holder<std::remove_cv_t<MaterialType>, std::remove_cv_t<ConstitutiveIntegratorT>>;

   /// Viewed instance, not owned. Never null after construction.
   MaterialType* material_{nullptr};
   /// Viewed stress update, not owned. Never null after construction.
   ConstitutiveIntegratorT* integrator_{nullptr};

public:
   /// View of material and integrator. Both must outlive the holder (not checked).
   RefHolder(MaterialType& material, ConstitutiveIntegratorT& integrator) noexcept
      : material_{std::addressof(material)}
      , integrator_{std::addressof(integrator)}
   {
      static_assert(sizeof(RefHolder) <= ref_buffer_size,
                    "RefHolder does not fit in the inline buffer of MaterialRef");
      static_assert(alignof(RefHolder) <= alignof(void*),
                    "RefHolder needs more alignment than the buffer of MaterialRef has");
   }

   /// Initial tangent of the viewed instance, see ConstInterface::tangent().
   tangent_type tangent() const override {
      return material_->initial_tangent();
   }

   /// Strain stored in the viewed instance.
   const strain_type& strain() const override {
      return material_->strain();
   }

   /// Stores state in the viewed instance.
   void set_strain(const strain_type& state) override {
      material_->set_strain(state);
   }

   /// Stores state in the viewed instance by move.
   void set_strain(strain_type&& state) override {
      material_->set_strain(std::move(state));
   }

   /// Stress of the update at strain k.
   stress_type stress(const strain_type& k) const override {
      return integrator_->stress(*material_, k);
   }

   /// Stress of the update at the carrier kin, see dispatch_stress.
   stress_type stress(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_stress<strain_type>(*integrator_, *material_, kin);
   }

   /// Tangent of the update at strain k.
   tangent_type tangent(const strain_type& k) const override {
      return integrator_->tangent(*material_, k);
   }

   /// Tangent of the update at the carrier kin, see dispatch_tangent.
   tangent_type tangent(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_tangent<strain_type>(*integrator_, *material_, kin);
   }

   /// Commit of the converged strain k through the update.
   void commit(const strain_type& k) override {
      integrator_->commit(*material_, k);
   }

   /// Commit of the converged carrier kin, see dispatch_commit.
   void commit(
      const fall_n::kin::Measures<space_type::dim>& kin) override {
      dispatch_commit<strain_type>(*integrator_, *material_, kin);
   }

   /// Revert through the update, see Interface::revert().
   void revert() override {
      integrator_->revert(*material_);
   }

   /// Replaces the internal variables of the viewed instance, with the routes of
   /// Holder::set_state.
   ///
   /// \param state  reference to an object of the law's state_type, not owned
   /// \throws fall_n::Error of kind usage when state refers to another type, and of kind
   ///         unsupported when the instance has no injection route
   void set_state(StateRef state) override {
      using MT = std::remove_cvref_t<MaterialType>;
      if constexpr (HasSetInternalState<MT>) {
         material_->set_state(
            state.as<typename MT::state_type>());
      } else if constexpr (WrapsInjectableRelation<MT>) {
         using RelT = std::remove_cvref_t<decltype(material_->law())>;
         const auto& s = state.as<typename RelT::state_type>();
         if constexpr (DrivenLaw<RelT>) {
            material_->algorithmic_state() = s;
         } else {
            material_->law().set_state(s);
         }
      } else {
         throw Error{ErrorKind::unsupported,
            "fall_n::MaterialRef::set_state: neither the instance nor its law has "
            "set_state(state_type). Check can_set_state() before the call."};
      }
   }

   /// True when set_state has an injection route for the instance type.
   bool can_set_state() const noexcept override {
      using MT = std::remove_cvref_t<MaterialType>;
      return HasSetInternalState<MT> || WrapsInjectableRelation<MT>;
   }

   /// Internal fields of the viewed instance, see detail::field_snapshot.
   FieldSnapshot field_snapshot() const override {
      return detail::field_snapshot(*material_);
   }

   /// Section properties of the viewed instance, see detail::section_snapshot.
   SectionSnapshot section_snapshot() const override {
      return detail::section_snapshot(*material_);
   }

   /// Owning deep copy of the viewed instance and update.
   std::unique_ptr<Interface<space_type>> clone_owned() const override {
      return std::make_unique<OwningModel>(*material_, *integrator_);
   }

   /// Builds in memory a read-only view of the same instance and update.
   void clone_const_ref(void* memory) const noexcept override {
      using ConstModel = ConstRefHolder<const MaterialType, const ConstitutiveIntegratorT>;
      std::construct_at(static_cast<ConstModel*>(memory), *material_, *integrator_);
   }

   /// Copies this view into memory.
   void clone_ref(void* memory) const noexcept override {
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

}  // namespace mat::detail

/// Non-owning read-only handle to an instance and a stress update owned elsewhere.
///
/// Keeps a mat::detail::ConstRefHolder in an inline buffer of three pointers, so it does not
/// allocate. It is valid while the referred objects live, or while the Material it was taken
/// from lives and keeps its holder (no move from it and no assignment to it). Copies refer to
/// the same objects.
///
/// \tparam MaterialPolicy  constitutive space of the instance
template<class MaterialPolicy>
class MaterialConstRef {
   /// Strain type of the space.
   using strain_type = typename MaterialPolicy::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename MaterialPolicy::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   /// Inline storage of the ConstRefHolder, aligned for void*.
   alignas(void*) std::array<std::byte, mat::detail::ref_buffer_size> buffer_{};

   /// Address where the holder is built.
   void* storage() noexcept { return buffer_.data(); }

   /// The holder living in buffer_. std::launder because an assignment ends one holder and
   /// builds another, possibly of another type, at the same address.
   mat::detail::ConstInterface<MaterialPolicy>* pimpl() noexcept {
      return std::launder(
         reinterpret_cast<mat::detail::ConstInterface<MaterialPolicy>*>(buffer_.data()));
   }

   /// The holder living in buffer_, read-only.
   const mat::detail::ConstInterface<MaterialPolicy>* pimpl() const noexcept {
      return std::launder(
         reinterpret_cast<const mat::detail::ConstInterface<MaterialPolicy>*>(buffer_.data()));
   }

public:
   /// Constitutive space of the handle.
   using space_type = MaterialPolicy;

   /// Read-only view of material and integrator.
   ///
   /// \tparam MaterialType  instance type whose MaterialPolicy is the handle's
   /// \tparam ConstitutiveIntegratorT  stress update for MaterialType
   /// \param material  instance to view, not owned
   /// \param integrator  stress update to view, not owned
   /// \pre  material and integrator outlive the handle (not checked)
   template <typename MaterialType, typename ConstitutiveIntegratorT>
   MaterialConstRef(MaterialType& material, ConstitutiveIntegratorT& integrator) {
      using Model = mat::detail::ConstRefHolder<const MaterialType, const ConstitutiveIntegratorT>;
      std::construct_at(static_cast<Model*>(storage()), material, integrator);
   }

   /// View of the instance and update that other owns.
   MaterialConstRef(Material<MaterialPolicy>& other);
   /// View of the instance and update that other owns.
   MaterialConstRef(const Material<MaterialPolicy>& other);
   /// View of the instance and update that other refers to. A const or temporary other is enough,
   /// because the view keeps no reference to the handle itself.
   MaterialConstRef(const MaterialRef<MaterialPolicy>& other);

   /// Copy of the view. Both handles refer to the same objects.
   MaterialConstRef(const MaterialConstRef& other) noexcept {
      other.pimpl()->clone_const_ref(storage());
   }

   /// Replaces the view with a copy of other's. Self-assignment changes nothing.
   ///
   /// Ends the holder and builds a copy of other's in the same buffer. Building a reference
   /// holder copies two pointers and cannot throw, so the handle is never left without one.
   MaterialConstRef& operator=(const MaterialConstRef& other) noexcept {
      if (this != &other) {
         std::destroy_at(pimpl());
         other.pimpl()->clone_const_ref(storage());
      }
      return *this;
   }

   /// Ends the holder. The referred objects are untouched.
   ~MaterialConstRef() {
      std::destroy_at(pimpl());
   }

   /// Tangent D₀ of the virgin point, whatever the committed history. See
   /// mat::detail::ConstInterface::tangent().
   [[nodiscard]] tangent_type tangent() const { return pimpl()->tangent(); }
   /// Strain stored in the instance.
   [[nodiscard]] const strain_type& strain() const { return pimpl()->strain(); }
   /// Stress σ(k) at strain k with the committed internal variables.
   [[nodiscard]] stress_type stress(const strain_type& k) const { return pimpl()->stress(k); }
   /// Stress at the carrier kin of a continuum point.
   [[nodiscard]] stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->stress(kin);
   }
   /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
   [[nodiscard]] tangent_type tangent(const strain_type& k) const { return pimpl()->tangent(k); }
   /// Tangent at the carrier kin of a continuum point.
   [[nodiscard]] tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->tangent(kin);
   }
   /// Internal fields of the instance for output.
   [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return pimpl()->field_snapshot(); }
   /// Section properties and fiber samples of the instance for output.
   [[nodiscard]] mat::SectionSnapshot section_snapshot() const { return pimpl()->section_snapshot(); }

   friend class Material<MaterialPolicy>;
   friend class MaterialRef<MaterialPolicy>;
};

/// Non-owning mutable handle to an instance and a stress update owned elsewhere.
///
/// Keeps a mat::detail::RefHolder in an inline buffer of three pointers, so it does not
/// allocate. It is valid while the referred objects live, or while the Material it was taken
/// from lives and keeps its holder. Copies refer to the same objects, and a commit through any
/// of them changes the shared instance.
///
/// \tparam MaterialPolicy  constitutive space of the instance
template<class MaterialPolicy>
class MaterialRef {
   /// Strain type of the space.
   using strain_type = typename MaterialPolicy::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename MaterialPolicy::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   /// Inline storage of the RefHolder, aligned for void*.
   alignas(void*) std::array<std::byte, mat::detail::ref_buffer_size> buffer_{};

   /// Address where the holder is built.
   void* storage() noexcept { return buffer_.data(); }

   /// The holder living in buffer_, laundered as MaterialConstRef does.
   mat::detail::Interface<MaterialPolicy>* pimpl() noexcept {
      return std::launder(
         reinterpret_cast<mat::detail::Interface<MaterialPolicy>*>(buffer_.data()));
   }

   /// The holder living in buffer_, read-only.
   const mat::detail::Interface<MaterialPolicy>* pimpl() const noexcept {
      return std::launder(
         reinterpret_cast<const mat::detail::Interface<MaterialPolicy>*>(buffer_.data()));
   }

public:
   /// Constitutive space of the handle.
   using space_type = MaterialPolicy;

   /// Mutable view of material and integrator.
   ///
   /// \tparam MaterialType  instance type whose MaterialPolicy is the handle's
   /// \tparam ConstitutiveIntegratorT  stress update modeling StressUpdate for MaterialType
   /// \param material  instance to view, not owned
   /// \param integrator  stress update to view, not owned
   /// \pre  material and integrator outlive the handle (not checked)
   template <typename MaterialType, typename ConstitutiveIntegratorT>
      requires mat::StressUpdate<ConstitutiveIntegratorT, MaterialType>
   MaterialRef(MaterialType& material, ConstitutiveIntegratorT& integrator) {
      using Model = mat::detail::RefHolder<MaterialType, ConstitutiveIntegratorT>;
      std::construct_at(static_cast<Model*>(storage()), material, integrator);
   }

   /// Mutable view of the instance and update that other owns.
   MaterialRef(Material<MaterialPolicy>& other);

   /// Copy of the view. Both handles refer to the same objects.
   MaterialRef(const MaterialRef& other) noexcept {
      other.pimpl()->clone_ref(storage());
   }

   /// Replaces the view with a copy of other's, in place as MaterialConstRef does.
   /// Self-assignment changes nothing.
   MaterialRef& operator=(const MaterialRef& other) noexcept {
      if (this != &other) {
         std::destroy_at(pimpl());
         other.pimpl()->clone_ref(storage());
      }
      return *this;
   }

   /// Ends the holder. The referred objects are untouched.
   ~MaterialRef() {
      std::destroy_at(pimpl());
   }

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
   [[nodiscard]] stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->stress(kin);
   }
   /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
   [[nodiscard]] tangent_type tangent(const strain_type& k) const { return pimpl()->tangent(k); }
   /// Tangent at the carrier kin of a continuum point.
   [[nodiscard]] tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->tangent(kin);
   }
   /// Accepts the converged strain k. The update advances α and the instance stores k.
   void commit(const strain_type& k) { pimpl()->commit(k); }
   /// Accepts the converged carrier kin of a continuum point.
   void commit(const fall_n::kin::Measures<MaterialPolicy::dim>& kin) {
      pimpl()->commit(kin);
   }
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
   /// Section properties and fiber samples of the instance for output.
   [[nodiscard]] mat::SectionSnapshot section_snapshot() const { return pimpl()->section_snapshot(); }
   /// Read-only handle to the same instance and update. It stays valid after *this ends, for as
   /// long as the referred objects live.
   [[nodiscard]] MaterialConstRef<MaterialPolicy> cref() const { return MaterialConstRef<MaterialPolicy>(*this); }

   friend class Material<MaterialPolicy>;
   friend class MaterialConstRef<MaterialPolicy>;
};

/// Owning type-erased material, one instance and one stress update with value semantics.
///
/// Keeps a mat::detail::Holder through std::unique_ptr. Copies are deep, and copying a
/// mat::Instance also copies its law, so two Materials built on it never share state. A
/// moved-from Material holds nothing and accepts only assignment or destruction. Here σ and ε
/// are the generalized stress and strain of MaterialPolicy, α the internal variables and
/// D = ∂σ/∂ε the tangent.
///
/// \tparam MaterialPolicy  constitutive space (ContinuumSpace, BeamSpace or ShellSpace)
template<class MaterialPolicy>
class Material {
   /// Strain type of the space.
   using strain_type = typename MaterialPolicy::StateVariableT;
   /// Stress type of the space.
   using stress_type = typename MaterialPolicy::stress_type;
   /// Square tangent matrix with one row and one column per strain component.
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   /// The owning holder. Null only after a move.
   std::unique_ptr<mat::detail::Interface<MaterialPolicy>> holder_;

public:
   /// Constitutive space of the handle.
   using space_type = MaterialPolicy;

   /// Takes ownership of material and integrator.
   ///
   /// \tparam MaterialType  instance type, normally mat::Instance<Law, Storage>. Its
   ///                       MaterialPolicy must be the handle's (checked at compile time by the
   ///                       conversion of the holder pointer)
   /// \tparam ConstitutiveIntegratorT  stress update modeling StressUpdate for the instance,
   ///                                  ElasticUpdate, InelasticUpdate or ProblemUpdate
   /// \param material  instance, moved into the holder
   /// \param integrator  stress update, moved into the holder
   template <typename MaterialType, typename ConstitutiveIntegratorT>
      requires mat::StressUpdate<ConstitutiveIntegratorT, MaterialType>
   Material(MaterialType material, ConstitutiveIntegratorT integrator) {
      using Model = mat::detail::Holder<MaterialType, ConstitutiveIntegratorT>;
      holder_ = std::make_unique<Model>(std::move(material), std::move(integrator));
   }

   /// Takes ownership of a law, in a mat::Instance with the default storage (mat::LastStrain),
   /// with the stress update chosen by the tier of the law.
   ///
   /// The update is mat::InelasticUpdate for a law with internal variables (mat::InelasticLaw)
   /// and mat::ElasticUpdate for any other law, as mat::detail::DefaultUpdate states. Another
   /// storage or update, such as mat::ProblemUpdate, goes through the two-argument
   /// constructor. The class template argument deduces from the law:
   ///
   /// \code
   /// Material steel{mat::LinearElastic3D{200.0e3, 0.3}};  // Material<mat::Solid3D>
   /// \endcode
   ///
   /// \tparam L  law type modeling mat::Law, whose space_type is MaterialPolicy; a mat::Instance
   ///            is not accepted, since it already names its storage
   /// \param law  the law, moved into the instance
   template <mat::Law L>
      requires (!mat::detail::is_instance_v<L>
                && std::same_as<typename L::space_type, MaterialPolicy>
                && mat::StressUpdate<mat::detail::DefaultUpdate<L>, mat::Instance<L>>)
   explicit Material(L law)
      : Material(mat::Instance<L>{std::move(law)}, mat::detail::DefaultUpdate<L>{})
   {}

   /// Deep copy of other's instance and update.
   Material(const Material& other)
      : holder_(other.holder_->clone_owned())
   {}

   /// Deep copy of what other refers to. Not explicit, so a view converts to a copy implicitly.
   Material(const MaterialConstRef<MaterialPolicy>& other)
      : holder_(other.pimpl()->clone_owned())
   {}

   /// Deep copy of what other refers to. Not explicit, so a view converts to a copy implicitly.
   Material(const MaterialRef<MaterialPolicy>& other)
      : holder_(other.pimpl()->clone_owned())
   {}

   /// Deep copy of other, by copy and swap.
   Material& operator=(const Material& other) {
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
   [[nodiscard]] stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return holder_->stress(kin);
   }
   /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
   [[nodiscard]] tangent_type tangent(const strain_type& k) const { return holder_->tangent(k); }
   /// Tangent at the carrier kin of a continuum point.
   [[nodiscard]] tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return holder_->tangent(kin);
   }
   /// Accepts the converged strain k. The update advances α and the instance stores k.
   void commit(const strain_type& k) { holder_->commit(k); }
   /// Accepts the converged carrier kin of a continuum point.
   void commit(const fall_n::kin::Measures<MaterialPolicy::dim>& kin) {
      holder_->commit(kin);
   }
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
   /// Section properties and fiber samples of the instance for output.
   [[nodiscard]] mat::SectionSnapshot section_snapshot() const { return holder_->section_snapshot(); }
   /// Read-only view of the owned instance and update, valid while *this keeps its holder.
   [[nodiscard]] MaterialConstRef<MaterialPolicy> cref() const { return MaterialConstRef<MaterialPolicy>(*this); }
   /// Mutable view of the owned instance and update, valid while *this keeps its holder.
   [[nodiscard]] MaterialRef<MaterialPolicy> ref() { return MaterialRef<MaterialPolicy>(*this); }

   /// Destroys the holder, the instance and the update.
   ~Material() = default;
   /// Takes other's holder. other is left empty.
   Material(Material&&) = default;
   /// Takes other's holder and destroys the previous one. other is left empty.
   Material& operator=(Material&&) = default;

   friend class MaterialConstRef<MaterialPolicy>;
   friend class MaterialRef<MaterialPolicy>;
};

/// Deduces the constitutive space of a Material built from a law: Material<L::space_type>.
///
/// \tparam L  law type modeling mat::Law with a space_type; not a mat::Instance
template <mat::Law L>
   requires (!mat::detail::is_instance_v<L>)
Material(L) -> Material<typename L::space_type>;

template<class MaterialPolicy>
MaterialConstRef<MaterialPolicy>::MaterialConstRef(Material<MaterialPolicy>& other) {
   other.holder_->clone_const_ref(storage());
}

template<class MaterialPolicy>
MaterialConstRef<MaterialPolicy>::MaterialConstRef(const Material<MaterialPolicy>& other) {
   other.holder_->clone_const_ref(storage());
}

template<class MaterialPolicy>
MaterialConstRef<MaterialPolicy>::MaterialConstRef(const MaterialRef<MaterialPolicy>& other) {
   other.pimpl()->clone_const_ref(storage());
}

template<class MaterialPolicy>
MaterialRef<MaterialPolicy>::MaterialRef(Material<MaterialPolicy>& other) {
   other.holder_->clone_ref(storage());
}

/// Alias of Material<ConstitutiveSpace>.
template<class ConstitutiveSpace>
using ConstitutiveHandle = Material<ConstitutiveSpace>;

/// Alias of MaterialConstRef<ConstitutiveSpace>.
template<class ConstitutiveSpace>
using ConstitutiveConstHandleRef = MaterialConstRef<ConstitutiveSpace>;

/// Alias of MaterialRef<ConstitutiveSpace>.
template<class ConstitutiveSpace>
using ConstitutiveHandleRef = MaterialRef<ConstitutiveSpace>;

}  // namespace fall_n
