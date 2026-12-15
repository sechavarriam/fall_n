#ifndef FN_MATERIAL
#define FN_MATERIAL

#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>

// ============================================================================
//  Material<ConstitutiveSpace> — owning erased constitutive handle
// ============================================================================
//
//  Semantically, this wrapper is not a physical material.  It is an owning
//  runtime handle that binds:
//    1. a concrete stateful constitutive site (MaterialInstance / ConstitutiveSite),
//    2. a constitutive integrator,
//    3. a uniform erased interface for heterogeneous containers.
//
//  The borrowed companions MaterialConstRef / MaterialRef provide the
//  corresponding non-owning erased views.
//
// ============================================================================

#include "DeformationLaw.hh"
#include "ConstitutiveIntegrator.hh"
#include "InternalFieldSnapshot.hh"
#include "MaterialPolicy.hh"
#include "SectionConstitutiveSnapshot.hh"

namespace fall_n {

template<class MaterialPolicy> class Material;
template<class MaterialPolicy> class MaterialConstRef;
template<class MaterialPolicy> class MaterialRef;

namespace mat {

// ─── StateRef: lightweight non-owning type-erased reference ──────────────
//
//  Replaces std::any in the state-injection API.  Zero allocation, zero copy:
//  just a const void* plus a type hash for safety.  The referred-to object
//  must outlive the StateRef.
//
//  Construct:  StateRef::from(some_state)
//  Extract:    ref.as<MenegottoPintoState>()    — throws on type mismatch.

struct StateRef {
   const void*           data_  = nullptr;
   const std::type_info* type_  = nullptr;

   constexpr StateRef() noexcept = default;
   constexpr StateRef(const void* d, const std::type_info* t) noexcept
      : data_{d}, type_{t} {}

   template <typename T>
   static StateRef from(const T& value) noexcept {
      return StateRef{&value, &typeid(T)};
   }

   template <typename T>
   [[nodiscard]] const T& as() const {
      if (!type_ || *type_ != typeid(T))
         throw std::runtime_error("StateRef::as(): type mismatch in state injection");
      return *static_cast<const T*>(data_);
   }

   [[nodiscard]] constexpr explicit operator bool() const noexcept { return data_ != nullptr; }
};

}  // namespace mat

namespace mat::detail {

template<class MaterialPolicy>
class Interface;

template<class MaterialPolicy>
class ConstInterface {
   using strain_type = typename MaterialPolicy::StateVariableT;
   using stress_type = typename MaterialPolicy::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

public:
   virtual ~ConstInterface() = default;

   virtual std::unique_ptr<Interface<MaterialPolicy>> clone_owned() const = 0;
   virtual void clone_const_ref(ConstInterface* memory) const = 0;

   virtual tangent_type tangent() const = 0;
   virtual const strain_type& strain() const = 0;
   virtual stress_type stress(const strain_type& k) const = 0;
   virtual stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const = 0;
   virtual tangent_type tangent(const strain_type& k) const = 0;
    virtual tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const = 0;
   virtual FieldSnapshot field_snapshot() const { return {}; }
   virtual SectionSnapshot section_snapshot() const { return {}; }
};

// Helper: detect set_internal_state() capability at compile time.
template <typename M>
concept HasSetInternalState = requires(M& m, const typename M::state_type& a) {
   m.set_state(a);
};

// Helper: detect constitutive_relation() accessor wrapping an injectable relation.
template <typename M>
concept WrapsInjectableRelation = requires(M& m) {
   { m.law() };
} && HasSetInternalState<
   std::remove_cvref_t<decltype(std::declval<M&>().law())>>;

template<class MaterialPolicy>
class Interface : public ConstInterface<MaterialPolicy> {
   using strain_type = typename MaterialPolicy::StateVariableT;

public:
   virtual void clone_ref(Interface* memory) const = 0;
   virtual void set_strain(const strain_type& state) = 0;
   virtual void set_strain(strain_type&& state) = 0;
   virtual void commit(const strain_type& k) = 0;
   virtual void commit(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) = 0;
   virtual void revert() = 0;

   /// Inject a type-erased internal state (for FE² state transfer).
   /// Default: throws if the concrete model does not support injection.
   virtual void set_state(StateRef /*state*/) {
      throw std::runtime_error(
         "inject_internal_state: material does not support state injection");
   }

   /// Check at runtime whether the concrete model supports state injection.
   virtual bool can_set_state() const noexcept { return false; }
};

template <typename MaterialType>
FieldSnapshot field_snapshot(const MaterialType& material) {
   FieldSnapshot snap;

   // Each constitutive state with internal fields writes them in its own
   // fields(state, snapshot), declared next to the state (FieldSource).
   if constexpr (requires { material.state(); }) {
      using State = std::remove_cvref_t<decltype(material.state())>;
      if constexpr (FieldSource<State>) {
         fields(material.state(), snap);
      }
   }

   if constexpr (requires { material.last_evaluation_diagnostics(); }) {
      const auto& diag = material.last_evaluation_diagnostics();
      snap.solution_mode = diag.solution_mode;
      snap.trial_sigma_o = diag.trial_sigma_o;
      snap.trial_tau_o = diag.trial_tau_o;
      snap.no_flow_coupling_update_norm = diag.no_flow_coupling_update_norm;
      snap.no_flow_recovery_residual = diag.no_flow_recovery_residual;
      snap.no_flow_stabilization_iterations =
         diag.no_flow_stabilization_iterations;
      snap.no_flow_crack_state_switches =
         diag.no_flow_crack_state_switches;
      snap.no_flow_stabilized = diag.no_flow_stabilized;
   }

   return snap;
}

template <typename MaterialType>
SectionSnapshot section_snapshot(const MaterialType& material) {
   SectionSnapshot snap;

   const auto& relation = material.law();

   if constexpr (requires {
      relation.young_modulus();
      relation.shear_modulus();
      relation.area();
   }) {
      BeamSnapshot beam;
      beam.young_modulus = relation.young_modulus();
      beam.shear_modulus = relation.shear_modulus();
      beam.area = relation.area();

      if constexpr (requires { relation.moment_of_inertia_y(); }) {
         beam.inertia_y = relation.moment_of_inertia_y();
      } else if constexpr (requires { relation.moment_of_inertia(); }) {
         beam.inertia_y = relation.moment_of_inertia();
      }

      if constexpr (requires { relation.moment_of_inertia_z(); }) {
         beam.inertia_z = relation.moment_of_inertia_z();
      }

      if constexpr (requires { relation.torsional_constant(); }) {
         beam.torsion_constant = relation.torsional_constant();
      }

      if constexpr (requires { relation.shear_correction_y(); }) {
         beam.shear_factor_y = relation.shear_correction_y();
      } else if constexpr (requires { relation.shear_factor(); }) {
         beam.shear_factor_y = relation.shear_factor();
      }

      if constexpr (requires { relation.shear_correction_z(); }) {
         beam.shear_factor_z = relation.shear_correction_z();
      } else if constexpr (requires { relation.shear_factor(); }) {
         beam.shear_factor_z = relation.shear_factor();
      }

      snap.beam = beam;
   }

   if constexpr (requires {
      relation.young_modulus();
      relation.poisson_ratio();
      relation.thickness();
   }) {
      ShellSnapshot shell;
      shell.young_modulus = relation.young_modulus();
      shell.poisson_ratio = relation.poisson_ratio();
      if constexpr (requires { relation.shear_modulus(); }) {
         shell.shear_modulus = relation.shear_modulus();
      }
      shell.thickness = relation.thickness();
      if constexpr (requires { relation.shear_factor(); }) {
         shell.shear_factor = relation.shear_factor();
      }
      snap.shell = shell;
   }

   if constexpr (requires { relation.fiber_field_snapshot(material.strain()); }) {
      snap.fibers = relation.fiber_field_snapshot(material.strain());
   }

   return snap;
}

template <typename MaterialType, typename ConstitutiveIntegratorT>
class ConstRefHolder;

template <typename MaterialType, typename ConstitutiveIntegratorT>
class RefHolder;

// ─────────────────────────────────────────────────────────────────────────────
//  Kinematic dispatch helpers
// ─────────────────────────────────────────────────────────────────────────────
//  Consolidate the recurring if-constexpr pattern used by the three
//  type-erased model classes.  Prefer the full ConstitutiveKinematics
//  overload when the integrator provides one; otherwise collapse to the
//  reduced kinematic measure so that structural (non-continuum) integrators
//  remain backward-compatible.
// ─────────────────────────────────────────────────────────────────────────────

template <typename StateVariableT, typename IntegratorT, typename MaterialT, std::size_t Dim>
auto dispatch_stress(
    const IntegratorT& integrator,
    const MaterialT& material,
    const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (requires { integrator.stress(material, kin); }) {
        return integrator.stress(material, kin);
    } else {
        return integrator.stress(
            material,
            make_strain<StateVariableT>(kin));
    }
}

template <typename StateVariableT, typename IntegratorT, typename MaterialT, std::size_t Dim>
auto dispatch_tangent(
    const IntegratorT& integrator,
    const MaterialT& material,
    const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (requires { integrator.tangent(material, kin); }) {
        return integrator.tangent(material, kin);
    } else {
        return integrator.tangent(
            material,
            make_strain<StateVariableT>(kin));
    }
}

template <typename StateVariableT, typename IntegratorT, typename MaterialT, std::size_t Dim>
void dispatch_commit(
    const IntegratorT& integrator,
    MaterialT& material,
    const fall_n::kin::Measures<Dim>& kin)
{
    if constexpr (requires { integrator.commit(material, kin); }) {
        integrator.commit(material, kin);
    } else {
        integrator.commit(
            material,
            make_strain<StateVariableT>(kin));
    }
}

template <typename MaterialType, typename ConstitutiveIntegratorT>
class Holder : public Interface<typename MaterialType::MaterialPolicy> {
   using space_type = typename MaterialType::MaterialPolicy;
   using strain_type = typename space_type::StateVariableT;
   using stress_type = typename space_type::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   MaterialType material_;
   ConstitutiveIntegratorT integrator_;

public:
   explicit Holder(MaterialType material, ConstitutiveIntegratorT integrator)
      : material_{std::move(material)}
      , integrator_{std::move(integrator)}
   {}

   tangent_type tangent() const override {
      strain_type zero_state{};
      return integrator_.tangent(material_, zero_state);
   }

   const strain_type& strain() const override {
      return material_.strain();
   }

   void set_strain(const strain_type& state) override {
      material_.set_strain(state);
   }

   void set_strain(strain_type&& state) override {
      material_.set_strain(std::move(state));
   }

   stress_type stress(const strain_type& k) const override {
      return integrator_.stress(material_, k);
   }

   stress_type stress(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_stress<strain_type>(integrator_, material_, kin);
   }

   tangent_type tangent(const strain_type& k) const override {
      return integrator_.tangent(material_, k);
   }

   tangent_type tangent(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_tangent<strain_type>(integrator_, material_, kin);
   }

   void commit(const strain_type& k) override {
      integrator_.commit(material_, k);
   }

   void commit(
      const fall_n::kin::Measures<space_type::dim>& kin) override {
      dispatch_commit<strain_type>(integrator_, material_, kin);
   }

   void revert() override {
      integrator_.revert(material_);
   }

   void set_state(StateRef state) override {
      if constexpr (HasSetInternalState<MaterialType>) {
         material_.set_state(
            state.as<typename MaterialType::state_type>());
      } else if constexpr (WrapsInjectableRelation<MaterialType>) {
         using RelT = std::remove_cvref_t<decltype(material_.law())>;
         const auto& s = state.as<typename RelT::state_type>();
         material_.law().set_state(s);
         // Also sync the ConstitutiveSite's algorithmic state
         // (used by Level 3 compute_response dispatch).
         if constexpr (requires { material_.algorithmic_state() = s; }) {
            material_.algorithmic_state() = s;
         }
      } else {
         throw std::runtime_error(
            "inject_internal_state: concrete material lacks set_internal_state()");
      }
   }

   bool can_set_state() const noexcept override {
      return HasSetInternalState<MaterialType> || WrapsInjectableRelation<MaterialType>;
   }

   FieldSnapshot field_snapshot() const override {
      return detail::field_snapshot(material_);
   }

   SectionSnapshot section_snapshot() const override {
      return detail::section_snapshot(material_);
   }

   std::unique_ptr<Interface<space_type>> clone_owned() const override {
      return std::make_unique<Holder>(*this);
   }

   void clone_const_ref(ConstInterface<space_type>* memory) const override {
      using Model = ConstRefHolder<const MaterialType, const ConstitutiveIntegratorT>;
      std::construct_at(static_cast<Model*>(memory), material_, integrator_);
   }

   void clone_ref(Interface<space_type>* memory) const override {
      using Model = RefHolder<MaterialType, ConstitutiveIntegratorT>;
      std::construct_at(
         static_cast<Model*>(memory),
         const_cast<MaterialType&>(material_),
         const_cast<ConstitutiveIntegratorT&>(integrator_));
   }
};

template <typename MaterialType, typename ConstitutiveIntegratorT>
class ConstRefHolder
   : public ConstInterface<typename std::remove_cvref_t<MaterialType>::MaterialPolicy> {
   using RawMaterialT = std::remove_cvref_t<MaterialType>;
   using space_type = typename RawMaterialT::MaterialPolicy;
   using strain_type = typename space_type::StateVariableT;
   using stress_type = typename space_type::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
   using OwningModel = Holder<std::remove_cv_t<MaterialType>, std::remove_cv_t<ConstitutiveIntegratorT>>;

   MaterialType* material_{nullptr};
   ConstitutiveIntegratorT* integrator_{nullptr};

public:
   ConstRefHolder(MaterialType& material, ConstitutiveIntegratorT& integrator)
      : material_{std::addressof(material)}
      , integrator_{std::addressof(integrator)}
   {}

   tangent_type tangent() const override {
      strain_type zero_state{};
      return integrator_->tangent(*material_, zero_state);
   }

   const strain_type& strain() const override {
      return material_->strain();
   }

   stress_type stress(const strain_type& k) const override {
      return integrator_->stress(*material_, k);
   }

   stress_type stress(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_stress<strain_type>(*integrator_, *material_, kin);
   }

   tangent_type tangent(const strain_type& k) const override {
      return integrator_->tangent(*material_, k);
   }

   tangent_type tangent(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_tangent<strain_type>(*integrator_, *material_, kin);
   }

   FieldSnapshot field_snapshot() const override {
      return detail::field_snapshot(*material_);
   }

   SectionSnapshot section_snapshot() const override {
      return detail::section_snapshot(*material_);
   }

   std::unique_ptr<Interface<space_type>> clone_owned() const override {
      return std::make_unique<OwningModel>(*material_, *integrator_);
   }

   void clone_const_ref(ConstInterface<space_type>* memory) const override {
      std::construct_at(static_cast<ConstRefHolder*>(memory), *this);
   }
};

template <typename MaterialType, typename ConstitutiveIntegratorT>
class RefHolder
   : public Interface<typename std::remove_cvref_t<MaterialType>::MaterialPolicy> {
   using RawMaterialT = std::remove_cvref_t<MaterialType>;
   using space_type = typename RawMaterialT::MaterialPolicy;
   using strain_type = typename space_type::StateVariableT;
   using stress_type = typename space_type::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;
   using OwningModel = Holder<std::remove_cv_t<MaterialType>, std::remove_cv_t<ConstitutiveIntegratorT>>;

   MaterialType* material_{nullptr};
   ConstitutiveIntegratorT* integrator_{nullptr};

public:
   RefHolder(MaterialType& material, ConstitutiveIntegratorT& integrator)
      : material_{std::addressof(material)}
      , integrator_{std::addressof(integrator)}
   {}

   tangent_type tangent() const override {
      strain_type zero_state{};
      return integrator_->tangent(*material_, zero_state);
   }

   const strain_type& strain() const override {
      return material_->strain();
   }

   void set_strain(const strain_type& state) override {
      material_->set_strain(state);
   }

   void set_strain(strain_type&& state) override {
      material_->set_strain(std::move(state));
   }

   stress_type stress(const strain_type& k) const override {
      return integrator_->stress(*material_, k);
   }

   stress_type stress(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_stress<strain_type>(*integrator_, *material_, kin);
   }

   tangent_type tangent(const strain_type& k) const override {
      return integrator_->tangent(*material_, k);
   }

   tangent_type tangent(
      const fall_n::kin::Measures<space_type::dim>& kin) const override {
      return dispatch_tangent<strain_type>(*integrator_, *material_, kin);
   }

   void commit(const strain_type& k) override {
      integrator_->commit(*material_, k);
   }

   void commit(
      const fall_n::kin::Measures<space_type::dim>& kin) override {
      dispatch_commit<strain_type>(*integrator_, *material_, kin);
   }

   void revert() override {
      integrator_->revert(*material_);
   }

   void set_state(StateRef state) override {
      using MT = std::remove_cvref_t<MaterialType>;
      if constexpr (HasSetInternalState<MT>) {
         material_->set_state(
            state.as<typename MT::state_type>());
      } else if constexpr (WrapsInjectableRelation<MT>) {
         using RelT = std::remove_cvref_t<decltype(material_->law())>;
         const auto& s = state.as<typename RelT::state_type>();
         material_->law().set_state(s);
         if constexpr (requires { material_->algorithmic_state() = s; }) {
            material_->algorithmic_state() = s;
         }
      } else {
         throw std::runtime_error(
            "inject_internal_state: concrete material lacks set_internal_state()");
      }
   }

   bool can_set_state() const noexcept override {
      using MT = std::remove_cvref_t<MaterialType>;
      return HasSetInternalState<MT> || WrapsInjectableRelation<MT>;
   }

   FieldSnapshot field_snapshot() const override {
      return detail::field_snapshot(*material_);
   }

   SectionSnapshot section_snapshot() const override {
      return detail::section_snapshot(*material_);
   }

   std::unique_ptr<Interface<space_type>> clone_owned() const override {
      return std::make_unique<OwningModel>(*material_, *integrator_);
   }

   void clone_const_ref(ConstInterface<space_type>* memory) const override {
      using ConstModel = ConstRefHolder<const MaterialType, const ConstitutiveIntegratorT>;
      std::construct_at(static_cast<ConstModel*>(memory), *material_, *integrator_);
   }

   void clone_ref(Interface<space_type>* memory) const override {
      std::construct_at(static_cast<RefHolder*>(memory), *this);
   }
};

}  // namespace mat::detail

template<class MaterialPolicy>
class MaterialConstRef {
   using strain_type = typename MaterialPolicy::StateVariableT;
   using stress_type = typename MaterialPolicy::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   static constexpr std::size_t buffer_size = 3U * sizeof(void*);
   alignas(void*) std::array<std::byte, buffer_size> buffer_{};

   mat::detail::ConstInterface<MaterialPolicy>* pimpl() {
      return reinterpret_cast<mat::detail::ConstInterface<MaterialPolicy>*>(buffer_.data());
   }

   const mat::detail::ConstInterface<MaterialPolicy>* pimpl() const {
      return reinterpret_cast<const mat::detail::ConstInterface<MaterialPolicy>*>(buffer_.data());
   }

public:
   using space_type = MaterialPolicy;

   template <typename MaterialType, typename ConstitutiveIntegratorT>
   MaterialConstRef(MaterialType& material, ConstitutiveIntegratorT& integrator) {
      using Model = mat::detail::ConstRefHolder<const MaterialType, const ConstitutiveIntegratorT>;
      static_assert(sizeof(Model) == buffer_size, "Invalid non-owning material const-ref size");
      static_assert(alignof(Model) == alignof(void*), "Invalid non-owning material const-ref alignment");
      std::construct_at(static_cast<Model*>(pimpl()), material, integrator);
   }

   MaterialConstRef(Material<MaterialPolicy>& other);
   MaterialConstRef(const Material<MaterialPolicy>& other);
   MaterialConstRef(MaterialRef<MaterialPolicy>& other);

   MaterialConstRef(const MaterialConstRef& other) {
      other.pimpl()->clone_const_ref(pimpl());
   }

   MaterialConstRef& operator=(const MaterialConstRef& other) {
      MaterialConstRef copy(other);
      buffer_.swap(copy.buffer_);
      return *this;
   }

   ~MaterialConstRef() {
      std::destroy_at(pimpl());
   }

   [[nodiscard]] tangent_type tangent() const { return pimpl()->tangent(); }
   [[nodiscard]] const strain_type& strain() const { return pimpl()->strain(); }
   [[nodiscard]] stress_type stress(const strain_type& k) const { return pimpl()->stress(k); }
   [[nodiscard]] stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->stress(kin);
   }
   [[nodiscard]] tangent_type tangent(const strain_type& k) const { return pimpl()->tangent(k); }
   [[nodiscard]] tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->tangent(kin);
   }
   [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return pimpl()->field_snapshot(); }
   [[nodiscard]] mat::SectionSnapshot section_snapshot() const { return pimpl()->section_snapshot(); }

   friend class Material<MaterialPolicy>;
   friend class MaterialRef<MaterialPolicy>;
};

template<class MaterialPolicy>
class MaterialRef {
   using strain_type = typename MaterialPolicy::StateVariableT;
   using stress_type = typename MaterialPolicy::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   static constexpr std::size_t buffer_size = 3U * sizeof(void*);
   alignas(void*) std::array<std::byte, buffer_size> buffer_{};

   mat::detail::Interface<MaterialPolicy>* pimpl() {
      return reinterpret_cast<mat::detail::Interface<MaterialPolicy>*>(buffer_.data());
   }

   const mat::detail::Interface<MaterialPolicy>* pimpl() const {
      return reinterpret_cast<const mat::detail::Interface<MaterialPolicy>*>(buffer_.data());
   }

public:
   using space_type = MaterialPolicy;

   template <typename MaterialType, typename ConstitutiveIntegratorT>
   MaterialRef(MaterialType& material, ConstitutiveIntegratorT& integrator) {
      using Model = mat::detail::RefHolder<MaterialType, ConstitutiveIntegratorT>;
      static_assert(sizeof(Model) == buffer_size, "Invalid non-owning material ref size");
      static_assert(alignof(Model) == alignof(void*), "Invalid non-owning material ref alignment");
      std::construct_at(static_cast<Model*>(pimpl()), material, integrator);
   }

   MaterialRef(Material<MaterialPolicy>& other);

   MaterialRef(const MaterialRef& other) {
      other.pimpl()->clone_ref(pimpl());
   }

   MaterialRef& operator=(const MaterialRef& other) {
      MaterialRef copy(other);
      buffer_.swap(copy.buffer_);
      return *this;
   }

   ~MaterialRef() {
      std::destroy_at(pimpl());
   }

   [[nodiscard]] tangent_type tangent() const { return pimpl()->tangent(); }
   [[nodiscard]] const strain_type& strain() const { return pimpl()->strain(); }
   void set_strain(const strain_type& state) { pimpl()->set_strain(state); }
   void set_strain(strain_type&& state) { pimpl()->set_strain(std::move(state)); }
   [[nodiscard]] stress_type stress(const strain_type& k) const { return pimpl()->stress(k); }
   [[nodiscard]] stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->stress(kin);
   }
   [[nodiscard]] tangent_type tangent(const strain_type& k) const { return pimpl()->tangent(k); }
   [[nodiscard]] tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return pimpl()->tangent(kin);
   }
   void commit(const strain_type& k) { pimpl()->commit(k); }
   void commit(const fall_n::kin::Measures<MaterialPolicy::dim>& kin) {
      pimpl()->commit(kin);
   }
   void revert() { pimpl()->revert(); }
   void set_state(mat::StateRef state) { pimpl()->set_state(state); }
   [[nodiscard]] bool can_set_state() const noexcept { return pimpl()->can_set_state(); }
   [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return pimpl()->field_snapshot(); }
   [[nodiscard]] mat::SectionSnapshot section_snapshot() const { return pimpl()->section_snapshot(); }
   [[nodiscard]] MaterialConstRef<MaterialPolicy> cref() const { return MaterialConstRef<MaterialPolicy>(*this); }

   friend class Material<MaterialPolicy>;
   friend class MaterialConstRef<MaterialPolicy>;
};

template<class MaterialPolicy>
class Material {
   using strain_type = typename MaterialPolicy::StateVariableT;
   using stress_type = typename MaterialPolicy::stress_type;
   using tangent_type = Eigen::Matrix<double, strain_type::num_components, strain_type::num_components>;

   std::unique_ptr<mat::detail::Interface<MaterialPolicy>> holder_;

public:
   using space_type = MaterialPolicy;

   template <typename MaterialType, typename ConstitutiveIntegratorT>
   Material(MaterialType material, ConstitutiveIntegratorT integrator) {
      using Model = mat::detail::Holder<MaterialType, ConstitutiveIntegratorT>;
      holder_ = std::make_unique<Model>(std::move(material), std::move(integrator));
   }

   Material(const Material& other)
      : holder_(other.holder_->clone_owned())
   {}

   Material(const MaterialConstRef<MaterialPolicy>& other)
      : holder_(other.pimpl()->clone_owned())
   {}

   Material(const MaterialRef<MaterialPolicy>& other)
      : holder_(other.pimpl()->clone_owned())
   {}

   Material& operator=(const Material& other) {
      Material copy(other);
      holder_.swap(copy.holder_);
      return *this;
   }

   [[nodiscard]] tangent_type tangent() const { return holder_->tangent(); }
   [[nodiscard]] const strain_type& strain() const { return holder_->strain(); }
   void set_strain(const strain_type& state) { holder_->set_strain(state); }
   void set_strain(strain_type&& state) { holder_->set_strain(std::move(state)); }
   [[nodiscard]] stress_type stress(const strain_type& k) const { return holder_->stress(k); }
   [[nodiscard]] stress_type stress(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return holder_->stress(kin);
   }
   [[nodiscard]] tangent_type tangent(const strain_type& k) const { return holder_->tangent(k); }
   [[nodiscard]] tangent_type tangent(
      const fall_n::kin::Measures<MaterialPolicy::dim>& kin) const {
      return holder_->tangent(kin);
   }
   void commit(const strain_type& k) { holder_->commit(k); }
   void commit(const fall_n::kin::Measures<MaterialPolicy::dim>& kin) {
      holder_->commit(kin);
   }
   void revert() { holder_->revert(); }
   void set_state(mat::StateRef state) { holder_->set_state(state); }
   [[nodiscard]] bool can_set_state() const noexcept { return holder_->can_set_state(); }
   [[nodiscard]] mat::FieldSnapshot field_snapshot() const { return holder_->field_snapshot(); }
   [[nodiscard]] mat::SectionSnapshot section_snapshot() const { return holder_->section_snapshot(); }
   [[nodiscard]] MaterialConstRef<MaterialPolicy> cref() const { return MaterialConstRef<MaterialPolicy>(*this); }
   [[nodiscard]] MaterialRef<MaterialPolicy> ref() { return MaterialRef<MaterialPolicy>(*this); }

   ~Material() = default;
   Material(Material&&) = default;
   Material& operator=(Material&&) = default;

   friend class MaterialConstRef<MaterialPolicy>;
   friend class MaterialRef<MaterialPolicy>;
};

template<class MaterialPolicy>
MaterialConstRef<MaterialPolicy>::MaterialConstRef(Material<MaterialPolicy>& other) {
   other.holder_->clone_const_ref(pimpl());
}

template<class MaterialPolicy>
MaterialConstRef<MaterialPolicy>::MaterialConstRef(const Material<MaterialPolicy>& other) {
   other.holder_->clone_const_ref(pimpl());
}

template<class MaterialPolicy>
MaterialConstRef<MaterialPolicy>::MaterialConstRef(MaterialRef<MaterialPolicy>& other) {
   other.pimpl()->clone_const_ref(pimpl());
}

template<class MaterialPolicy>
MaterialRef<MaterialPolicy>::MaterialRef(Material<MaterialPolicy>& other) {
   other.holder_->clone_ref(pimpl());
}

template<class ConstitutiveSpace>
using ConstitutiveHandle = Material<ConstitutiveSpace>;

template<class ConstitutiveSpace>
using ConstitutiveConstHandleRef = MaterialConstRef<ConstitutiveSpace>;

template<class ConstitutiveSpace>
using ConstitutiveHandleRef = MaterialRef<ConstitutiveSpace>;

}  // namespace fall_n

#endif
