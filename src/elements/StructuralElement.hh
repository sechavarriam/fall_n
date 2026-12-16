#ifndef FALL_STRUCTURAL_ELEMENT_ABSTRACTION
#define FALL_STRUCTURAL_ELEMENT_ABSTRACTION

// =============================================================================
//  StructuralElement — Type-erased wrapper for structural finite elements
// =============================================================================
//
//  Analogous to FEM_Element (which wraps *any* FiniteElement), but
//  scoped to the structural element family: beams, shells, cables, etc.
//
//  Use case:
//    SingleElementPolicy<StructuralElement>
//      → std::vector<StructuralElement>
//      → each wraps a concrete structural element (BeamElement, ShellElement…)
//
//  Why a separate type from FEM_Element?
//    1. Architectural clarity — structural vs continuum vs mixed.
//    2. Future: extended virtual interface for structural-specific queries
//       (section forces, beam frame, section geometry) without polluting
//       the base FiniteElement concept.
//    3. Type safety — prevents accidentally mixing continuum elements
//       into a "structural-only" model.
//
//  For truly heterogeneous meshes (continuum + structural), use
//  MultiElementPolicy with FEM_Element instead.
//
//  Design: External Polymorphism (Concept/Model/pimpl_), identical
//  pattern to FEM_Element. Value semantics via clone().
//
// =============================================================================

#include <memory>
#include <cstddef>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include <petsc.h>
#include <Eigen/Dense>

#include "FiniteElementConcept.hh"
#include "StructuralMassPolicy.hh"
#include <fall_n/mat/SectionSnapshot.hh>


namespace fall_n::elem {

class StructuralElement {

    // ── Inner concept (virtual interface) ─────────────────────────

    struct Interface {
        virtual ~Interface() = default;
        virtual std::unique_ptr<Interface> clone() const = 0;

        // Assembly interface (mirrors FiniteElement concept)
        virtual void declare_dofs()                 = 0;
        virtual void add_K(Mat K)                        = 0;
        virtual void add_internal_force(Vec u, Vec f)  = 0;
        virtual void add_K_T(Vec u, Mat K) = 0;
        virtual void commit(Vec u)           = 0;
        virtual void revert()                = 0;

        // Topology
        virtual std::size_t num_nodes()              const  = 0;
        virtual std::size_t num_points() const  = 0;
        virtual PetscInt    plex_id()               const  = 0;

        // Standalone-vector interface (for DynamicAnalysis parallel assembly)
        virtual Eigen::VectorXd gather(Vec /*u_local*/) const {
            return {};
        }
        virtual Eigen::VectorXd internal_force(const Eigen::VectorXd& /*u_e*/) {
            return {};
        }
        virtual Eigen::MatrixXd K_T(const Eigen::VectorXd& /*u_e*/) {
            return {};
        }
        virtual const std::vector<PetscInt>& dofs() {
            static const std::vector<PetscInt> empty;
            return empty;
        }

        // Mass matrix (optional, for dynamic analysis)
        virtual double density()                     const  { return 0.0; }
        virtual void   set_density(double /*rho*/)          {}
        virtual void   add_mass(Mat /*M*/)               {}
        virtual void   set_lumping(
            Lumping /*policy*/) {}
        virtual Lumping lumping() const {
            return Lumping::consistent;
        }

        // Introspection for structural-only post-processing/reconstruction.
        // This stays out of the FiniteElement concept and therefore out of
        // the solver hot path.
        virtual const std::type_info& concrete_type() const noexcept = 0;
        virtual const void* raw_ptr() const noexcept = 0;
        virtual void* raw_ptr() noexcept = 0;

        // Section constitutive snapshots (for observers, damage tracking, etc.)
        virtual std::vector<fall_n::mat::SectionSnapshot> section_snapshots() const {
            return {};
        }
    };

    // ── Inner model (type-specific bridge) ────────────────────────

    template <FiniteElement T>
    struct Holder final : Interface {
        T element_;

        explicit Holder(T elem) : element_(std::move(elem)) {}

        std::unique_ptr<Interface> clone() const override {
            return std::make_unique<Holder>(*this);
        }

        void declare_dofs()                 override { element_.declare_dofs(); }
        void add_K(Mat K)                        override { element_.add_K(K); }
        void add_internal_force(Vec u, Vec f)  override { element_.add_internal_force(u, f); }
        void add_K_T(Vec u, Mat K) override { element_.add_K_T(u, K); }
        void commit(Vec u)           override { element_.commit(u); }
        void revert()                override { element_.revert(); }

        std::size_t num_nodes()              const  override { return element_.num_nodes(); }
        std::size_t num_points() const  override { return element_.num_points(); }
        PetscInt    plex_id()               const  override { return element_.plex_id(); }

        Eigen::VectorXd gather(Vec u_local) const override {
            if constexpr (requires { element_.gather(u_local); })
                return element_.gather(u_local);
            else return {};
        }
        Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) override {
            if constexpr (requires { element_.internal_force(u_e); })
                return element_.internal_force(u_e);
            else return {};
        }
        Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e) override {
            if constexpr (requires { element_.K_T(u_e); })
                return element_.K_T(u_e);
            else return {};
        }
        const std::vector<PetscInt>& dofs() override {
            if constexpr (requires { element_.dofs(); })
                return element_.dofs();
            else { static const std::vector<PetscInt> empty; return empty; }
        }

        double density() const override {
            if constexpr (requires { element_.density(); })
                return element_.density();
            else return 0.0;
        }
        void set_density(double rho) override {
            if constexpr (requires { element_.set_density(rho); })
                element_.set_density(rho);
        }
        void add_mass(Mat M) override {
            if constexpr (requires { element_.add_mass(M); })
                element_.add_mass(M);
        }
        void set_lumping(Lumping policy) override {
            if constexpr (requires { element_.set_lumping(policy); })
                element_.set_lumping(policy);
        }
        Lumping lumping() const override {
            if constexpr (requires { element_.lumping(); })
                return element_.lumping();
            else
                return Lumping::consistent;
        }

        const std::type_info& concrete_type() const noexcept override { return typeid(T); }
        const void* raw_ptr() const noexcept override { return &element_; }
        void* raw_ptr() noexcept override { return &element_; }

        std::vector<fall_n::mat::SectionSnapshot> section_snapshots() const override {
            if constexpr (requires { element_.sections(); }) {
                const auto& secs = element_.sections();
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

    // ── Pimpl ─────────────────────────────────────────────────────

    std::unique_ptr<Interface> impl_;

public:

    // ── Construct from any FiniteElement (self-wrap guard) ────────

    template <FiniteElement T>
        requires (!std::same_as<std::remove_cvref_t<T>, StructuralElement>)
    StructuralElement(T element)                                        // NOLINT(google-explicit-constructor)
        : impl_(std::make_unique<Holder<std::remove_cvref_t<T>>>(
              std::move(element))) {}

    // ── Value semantics ──────────────────────────────────────────

    StructuralElement(const StructuralElement& other)
        : impl_(other.impl_->clone()) {}

    StructuralElement& operator=(const StructuralElement& other) {
        StructuralElement tmp(other);
        impl_.swap(tmp.impl_);
        return *this;
    }

    StructuralElement(StructuralElement&&) noexcept = default;
    StructuralElement& operator=(StructuralElement&&) noexcept = default;
    ~StructuralElement() = default;

    // ── Forwarding interface (satisfies FiniteElement) ────────────

    void declare_dofs()                    { impl_->declare_dofs(); }
    void add_K(Mat K)                           { impl_->add_K(K); }
    void add_internal_force(Vec u, Vec f)     { impl_->add_internal_force(u, f); }
    void add_K_T(Vec u, Mat K)    { impl_->add_K_T(u, K); }
    void commit(Vec u)              { impl_->commit(u); }
    void revert()                   { impl_->revert(); }

    auto num_nodes()              const -> std::size_t { return impl_->num_nodes(); }
    auto num_points() const -> std::size_t { return impl_->num_points(); }
    auto plex_id()               const -> PetscInt    { return impl_->plex_id(); }

    Eigen::VectorXd gather(Vec u_local) const { return impl_->gather(u_local); }
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e) { return impl_->internal_force(u_e); }
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e) { return impl_->K_T(u_e); }
    const std::vector<PetscInt>& dofs() { return impl_->dofs(); }

    auto density()           const -> double   { return impl_->density(); }
    void set_density(double rho)               { impl_->set_density(rho); }
    void add_mass(Mat M)                    { impl_->add_mass(M); }
    void set_lumping(Lumping policy)
    { impl_->set_lumping(policy); }
    auto lumping() const -> Lumping
    { return impl_->lumping(); }

    const std::type_info& concrete_type() const noexcept { return impl_->concrete_type(); }

    /// Section constitutive snapshots across all integration points.
    /// Empty if the element doesn't expose sections (e.g., pure continuum).
    [[nodiscard]] std::vector<fall_n::mat::SectionSnapshot> section_snapshots() const {
        return impl_->section_snapshots();
    }

    template <typename T>
    [[nodiscard]] const T* as() const noexcept {
        if (impl_->concrete_type() != typeid(T)) return nullptr;
        return static_cast<const T*>(impl_->raw_ptr());
    }

    template <typename T>
    [[nodiscard]] T* as() noexcept {
        if (impl_->concrete_type() != typeid(T)) return nullptr;
        return static_cast<T*>(impl_->raw_ptr());
    }
};


// ── Concept verification ─────────────────────────────────────────────────────

static_assert(FiniteElement<StructuralElement>,
    "StructuralElement must satisfy the FiniteElement concept");

}  // namespace fall_n::elem


#endif // FALL_STRUCTURAL_ELEMENT_ABSTRACTION
