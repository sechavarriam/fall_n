#pragma once

// =============================================================================
//  FEM_Element — Type-erased finite element wrapper (External Polymorphism)
// =============================================================================
//
//  Wraps any type satisfying the FiniteElement concept behind a uniform
//  value-semantic interface.  Used by MultiElementPolicy to store
//  heterogeneous elements (e.g. continuum + beam) in a single container.
//
//  Design:
//    - External Polymorphism (Concept / Model / type-erased handle)
//    - Value semantics (deep copy via clone(), move = default)
//    - The wrapper itself satisfies FiniteElement (recursive erasure OK)
//    - Self-wrapping guard prevents accidental double indirection
//
//  Cost of the indirection (per element, per method call):
//    - One virtual dispatch + one pointer chase (unique_ptr)
//    - Negligible vs. the Eigen linear algebra inside each element
//
//  When homogeneous storage suffices (all elements share the same concrete
//  type), use SingleElementPolicy<E> instead — zero overhead.
//
// =============================================================================

#include <memory>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <petsc.h>

#include <Eigen/Core>

#include <fall_n/FiniteElement.hh>
#include <fall_n/elem/Mass.hh>
#include <fall_n/mat/FieldSnapshot.hh>
#include <fall_n/elem/PointRecord.hh>
#include <typeinfo>
#include <Eigen/Dense>
#include <fall_n/mat/SectionSnapshot.hh>

// =============================================================================
//  GaussPointSnapshot — per integration point state for multiscale queries
// =============================================================================
//
//  Returned by FEM_Element::gauss_point_snapshots() to expose material
//  state through the type-erased interface.  This is the bridge that allows
//  MixedModel (MultiElementPolicy) sub-models to report crack/damage data
//  without requiring typed access to ContinuumElement::material_points().
//
//  Design:
//    - Self-contained value type (no dangling references).
//    - Carries the fields needed for multiscale crack tracking:
//      position, stress, strain, damage, crack normals/openings.
//    - Elements without material points return an empty vector (default).
//
// =============================================================================

namespace fall_n::elem {

struct PointSnapshot {
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Vector<double, 6> stress{Eigen::Vector<double, 6>::Zero()};
    Eigen::Vector<double, 6> strain{Eigen::Vector<double, 6>::Zero()};

    double damage{0.0};
    bool has_damage{false};
    int    num_cracks{0};
    bool has_history{false};
    double sigma_o_max{0.0};
    double tau_o_max{0.0};

    std::array<Eigen::Vector3d, 3> crack_normals{
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    std::array<double, 3> crack_openings{0.0, 0.0, 0.0};
    std::array<double, 3> crack_opening_max{0.0, 0.0, 0.0};
    std::array<bool, 3>   crack_closed{true, true, true};
};

class FEM_Element {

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

        // Standalone-vector interface for local linearisation / assembly.
        virtual Eigen::VectorXd gather(Vec /*u_local*/) {
            return {};
        }
        virtual Eigen::VectorXd
        internal_force(const Eigen::VectorXd& /*u_e*/) {
            return {};
        }
        virtual Eigen::MatrixXd
        K_T(const Eigen::VectorXd& /*u_e*/) {
            return {};
        }
        virtual const std::vector<PetscInt>& dofs() {
            static const std::vector<PetscInt> empty;
            return empty;
        }

        // Mass matrix (optional — defaults to no-op for elements without mass)
        virtual double density()                     const  { return 0.0; }
        virtual void   set_density(double /*rho*/)          {}
        virtual void   add_mass(Mat /*M*/)               {}
        virtual void   set_lumping(
            Lumping /*policy*/) {}
        virtual Lumping lumping() const {
            return Lumping::consistent;
        }

        // Post-processing: Gauss-point field export for VTK
        virtual std::vector<PointRecord>
            fields(Vec /*u_local*/) const { return {}; }

        // Material snapshots without stress recomputation. This preserves
        // the last constitutive-evaluation diagnostics from the Newton path.
        virtual std::vector<fall_n::mat::FieldSnapshot>
            field_snapshots() const { return {}; }

        // Multiscale: per-GP state snapshot (crack data, damage, stress/strain)
        virtual std::vector<PointSnapshot>
            point_snapshots(Vec /*u_local*/) const { return {}; }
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

        Eigen::VectorXd gather(Vec u_local) override {
            if constexpr (requires { element_.gather(u_local); })
                return element_.gather(u_local);
            else
                return {};
        }
        Eigen::VectorXd
        internal_force(const Eigen::VectorXd& u_e) override {
            if constexpr (requires { element_.internal_force(u_e); })
                return element_.internal_force(u_e);
            else
                return {};
        }
        Eigen::MatrixXd
        K_T(const Eigen::VectorXd& u_e) override {
            if constexpr (requires { element_.K_T(u_e); })
                return element_.K_T(u_e);
            else
                return {};
        }
        const std::vector<PetscInt>& dofs() override {
            if constexpr (requires { element_.dofs(); })
                return element_.dofs();
            else {
                static const std::vector<PetscInt> empty;
                return empty;
            }
        }

        // Mass matrix — forward if element supports it, else use defaults
        double density() const override {
            if constexpr (requires { element_.density(); })
                return element_.density();
            else
                return 0.0;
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

        std::vector<PointRecord>
        fields(Vec u_local) const override {
            if constexpr (requires { element_.fields(u_local); })
                return element_.fields(u_local);
            else
                return {};
        }

        std::vector<fall_n::mat::FieldSnapshot>
        field_snapshots() const override {
            if constexpr (requires { element_.material_points(); }) {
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

        std::vector<PointSnapshot>
        point_snapshots([[maybe_unused]] Vec u_local) const override {
            if constexpr (requires { element_.material_points(); }) {
                // Elements that expose material_points() (ContinuumElement) can
                // be queried for per-GP crack/damage state.  Others return {}.
                std::vector<PointSnapshot> out;
                const auto& mps = element_.material_points();
                out.reserve(mps.size());

                // Access Gauss-point coordinates via the element geometry.
                // The geometry's integration_points() provides (x,y,z) for each GP.
                [[maybe_unused]] bool has_geometry = false;
                const void* geom_ptr = nullptr;
                if constexpr (requires { element_.cell(); }) {
                    geom_ptr = element_.cell();
                    has_geometry = true;
                }

                // u_local may be null: only the updated Lagrangian continuum reads it.
                constexpr bool reports = requires(const Eigen::VectorXd& u) {
                    element_.reported_stress(std::size_t{0}, u);
                };
                Eigen::VectorXd u_e;
                if constexpr (reports)
                    u_e = element_.reported_stress_input(u_local);

                std::size_t gp_idx = 0;
                for (const auto& mp : mps) {
                    PointSnapshot snap;

                    // Position from geometry integration points
                    if constexpr (requires { element_.cell(); }) {
                        const auto& gpts = element_.cell()->integration_points();
                        if (gp_idx < gpts.size()) {
                            snap.position = Eigen::Vector3d{
                                gpts[gp_idx].coord(0),
                                gpts[gp_idx].coord(1),
                                gpts[gp_idx].coord(2)};
                        }
                    }

                    // Stress/strain from current material state (the updated
                    // Lagrangian continuum reports σ, see reported_stress)
                    const auto& state = mp.strain();
                    auto put_stress = [&snap](const auto& response) {
                        const auto& sv = response.components();
                        for (int i = 0; i < std::min<int>(6, sv.size()); ++i)
                            snap.stress[i] = sv[i];
                    };
                    if constexpr (reports) {
                        put_stress(element_.reported_stress(gp_idx, u_e));
                    } else {
                        put_stress(mp.stress(state));
                    }
                    const auto& ev = state.components();
                    for (int i = 0; i < std::min<int>(6, ev.size()); ++i)
                        snap.strain[i] = ev[i];

                    // Crack/damage from internal field snapshot
                    auto ifs = mp.snapshot();
                    snap.damage     = ifs.damage.value_or(0.0);
                    snap.has_damage = ifs.has_damage();
                    snap.num_cracks = ifs.num_cracks.value_or(0);
                    snap.has_history =
                        ifs.has_fracture_history();
                    snap.sigma_o_max = ifs.peak_normal.value_or(0.0);
                    snap.tau_o_max   = ifs.peak_shear.value_or(0.0);

                    auto to_vec = [](const auto& opt) -> Eigen::Vector3d {
                        if (!opt) return Eigen::Vector3d::Zero();
                        return Eigen::Vector3d{(*opt)[0], (*opt)[1], (*opt)[2]};
                    };
                    snap.crack_normals[0] = to_vec(ifs.crack_normal_1);
                    snap.crack_normals[1] = to_vec(ifs.crack_normal_2);
                    snap.crack_normals[2] = to_vec(ifs.crack_normal_3);
                    snap.crack_openings[0] = ifs.crack_strain_1.value_or(0.0);
                    snap.crack_openings[1] = ifs.crack_strain_2.value_or(0.0);
                    snap.crack_openings[2] = ifs.crack_strain_3.value_or(0.0);
                    snap.crack_opening_max[0] =
                        ifs.crack_strain_max_1.value_or(
                            snap.crack_openings[0]);
                    snap.crack_opening_max[1] =
                        ifs.crack_strain_max_2.value_or(
                            snap.crack_openings[1]);
                    snap.crack_opening_max[2] =
                        ifs.crack_strain_max_3.value_or(
                            snap.crack_openings[2]);
                    snap.crack_closed[0] = ifs.crack_closed_1.value_or(1.0) > 0.5;
                    snap.crack_closed[1] = ifs.crack_closed_2.value_or(1.0) > 0.5;
                    snap.crack_closed[2] = ifs.crack_closed_3.value_or(1.0) > 0.5;

                    out.push_back(snap);
                    ++gp_idx;
                }
                return out;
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
        requires (!std::same_as<std::remove_cvref_t<T>, FEM_Element>)
    FEM_Element(T element)                                              // NOLINT(google-explicit-constructor)
        : impl_(std::make_unique<Holder<std::remove_cvref_t<T>>>(
              std::move(element))) {}

    // ── Value semantics ──────────────────────────────────────────

    FEM_Element(const FEM_Element& other) : impl_(other.impl_->clone()) {}

    FEM_Element& operator=(const FEM_Element& other) {
        FEM_Element tmp(other);         // copy-and-swap
        impl_.swap(tmp.impl_);
        return *this;
    }

    FEM_Element(FEM_Element&&) noexcept = default;
    FEM_Element& operator=(FEM_Element&&) noexcept = default;
    ~FEM_Element() = default;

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

    Eigen::VectorXd gather(Vec u_local)
    { return impl_->gather(u_local); }
    Eigen::VectorXd internal_force(const Eigen::VectorXd& u_e)
    { return impl_->internal_force(u_e); }
    Eigen::MatrixXd K_T(const Eigen::VectorXd& u_e)
    { return impl_->K_T(u_e); }
    const std::vector<PetscInt>& dofs()
    { return impl_->dofs(); }

    // Mass matrix interface
    auto density()           const -> double   { return impl_->density(); }
    void set_density(double rho)               { impl_->set_density(rho); }
    void add_mass(Mat M)                    { impl_->add_mass(M); }
    void set_lumping(Lumping policy)
    { impl_->set_lumping(policy); }
    auto lumping() const -> Lumping
    { return impl_->lumping(); }

    // Post-processing: type-erased Gauss-point field export
    auto fields(Vec u_local) const
        -> std::vector<PointRecord>
    {
        return impl_->fields(u_local);
    }

    // Multiscale: per-GP state snapshot through type-erased interface
    auto point_snapshots(Vec u_local) const
        -> std::vector<PointSnapshot>
    {
        return impl_->point_snapshots(u_local);
    }

    [[nodiscard]] auto field_snapshots() const
        -> std::vector<fall_n::mat::FieldSnapshot>
    {
        return impl_->field_snapshots();
    }
};

// FEM_Element itself satisfies FiniteElement (recursive erasure is valid)
static_assert(FiniteElement<FEM_Element>,
    "FEM_Element must satisfy the FiniteElement concept");

}  // namespace fall_n::elem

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
