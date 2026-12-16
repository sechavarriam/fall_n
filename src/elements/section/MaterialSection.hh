#ifndef FALL_N_MATERIAL_SECTION_HH
#define FALL_N_MATERIAL_SECTION_HH

// ============================================================================
//  MaterialSection<MaterialPolicy>  —  section constitutive point
// ============================================================================
//
//  Analogous to MaterialPoint (which binds a Material to an IntegrationPoint
//  in continuum elements), MaterialSection binds a **section constitutive
//  relation** (Material<BeamMaterial<…>>) to an integration point along
//  the beam axis.
//
//  The constitutive relation here maps:
//    generalized strains         →   section forces
//    (axial, curvature, shear)       (N, M, V, T)
//
//  Physical picture:
//
//    ContinuumElement  ──  IntegrationPoint  ──  MaterialPoint   (σ = f(ε))
//    StructuralElement ──  IntegrationPoint  ──  MaterialSection (S = f(e))
//
//  where S = section forces, e = generalized strains.
//
//  The IntegrationPoint is pure geometry (coordinates + weight).
//  MaterialSection decorates it with constitutive behavior.
//
// ============================================================================

#include <cstddef>
#include <optional>
#include <array>

#include <fall_n/Material.hh>
#include <fall_n/geom/IntegrationPoint.hh>

namespace fall_n::elem {

template <class MaterialPolicy, std::size_t PointDim = MaterialPolicy::dim>
class MaterialSection {

    using ConstitutiveHandleT = fall_n::Material<MaterialPolicy>;
    using MaterialT           = ConstitutiveHandleT; // legacy local alias
    using strain_type      = typename MaterialPolicy::StateVariableT;
    using stress_type             = typename MaterialPolicy::stress_type;

    static constexpr std::size_t num_strain_components =
        strain_type::num_components;
    using TangentMatrixT = Eigen::Matrix<double,
        num_strain_components, num_strain_components>;

    static constexpr std::size_t material_dim = MaterialPolicy::dim;

    std::size_t id_{};

    fall_n::geom::IntegrationPoint<PointDim>* integration_point_{nullptr};

    MaterialT material_;

    // ── Homogenized tangent override (for FE² coupling) ─────────────
    //  When set, tangent() and compute_response() use the override
    //  instead of querying the underlying material.
    //
    //  The linearized response is:
    //    sigma(epsilon) = force_override_ + tangent_override_ * (epsilon - strain_override_)
    //  where strain_override_ is the section strain at which force_override_
    //  and tangent_override_ were computed (set together via set_force_override).
    std::optional<TangentMatrixT> tangent_override_{};
    std::optional<Eigen::Vector<double, num_strain_components>> force_override_{};
    std::optional<Eigen::Vector<double, num_strain_components>> strain_override_{};
    // ↑ Type-erased section constitutive relation (e.g. TimoshenkoBeamSection3D
    //   wrapped in Material<TimoshenkoBeam3D>).  Includes the UpdateStrategy.

public:

    static constexpr std::size_t dim = PointDim;
    using space_type = MaterialPolicy;

    // ── Coordinate access (from the integration point) ──────────────────

    [[nodiscard]] const std::array<double, dim>& coord() const noexcept { return integration_point_->coord(); }
    [[nodiscard]] double coord(std::size_t i) const noexcept { return integration_point_->coord(i); }
    [[nodiscard]] const double* data() const noexcept { return integration_point_->data(); }
    [[nodiscard]] double* data() noexcept { return integration_point_->data(); }
    [[nodiscard]] double weight() const noexcept { return integration_point_->reference_weight(); }

    // ── State management ────────────────────────────────────────────────

    void set_strain(const strain_type& state) noexcept {
        material_.set_strain(state);
    }
    void set_strain(strain_type&& state) noexcept {
        material_.set_strain(std::forward<strain_type>(state));
    }

    decltype(auto) strain() const noexcept {
        return material_.strain();
    }

    // ── Constitutive interface (strategy-mediated) ──────────────────────

    [[nodiscard]] auto stress(const strain_type& k) const {
        if (force_override_) {
            // Linearized response: sigma = sigma_0 + D_hom * (epsilon - epsilon_0)
            Eigen::Vector<double, num_strain_components> sigma_vec = *force_override_;
            if (tangent_override_ && strain_override_) {
                Eigen::Vector<double, num_strain_components> eps = k.components();
                sigma_vec += (*tangent_override_) * (eps - *strain_override_);
            }
            stress_type sigma;
            sigma.set_components(sigma_vec);
            return sigma;
        }
        return material_.stress(k);
    }

    [[nodiscard]] auto tangent(const strain_type& k) const {
        if (tangent_override_) return *tangent_override_;
        return material_.tangent(k);
    }

    // ── FE² coupling: homogenized override ──────────────────────────

    /// Set a homogenized tangent that bypasses the material model.
    void set_tangent_override(const TangentMatrixT& D_hom) {
        tangent_override_ = D_hom;
    }

    /// Set homogenized section forces [N, My, Mz, Vy, Vz, T] and the
    /// reference strain at which they were computed.  The linearized 
    /// response sigma_0 + D_hom*(epsilon - epsilon_0) is used during
    /// the macro Newton–Raphson to keep forces consistent with the tangent.
    void set_force_override(
        const Eigen::Vector<double, num_strain_components>& f_hom,
        const Eigen::Vector<double, num_strain_components>& strain_ref)
    {
        force_override_  = f_hom;
        strain_override_ = strain_ref;
    }

    /// Clear all overrides — revert to material model.
    void clear_overrides() noexcept {
        tangent_override_.reset();
        force_override_.reset();
        strain_override_.reset();
    }

    /// Check if this section has an active FE² override.
    [[nodiscard]] bool has_override() const noexcept {
        return tangent_override_.has_value();
    }

    void commit(const strain_type& k) {
        material_.commit(k);
    }

    void revert() {
        material_.revert();
    }

    // ── Initial section stiffness ───────────────────────────────────────
    // Tangent of the virgin section. Neither the committed history nor an
    // FE² override enters.

    auto tangent() { return material_.tangent(); }

    // ── Binding ─────────────────────────────────────────────────────────

    void bind_integration_point(fall_n::geom::IntegrationPoint<PointDim>& pt) {
        integration_point_ = &pt;
    }

    [[nodiscard]] bool has_integration_point() const noexcept { return integration_point_ != nullptr; }

    [[nodiscard]] fall_n::geom::IntegrationPoint<PointDim>*       integration_point()       noexcept { return integration_point_; }
    [[nodiscard]] const fall_n::geom::IntegrationPoint<PointDim>* integration_point() const noexcept { return integration_point_; }

    [[nodiscard]] fall_n::mat::SectionSnapshot section_snapshot() const {
        return material_.section_snapshot();
    }

    [[nodiscard]] fall_n::MaterialConstRef<MaterialPolicy> material_cref() const {
        return constitutive_cref();
    }

    [[nodiscard]] fall_n::MaterialRef<MaterialPolicy> material_ref() {
        return constitutive_ref();
    }

    [[nodiscard]] fall_n::MaterialConstRef<MaterialPolicy> constitutive_cref() const {
        return material_.cref();
    }

    [[nodiscard]] fall_n::MaterialRef<MaterialPolicy> constitutive_ref() {
        return material_.ref();
    }

    // ── Identification ──────────────────────────────────────────────────

    [[nodiscard]] std::size_t id() const noexcept { return id_; }
    void set_id(std::size_t id) noexcept { id_ = id; }

    // ── Constructors ────────────────────────────────────────────────────

    explicit MaterialSection(MaterialT material) : material_{std::move(material)} {}

    MaterialSection() = default;
    ~MaterialSection() = default;
};

template <class ConstitutiveSpace, std::size_t PointDim = ConstitutiveSpace::dim>
using SectionConstitutiveSite = MaterialSection<ConstitutiveSpace, PointDim>;

}  // namespace fall_n::elem

#endif // FALL_N_MATERIAL_SECTION_HH
