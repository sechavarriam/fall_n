#pragma once

/// \file
/// elem::MaterialSection, the constitutive site of a beam or shell element: one owned section
/// law (fall_n::Material of a mat::BeamSpace or mat::ShellSpace) bound to one integration point,
/// mapping generalized strains to stress resultants, with the homogenized overrides of the FE²
/// coupling and the alias SectionConstitutiveSite.

#include <cstddef>
#include <optional>
#include <array>

#include <fall_n/Material.hh>
#include <fall_n/geom/IntegrationPoint.hh>

namespace fall_n::elem {

/// Constitutive site of a structural element: one owned section law bound to one integration
/// point of the element axis or mid-surface.
///
/// It is the counterpart of MaterialPoint for structural elements. The section law maps the
/// generalized strains of the section (ε, κ, γ, θ' of a beam; membrane strains, curvatures and
/// transverse shear strains of a shell) to the stress resultants that are their work conjugate
/// (N, M, V, T of a beam; N, M, Q of a shell). The integration point carries only geometry
/// (position and reference weight).
///
/// For the FE² coupling the site can replace the law by a homogenized response. With a force
/// override f₀ at the reference strain ε₀ and a tangent override D_hom,
///     s(ε) = f₀ + D_hom (ε − ε₀),   ∂s/∂ε = D_hom,
/// which keeps the resultants of the macro Newton iteration consistent with the tangent.
///
/// \tparam MaterialPolicy  section constitutive space, a mat::BeamSpace or mat::ShellSpace such
///                         as mat::Timoshenko3D, mat::Timoshenko2D or mat::Shell3D
/// \tparam PointDim        dimension of the coordinates of the integration point, the spatial
///                         dimension of the element (default MaterialPolicy::dim)
template <class MaterialPolicy, std::size_t PointDim = MaterialPolicy::dim>
class MaterialSection {

    /// Owning type-erased section law of the constitutive space.
    using ConstitutiveHandleT = fall_n::Material<MaterialPolicy>;
    /// Material type held by the section, the same type as ConstitutiveHandleT.
    using material_type           = ConstitutiveHandleT;
    /// Generalized strain of the section that the law stores and reads.
    using strain_type      = typename MaterialPolicy::StateVariableT;
    /// Stress resultants that the law returns, the work conjugate of strain_type.
    using stress_type             = typename MaterialPolicy::stress_type;

    /// Number of generalized strain components of the section.
    static constexpr std::size_t num_components =
        strain_type::num_components;
    /// Section tangent D = ∂s/∂ε, num_components × num_components.
    using tangent_type = Eigen::Matrix<double,
        num_components, num_components>;

    /// Spatial dimension of the constitutive space; no member reads it.
    static constexpr std::size_t material_dim = MaterialPolicy::dim;

    /// Identifier of the section, set by set_id; zero by default.
    std::size_t id_{};

    /// Integration point that this site samples. Non-owning; null until bind.
    fall_n::geom::IntegrationPoint<PointDim>* integration_point_{nullptr};

    /// Owned type-erased section law (for example a fiber section or an elastic section) with
    /// its stress update and committed state.
    material_type material_;

    /// Homogenized tangent D_hom of the FE² coupling; when set, tangent(k) returns it.
    std::optional<tangent_type> tangent_override_{};
    /// Homogenized resultants f₀ of the FE² coupling; when set, stress(k) is built from them.
    std::optional<Eigen::Vector<double, num_components>> force_override_{};
    /// Generalized strain ε₀ at which force_override_ was computed; set with it.
    std::optional<Eigen::Vector<double, num_components>> strain_override_{};

public:

    /// Dimension of the coordinates of the integration point.
    static constexpr std::size_t dim = PointDim;
    /// Constitutive space of the section law.
    using space_type = MaterialPolicy;

    // Coordinates of the bound integration point.

    /// Physical position x_g of the bound integration point [L]. \pre bound (not checked).
    [[nodiscard]] const std::array<double, dim>& coord() const noexcept { return integration_point_->coord(); }
    /// Component i of the position x_g [L]. \pre bound and i < dim (not checked).
    [[nodiscard]] double coord(std::size_t i) const noexcept { return integration_point_->coord(i); }
    /// Pointer to the dim coordinates of x_g [L]; the integration point owns them.
    [[nodiscard]] const double* data() const noexcept { return integration_point_->data(); }
    /// Mutable pointer to the dim coordinates of x_g [L]; the integration point owns them.
    [[nodiscard]] double* data() noexcept { return integration_point_->data(); }
    /// Reference weight w_g of the quadrature rule [-], without the factor det J.
    [[nodiscard]] double weight() const noexcept { return integration_point_->reference_weight(); }

    // Strain storage.

    /// Stores the generalized strain in the law without a stress update or a commit.
    void set_strain(const strain_type& state) noexcept {
        material_.set_strain(state);
    }
    /// Stores the generalized strain in the law without a stress update or a commit.
    void set_strain(strain_type&& state) noexcept {
        material_.set_strain(std::forward<strain_type>(state));
    }

    /// Generalized strain stored by the last set_strain or commit.
    decltype(auto) strain() const noexcept {
        return material_.strain();
    }

    // Constitutive interface. Each call goes through the type-erased fall_n::Material, which
    // routes it through its stress update; none of them changes the state.

    /// Stress resultants s(k) at the generalized strain k.
    ///
    /// With a force override the law is not called: the result is f₀ + D_hom (k − ε₀) when a
    /// tangent override is also set, and the constant f₀ otherwise. Without a force override it
    /// is the law's response with the committed internal variables, also when only a tangent
    /// override is set.
    [[nodiscard]] auto stress(const strain_type& k) const {
        if (force_override_) {
            // Linearized response s = f₀ + D_hom (k − ε₀).
            Eigen::Vector<double, num_components> sigma_vec = *force_override_;
            if (tangent_override_ && strain_override_) {
                Eigen::Vector<double, num_components> eps = k.components();
                sigma_vec += (*tangent_override_) * (eps - *strain_override_);
            }
            stress_type sigma;
            sigma.set_components(sigma_vec);
            return sigma;
        }
        return material_.stress(k);
    }

    /// Section tangent D = ∂s/∂ε at k: D_hom when a tangent override is set, otherwise the
    /// tangent of the law with the committed internal variables.
    [[nodiscard]] auto tangent(const strain_type& k) const {
        if (tangent_override_) return *tangent_override_;
        return material_.tangent(k);
    }

    // Homogenized overrides of the FE² coupling.

    /// Makes tangent(k) return D_hom instead of the tangent of the law.
    ///
    /// \param D_hom  homogenized section tangent, in the component order of strain_type
    void override_tangent(const tangent_type& D_hom) {
        tangent_override_ = D_hom;
    }

    /// Makes stress(k) return the linearized homogenized response f₀ + D_hom (k − ε₀).
    ///
    /// \param f_hom       homogenized resultants f₀, in the component order of stress_type (for
    ///                    mat::Timoshenko3D: N, M_y, M_z, V_y, V_z, T)
    /// \param strain_ref  generalized strain ε₀ at which f_hom and the tangent override were
    ///                    computed
    void override_forces(
        const Eigen::Vector<double, num_components>& f_hom,
        const Eigen::Vector<double, num_components>& strain_ref)
    {
        force_override_  = f_hom;
        strain_override_ = strain_ref;
    }

    /// Removes the tangent and force overrides, so the law answers again.
    void clear_overrides() noexcept {
        tangent_override_.reset();
        force_override_.reset();
        strain_override_.reset();
    }

    /// True when a tangent override is set; a force override alone does not count.
    [[nodiscard]] bool has_override() const noexcept {
        return tangent_override_.has_value();
    }

    /// Commits the state of the law at the generalized strain k. The overrides do not take
    /// part: the law commits its own response.
    void commit(const strain_type& k) {
        material_.commit(k);
    }

    /// Restores the last committed state of the law, discarding trial values. The overrides
    /// are kept.
    void revert() {
        material_.revert();
    }

    /// Tangent D₀ of the virgin section, at zero strain and before any commit.
    ///
    /// Neither the committed history nor an FE² override enters; the linear element stiffness
    /// K is built from it.
    auto tangent() { return material_.tangent(); }

    // Binding to the integration point.

    /// Attaches the site to the integration point pt of the cell.
    ///
    /// \param pt  integration point, not owned; it must outlive this site or the next bind
    void bind(fall_n::geom::IntegrationPoint<PointDim>& pt) {
        integration_point_ = &pt;
    }

    /// True when the site is bound to an integration point.
    [[nodiscard]] bool is_bound() const noexcept { return integration_point_ != nullptr; }

    /// Bound integration point, not owned; null before bind.
    [[nodiscard]] fall_n::geom::IntegrationPoint<PointDim>*       integration_point()       noexcept { return integration_point_; }
    /// Bound integration point, not owned; null before bind.
    [[nodiscard]] const fall_n::geom::IntegrationPoint<PointDim>* integration_point() const noexcept { return integration_point_; }

    /// Section properties of the law for output and mass (area, inertias, thickness, fiber
    /// samples); blocks the law does not provide stay empty.
    [[nodiscard]] fall_n::mat::SectionSnapshot snapshot() const {
        return material_.section_snapshot();
    }

    /// Non-owning read-only view of the section law; the same as constitutive_cref().
    [[nodiscard]] fall_n::MaterialConstRef<MaterialPolicy> material_cref() const {
        return constitutive_cref();
    }

    /// Non-owning mutable view of the section law; the same as constitutive_ref().
    [[nodiscard]] fall_n::MaterialRef<MaterialPolicy> material_ref() {
        return constitutive_ref();
    }

    /// Non-owning read-only view of the section law, valid while this site lives.
    [[nodiscard]] fall_n::MaterialConstRef<MaterialPolicy> constitutive_cref() const {
        return material_.cref();
    }

    /// Non-owning mutable view of the section law, valid while this site lives.
    [[nodiscard]] fall_n::MaterialRef<MaterialPolicy> constitutive_ref() {
        return material_.ref();
    }

    // Identification.

    /// Identifier of the section, as set_id stored it.
    [[nodiscard]] std::size_t id() const noexcept { return id_; }
    /// Stores the identifier of the section.
    void set_id(std::size_t id) noexcept { id_ = id; }

    // Construction.

    /// Site that takes over material, not bound to an integration point.
    explicit MaterialSection(material_type material) : material_{std::move(material)} {}

    /// Defaulted, and defined as deleted, because fall_n::Material has no default
    /// constructor: every site is built from a section law.
    MaterialSection() = default;
    /// Destroys the owned law; the integration point is not touched.
    ~MaterialSection() = default;
};

/// Alias of MaterialSection<ConstitutiveSpace, PointDim>, the constitutive site of a structural
/// element.
template <class ConstitutiveSpace, std::size_t PointDim = ConstitutiveSpace::dim>
using SectionConstitutiveSite = MaterialSection<ConstitutiveSpace, PointDim>;

}  // namespace fall_n::elem
