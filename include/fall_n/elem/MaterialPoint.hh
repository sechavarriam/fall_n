#pragma once

/// \file
/// elem::MaterialPoint, the constitutive site of a continuum element: one owned type-erased
/// fall_n::Material attached to one integration point of the cell of the element, with its
/// alias ContinuumConstitutiveSite.

#include <optional>
#include <memory>
#include <array>

#include <fall_n/Material.hh>
#include <fall_n/geom/IntegrationPoint.hh>
#include <fall_n/kin/Measures.hh>

namespace fall_n::elem {

/// Constitutive site of a continuum element: one owned material bound to one integration point.
///
/// The integration point (position x_g and reference weight w_g) belongs to the cell of the
/// element. The material point keeps a non-owning pointer to it and adds the constitutive
/// behavior, so it is a role layered on a sampling site and not a mesh entity. Stress, tangent,
/// commit, revert and state transfer delegate to the owned fall_n::Material, whose stress update
/// routes each call. Copies of a material point copy the material and its committed state.
///
/// \tparam MaterialPolicy  constitutive space of the law, a mat::ContinuumSpace such as
///                         mat::Solid3D
template<class MaterialPolicy>
class MaterialPoint{
        /// Unused constant; no member reads it.
        static constexpr std::size_t counter{0};

    private:
        /// Owning type-erased material of the constitutive space.
        using ConstitutiveHandleT = fall_n::Material<MaterialPolicy>;
        /// Material type held by the point, the same type as ConstitutiveHandleT.
        using material_type           = ConstitutiveHandleT;
        /// Strain that the law stores and reads, in Voigt notation with engineering shear.
        using strain_type      = MaterialPolicy::StateVariableT;
        /// Stress that the law returns, the work conjugate of strain_type.
        using stress_type             = MaterialPolicy::stress_type;

        /// Identifier of the point. No member sets or reads it, and it is not initialized.
        std::size_t id_;

        /// Integration point of the cell that this site samples. Non-owning; it has no default
        /// value, so it is indeterminate until bind.
        fall_n::geom::IntegrationPoint<MaterialPolicy::dim>* point_;

        /// Owned material of the site, with its stress update and committed state.
        material_type material_;

    public:

        /// Spatial dimension of the constitutive space and of the integration point.
        static constexpr std::size_t dim = MaterialPolicy::dim;
        /// Constitutive space of the law.
        using space_type = MaterialPolicy;

        /// Physical position x_g of the bound integration point [L]. \pre bound (not checked).
        [[nodiscard]] const std::array<double, dim>& coord() const noexcept { return point_->coord(); }
        /// Component i of the position x_g [L]. \pre bound and i < dim (not checked).
        [[nodiscard]] double coord(std::size_t i) const noexcept { return point_->coord(i); }
        /// Pointer to the dim coordinates of x_g [L]; the integration point owns them.
        [[nodiscard]] const double* data() const noexcept { return point_->data(); }
        /// Mutable pointer to the dim coordinates of x_g [L]; the integration point owns them.
        [[nodiscard]] double* data() noexcept { return point_->data(); }
        /// Reference weight w_g of the quadrature rule [-], without the factor det J.
        [[nodiscard]] double weight() const noexcept { return point_->reference_weight(); }

        /// Stores the strain in the material without a stress update or a commit.
        void set_strain(const strain_type& state) noexcept {material_.set_strain(state);};
        /// Stores the strain in the material without a stress update or a commit.
        void set_strain(strain_type&& state) noexcept {material_.set_strain(std::forward<strain_type>(state));};

        /// Strain stored by the last set_strain or commit.
        decltype(auto) strain() const noexcept { return material_.strain(); };

        // Constitutive interface. Each call goes through the type-erased fall_n::Material,
        // which routes it through its stress update; none of them changes the state.

        /// Stress σ(k) at strain k with the committed internal variables.
        [[nodiscard]] auto stress(const strain_type& k) const {
            return material_.stress(k);
        }

        /// Stress at the kinematic measures kin of the point (F, strains, rotation).
        ///
        /// A law with a kin::Measures overload reads kin; any other law reads the strain of the
        /// active formulation in Voigt notation.
        [[nodiscard]] auto stress(
            const fall_n::kin::Measures<dim>& kin) const {
            return material_.stress(kin);
        }

        /// Tangent D = ∂σ/∂ε at strain k with the committed internal variables.
        [[nodiscard]] auto tangent(const strain_type& k) const {
            return material_.tangent(k);
        }

        /// Tangent D at the kinematic measures kin, routed as stress(kin) is.
        [[nodiscard]] auto tangent(
            const fall_n::kin::Measures<dim>& kin) const {
            return material_.tangent(kin);
        }

        /// Commits the state of the law at strain k: the internal variables take their values
        /// at k and become the committed state.
        void commit(const strain_type& k) {
            material_.commit(k);
        }

        /// Commits the state of the law at the kinematic measures kin, routed as stress(kin) is.
        void commit(const fall_n::kin::Measures<dim>& kin) {
            material_.commit(kin);
        }

        /// Restores the last committed state of the law, discarding trial values.
        void revert() {
            material_.revert();
        }

        /// Replaces the internal variables of the law with the object that state refers to,
        /// for the transfer of state between scales (FE²).
        ///
        /// \param state  reference to an object of the law's state_type, not owned
        /// \throws fall_n::Error of kind unsupported when the law has no injection route, and
        ///         of kind usage when state refers to another type; can_set_state() tells
        ///         beforehand
        void set_state(fall_n::mat::StateRef state) {
            material_.set_state(state);
        }

        /// True when set_state has an injection route for the law of this point.
        [[nodiscard]] bool can_set_state() const noexcept {
            return material_.can_set_state();
        }

        /// Internal fields of the law for output (damage, cracks, plastic strain, ...).
        ///
        /// Spans in the result view the state of the material and are valid while that state
        /// is unchanged.
        [[nodiscard]] fall_n::mat::FieldSnapshot snapshot() const {
            return material_.field_snapshot();
        }

        /// Non-owning read-only view of the material; the same as constitutive_cref().
        [[nodiscard]] fall_n::MaterialConstRef<MaterialPolicy> material_cref() const {
            return constitutive_cref();
        }

        /// Non-owning mutable view of the material; the same as constitutive_ref().
        [[nodiscard]] fall_n::MaterialRef<MaterialPolicy> material_ref() {
            return constitutive_ref();
        }

        /// Non-owning read-only view of the material, valid while this point lives.
        [[nodiscard]] fall_n::MaterialConstRef<MaterialPolicy> constitutive_cref() const {
            return material_.cref();
        }

        /// Non-owning mutable view of the material, valid while this point lives.
        [[nodiscard]] fall_n::MaterialRef<MaterialPolicy> constitutive_ref() {
            return material_.ref();
        }

        /// Attaches the site to the integration point p of the cell.
        ///
        /// \param p  integration point, not owned; it must outlive this site or the next bind
        void bind(fall_n::geom::IntegrationPoint<dim>& p){
            point_ = &p;
        };

        /// Bound integration point, not owned.
        [[nodiscard]] fall_n::geom::IntegrationPoint<dim>* integration_point() noexcept { return point_; }
        /// Bound integration point, not owned.
        [[nodiscard]] const fall_n::geom::IntegrationPoint<dim>* integration_point() const noexcept { return point_; }


        /// Tangent D₀ of the virgin point, at zero strain and before any commit.
        ///
        /// The committed history does not enter; the linear element stiffness K is built from it.
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components> tangent() {return material_.tangent();};

        /// Site with a copy of material, not bound to an integration point.
        MaterialPoint(material_type material)   : material_{material} {};
        /// Site that takes over material, not bound to an integration point.
        MaterialPoint(material_type&& material) : material_{std::move(material)} {};

        /// Defaulted, and defined as deleted, because fall_n::Material has no default
        /// constructor: every site is built from a material.
        MaterialPoint() = default;
        /// Destroys the owned material; the integration point is not touched.
        ~MaterialPoint() = default;

};

/// Alias of MaterialPoint<ConstitutiveSpace>, the constitutive site of a continuum element.
template<class ConstitutiveSpace>
using ContinuumConstitutiveSite = MaterialPoint<ConstitutiveSpace>;

}  // namespace fall_n::elem
