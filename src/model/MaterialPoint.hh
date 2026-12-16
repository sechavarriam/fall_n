#ifndef FALL_N_MATERIAL_POINT_HH
#define FALL_N_MATERIAL_POINT_HH

#include <optional> 
#include <memory>

#include <fall_n/Material.hh>
#include <fall_n/geom/IntegrationPoint.hh>
#include <fall_n/kin/Measures.hh>

namespace fall_n::elem {

template<class MaterialPolicy> 
class MaterialPoint{// Legacy name for a continuum constitutive site.
        static constexpr std::size_t counter{0};

    private:
        using ConstitutiveHandleT = fall_n::Material<MaterialPolicy>;
        using MaterialT           = ConstitutiveHandleT; // legacy local alias
        using strain_type      = MaterialPolicy::StateVariableT;
        using stress_type             = MaterialPolicy::stress_type;

        std::size_t id_; // Unique identifier for the material point.

        fall_n::geom::IntegrationPoint<MaterialPolicy::dim>* gauss_point_;
        // Non-owning link to the numerical sampling site.  MaterialPoint is a
        // constitutive role layered on top of an integration site, not a
        // geometric/topological entity of the mesh.

        MaterialT material_;
        // Owning erased constitutive handle attached to this continuum site.

    public:

        static constexpr std::size_t dim = MaterialPolicy::dim;
        using space_type = MaterialPolicy;

        [[nodiscard]] const std::array<double, dim>& coord() const noexcept { return gauss_point_->coord(); }
        [[nodiscard]] double coord(std::size_t i) const noexcept { return gauss_point_->coord(i); }
        [[nodiscard]] const double* data() const noexcept { return gauss_point_->data(); }
        [[nodiscard]] double* data() noexcept { return gauss_point_->data(); }
        [[nodiscard]] double weight() const noexcept { return gauss_point_->reference_weight(); }

        void set_strain(const strain_type& state) noexcept {material_.set_strain(state);};
        void set_strain(strain_type&& state) noexcept {material_.set_strain(std::forward<strain_type>(state));};
        
        decltype(auto) strain() const noexcept { return material_.strain(); };

        // ─── Constitutive interface (Strategy-mediated) ─────────────
        //  These methods delegate through the type-erased Material<>,
        //  which routes through the injected UpdateStrategy.

        [[nodiscard]] auto stress(const strain_type& k) const {
            return material_.stress(k);
        }

        [[nodiscard]] auto stress(
            const fall_n::kin::Measures<dim>& kin) const {
            return material_.stress(kin);
        }

        [[nodiscard]] auto tangent(const strain_type& k) const {
            return material_.tangent(k);
        }

        [[nodiscard]] auto tangent(
            const fall_n::kin::Measures<dim>& kin) const {
            return material_.tangent(kin);
        }

        void commit(const strain_type& k) {
            material_.commit(k);
        }

        void commit(const fall_n::kin::Measures<dim>& kin) {
            material_.commit(kin);
        }

        void revert() {
            material_.revert();
        }

        // ─── State injection (FE² state transfer) ───────────────
        void set_state(fall_n::mat::StateRef state) {
            material_.set_state(state);
        }

        [[nodiscard]] bool can_set_state() const noexcept {
            return material_.can_set_state();
        }

        // ─── Internal state export (post-processing) ────────────
        [[nodiscard]] fall_n::mat::FieldSnapshot internal_field_snapshot() const {
            return material_.field_snapshot();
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

        void bind_integration_point(fall_n::geom::IntegrationPoint<dim>& p){
            gauss_point_ = &p;
        };

        [[nodiscard]] fall_n::geom::IntegrationPoint<dim>* integration_point() noexcept { return gauss_point_; }
        [[nodiscard]] const fall_n::geom::IntegrationPoint<dim>* integration_point() const noexcept { return gauss_point_; }


        // Tangent of the virgin point. The committed history does not enter.
        Eigen::Matrix<double, strain_type::num_components, strain_type::num_components> tangent() {return material_.tangent();}; 
        //C() const {return material_.C();}; 

        MaterialPoint(MaterialT material)   : material_{material} {};
        MaterialPoint(MaterialT&& material) : material_{std::move(material)} {};

        MaterialPoint() = default;
        ~MaterialPoint() = default;
        
};

template<class ConstitutiveSpace>
using ContinuumConstitutiveSite = MaterialPoint<ConstitutiveSpace>;

}  // namespace fall_n::elem

#endif // FALL_N_MATERIAL_POINT_HH
