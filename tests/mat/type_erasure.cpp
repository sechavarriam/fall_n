// Tests Material<> type erasure with injected constitutive integrators, state storage policies and borrowed views.

#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>
#include <cmath>

#include "check.hh"
#include "doctest.h"

#include <fall_n/mat/Instance.hh>
#include <fall_n/Material.hh>
#include <fall_n/mat/StressUpdate.hh>
#include <fall_n/mat/FiberSection.hh>

static_assert(std::same_as<fall_n::mat::ThreeDimensionalConstitutiveSpace, fall_n::mat::Solid3D>);
static_assert(std::same_as<fall_n::mat::TimoshenkoBeamConstitutiveSpace3D, fall_n::mat::Timoshenko3D>);
static_assert(std::same_as<fall_n::ConstitutiveHandle<fall_n::mat::ThreeDimensionalConstitutiveSpace>,
                           fall_n::Material<fall_n::mat::Solid3D>>);
static_assert(std::same_as<fall_n::mat::ElasticConstitutiveSite<fall_n::mat::LinearElastic3D>,
                           fall_n::mat::ContinuumIsotropicElasticMaterial>);
static_assert(std::same_as<fall_n::mat::LastStrain<fall_n::mat::Strain<6>>, fall_n::mat::LastStrain<fall_n::mat::Strain<6>>>);
static_assert(std::same_as<fall_n::mat::HistoryTrackedInelasticMaterial<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>>,
                           fall_n::mat::HistoryTrackingConstitutiveSite<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>>>);
static_assert(fall_n::mat::detail::HistoryBuffer<fall_n::mat::detail::RingBuffer<fall_n::mat::Strain<6>, 2>, fall_n::mat::Strain<6>>);
static_assert(std::same_as<CommittedConstitutiveState<fall_n::mat::Strain<6>>,
                           ConstitutiveState<fall_n::mat::LastStrain, fall_n::mat::Strain<6>>>);
static_assert(fall_n::mat::StressUpdate<fall_n::mat::ElasticConstitutiveIntegrator,
                                           fall_n::mat::ContinuumIsotropicElasticMaterial>);
static_assert(fall_n::mat::StressUpdate<fall_n::mat::EmbeddedInelasticConstitutiveIntegrator,
                                           fall_n::mat::J2PlasticMaterial3D>);

// Helper: approximate equality for Eigen objects
template <typename D1, typename D2>
bool approx_equal(const Eigen::MatrixBase<D1>& a,
                  const Eigen::MatrixBase<D2>& b,
                  double tol = 1e-10) {
    return (a - b).norm() < tol;
}

struct KinematicOnlyCommitIntegrator {
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return site.stress(k);
    }

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return site.tangent(k);
    }

    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
    {
        fall_n::mat::detail::commit_storage(site, k);
    }

    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT& site) const
    {
        fall_n::mat::detail::revert_storage(site);
    }
};

// An assignment ends the holder of a view before it builds the new one, so it must not throw.
static_assert(std::is_nothrow_copy_constructible_v<fall_n::MaterialRef<fall_n::mat::Solid3D>>);
static_assert(std::is_nothrow_copy_assignable_v<fall_n::MaterialRef<fall_n::mat::Solid3D>>);
static_assert(std::is_nothrow_copy_constructible_v<fall_n::MaterialConstRef<fall_n::mat::Solid3D>>);
static_assert(std::is_nothrow_copy_assignable_v<fall_n::MaterialConstRef<fall_n::mat::Solid3D>>);

// Same update without revert. The holders call revert, so the concept must reject it and the
// handles must not accept it.
struct UpdateWithoutRevert {
    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto stress(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::stress_type
    {
        return site.stress(k);
    }

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
        -> typename ConstitutiveSiteT::tangent_type
    {
        return site.tangent(k);
    }

    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::strain_type& k) const
    {
        fall_n::mat::detail::commit_storage(site, k);
    }
};

static_assert(fall_n::mat::StressUpdate<KinematicOnlyCommitIntegrator,
                                        fall_n::mat::J2PlasticMaterial3D>);
static_assert(!fall_n::mat::StressUpdate<UpdateWithoutRevert,
                                         fall_n::mat::J2PlasticMaterial3D>);
static_assert(std::constructible_from<fall_n::Material<fall_n::mat::Solid3D>,
                                      fall_n::mat::J2PlasticMaterial3D,
                                      KinematicOnlyCommitIntegrator>);
static_assert(!std::constructible_from<fall_n::Material<fall_n::mat::Solid3D>,
                                       fall_n::mat::J2PlasticMaterial3D,
                                       UpdateWithoutRevert>);
static_assert(!std::constructible_from<fall_n::MaterialRef<fall_n::mat::Solid3D>,
                                       fall_n::mat::J2PlasticMaterial3D&,
                                       UpdateWithoutRevert&>);

// An instance always has a law that the caller chose, even when the law type has a default
// constructor, which leaves its parameters at zero.
static_assert(std::default_initializable<fall_n::mat::LinearElastic3D>);
static_assert(!std::default_initializable<fall_n::mat::ContinuumIsotropicElasticMaterial>);
static_assert(!std::default_initializable<fall_n::mat::J2PlasticMaterial3D>);

// One law object may serve several instances when no commit can change it: a linear law, or a
// driven law, whose internal variables live in each instance. A fiber section keeps the history
// in its fibers and is not driven, so it must not be shared.
using FiberSectionLaw = fall_n::mat::FiberSection<fall_n::mat::Timoshenko3D>;
static_assert(fall_n::mat::ShareableLaw<fall_n::mat::LinearElastic3D>);
static_assert(fall_n::mat::ShareableLaw<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>>);
static_assert(fall_n::mat::InelasticLaw<FiberSectionLaw> &&
              !fall_n::mat::DrivenLaw<FiberSectionLaw>);
static_assert(!fall_n::mat::ShareableLaw<FiberSectionLaw>);
static_assert(std::constructible_from<fall_n::mat::ContinuumIsotropicElasticMaterial,
                                      std::shared_ptr<fall_n::mat::LinearElastic3D>>);
static_assert(std::constructible_from<
              fall_n::mat::J2PlasticMaterial3D,
              std::shared_ptr<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>>>);
static_assert(!std::constructible_from<fall_n::mat::InelasticMaterial<FiberSectionLaw>,
                                       std::shared_ptr<FiberSectionLaw>>);

// ─── Test 1: Elastic material through type-erasure ───────────────────────────

TEST_CASE("elastic material through ElasticUpdate") {

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_instance{200.0, 0.3};

    // Wrap in type-erasure with ElasticUpdate strategy
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    // Create a uniaxial-like test strain
    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.001, -0.0003, -0.0003, 0.0, 0.0, 0.0)
            .finished());

    // Test compute_response through type-erasure → Strategy → Relation
    auto sigma = mat.stress(eps);

    // Verify: σ = C·ε (the Strategy should not alter the result)
    auto C = mat.tangent();
    Eigen::Vector<double, 6> sigma_expected = C * eps.components();
    // compute_response must equal C * eps for elastic material
    CHECK(approx_equal(sigma.components(), sigma_expected));

    // tangent(ε) must equal C() for elastic material
    auto C_t = mat.tangent(eps);
    // tangent(eps) must equal C() for elastic material
    CHECK(approx_equal(C, C_t));

    // commit must be a no-op (no crash)
    mat.commit(eps);

    // State management through type-erasure
    mat.set_strain(eps);
    const auto& state = mat.strain();
    // state must be updated after update_state
    CHECK(approx_equal(state.components(), eps.components()));
}

// ─── Test 2: Inelastic material through type-erasure ─────────────────────────

TEST_CASE("J2 plasticity through InelasticUpdate") {

    // J2 with E=200, ν=0.3, σ_y0=0.250, H=10
    fall_n::mat::J2PlasticMaterial3D mat_instance{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250,
                                                   .H = 10.0}};

    // Wrap with InelasticUpdate strategy
    fall_n::Material<fall_n::mat::Solid3D> mat{mat_instance, fall_n::mat::InelasticUpdate{}};

    // ── 2a: Elastic regime (small strain, below yield) ─────────


    fall_n::mat::Strain<6> eps_small;
    eps_small.set_strain(
        (Eigen::Vector<double, 6>() << 1e-6, -3e-7, -3e-7, 0.0, 0.0, 0.0)
            .finished());

    auto sigma_small = mat.stress(eps_small);
    (void)sigma_small; // verified implicitly through tangent check
    auto C_t_small   = mat.tangent(eps_small);
    auto C_elastic   = mat.tangent(); // At zero state → elastic tangent

    // In elastic regime, tangent should equal elastic tangent
    // tangent must equal elastic tangent below yield
    CHECK(approx_equal(C_t_small, C_elastic, 1e-6));


    // ── 2b: Plastic regime (large strain, above yield) ─────────


    fall_n::mat::Strain<6> eps_large;
    eps_large.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());

    [[maybe_unused]] auto sigma_large = mat.stress(eps_large);
    auto C_t_large   = mat.tangent(eps_large);

    // In plastic regime, consistent tangent must differ from elastic tangent
    double tangent_diff = (C_t_large - C_elastic).norm();
    // consistent tangent must differ from elastic in plastic regime
    CHECK(tangent_diff > 1e-6);


    // ── 2c: commit evolves internal state ───────────────────────


    // Capture response BEFORE commit
    auto sigma_pre_commit = mat.stress(eps_large);

    // Commit — this calls Strategy.commit → material.update(ε)
    // which runs the return-mapping and updates α = {ε^p, ε̄^p}
    mat.commit(eps_large);

    // After commit, re-evaluating at the SAME total strain must give the
    // SAME stress — the return-mapping is self-consistent (idempotent) for
    // purely normal strains where Ce·n̂ = 2G·n̂ exactly.
    auto sigma_post_commit = mat.stress(eps_large);

    double stress_diff = (sigma_post_commit.components()
                        - sigma_pre_commit.components()).norm();
    // committed state must be self-consistent at same strain
    CHECK(stress_diff < 1e-10);

    // Verify state ACTUALLY evolved: compare committed material vs a FRESH
    // (un-committed) material at a NON-PROPORTIONAL strain.  For proportional
    // loading with linear isotropic hardening the return mapping is path-
    // independent, so we must change deviatoric direction to reveal the
    // committed plastic strain.
    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0.0, 0.0, 0.0)
            .finished());

    fall_n::Material<fall_n::mat::Solid3D> mat_fresh{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::InelasticUpdate{}};
    auto sigma_fresh    = mat_fresh.stress(eps_np);
    auto sigma_commited = mat.stress(eps_np);
    double evolution_diff = (sigma_commited.components()
                           - sigma_fresh.components()).norm();
    // committed material must differ from fresh at non-proportional strain
    CHECK(evolution_diff > 1e-10);

    // Second commit at a non-proportional strain — again self-consistent
    fall_n::mat::Strain<6> eps_larger;
    eps_larger.set_strain(
        (Eigen::Vector<double, 6>() << 0.02, -0.006, -0.006, 0.0, 0.0, 0.0)
            .finished());
    auto sigma_step2_a = mat.stress(eps_larger);
    mat.commit(eps_larger);
    auto sigma_step2_b = mat.stress(eps_larger);

    double stress_diff_2 = (sigma_step2_b.components()
                          - sigma_step2_a.components()).norm();
    // second commit also self-consistent at same strain
    CHECK(stress_diff_2 < 1e-10);
}

// ─── Test 3: Copy semantics (deep clone through type-erasure) ────────────────

TEST_CASE("copies through type erasure are deep clones") {

    fall_n::Material<fall_n::mat::Solid3D> mat1{
        fall_n::mat::ContinuumIsotropicElasticMaterial{200.0, 0.3}, fall_n::mat::ElasticUpdate{}};

    // Copy: should deep-clone via the Prototype pattern (clone())
    fall_n::Material<fall_n::mat::Solid3D> mat2 = mat1;

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.001, 0.0, 0.0, 0.0, 0.0, 0.0)
            .finished());

    // Both copies should produce identical responses
    auto sigma1 = mat1.stress(eps);
    auto sigma2 = mat2.stress(eps);
    // copies must produce identical responses
    CHECK(approx_equal(sigma1.components(), sigma2.components()));

    // Modify the copy's state — original must be unaffected
    mat2.set_strain(eps);

    const auto& s1 = mat1.strain();
    const auto& s2 = mat2.strain();

    // original must be unaffected after modifying copy
    CHECK(s1.components().norm() < 1e-15);
    // copy must reflect state update
    CHECK(s2.components().norm() > 1e-15);
}

// ─── Test 4: Strategy type safety ────────────────────────────────────────────

TEST_CASE("update strategies combine with elastic and inelastic materials") {

    // ElasticUpdate with elastic material → OK
    {
        fall_n::Material<fall_n::mat::Solid3D> mat{
            fall_n::mat::ContinuumIsotropicElasticMaterial{200.0, 0.3}, fall_n::mat::ElasticUpdate{}};
        fall_n::mat::Strain<6> eps;
        eps.set_strain(
            (Eigen::Vector<double, 6>() << 0.001, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());
        [[maybe_unused]] auto sigma = mat.stress(eps);
        mat.commit(eps); // ElasticUpdate::commit is a no-op
    }

    // InelasticUpdate with inelastic material → OK
    {
        fall_n::Material<fall_n::mat::Solid3D> mat{
            fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
            fall_n::mat::InelasticUpdate{}};
        fall_n::mat::Strain<6> eps;
        eps.set_strain(
            (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
                .finished());
        [[maybe_unused]] auto sigma = mat.stress(eps);
        mat.commit(eps); // InelasticUpdate::commit calls material.update(k)
    }

    // ElasticUpdate with inelastic material → Strategy is no-op commit
    // (valid: you can use an inelastic model without committing state)
    {
        fall_n::Material<fall_n::mat::Solid3D> mat{
            fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
            fall_n::mat::ElasticUpdate{}};
        fall_n::mat::Strain<6> eps;
        eps.set_strain(
            (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
                .finished());
        [[maybe_unused]] auto sigma = mat.stress(eps);
        mat.commit(eps); // ElasticUpdate::commit is no-op (state not evolved)
    }

}

// ─── Test 5: Borrowed non-owning type-erasure views ─────────────────────────

TEST_CASE("non-owning MaterialRef and MaterialConstRef views") {

    fall_n::Material<fall_n::mat::Solid3D> owner{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::InelasticUpdate{}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());

    auto owner_sigma = owner.stress(eps);

    fall_n::MaterialConstRef<fall_n::mat::Solid3D> cref{owner};
    auto cref_sigma = cref.stress(eps);
    // MaterialConstRef must observe the same constitutive response
    CHECK(approx_equal(owner_sigma.components(), cref_sigma.components()));

    fall_n::MaterialRef<fall_n::mat::Solid3D> ref{owner};
    ref.commit(eps);

    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0.0, 0.0, 0.0)
            .finished());

    auto sigma_after_ref_commit = owner.stress(eps_np);
    fall_n::Material<fall_n::mat::Solid3D> fresh{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::InelasticUpdate{}};
    auto sigma_fresh = fresh.stress(eps_np);
    // MaterialRef must mutate the borrowed owner state
    CHECK((sigma_after_ref_commit.components() - sigma_fresh.components()).norm() > 1e-10);

    fall_n::Material<fall_n::mat::Solid3D> clone_from_view{cref};
    clone_from_view.set_strain(eps_np);
    // Cloning from MaterialConstRef must produce independent owning state
    CHECK((clone_from_view.strain().components() - owner.strain().components()).norm() > 1e-10);

    // Direct borrowed view over a concrete material + strategy without
    // first materializing a heap-owning Material<> wrapper.
    fall_n::mat::ElasticConstitutiveSite<fall_n::mat::LinearElastic3D> typed_material{200.0, 0.3};
    fall_n::mat::ElasticUpdate typed_strategy{};
    fall_n::ConstitutiveConstHandleRef<fall_n::mat::ThreeDimensionalConstitutiveSpace> typed_cref{typed_material, typed_strategy};
    auto typed_sigma = typed_cref.stress(eps);
    auto typed_expected = typed_material.stress(eps);
    // Borrowed view over concrete material + strategy must be valid
    CHECK(approx_equal(typed_sigma.components(), typed_expected.components()));
}

// The handle must view the instance of the original, so a change made through the original is
// seen through the handle: same stored strain and same stress after the commit.
TEST_CASE("read-only handle taken from a const MaterialRef views the same instance") {

    fall_n::Material<fall_n::mat::Solid3D> owner{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::InelasticUpdate{}};
    const fall_n::MaterialRef<fall_n::mat::Solid3D> view{owner};

    const auto handle = view.cref();
    const fall_n::MaterialConstRef<fall_n::mat::Solid3D> from_temporary{owner.ref()};
    CHECK(&handle.strain() == &owner.strain());
    CHECK(&from_temporary.strain() == &owner.strain());

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());
    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0.0, 0.0, 0.0)
            .finished());
    const auto sigma_virgin = owner.stress(eps_np);

    owner.commit(eps);
    const auto sigma_committed = owner.stress(eps_np);
    REQUIRE((sigma_committed.components() - sigma_virgin.components()).norm() > 1e-10);

    for (const auto* seen : {&handle, &from_temporary}) {
        CHECK((seen->strain().components() - eps.components()).norm() == 0.0);
        const auto sigma_seen = seen->stress(eps_np);
        CHECK((sigma_seen.components() - sigma_committed.components()).norm() == 0.0);
    }
}

// The two views hold different holder types (linear law with ElasticUpdate, J2 law with
// InelasticUpdate). After the assignment both refer to the J2 instance, and the linear one
// keeps its state.
TEST_CASE("assignment rebinds a borrowed view to another instance") {

    fall_n::Material<fall_n::mat::Solid3D> elastic{
        fall_n::mat::ContinuumIsotropicElasticMaterial{100.0, 0.2}, fall_n::mat::ElasticUpdate{}};
    fall_n::Material<fall_n::mat::Solid3D> plastic{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::InelasticUpdate{}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());
    const auto sigma_elastic = elastic.stress(eps);
    const auto sigma_plastic = plastic.stress(eps);
    REQUIRE((sigma_elastic.components() - sigma_plastic.components()).norm() > 1e-3);

    fall_n::MaterialRef<fall_n::mat::Solid3D> view{elastic};
    const fall_n::MaterialRef<fall_n::mat::Solid3D> plastic_view{plastic};
    view = plastic_view;
    CHECK(&view.strain() == &plastic.strain());
    const auto sigma_view = view.stress(eps);
    CHECK((sigma_view.components() - sigma_plastic.components()).norm() == 0.0);
    view.commit(eps);
    CHECK((plastic.strain().components() - eps.components()).norm() == 0.0);
    CHECK(elastic.strain().components().norm() == 0.0);

    fall_n::MaterialConstRef<fall_n::mat::Solid3D> const_view{elastic};
    const_view = plastic.cref();
    CHECK(&const_view.strain() == &plastic.strain());
    const_view = elastic.cref();
    CHECK(&const_view.strain() == &elastic.strain());
    const auto sigma_const_view = const_view.stress(eps);
    CHECK((sigma_const_view.components() - sigma_elastic.components()).norm() == 0.0);

    // Self-assignment keeps the view.
    const auto& same_view = view;
    view = same_view;
    CHECK(&view.strain() == &plastic.strain());
    const auto& same_const_view = const_view;
    const_view = same_const_view;
    CHECK(&const_view.strain() == &elastic.strain());
}

TEST_CASE("an instance rejects a null shared law") {
    CHECK_THROWS_KIND(
        fall_n::mat::ContinuumIsotropicElasticMaterial{
            std::shared_ptr<fall_n::mat::LinearElastic3D>{}},
        fall_n::ErrorKind::usage);
}

// Two material points share one J2 law object. Each keeps its own plastic strain, so the point
// that was not committed still answers as a virgin one.
TEST_CASE("instances that share a driven law keep separate internal variables") {

    const auto law = std::make_shared<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>>(
        fall_n::mat::PlasticityParameters{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0});
    fall_n::mat::J2PlasticMaterial3D loaded{law};
    const fall_n::mat::J2PlasticMaterial3D resting{law};
    const fall_n::mat::J2PlasticMaterial3D virgin{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250,
                                                   .H = 10.0}};
    REQUIRE(loaded.shared_law() == resting.shared_law());

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());
    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0.0, 0.0, 0.0)
            .finished());

    loaded.commit(eps);
    CHECK(loaded.state().eps_bar_p() > 1e-6);
    CHECK(resting.state().eps_bar_p() == 0.0);
    const auto sigma_virgin = virgin.stress(eps_np);
    const auto sigma_resting = resting.stress(eps_np);
    const auto sigma_loaded = loaded.stress(eps_np);
    CHECK((sigma_resting.components() - sigma_virgin.components()).norm() == 0.0);
    CHECK((sigma_loaded.components() - sigma_virgin.components()).norm() > 1e-10);
}

// ─── Test 6: Constitutive state-storage policies ────────────────────────────

TEST_CASE("constitutive state storage policies") {

    fall_n::mat::Strain<6> eps_a;
    eps_a.set_strain(
        (Eigen::Vector<double, 6>() << 0.001, 0.0, 0.0, 0.0, 0.0, 0.0)
            .finished());
    fall_n::mat::Strain<6> eps_b;
    eps_b.set_strain(
        (Eigen::Vector<double, 6>() << 0.002, 0.0, 0.0, 0.0, 0.0, 0.0)
            .finished());

    {
        CommittedConstitutiveState<fall_n::mat::Strain<6>> state;
        state.push(eps_a);
        state.push(eps_b);
        // CommittedConstitutiveState must expose the latest committed value
        CHECK(approx_equal(state.current().components(), eps_b.components()));
    }

    {
        MaterialState<fall_n::mat::LastStrain, fall_n::mat::Strain<6>> state;
        state.push(eps_a);
        state.push(eps_b);
        // CommittedState must keep only the latest committed/current value
        CHECK(approx_equal(state.current().components(), eps_b.components()));
    }

    {
        HistoryConstitutiveState<fall_n::mat::Strain<6>> history;
        history.push(eps_a);
        history.push(eps_b);
        // HistoryConstitutiveState must preserve the full explicit history
        CHECK(history.size() == 2);
        // HistoryConstitutiveState must preserve logical oldest-to-newest indexing
        CHECK(approx_equal(history[0].components(), eps_a.components()));
        // HistoryConstitutiveState latest slot must equal the latest committed sample
        CHECK(approx_equal(history[1].components(), eps_b.components()));
    }

    {
        fall_n::mat::HistoryState<fall_n::mat::Strain<6>> history;
        history.push(eps_a);
        history.push(eps_b);
        // HistoryState must preserve the full explicit history
        CHECK(history.size() == 2);
        // HistoryState current_value must return the latest stored state
        CHECK(approx_equal(history.current().components(), eps_b.components()));
    }

    {
        fall_n::mat::detail::RingBuffer<fall_n::mat::Strain<6>, 2> storage;
        storage.push_back(eps_a);
        storage.push_back(eps_b);

        fall_n::mat::Strain<6> eps_c;
        eps_c.set_strain(
            (Eigen::Vector<double, 6>() << 0.003, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());
        storage.push_back(eps_c);

        // CircularHistoryStorage must keep a fixed-size window
        CHECK(storage.size() == 2);
        // CircularHistoryStorage must overwrite the oldest sample after wrap-around
        CHECK(approx_equal(storage[0].components(), eps_b.components()));
        // CircularHistoryStorage logical order must remain oldest-to-newest
        CHECK(approx_equal(storage[1].components(), eps_c.components()));
        // CircularHistoryStorage back() must expose the latest sample
        CHECK(approx_equal(storage.back().components(), eps_c.components()));
    }

    {
        MaterialState<fall_n::mat::StrainRing<2>::template store_type, fall_n::mat::Strain<6>> state;

        fall_n::mat::Strain<6> eps_c;
        eps_c.set_strain(
            (Eigen::Vector<double, 6>() << 0.003, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());

        state.push(eps_a);
        state.push(eps_b);
        state.push(eps_c);

        // CircularHistoryPolicy must expose the bounded window through MaterialState
        CHECK(state.size() == 2);
        // MaterialState with CircularHistoryPolicy must keep the most recent window
        CHECK(approx_equal(state[0].components(), eps_b.components()));
        // MaterialState with CircularHistoryPolicy must preserve logical ordering
        CHECK(approx_equal(state[1].components(), eps_c.components()));
    }

    {
        TrialCommittedConstitutiveState<fall_n::mat::Strain<6>> state;
        // TrialCommittedConstitutiveState must start without a staged trial state
        CHECK(!state.has_trial());
        state.push(eps_a);
        // TrialCommittedConstitutiveState update must stage a trial value
        CHECK(state.has_trial());
        state.commit();
        // TrialCommittedConstitutiveState commit_trial must promote the staged value
        CHECK(approx_equal(state.committed().components(), eps_a.components()));
    }

    {
        MaterialState<fall_n::mat::TrialStrain, fall_n::mat::Strain<6>> state;
        // TrialCommittedState must start without a staged trial state
        CHECK(!state.has_trial());

        state.push(eps_a);
        // TrialCommittedState update must stage a trial value
        CHECK(state.has_trial());
        // current_value must expose the trial state while it is staged
        CHECK(approx_equal(state.current().components(), eps_a.components()));
        // trial_value_p must be valid while a trial state is staged
        CHECK(state.trial_value_p() != nullptr);

        state.revert();
        // revert_trial must discard the staged trial state
        CHECK(!state.has_trial());
        // after revert_trial the state must return to the committed value
        CHECK(approx_equal(state.current().components(), Eigen::Vector<double, 6>::Zero()));

        state.push(eps_b);
        state.commit();
        // commit_trial must clear the staged trial state
        CHECK(!state.has_trial());
        // commit_trial must promote the trial state to committed state
        CHECK(approx_equal(state.current().components(), eps_b.components()));
        // committed_value must expose the last accepted constitutive state
        CHECK(approx_equal(state.committed().components(), eps_b.components()));
    }

    {
        fall_n::mat::InelasticConstitutiveSite<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>> mat{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}};
        mat.set_strain(eps_a);
        mat.set_strain(eps_b);
        // Default inelastic constitutive sites retain only the latest committed state
        CHECK(approx_equal(mat.strain().components(), eps_b.components()));
        // MaterialInstance::constitutive_state must expose the semantic state object
        CHECK(approx_equal(mat.storage().current().components(), eps_b.components()));
    }

    {
        fall_n::mat::HistoryTrackingConstitutiveSite<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>> mat{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}};
        mat.set_strain(eps_a);
        mat.set_strain(eps_b);
        // Explicit history-tracking constitutive sites must still expose the latest state
        CHECK(approx_equal(mat.strain().components(), eps_b.components()));
    }

    {
        fall_n::mat::CircularHistoryConstitutiveSite<fall_n::mat::J2Plasticity<fall_n::mat::Solid3D>, 2> mat{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}};
        fall_n::mat::Strain<6> eps_c;
        eps_c.set_strain(
            (Eigen::Vector<double, 6>() << 0.003, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());
        mat.set_strain(eps_a);
        mat.set_strain(eps_b);
        mat.set_strain(eps_c);
        // Circular-history constitutive sites must expose the latest committed sample
        CHECK(approx_equal(mat.strain().components(), eps_c.components()));
        // MaterialInstance::constitutive_state must preserve bounded history metadata
        CHECK(mat.storage().size() == 2);
        // Circular-history constitutive state must retain the most recent bounded window
        CHECK(approx_equal(mat.storage()[0].components(), eps_b.components()));
    }

}

// ─── Test 7: Custom constitutive integrator injection ───────────────────────

TEST_CASE("custom constitutive integrator injection") {

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());

    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0.0, 0.0, 0.0)
            .finished());

    fall_n::Material<fall_n::mat::Solid3D> embedded{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::EmbeddedInelasticConstitutiveIntegrator{}};

    fall_n::Material<fall_n::mat::Solid3D> kinematic_only{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        KinematicOnlyCommitIntegrator{}};

    embedded.commit(eps);
    kinematic_only.commit(eps);

    auto sigma_embedded = embedded.stress(eps_np);
    auto sigma_kinematic_only = kinematic_only.stress(eps_np);

    fall_n::Material<fall_n::mat::Solid3D> fresh{
        fall_n::mat::J2PlasticMaterial3D{{.E = 200.0, .nu = 0.3, .sigma_y = 0.250, .H = 10.0}},
        fall_n::mat::EmbeddedInelasticConstitutiveIntegrator{}};
    auto sigma_fresh = fresh.stress(eps_np);

    // Embedded integrator must evolve the relation internal state
    CHECK((sigma_embedded.components() - sigma_fresh.components()).norm() > 1e-10);
    // A custom integrator can suppress constitutive-law evolution while preserving the same site type
    CHECK(approx_equal(sigma_kinematic_only.components(), sigma_fresh.components()));
    // The custom integrator must still be able to update the constitutive-site kinematic state
    CHECK(approx_equal(kinematic_only.strain().components(), eps.components()));
}
