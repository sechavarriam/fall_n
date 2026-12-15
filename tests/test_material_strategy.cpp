// Tests Material<> type erasure with injected constitutive integrators, state storage policies and borrowed views.

#include <utility>
#include <cmath>

#include "doctest.h"

#include "../src/materials/LinealElasticMaterial.hh"
#include "../src/materials/Material.hh"
#include "../src/materials/ConstitutiveIntegrator.hh"

static_assert(std::same_as<fall_n::mat::ThreeDimensionalConstitutiveSpace, fall_n::mat::ThreeDimensionalMaterial>);
static_assert(std::same_as<fall_n::mat::TimoshenkoBeamConstitutiveSpace3D, fall_n::mat::TimoshenkoBeam3D>);
static_assert(std::same_as<fall_n::ConstitutiveHandle<fall_n::mat::ThreeDimensionalConstitutiveSpace>,
                           fall_n::Material<fall_n::mat::ThreeDimensionalMaterial>>);
static_assert(std::same_as<fall_n::mat::ElasticConstitutiveSite<fall_n::mat::ContinuumIsotropicRelation>,
                           fall_n::mat::ContinuumIsotropicElasticMaterial>);
static_assert(std::same_as<fall_n::mat::CommittedState<fall_n::mat::Strain<6>>, fall_n::mat::ElasticState<fall_n::mat::Strain<6>>>);
static_assert(std::same_as<fall_n::mat::HistoryTrackedInelasticMaterial<J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>>,
                           fall_n::mat::HistoryTrackingConstitutiveSite<J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>>>);
static_assert(fall_n::mat::detail::HistoryStorageFor<fall_n::mat::detail::CircularHistoryStorage<fall_n::mat::Strain<6>, 2>, fall_n::mat::Strain<6>>);
static_assert(std::same_as<CommittedConstitutiveState<fall_n::mat::Strain<6>>,
                           ConstitutiveState<fall_n::mat::CommittedState, fall_n::mat::Strain<6>>>);
static_assert(fall_n::mat::ConstitutiveIntegratorConcept<fall_n::mat::ElasticConstitutiveIntegrator,
                                           fall_n::mat::ContinuumIsotropicElasticMaterial>);
static_assert(fall_n::mat::ConstitutiveIntegratorConcept<fall_n::mat::EmbeddedInelasticConstitutiveIntegrator,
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
    [[nodiscard]] auto compute_response(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::KinematicT& k) const
        -> typename ConstitutiveSiteT::ConjugateT
    {
        return site.constitutive_relation().compute_response(k);
    }

    template <typename ConstitutiveSiteT>
    [[nodiscard]] auto tangent(
        const ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::KinematicT& k) const
        -> typename ConstitutiveSiteT::TangentT
    {
        return site.constitutive_relation().tangent(k);
    }

    template <typename ConstitutiveSiteT>
    void commit(
        ConstitutiveSiteT& site,
        const typename ConstitutiveSiteT::KinematicT& k) const
    {
        fall_n::mat::detail::commit_constitutive_state(site, k);
    }

    template <typename ConstitutiveSiteT>
    void revert(ConstitutiveSiteT& site) const
    {
        fall_n::mat::detail::revert_constitutive_state(site);
    }
};

// ─── Test 1: Elastic material through type-erasure ───────────────────────────

TEST_CASE("elastic material through ElasticUpdate") {

    fall_n::mat::ContinuumIsotropicElasticMaterial mat_instance{200.0, 0.3};

    // Wrap in type-erasure with ElasticUpdate strategy
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_instance, fall_n::mat::ElasticUpdate{}};

    // Create a uniaxial-like test strain
    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.001, -0.0003, -0.0003, 0.0, 0.0, 0.0)
            .finished());

    // Test compute_response through type-erasure → Strategy → Relation
    auto sigma = mat.compute_response(eps);

    // Verify: σ = C·ε (the Strategy should not alter the result)
    auto C = mat.C();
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
    mat.update_state(eps);
    const auto& state = mat.current_state();
    // state must be updated after update_state
    CHECK(approx_equal(state.components(), eps.components()));
}

// ─── Test 2: Inelastic material through type-erasure ─────────────────────────

TEST_CASE("J2 plasticity through InelasticUpdate") {

    // J2 with E=200, ν=0.3, σ_y0=0.250, H=10
    fall_n::mat::J2PlasticMaterial3D mat_instance{200.0, 0.3, 0.250, 10.0};

    // Wrap with InelasticUpdate strategy
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{mat_instance, fall_n::mat::InelasticUpdate{}};

    // ── 2a: Elastic regime (small strain, below yield) ─────────


    fall_n::mat::Strain<6> eps_small;
    eps_small.set_strain(
        (Eigen::Vector<double, 6>() << 1e-6, -3e-7, -3e-7, 0.0, 0.0, 0.0)
            .finished());

    auto sigma_small = mat.compute_response(eps_small);
    (void)sigma_small; // verified implicitly through tangent check
    auto C_t_small   = mat.tangent(eps_small);
    auto C_elastic   = mat.C(); // At zero state → elastic tangent

    // In elastic regime, tangent should equal elastic tangent
    // tangent must equal elastic tangent below yield
    CHECK(approx_equal(C_t_small, C_elastic, 1e-6));


    // ── 2b: Plastic regime (large strain, above yield) ─────────


    fall_n::mat::Strain<6> eps_large;
    eps_large.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());

    [[maybe_unused]] auto sigma_large = mat.compute_response(eps_large);
    auto C_t_large   = mat.tangent(eps_large);

    // In plastic regime, consistent tangent must differ from elastic tangent
    double tangent_diff = (C_t_large - C_elastic).norm();
    // consistent tangent must differ from elastic in plastic regime
    CHECK(tangent_diff > 1e-6);


    // ── 2c: commit evolves internal state ───────────────────────


    // Capture response BEFORE commit
    auto sigma_pre_commit = mat.compute_response(eps_large);

    // Commit — this calls Strategy.commit → material.update(ε)
    // which runs the return-mapping and updates α = {ε^p, ε̄^p}
    mat.commit(eps_large);

    // After commit, re-evaluating at the SAME total strain must give the
    // SAME stress — the return-mapping is self-consistent (idempotent) for
    // purely normal strains where Ce·n̂ = 2G·n̂ exactly.
    auto sigma_post_commit = mat.compute_response(eps_large);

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

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat_fresh{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};
    auto sigma_fresh    = mat_fresh.compute_response(eps_np);
    auto sigma_commited = mat.compute_response(eps_np);
    double evolution_diff = (sigma_commited.components()
                           - sigma_fresh.components()).norm();
    // committed material must differ from fresh at non-proportional strain
    CHECK(evolution_diff > 1e-10);

    // Second commit at a non-proportional strain — again self-consistent
    fall_n::mat::Strain<6> eps_larger;
    eps_larger.set_strain(
        (Eigen::Vector<double, 6>() << 0.02, -0.006, -0.006, 0.0, 0.0, 0.0)
            .finished());
    auto sigma_step2_a = mat.compute_response(eps_larger);
    mat.commit(eps_larger);
    auto sigma_step2_b = mat.compute_response(eps_larger);

    double stress_diff_2 = (sigma_step2_b.components()
                          - sigma_step2_a.components()).norm();
    // second commit also self-consistent at same strain
    CHECK(stress_diff_2 < 1e-10);
}

// ─── Test 3: Copy semantics (deep clone through type-erasure) ────────────────

TEST_CASE("copies through type erasure are deep clones") {

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat1{
        fall_n::mat::ContinuumIsotropicElasticMaterial{200.0, 0.3}, fall_n::mat::ElasticUpdate{}};

    // Copy: should deep-clone via the Prototype pattern (clone())
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat2 = mat1;

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.001, 0.0, 0.0, 0.0, 0.0, 0.0)
            .finished());

    // Both copies should produce identical responses
    auto sigma1 = mat1.compute_response(eps);
    auto sigma2 = mat2.compute_response(eps);
    // copies must produce identical responses
    CHECK(approx_equal(sigma1.components(), sigma2.components()));

    // Modify the copy's state — original must be unaffected
    mat2.update_state(eps);

    const auto& s1 = mat1.current_state();
    const auto& s2 = mat2.current_state();

    // original must be unaffected after modifying copy
    CHECK(s1.components().norm() < 1e-15);
    // copy must reflect state update
    CHECK(s2.components().norm() > 1e-15);
}

// ─── Test 4: Strategy type safety ────────────────────────────────────────────

TEST_CASE("update strategies combine with elastic and inelastic materials") {

    // ElasticUpdate with elastic material → OK
    {
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{
            fall_n::mat::ContinuumIsotropicElasticMaterial{200.0, 0.3}, fall_n::mat::ElasticUpdate{}};
        fall_n::mat::Strain<6> eps;
        eps.set_strain(
            (Eigen::Vector<double, 6>() << 0.001, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());
        [[maybe_unused]] auto sigma = mat.compute_response(eps);
        mat.commit(eps); // ElasticUpdate::commit is a no-op
    }

    // InelasticUpdate with inelastic material → OK
    {
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{
            fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};
        fall_n::mat::Strain<6> eps;
        eps.set_strain(
            (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
                .finished());
        [[maybe_unused]] auto sigma = mat.compute_response(eps);
        mat.commit(eps); // InelasticUpdate::commit calls material.update(k)
    }

    // ElasticUpdate with inelastic material → Strategy is no-op commit
    // (valid: you can use an inelastic model without committing state)
    {
        fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> mat{
            fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, fall_n::mat::ElasticUpdate{}};
        fall_n::mat::Strain<6> eps;
        eps.set_strain(
            (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
                .finished());
        [[maybe_unused]] auto sigma = mat.compute_response(eps);
        mat.commit(eps); // ElasticUpdate::commit is no-op (state not evolved)
    }

}

// ─── Test 5: Borrowed non-owning type-erasure views ─────────────────────────

TEST_CASE("non-owning MaterialRef and MaterialConstRef views") {

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> owner{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};

    fall_n::mat::Strain<6> eps;
    eps.set_strain(
        (Eigen::Vector<double, 6>() << 0.01, -0.003, -0.003, 0.0, 0.0, 0.0)
            .finished());

    auto owner_sigma = owner.compute_response(eps);

    fall_n::MaterialConstRef<fall_n::mat::ThreeDimensionalMaterial> cref{owner};
    auto cref_sigma = cref.compute_response(eps);
    // MaterialConstRef must observe the same constitutive response
    CHECK(approx_equal(owner_sigma.components(), cref_sigma.components()));

    fall_n::MaterialRef<fall_n::mat::ThreeDimensionalMaterial> ref{owner};
    ref.commit(eps);

    fall_n::mat::Strain<6> eps_np;
    eps_np.set_strain(
        (Eigen::Vector<double, 6>() << 0.005, 0.005, -0.010, 0.0, 0.0, 0.0)
            .finished());

    auto sigma_after_ref_commit = owner.compute_response(eps_np);
    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> fresh{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0}, fall_n::mat::InelasticUpdate{}};
    auto sigma_fresh = fresh.compute_response(eps_np);
    // MaterialRef must mutate the borrowed owner state
    CHECK((sigma_after_ref_commit.components() - sigma_fresh.components()).norm() > 1e-10);

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> clone_from_view{cref};
    clone_from_view.update_state(eps_np);
    // Cloning from MaterialConstRef must produce independent owning state
    CHECK((clone_from_view.current_state().components() - owner.current_state().components()).norm() > 1e-10);

    // Direct borrowed view over a concrete material + strategy without
    // first materializing a heap-owning Material<> wrapper.
    fall_n::mat::ElasticConstitutiveSite<fall_n::mat::ContinuumIsotropicRelation> typed_material{200.0, 0.3};
    fall_n::mat::ElasticUpdate typed_strategy{};
    fall_n::ConstitutiveConstHandleRef<fall_n::mat::ThreeDimensionalConstitutiveSpace> typed_cref{typed_material, typed_strategy};
    auto typed_sigma = typed_cref.compute_response(eps);
    auto typed_expected = typed_material.compute_response(eps);
    // Borrowed view over concrete material + strategy must be valid
    CHECK(approx_equal(typed_sigma.components(), typed_expected.components()));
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
        state.update(eps_a);
        state.update(eps_b);
        // CommittedConstitutiveState must expose the latest committed value
        CHECK(approx_equal(state.current_value().components(), eps_b.components()));
    }

    {
        MaterialState<fall_n::mat::CommittedState, fall_n::mat::Strain<6>> state;
        state.update(eps_a);
        state.update(eps_b);
        // CommittedState must keep only the latest committed/current value
        CHECK(approx_equal(state.current_value().components(), eps_b.components()));
    }

    {
        HistoryConstitutiveState<fall_n::mat::Strain<6>> history;
        history.update(eps_a);
        history.update(eps_b);
        // HistoryConstitutiveState must preserve the full explicit history
        CHECK(history.size() == 2);
        // HistoryConstitutiveState must preserve logical oldest-to-newest indexing
        CHECK(approx_equal(history[0].components(), eps_a.components()));
        // HistoryConstitutiveState latest slot must equal the latest committed sample
        CHECK(approx_equal(history[1].components(), eps_b.components()));
    }

    {
        fall_n::mat::HistoryState<fall_n::mat::Strain<6>> history;
        history.update(eps_a);
        history.update(eps_b);
        // HistoryState must preserve the full explicit history
        CHECK(history.size() == 2);
        // HistoryState current_value must return the latest stored state
        CHECK(approx_equal(history.current_value().components(), eps_b.components()));
    }

    {
        fall_n::mat::detail::CircularHistoryStorage<fall_n::mat::Strain<6>, 2> storage;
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
        MaterialState<fall_n::mat::CircularHistoryPolicy<2>::template Policy, fall_n::mat::Strain<6>> state;

        fall_n::mat::Strain<6> eps_c;
        eps_c.set_strain(
            (Eigen::Vector<double, 6>() << 0.003, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());

        state.update(eps_a);
        state.update(eps_b);
        state.update(eps_c);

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
        CHECK(!state.has_trial_value());
        state.update(eps_a);
        // TrialCommittedConstitutiveState update must stage a trial value
        CHECK(state.has_trial_value());
        state.commit_trial();
        // TrialCommittedConstitutiveState commit_trial must promote the staged value
        CHECK(approx_equal(state.committed_value().components(), eps_a.components()));
    }

    {
        MaterialState<fall_n::mat::TrialCommittedState, fall_n::mat::Strain<6>> state;
        // TrialCommittedState must start without a staged trial state
        CHECK(!state.has_trial_value());

        state.update(eps_a);
        // TrialCommittedState update must stage a trial value
        CHECK(state.has_trial_value());
        // current_value must expose the trial state while it is staged
        CHECK(approx_equal(state.current_value().components(), eps_a.components()));
        // trial_value_p must be valid while a trial state is staged
        CHECK(state.trial_value_p() != nullptr);

        state.revert_trial();
        // revert_trial must discard the staged trial state
        CHECK(!state.has_trial_value());
        // after revert_trial the state must return to the committed value
        CHECK(approx_equal(state.current_value().components(), Eigen::Vector<double, 6>::Zero()));

        state.update(eps_b);
        state.commit_trial();
        // commit_trial must clear the staged trial state
        CHECK(!state.has_trial_value());
        // commit_trial must promote the trial state to committed state
        CHECK(approx_equal(state.current_value().components(), eps_b.components()));
        // committed_value must expose the last accepted constitutive state
        CHECK(approx_equal(state.committed_value().components(), eps_b.components()));
    }

    {
        fall_n::mat::InelasticConstitutiveSite<J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>> mat{
            200.0, 0.3, 0.250, 10.0};
        mat.update_state(eps_a);
        mat.update_state(eps_b);
        // Default inelastic constitutive sites retain only the latest committed state
        CHECK(approx_equal(mat.current_state().components(), eps_b.components()));
        // MaterialInstance::constitutive_state must expose the semantic state object
        CHECK(approx_equal(mat.constitutive_state().current_value().components(), eps_b.components()));
    }

    {
        fall_n::mat::HistoryTrackingConstitutiveSite<J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>> mat{
            200.0, 0.3, 0.250, 10.0};
        mat.update_state(eps_a);
        mat.update_state(eps_b);
        // Explicit history-tracking constitutive sites must still expose the latest state
        CHECK(approx_equal(mat.current_state().components(), eps_b.components()));
    }

    {
        fall_n::mat::CircularHistoryConstitutiveSite<J2PlasticityRelation<fall_n::mat::ThreeDimensionalMaterial>, 2> mat{
            200.0, 0.3, 0.250, 10.0};
        fall_n::mat::Strain<6> eps_c;
        eps_c.set_strain(
            (Eigen::Vector<double, 6>() << 0.003, 0.0, 0.0, 0.0, 0.0, 0.0)
                .finished());
        mat.update_state(eps_a);
        mat.update_state(eps_b);
        mat.update_state(eps_c);
        // Circular-history constitutive sites must expose the latest committed sample
        CHECK(approx_equal(mat.current_state().components(), eps_c.components()));
        // MaterialInstance::constitutive_state must preserve bounded history metadata
        CHECK(mat.constitutive_state().size() == 2);
        // Circular-history constitutive state must retain the most recent bounded window
        CHECK(approx_equal(mat.constitutive_state()[0].components(), eps_b.components()));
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

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> embedded{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0},
        fall_n::mat::EmbeddedInelasticConstitutiveIntegrator{}};

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> kinematic_only{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0},
        KinematicOnlyCommitIntegrator{}};

    embedded.commit(eps);
    kinematic_only.commit(eps);

    auto sigma_embedded = embedded.compute_response(eps_np);
    auto sigma_kinematic_only = kinematic_only.compute_response(eps_np);

    fall_n::Material<fall_n::mat::ThreeDimensionalMaterial> fresh{
        fall_n::mat::J2PlasticMaterial3D{200.0, 0.3, 0.250, 10.0},
        fall_n::mat::EmbeddedInelasticConstitutiveIntegrator{}};
    auto sigma_fresh = fresh.compute_response(eps_np);

    // Embedded integrator must evolve the relation internal state
    CHECK((sigma_embedded.components() - sigma_fresh.components()).norm() > 1e-10);
    // A custom integrator can suppress constitutive-law evolution while preserving the same site type
    CHECK(approx_equal(sigma_kinematic_only.components(), sigma_fresh.components()));
    // The custom integrator must still be able to update the constitutive-site kinematic state
    CHECK(approx_equal(kinematic_only.current_state().components(), eps.components()));
}
