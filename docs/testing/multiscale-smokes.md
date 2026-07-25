# Multiscale staged smokes and replay chains

This group collects the fast, in-memory smoke tests that guard the FE² multiscale plumbing of the reduced reinforced-concrete (RC) column and the L-shaped 16-storey demonstrator. None of them run the heavy XFEM local solve; instead each drives the *staged replay chain* — activation criterion, replay plan, runtime policy, local-site batch plan, and synthetic elastic/guarded upscaling results — on synthetic ramped-cyclic histories, asserting the stage-by-stage gates declared by the "Plan v2" driver suite (Fase 4A through Fase 6). The shared primitives under test are `ReducedRCMultiscaleReplayPlan`, `FirstInelasticFiberCriterion`, `EnrichmentActivationPolicy`, `UpscalingResult::passes_guarded_smoke_gate`, and the material-history transfer machinery. Their purpose is to keep the multiscale scaffolding wired and honest — every JSON manifest, activation decision, and coupling gate stays reproducible — while the hour-scale physics runs remain scoped to dedicated branches. The FE² homogenization framing follows Feyel & Chaboche (2000) and Feyel (2003); the Hill–Mandel macrohomogeneity requirement follows Hill (1963).

## test_fe2_column_cyclic_one_way_smoke

File: `tests/test_fe2_column_cyclic_one_way_smoke.cpp` (Plan v2 §Stage A).

**Implementation.** Builds a 121-sample synthetic ramped-cyclic 200 mm column history ($\text{drift}(t)=200\,t\sin(4\pi t)$ mm, with a $\tanh$ base-shear and moment surrogate). It asserts the `FirstInelasticFiberCriterion` fires (`first_trigger_index < 60`, i.e. well before the peak drift), that `make_reduced_rc_multiscale_replay_plan` selects exactly one site, and that the site-level criterion is not `not_triggered`. It then assembles a synthetic one-way `UpscalingResult` whose homogenized sectional tangent is damage-scaled, $D_\text{hom}=\operatorname{diag}(s\,EA,\ s\,EI)$ with $s=\operatorname{clamp}(1-d,0.05,1)$, $EA=6000$ MN, $EI=30$ MN·m², $f_\text{hom}=D_\text{hom}\,\varepsilon_\text{ref}$, and checks `passes_guarded_smoke_gate(0.03, 6)`. Finally it exercises the shared `ReducedRCFE2ColumnValidation` contract in `surrogate_smoke` mode and asserts `site_result.activated`, `response_gate_passed`, and `summary.passed()`.

**Motivation.** Guards the Stage-A one-way FE² path: activation must precede peak demand, the planner must promote the loaded site, and the guarded smoke gate must pass without loosening. It protects the wiring between the replay plan, the activation criterion, and the common column-validation summary against regressions.

**Theory.** The activation predicate is a first-inelastic-fiber criterion: rebar yield when $|\sigma_s|\ge f_y$, or extreme-fiber strain when $|\kappa|\,c\ge\varepsilon_y=f_y/E_s\approx0.0021$ (A615 Gr. 60), or a damage floor. This mirrors the moment-curvature onset of nonlinearity in a fiber beam-column section (Spacone et al. 1996). The secant scaling $s=1-d$ is the isotropic continuum-damage stiffness reduction of Lemaitre & Chaboche (1990). The envelope check on $M_\text{synth}=|f_\text{hom}(1)|$ is deliberately only asserted finite and positive here, because the synthetic homogenized moment and the $\tanh$ macro envelope are calibrated independently; the real relative-moment-envelope gate applies only to the measured cyclic CSV.

## test_fe2_column_cyclic_two_way

File: `tests/test_fe2_column_cyclic_two_way_smoke.cpp` (Plan v2 §Stage B).

**Implementation.** Reuses the 121-sample history, confirms the criterion fires on the selected site, then runs a synthetic staggered coupling loop mirroring the two-way FE² column driver: $D_\text{curr}\leftarrow(1-\omega)D_\text{prev}+\omega D_\text{target}$ with relaxation $\omega=0.7$, tolerance $0.05$, and at most 4 iterations, using residual $r=\lVert D_\text{curr}-D_\text{prev}\rVert_F/\lVert D_\text{macro}\rVert_F$. It asserts convergence within `MAX_ITER`, $r\le$ tol, and that the final $D_\text{hom}$ diagonal is non-negative and bounded above by the macro reference ($EA$, $EI$). The same is verified through the shared helper `run_reduced_rc_fe2_surrogate_staggered_iteration`, additionally checking that `residual_history.size() == iterations` and is non-empty.

**Motivation.** Protects the two-way (macro↔local) staggered coupling contract: convergence, bounded iteration count, a recorded residual history, and physically admissible (degrading, non-restiffening) sectional tangents. It guards against a coupling loop that fails to contract or produces stiffness outside $[0, EA]\times[0, EI]$.

**Theory.** The update is an under-relaxed fixed-point (Richardson) iteration for the coupled homogenization problem; the per-step contraction factor is $|1-\omega|=0.3$, so the normalized residual decays geometrically and clears the $0.05$ tolerance in a few sweeps. Under-relaxation is the standard stabilizer for staggered partitioned schemes when the coupling operator is stiff. The upper bound $D_\text{hom}\le D_\text{macro}$ encodes that homogenized damage can only soften the section relative to the pristine tangent, consistent with the Hill–Mandel energy equivalence (Hill 1963).

## test_multiscale_fase4_chain_smoke

File: `tests/test_multiscale_fase4_chain_smoke.cpp` (Plan v2 §Fase 4 chain, 4A→4D).

**Implementation.** Runs the full four-stage chain on a 97-sample history. Fase 4A: the replay plan reports `history_sample_count == 97`, `selected_site_count == 1`, `ready_for_one_way_replay`, and the runtime policy is `ready_for_local_site_batch` with a bounded cache budget. Fase 4B: `make_reduced_rc_local_site_batch_plan` yields `batch_count >= 1`, one selected site, and a first row whose `solver_kind == direct_lu_reference`. Fase 4C: a synthetic *elastic* `UpscalingResult` ($D_\text{hom}=\operatorname{diag}(EA,EI)$, `frobenius_residual == 0`) passes the $(0.03,6)$ gate. Fase 4D: an `EnrichmentActivationProbe` on the `xfem_shifted_heaviside` site returns `activated`, and a *guarded* result with `frobenius_residual = 0.005 + 0.020·d` passes the canonical gate (at $d=1$ this is $0.025<0.030$, so no loosening is allowed).

**Motivation.** This is the backbone regression for the staged multiscale chain: it guarantees each stage hands off to the next (plan → policy → batch → elastic → guarded) and that the guarded frobenius budget is honoured even at damage saturation.

**Theory.** `frobenius_residual` is the normalized Frobenius distance between the observed macro operator and the homogenized tangent, the discrete surrogate for the Hill–Mandel consistency error in FE² (Feyel & Chaboche 2000). The enrichment probe implements a conjunctive activation rule (site kind is enrichable AND $d\ge0.20$ AND principal strain $\ge2.5\times10^{-3}$ AND macro step $\ge10$), whose principal-strain threshold marks localization onset in the XFEM shifted-Heaviside model of Moës, Dolbow & Belytschko (1999).

## test_multiscale_fase5_cyclic_two_way

File: `tests/test_multiscale_fase5_cyclic_two_way_smoke.cpp` (Plan v2 §Fase 5.4).

**Implementation.** Generates a five-amplitude cyclic protocol (50→300 mm, 24 samples each, 144 total) for three cantilever sites (`z_over_l` = 0.02/0.10/0.30, demand scales 1.00/0.70/0.40) and walks the chain via `build_multi_site_replay_samples_from_csv`. On the full protocol it asserts `selected_sites == 3`, `activated_sites == 3`, `max_damage > 0.99`, and `max_guarded_frob < 0.030`. It then re-walks every amplitude prefix (24, 48, …, 144) and asserts that damage and guarded frobenius grow monotonically (within $10^{-12}$), never breach the gate, and that `selected_site_count` never exceeds 3.

**Motivation.** A cyclic, large-amplitude two-way check that damage and the guarded residual accumulate monotonically with peak experienced drift and that the coupling gate holds at saturation. It guards the honesty label `synthetic_cyclic_chain_no_real_xfem_local_solve` — the real heavy local solve stays in the research-level benchmark.

**Theory.** Damage is driven by the peak experienced amplitude ($d=\min(1, A/300)$), an envelope/peak-oriented degradation consistent with monotone damage evolution under cyclic loading (Lemaitre & Chaboche 1990). Because $d$ is non-decreasing in the amplitude history, both $s=1-d$ and the guarded residual $0.005+0.020\,d$ are monotone in the prefix length — the property the test pins.

## test_multiscale_fase5_multi_site_chain_smoke

File: `tests/test_multiscale_fase5_multi_site_chain_smoke.cpp` (Plan v2 §Fase 5.3).

**Implementation.** Replicates the 97-sample history across three cantilever sites (same `z_over_l`/demand-scale layout) and walks 4A→4D. It asserts `candidate_site_count == 3`, `selected_site_count == 3`, `ready_for_one_way_replay`; a runtime policy that is batch-ready with a bounded cache; a batch plan of exactly three rows; and that `activation_score` is monotonically non-increasing across the sites (highest demand first). For every selected site it builds an elastic baseline (passes gate) and a guarded result, runs the enrichment probe, and asserts all three sites activate, all three pass the guarded gate, and `max_guarded_frob < 0.030`.

**Motivation.** Extends the single-site chain to a multi-site cantilever, protecting the site-ranking invariant (score decreases with height/decreasing demand) and confirming that even the lowest-demand site ($z=0.30$, scale 0.40, $d\lesssim0.32$) still clears the $d\ge0.20$ activation gate.

**Theory.** `activation_score` is the max over normalized demand ratios (curvature, moment, steel stress, damage, accumulated work each divided by its threshold), so a score $\ge1$ means at least one channel has reached its activation level. Decreasing demand with height along a cantilever gives the monotone ranking, reflecting the base-concentrated inelasticity of a flexural RC member.

## test_multiscale_multi_site_replay_smoke

File: `tests/test_multiscale_multi_site_replay_smoke.cpp` (Plan v2 §Fase 4, Fase 5.3 stepping stone).

**Implementation.** Drives `build_multi_site_replay_samples_from_csv` on three sites and asserts `samples.size() == rows.size()·sites.size()`, `candidate_site_count == 3`, `selected_site_count == 3`, and `ready_for_one_way_replay`. It checks the plan is sorted by descending `activation_score` (monotone non-increasing) and that `sites.front().z_over_l < sites.back().z_over_l` — the base site ranks first. With explicit batch settings (auto concurrency, 1024 MiB hot-state budget, 512 MiB LU-factorization budget) it confirms the local-site batch plan is ready, packs all three sites into `batch_count >= 1` batches with three rows.

**Motivation.** Isolates the multi-site sample-expansion and ranking logic (a stepping stone to Fase 5.3) from the heavier chain, guarding the sample-count identity, the descending-score ordering, and the memory-budgeted batch packing.

**Theory.** The batch plan is a bin-packing of local sites under hot-state and direct-LU factorization memory budgets, the resource-management layer that makes concurrent local FE² solves tractable — analogous to how FE² schedules micro-problems per macro integration point (Feyel 2003).

## test_multiscale_one_way_replay_plan_smoke

File: `tests/test_multiscale_one_way_replay_plan_smoke.cpp` (Plan v2 §Fase 4A regression).

**Implementation.** With a single-site 97-sample ramped-cyclic history under the *default* planner settings (the canonical ones the heavy XFEM driver uses), it asserts `candidate_site_count == 1`, `selected_site_count == 1`, `ready_for_one_way_replay`, and that the site's `activation_kind == guarded_two_way_candidate`. It then builds the runtime policy and asserts `ready_for_local_site_batch`, `cache_budget_is_bounded`, `seed_state_reuse_enabled`, and `max_cached_seed_states >= 1`.

**Motivation.** The minimal Fase 4A regression: a ~200 mm peak-drift history with near-unit damage must be promoted to a *guarded two-way candidate* (not merely monitored), and the derived policy must enable seed-state reuse with a bounded cache. It pins the default thresholds against silent drift.

**Theory.** Site classification is a two-threshold rule: a selected site with score above the guarded threshold becomes a `guarded_two_way_candidate`; between 1 and that threshold it is `xfem_enriched_replay`; monitored otherwise. Seed-state reuse warm-starts the local nonlinear solve from the last accepted micro state, the multiscale analogue of history-variable continuation that keeps Newton iteration counts bounded across load steps.

## test_multiscale_material_history_transfer

File: `tests/test_multiscale_material_history_transfer.cpp`.

**Implementation.** Drives a `MenegottoPintoSteel` model ($E=200$ GPa, $f_y=420$ MPa, hardening $b=0.01$) through a seven-point reversing strain path, committing state after each step and recording uniaxial `MaterialHistorySample`s tagged `fall_n::MenegottoPintoState:v1`. It serializes the last committed state to a blob, restores it via `restore_material_history_state_blob`, and asserts the restored `yielded`, `eps_committed` (to $10^{-14}$) and `sig_committed` (to $10^{-8}$) match. Continuing one further reversal ($\varepsilon=-0.0018$), the seeded-local response matches the macro response to $10^{-10}$ while a *virgin* state differs by more than 1 MPa. It then relabels the history to an `EmbeddedRebar` local site and checks the `same_physical_site` / `same_discrete_site` distinction, runs `audit_material_history_transfer` (asserting `compatible`, `site_mapping_compatible`, `state_available`, and work/kinematic gaps below $10^{-14}$), and finally perturbs a conjugate work component by 10 % to confirm the relative work gap exceeds $10^{-4}$.

**Motivation.** Guards macro→local material-state handoff: a seeded local rebar must resume the exact hysteretic branch of the macro fiber, a virgin state must not, and the transfer audit must detect any energy inconsistency between source and target histories.

**Theory.** The Menegotto–Pinto (1973) steel law, with the Filippou et al. (1983) isotropic-hardening extension, is path-dependent: the current tangent depends on the last reversal point and the yielding history. Transferring only the current strain therefore under-determines the branch — the committed state (reversal coordinates, yield flag) is the memory that must move, which is exactly why the virgin state diverges. The audit compares the discrete stress-power $\int\sigma\,d\varepsilon$ along both histories, a Hill–Mandel-style work-conjugacy check (Hill 1963) that flags a perturbed conjugate force as an energy leak.

## test_lshaped_multiscale_16storey_staging_policy_smoke

File: `tests/test_lshaped_multiscale_16storey_staging_policy_smoke.cpp` (Plan v2 §Fase 6).

**Implementation.** An in-memory replica of the 16-storey staging driver. It builds a triangular inter-storey demand profile peaking near storeys $N/3=5$ and $7N/10=11$ (the L-shape transitions), runs each storey through Fase 4A's planner plus the activation probe, and records per-storey damage, activation, and guarded frobenius. Sorting storeys by damage, it asserts three hypotheses: **H1** — at least one of the top-5 storeys lies within $\pm1$ of an expected peak (5 or 11); **H2** — all top-5 storeys have damage $>0.5$; **H3** — every storey's guarded frobenius $<0.030$. It also asserts all top-5 storeys activate.

**Motivation.** Confirms the storey-level staging policy concentrates enrichment where demand concentrates (the re-entrant-corner storeys of the L-shape) and that the guarded budget holds building-wide. It is the reduced-order sanity check standing in for the hour-scale 16-storey FE² run.

**Theory.** The triangular peaks model the drift concentration at plan-irregular (L-shaped) storey transitions, where torsional coupling and stiffness discontinuities amplify local demand — the mechanism that makes those storeys the natural sites for XFEM enrichment. The top-K-by-damage selection is a demand-ranked adaptive placement of local models, the multiscale analogue of adaptive mesh/model refinement at damage hot spots.

## test_phase4_multiscale_stage_manifest_emitter

File: `tests/test_phase4_multiscale_stage_manifest_emitter.cpp` (Plan v2 §Fase 4).

**Implementation.** This is a *manifest emitter*, not an FE² run. It iterates `canonical_reduced_rc_multiscale_start_stage_table_v` and asserts the catalog holds exactly four stages — one each of `one_way_replay`, `local_site_batch`, `elastic_fe2_smoke`, `enriched_fe2_guarded_smoke` — with these invariants:

| Stage | `may_run_before_two_way_fe2` | `requires_xfem_enriched_dofs` |
|---|---|---|
| one_way_replay | true | true |
| local_site_batch | true | (unchecked) |
| elastic_fe2_smoke | true | false |
| enriched_fe2_guarded_smoke | false | true |

Every stage must declare a non-empty `expected_artifact`. It then writes each stage's declared artifact (a header-only CSV stub for the 4B per-site timing file, a metadata JSON otherwise) into `data/output/validation_reboot/`, each carrying `runtime_status = "pending_full_runtime"`, plus a top-level `audit_phase4_multiscale_stage_manifest.json` summarizing the four stages and their scoped-deferred runtime dispositions.

**Motivation.** Ensures the four stage artifacts referenced throughout the catalog and thesis Cap. 79 always exist (so downstream xelatex and Python plot scripts never fail on a missing file) and that the catalog's staggered-chain invariants hold: exactly one guarded-smoke stage gates two-way FE², the elastic smoke needs no enriched DOFs, and the guarded smoke does.

::: note
The `runtime_status = "pending_full_runtime"` field and the `scoped_deferred_to_branch` dispositions are the honest-status contract: catalog invariants are verified at compile and runtime here, while the hour-scale FE² runs are deferred to dedicated branches. The emitter distributes the *stage scaffolding*, not physics results.
:::

**Theory.** The stage table encodes the admissible ordering of a partitioned FE² startup: one-way replay and elastic smokes may precede two-way coupling, but the enriched guarded smoke — which activates XFEM shifted-Heaviside DOFs (Belytschko & Black 1999; Moës et al. 1999) — may only run once two-way coupling is engaged, because enrichment changes the local kinematic space and therefore the homogenized operator fed back to the macro scale.
