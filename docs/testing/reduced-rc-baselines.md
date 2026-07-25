# Reduced RC-column baselines and moment–curvature closure

This group is a slice of the thesis reproducibility campaign (`src/validation/`, namespace `fall_n::validation_reboot`) that builds a bottom-up ladder of reinforced-concrete (RC) column reference models: a uniaxial constitutive point, a single truss member, a fiber section, a full 3D continuum column with embedded reinforcement, and finally a *closure* check that a structural fiber beam-column reproduces the pure section moment–curvature law. Most of these are integration/slow "smoke" runs rather than single-identity unit tests. They pin benchmark catalogs, CSV/manifest schemas, runtime dispatch policies, and sensitivity surfaces so that later multiscale (FE²) work can promote any rung of the ladder as a local model with confidence that its numbers, artifacts, and taxonomy have not drifted. None of the seven files carries a header banner, so each subsection below is written directly against the test body.

## tests/test_reduced_rc_column_material_baseline.cpp

**Implementation.** Drives `run_reduced_rc_column_material_baseline` at the point (single material) level through three protocols: a cyclic steel-rebar history at amplitude levels $\{0.002, 0.004\}$, a monotonic push of the unconfined-concrete law to $\varepsilon=-0.004$, and a fully custom four-step concrete strain replay. Every record carries `strain`, `stress_mpa`, `tangent_mpa`, and `energy_density_mpa`; the helper `all_finite` asserts none is NaN/Inf. The custom-replay case asserts a specific record bookkeeping — four supplied steps expand to five records (the seeded initial state plus four), the last `step` id is `4`, and the last strain equals $-5\times10^{-5}$ to $10^{-12}$.

**Motivation.** Guards the constitutive point drivers that seed every higher model. It protects the arbitrary-history replay contract (custom step ids and final strain are preserved verbatim) and the finiteness of the exported tangent and accumulated energy density, which are the quantities the truss, section, and continuum layers consume.

**Theory.** The steel path is the Menegotto–Pinto model (Menegotto & Pinto 1973), whose curved transition between two straight asymptotes reproduces the Bauschinger softening seen on load reversal:
$$\sigma^* = b\,\varepsilon^* + \frac{(1-b)\,\varepsilon^*}{\left(1+\varepsilon^{*R}\right)^{1/R}},$$
with hardening ratio $b$ and a curvature parameter $R$ that decays with plastic excursion. The concrete path is a smeared internal-state (damage-type) uniaxial law, consistent with how the taxonomy test classifies it. `energy_density_mpa` is the accumulated strain-energy density $w=\int\sigma\,d\varepsilon$, so a finite, monotone-in-dissipation value is itself a weak thermodynamic admissibility check.

## tests/test_reduced_rc_column_truss_baseline.cpp

**Implementation.** Runs `run_reduced_rc_column_truss_baseline` on a unit-length quadratic (3-node) truss under a cyclic compression-return strain protocol and compares it point-for-point against the direct Menegotto material driver. Assertions: material and truss produce the same number of records; the quadratic element exports exactly three Gauss-point records per step; stress agreement `max_abs_stress_error_mpa < 1e-9`, Gauss and element tangent agreement `< 1e-8`; the Gauss-point strain and stress *spread* across the three points are $<10^{-12}$ and $<10^{-9}$; the interior mid-node axial force stays $<10^{-10}$; and the end force closes against $\sigma A$ to $<10^{-10}$.

**Motivation.** This is a patch test for the axial line element: it proves that element assembly, the $B$-matrix, and the 3-point Gauss–Legendre quadrature introduce no error on top of the constitutive point, so any later truss (standalone or embedded rebar) inherits the verified material response exactly.

**Theory.** Under an affine axial displacement field the strain $\varepsilon=du/dx$ is constant, so every quadrature point sees identical strain (zero spread) and the element carries a uniform stress $\sigma$. For a constant-stress field the interior node of a quadratic element receives no net internal force (equilibrium of a self-equilibrated constant field), and the end node force equals the axial resultant $N=\sigma A$. The condensed element tangent must reduce to the uniaxial material tangent $E_t A/L$. These are the classic one-element consistency conditions of the displacement FE method (Zienkiewicz & Taylor).

## tests/test_reduced_rc_column_section_baseline.cpp

**Implementation.** Exercises `run_reduced_rc_column_section_moment_curvature_baseline`, which imposes a curvature ramp and, at each step, Newton-iterates the centroidal axial strain that closes a target axial force, then reports moment and tangent section stiffnesses. Six checks:

- 24 curvature steps yield exactly 25 records with all of `solved_axial_strain, curvature_y, axial_force, moment_y, tangent_ea, tangent_eiy, final_axial_force_residual` finite and at least one non-trivial moment.
- With a $0.02$ MN compression target the internal axial force sits at $-0.02$ MN and the residual stays within $5\times$ the $10^{-9}$ Newton tolerance at every step, with `newton_iterations > 0`.
- A byte-exact CSV contract for four artifacts (`section_moment_curvature_baseline.csv`, `section_tangent_diagnostics.csv`, `section_fiber_state_history.csv`, `section_control_trace.csv`), each header string asserted in full.
- A positive, internally consistent timing surface (`total_wall_seconds ≥ solve_wall_seconds > 0`).
- In `elasticized` mode the monotonic moment branch is strictly increasing and the secant $M/\phi$ equals the reported tangent `tangent_eiy` to a relative $10^{-8}$.
- A cyclic curvature history over levels $\{0.003, 0.006\}$ visits positive, negative, and returned-near-zero curvature.

**Motivation.** Pins the sectional constitutive relation and its reproducibility artifacts. The axial-force closure guards the inner equilibrium loop; the exact CSV headers freeze the schema the closure and matrix tests downstream read back; the elasticized secant≡tangent identity is a linearity sanity check that catches sign or condensation bugs in the tangent stiffness.

**Theory.** A fiber section enforces the plane-sections (Bernoulli) kinematics $\varepsilon(y,z)=\varepsilon_0+\kappa_y\,z$, integrates the uniaxial fiber stresses to the resultants
$$N=\sum_i \sigma_i A_i,\qquad M_y=\sum_i \sigma_i A_i\,z_i,$$
and assembles the tangent section stiffness
$$\mathbf{k}_s=\sum_i E_{t,i} A_i\begin{bmatrix}1 & z_i\\ z_i & z_i^2\end{bmatrix}=\begin{bmatrix}EA & ES\\ ES & EI\end{bmatrix}.$$
Given curvature $\kappa_y$, Newton solves $N(\varepsilon_0,\kappa_y)=N_\text{target}$ for $\varepsilon_0$; the reported `tangent_eiy` is the axial-condensed flexural stiffness (the Schur complement $EI-ES^2/EA$), which the diagnostics CSV cross-checks against a finite-difference tangent. In the elastic limit $E_t$ is constant, so $M=EI\,\kappa$ exactly and secant equals tangent. This is the standard fiber beam-column section kernel (Spacone, Filippou & Taucer 1996).

## tests/test_reduced_rc_column_continuum_baseline.cpp

**Implementation.** The heaviest file (≈1550 lines): a 3D hexahedral concrete column with longitudinal reinforcement as embedded truss lines, penalty-coupled to the host. It runs `run_reduced_rc_column_small_strain_continuum_case_result` (and its finite-strain variant) across many sub-scenarios and, at the end, a hand-assembled linearized preload slice. Highlights:

- *Rebar-area taxonomy*: the structural-matched eight-bar layout reproduces the structural steel area and bar count to $10^{-14}$ and flags area-equivalence; the enriched twelve-bar branch declares 12 bars and refuses to masquerade as the structural area; the default axial preload uses a `composite_section_force_split`.
- *Elasticized monotonic smoke*: completes, records hysteresis/control-state/rebar histories, writes `hysteresis.csv`, `control_state.csv`, `crack_state.csv`, `rebar_history.csv`, promotes the fracture-secant tangent (labelled Ko–Bathe) and the mesh-aware characteristic length (mean longitudinal host edge), which evaluates to exactly $800$ mm. The embedded top rebar tracks the host top face to within a $10^{-4}$ gap; the default layout has 8 distinct bars.
- *Perfect-bond consistency*: the exported truss strain matches the projected bar kinematics to $10^{-12}$ and the embedded steel stays within $2\times10^{-4}$ of the projected host axial strain in the elastic case.
- *Kinematic dispatch*: small-strain, Total Lagrangian, Updated Lagrangian, and corotational policies all complete and match the small-displacement base shear to a relative $10^{-5}$.
- *Affine top cap*: an affine bending-rotation penalty cap enforces the requested top rotation to $10^{-6}$, holds the top axial field planar (RMS residual $<10^{-8}$), and still permits the axial wedge.
- *Support-resultant recovery*: for Hex20 and Hex27, the base axial reaction recovers the applied $0.02$ MN surface traction to $10^{-6}$, including the rebar end-cap contribution in the embedded case.
- *Embedding geometry*: a 2-node bar inside a single Hex20 leaves no interior node to couple (0 couplings) while a 3-node bar couples its midpoint (1); cover-aligned prisms map boundary/interface bars to host faces at $\xi=-1$; a closed stirrup polyline expands to four truss segments and four embedded nodes.
- *Linearized preload slice*: assembles element and penalty-coupling tangents separately, solves directly with LU (`KSPPREONLY`+`PCLU`), and asserts KSP convergence and a relative residual $<10^{-8}$ for Hex20/Truss², Hex20/Truss³, and Hex27/Truss³, cross-validating the algebraic residual against the reassembled physical internal-force/coupling residual.

**Motivation.** This is the promoted continuum local model, so the test simultaneously guards physics (equilibrium of reactions, perfect-bond kinematics, mesh-objective fracture length), the runtime policy surface (kinematics, solver, continuation, top-cap enums), the coupling combinatorics (which bar nodes are interior and therefore coupled), and the full CSV artifact set the thesis figures replot.

**Theory.** Reinforcement is embedded rather than meshed: a rebar node $r$ is tied to the host by shape-function interpolation with a penalty force $\mathbf{f}=\alpha\big(\mathbf{u}_r-\sum_i N_i(\boldsymbol{\xi})\,\mathbf{u}_i^{h}\big)$, so as $\alpha\to\infty$ (here $\alpha=10^4E_c$) the bar follows the host displacement — the perfect-bond limit the $10^{-12}$/$2\times10^{-4}$ gap checks verify. Concrete uses $E_c=4700\sqrt{f'_c}$ MPa (ACI). Softening is regularized by a crack-band characteristic length $\ell_c$ (Bažant & Oh 1983) so the dissipated energy per crack area matches the fracture energy $G_f$ independently of mesh; here $\ell_c$ is the mean host edge along the axis. The four kinematic policies differ in strain measure and reference configuration — small strain $\boldsymbol{\varepsilon}=\tfrac12(\nabla\mathbf u+\nabla\mathbf u^{T})$ versus Green–Lagrange/PK2 for the Lagrangian families and a rotation-filtered corotational strain — yet all coincide to first order for infinitesimal displacements, which is why they must collapse onto one base shear.

::: note
Embedded stirrup loops and transverse reinforcement are exercised (history CSV, four-segment expansion) but the taxonomy deliberately classifies them as a *future-extension* branch, not promoted before bond-slip/localization validation.
:::

## tests/test_reduced_rc_column_moment_curvature_closure.cpp

**Implementation.** Runs `run_reduced_rc_column_moment_curvature_closure`, which drives the *structural* fiber beam-column (here 4 nodes, Gauss–Lobatto beam-axis quadrature, $0.02$ MN axial preload) through a monotonic drift push and compares it, at matched curvature, against the standalone *section* baseline. Three checks:

- The positive branch produces a non-trivial number of aligned points (`positive_branch_point_count == closure_records.size() ≥ 3`), every per-point error (`rel_moment_error`, `rel_tangent_error`, `rel_secant_error`, `rel_axial_force_error`) and every summary scalar is finite, structural max curvature is positive, and the section baseline sweeps at least as far in curvature as the structural run.
- A byte-exact CSV contract for the closure table, the summary row, and the nested `structural_baseline/` and `section_baseline/` artifacts.
- A bounded-error gate: `representative_closure_passes()` holds, `max_rel_axial_force_error < 1e-4`, and `rms_rel_moment_error`, `rms_rel_secant_error` are each $<10^{-2}$; a rich diagnostic dump prints on failure.

**Motivation.** This is the group's central "closure" claim — that assembling a section constitutive law into a beam-column and integrating along its axis returns the *same* moment–curvature relation at the monitored section. It regression-guards the structural assembly and beam-axis quadrature against the trusted single-section reference.

**Theory.** A displacement/force fiber beam-column integrates section resultants along its length with a beam-axis rule; Gauss–Lobatto is preferred for such elements because it places sample points at the member ends where inelasticity localizes into plastic hinges (Neuenhofer & Filippou 1997; Scott & Fenves 2006). Closure means the structural moment $M(\kappa)$ at the monitored section equals the section baseline $M_\text{sec}(\kappa)$ to within integration and interpolation error.

::: note
The RMS relative errors of the *integrated* response (moment, secant stiffness, axial force) are the closure metric. Tangent-stiffness ratios mix an analytic section tangent against an interpolated structural tangent, so they are reported as diagnostics only and are excluded from the pass criterion.
:::

## tests/test_reduced_rc_column_moment_curvature_closure_matrix.cpp

**Implementation.** Sweeps the closure over a design matrix via `run_reduced_rc_column_moment_curvature_closure_matrix`, restricted to the Phase-3 runtime baseline. Three checks:

- The full frontier produces exactly `canonical_reduced_rc_column_phase3_baseline_case_count_v` cases, all completed with zero failures; it aggregates into 9 node-spread rows and 4 quadrature-spread rows; every case is `execution_ok` with finite error metrics, a non-empty id and output dir, and $\geq 2$ positive branch points; the worst axial-force error over the whole matrix stays $<10^{-4}$; node-spread rows each cover 4 cases and quadrature-spread rows each cover 9 (i.e. a $9\times4=36$-case grid of beam-node counts $\times$ beam-axis quadrature families).
- With a $\{2,4\}$-node $\times$ two-quadrature filter (4 cases), a byte-exact CSV contract for the cases, summary, node-spread, and quadrature-spread tables.
- With a $\{3,5,7\}$-node filter (12 cases), all case ids are unique and the spread aggregations still resolve to 9 node rows and 4 quadrature rows.

**Motivation.** Elevates the single closure into a sensitivity surface: it proves closure holds across the entire runtime-supported configuration frontier — every beam-node count and beam-axis quadrature rule the code will actually run — not just one lucky discretization, and it freezes the aggregate CSV schema and case-id uniqueness that downstream tooling keys on.

**Theory.** Refining the number of integration sections along the axis and switching the quadrature family (Gauss–Legendre versus Gauss–Lobatto) probes the numerical convergence and quadrature sensitivity of the fiber beam-column. A flat, small error across the node-count and quadrature spreads is evidence that the structural formulation is quadrature-objective for this response, the practical prerequisite for trusting it as a benchmark.

## tests/test_reduced_rc_benchmark_surface.cpp

**Implementation.** A fast, pure-metadata test over `LocalModelTaxonomy` and the benchmark input surface. It asserts the local-model classification of every rung and the wrapper/manifest contract:

| Model | discretization | reinforcement | maturity |
|---|---|---|---|
| Structural | structural section surrogate | constitutive section fibers | promoted (not multiscale-advertised) |
| Continuum (promoted) | standard continuum | embedded truss line | promoted, multiscale-ready |
| Continuum (plain) | standard continuum | none | comparison control |
| Continuum (boundary bars) | standard continuum | boundary truss line | comparison control |
| Truss | axial line member | standalone truss line | — |
| Section | structural section surrogate | — | comparison control |
| Steel material | uniaxial constitutive point | — (no fracture) | — |
| Concrete material | uniaxial constitutive point | smeared internal state | — |

It further asserts the promoted continuum uses a `smeared_internal_state` fracture representation, that future XFEM and interior-penalty DG routes are declared `future_extension` (XFEM requiring enriched DOFs and discrete crack geometry, DG requiring skeleton trace unknowns instead), and that the truss/continuum/xfem/structural/section/material benchmark input surfaces all carry a stable manifest contract and are flagged for future Python/Julia wrappers. The manifest version string is pinned to `fall_n_reduced_rc_benchmark_manifest_v1` and must appear in the JSON serialization.

**Motivation.** This is the catalog/schema anchor for the whole group. It prevents silent reclassification (e.g. a comparison control being promoted, or the reinforcement representation changing) and freezes the serialized manifest contract so external wrappers built against `_v1` do not break. It is the metadata counterpart to the numerical closure tests.

**Theory.** The taxonomy exists because these RC-column models are destined to act as microscale/local models in a multiscale (FE²) program, where a macro element queries a local model for its constitutive response. Each rung must therefore advertise its discretization, reinforcement representation, fracture representation, and promotion maturity explicitly. The declared-but-deferred routes are the standard discrete-crack enrichments: XFEM adds enriched degrees of freedom carrying an explicit crack geometry (Belytschko & Black 1999; Moës, Dolbow & Belytschko 1999), while interior-penalty discontinuous Galerkin instead introduces skeleton/trace unknowns on element faces (Arnold 1982). Both are marked future extensions rather than promoted baselines.
