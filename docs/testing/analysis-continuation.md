# Continuation and regularized solvers

This group exercises fall_n's family of robust equilibrium solvers built for problems where a plain Newton iteration is not enough: nonlinear systems with multiple solution branches, unstable equilibria at softening reversals, stalling iterations that need auto-tuning, and mixed load/displacement continuation. The unit tests use toy scalar backends (a cubic residual, a double-well potential, an SPD quadratic) to isolate each mechanism — deflation, energy line search, proximal regularization, meta-tuning, energy minimization, and bordered continuation — and then two integration tests drive the real finite-element stack through PETSc's bordered Newton and SNES. Every scalar backend models the `ContinuationBackend` interface (`create_vector`/`create_matrix`, `residual`, `tangent`, `apply_control`, `accept`), so the same solver templates run against both the toys and the FE analysis.

## regularized_newton_deflation

File: `tests/test_regularized_newton_deflation.cpp`

**Implementation.** A 1-DOF backend with residual $R(u)=(u-1)(u-2)(u-4)$ and analytic tangent $R'(u)=3u^2-14u+14$. Three blocks. (A) The default `RegularizedNewtonContinuation<CubicBackend>` (i.e. `NoDeflation` + `LevenbergMarquardt`) seeded at $u_0=3.8$ converges to a root ($|R(u)|<10^{-6}$) and specifically lands on the high stable root $u=4$ ($|u-4|<10^{-3}$). (B) The same solver templated with `ShermanMorrisonDeflation{power=2, shift=1, tau_max=50}` registers $u=4$ as spurious (`spurious_root_count()==1`), and after `advance_to` still hits a root but escapes the registered one ($|u-4|>0.5$). (C) `capture_state()`/`restore_state()` round-trips: it converges from $3.8$, snapshots, perturbs the seed to $0.5$ and re-solves, then restores and asserts the recovered solution equals the pre-perturbation value to within $10^{-12}$.

**Motivation.** Protects branch selection by deflation — the solver must be steerable away from a solution the analyst has flagged as spurious — while guaranteeing that the default (undeflated) path is byte-for-byte unchanged and that snapshot/restore is an exact round-trip (the basis for checkpoint/restart and for backtracking during continuation).

**Theory.** The cubic's roots split by the sign of $R'$: $u=1$ and $u=4$ are stable ($R'>0$), $u=2$ is unstable ($R'<0$), so an undamped Newton from $3.8$ falls into the nearest stable basin. Deflation removes a known root $u^\*$ by solving the deflated residual $G(u)=M(u)\,R(u)$ with a singular weight such as $M(u)=\big(\|u-u^\*\|^{-p}+\sigma\big)$, which introduces a pole at $u^\*$ so the iteration cannot re-converge there (Farrell, Birkisson & Funke 2015). The `power` and `shift` map to $p$ and $\sigma$; `tau_max` caps the weight. Because deflation multiplies the tangent by a rank-one correction, the deflated Jacobian is applied through the Sherman–Morrison identity $ (A+uv^\top)^{-1}=A^{-1}-\dfrac{A^{-1}uv^\top A^{-1}}{1+v^\top A^{-1}u}$, avoiding a full refactorization. Levenberg–Marquardt supplies the underlying regularized step $(K+\mu\,\mathrm{diag}\,K)\,\delta=-R$.

## regularized_newton_energy_linesearch

File: `tests/test_regularized_newton_energy_linesearch.cpp`

**Implementation.** A double-well potential $\Pi(u)=(u^2-1)^2$ with residual $R=\nabla\Pi=4u(u^2-1)$ and tangent $K=12u^2-4$; the residual zero at $u=0$ is an energy **maximum**. Backends optionally expose `incremental_energy(u, uref)`. Blocks: (A) plain Levenberg–Marquardt from $u_0=0.15$ walks into the maximum ($|u|<10^{-3}$) and reports it converged — documenting the pathology. (B) with `cfg.energy_linesearch = true` the solver refuses the maximum ($|u|>0.05$) and the energy never rises ($\Pi(u)\le\Pi(0.15)+10^{-12}$). (B2) with the gate on, from $u_0=0.8$ it still descends freely to the minimum $u=1$. (C) the healthy cubic benchmark (with analytic energy) from $3.8$ still lands on the energy-downhill root $u=4$. (D) with the gate **off**, an energy-capable backend and the plain backend produce bit-identical results (`u1 == u2`). (E) proximal continuation: `proximal_frac = 2.0` (so $\kappa=\text{frac}\cdot\|\mathrm{diag}\,K\|$ exceeds the peak negative curvature $|\Pi''(0)|=4$) crosses the $|R|$ ridge and, after a $\kappa=0$ polish, reaches the true minimum $u=1$ ($|u-1|<10^{-4}$). (F) `proximal_frac = 0.5` leaves the well-conditioned cubic from $3.5$ landing on $u=4$.

**Motivation.** Guards against Newton silently accepting energy maxima and saddles — the exact failure mode at a softening/limit reversal, where a residual zero need not be a stable equilibrium. It pins three invariants at once: the line search never lets the incremental energy increase, descent inside a healthy basin is unimpeded, and switching the energy capability on/off changes nothing when the gate is off (no behavioural drift). The proximal blocks guard branch selection by continuity in the hard case where both plain descent and pure maximum-avoidance stall on a residual ridge.

**Theory.** A Newton step for $R=0$ is not a descent test — it treats every critical point alike. Using the incremental potential $\Pi$ as a merit function and backtracking any step that raises it (an Armijo-type sufficient-decrease condition, Nocedal & Wright 2006) enforces convergence to minimizers, consistent with the principle of minimum potential energy for stable equilibrium. The proximal phase minimizes the Moreau-regularized objective $\Pi(u)+\tfrac{\kappa}{2}\|u-u_n\|^2$; adding $\kappa$ shifts the Hessian spectrum by $+\kappa$, so choosing $\kappa>|\lambda_{\min}(K)|$ makes each subproblem strictly convex with a single minimizer, and the proximal-point sequence (Martinet 1970; Rockafellar 1976) drifts across the nonconvex ridge before the unregularized polish recovers the exact root.

::: note
Blocks A and B are deliberately contrasting: A asserts the pathology (the maximum is reached and reported converged) so that B's assertion — the gate defeats it — is meaningful rather than vacuous.
:::

## regularized_newton_ca_tuner

File: `tests/test_regularized_newton_ca_tuner.cpp`

**Implementation.** The same cubic $R(u)=(u-1)(u-2)(u-4)$ from $u_0=3.5$. The default Levenberg–Marquardt config **stalls**: the Newton step overshoots root $4$ to $\approx 4.5$ where $|R|$ is larger, and the monotone-residual acceptance rejects it. The test first asserts the default residual stays large ($>10^{-2}$). Then a `CulturalAlgorithm<BoundedSearchSpace, NormativeKnowledge, SituationalKnowledge>` searches a 5-gene box — $\log_{10}\mu_0\in[-4,0]$, `grow`$\in[1.5,10]$, `drop`$\in[0.05,0.9]$, `mu_max_frac`$\in[0.02,2]$, `stag_max`$\in[4,40]$ — with population 16, 30 generations, seed `20260715`, and `target_fitness = -1e-6`. The objective decodes a genome into `(RegularizedNewtonConfig, LevenbergMarquardt)`, replays one continuation step, and returns fitness $=-|R|$. Assertions: the tuned config converges ($|R|<10^{-4}$), it uses **more** regularization than the default (`mu_max_frac` above the default), and a second run with the same seed gives an identical best fitness (determinism).

**Motivation.** An end-to-end regression on the Phase-P3 meta-tuning loop: the Cultural Algorithm must automatically rescue a config that the default settings cannot solve, must find that the physically-correct remedy is *more* regularization (a smaller trust step), and must be reproducible under a fixed seed — reproducibility being a hard requirement for thesis evidence.

**Theory.** The stall is a trust-region failure: the full Newton step from $3.5$ jumps past the root into a region of larger residual, and the globalization (monotone $|R|$ decrease) then blocks progress. Levenberg–Marquardt damps this by solving $(K+\mu\,\mathrm{diag}\,K)\,\delta=-R$; raising the cap `mu_max_frac` shrinks the step and biases it toward steepest descent so it lands short of the overshoot. The tuner is a Cultural Algorithm (Reynolds 1994): a population-based evolutionary search whose belief space holds *normative* knowledge (adaptive per-variable intervals) and *situational* knowledge (elite exemplars) that bias variation of the genome — here the solver configuration itself — with fitness $-|R|$ from a single replayed step. Determinism follows from the seeded RNG.

## tao_energy_continuation

File: `tests/test_tao_energy_continuation.cpp`

**Implementation.** `TaoEnergyContinuation` drives PETSc's TAO to *minimize* the incremental potential rather than zero a residual. (A) An SPD quadratic $\Pi=\tfrac12 u^\top A u - b^\top u$ with $A=\mathrm{diag}(2,3)$, $b=(2,3)$: `advance_to` lands on $A^{-1}b=(1,1)$ (each component within $10^{-5}$) and reports converged on the residual floor. (B) The double well $\Pi=(u^2-1)^2$ from $u_0=0.1$ descends to a minimizer $|u|=1$ (within $10^{-4}$) and, crucially, does **not** stall at $u=0$ — which is a residual zero ($R=4u(u^2-1)=0$) but an energy maximum ($|u|>0.5$ is asserted).

**Motivation.** Establishes the energy-driven alternative to residual-driven Newton: at a softening reversal the residual has spurious zeros at maxima and saddles, and a minimizer must be preferred. The quadratic case pins exactness of the linear solve embedded in the optimizer; the double-well case pins the whole point of the method — an unstable equilibrium that is a residual zero is never selected.

**Theory.** Because $R=\nabla\Pi$, solving $R=0$ finds all stationary points indiscriminately, whereas minimizing $\Pi$ enforces the second-order condition $\nabla^2\Pi\succeq 0$ and returns only (local) minima — the stable equilibria of the principle of minimum potential energy. For the SPD quadratic, stationarity $Au=b$ has the unique solution $A^{-1}b$, so minimization and root-finding coincide. TAO supplies the gradient/Hessian-based descent with its own convergence test (Balay et al., PETSc/TAO; Nocedal & Wright 2006 for the optimality conditions).

## petsc_nonlinear_analysis_bordered_adapter

File: `tests/test_petsc_nonlinear_analysis_bordered_adapter.cpp`

**Implementation.** A real FE step, not a toy. It builds a unit-cube hex8 (`LagrangeElement<3,2,2,2>` with a $2\times2\times2$ Gauss–Legendre integrator), an isotropic elastic material ($E=200$, $\nu=0.3$), a `SmallStrain` `Model` with the $x=0$ face clamped and equal x-forces on nodes $1,3,5,7$. A `NonlinearAnalysis` begins an incremental step under `LoadControl`, then the step is closed by `solve_petsc_bordered_mixed_control_newton` using a **fixed-control** bordered evaluation (`control_column_step = 1e-7`) with Newton settings max 8 iterations, residual tol $10^{-8}$, constraint tol $10^{-12}$, line search off. Assertions: the solve converges; the load parameter stays pinned at $1.0$ (the fixed-control constraint); a freshly recomputed residual norm at the accepted state is $<10^{-8}$; and after `apply_incremental_control_parameter` + `accept_external_solution_step`, the state is synchronized back so the model's state-vector norm is nonzero and the incremental clock (`current_time`) advances to $1.0$.

**Motivation.** Guards the bordered/augmented Newton adapter that couples the equilibrium residual to a control constraint. It verifies the constraint row genuinely pins the load parameter, that "converged" corresponds to a truly small residual at the accepted state (not just an iteration budget hit), and that an externally-solved $(u,\lambda)$ can be injected back into the analysis and correctly advance the load history — the plumbing every arc-length / mixed-control continuation relies on.

**Theory.** Continuation with a scalar control augments the $n\times n$ tangent into an $(n{+}1)\times(n{+}1)$ **bordered** system,

$$
\begin{bmatrix} K & \partial R/\partial\lambda \\ a^\top & b \end{bmatrix}
\begin{bmatrix} \delta u \\ \delta\lambda \end{bmatrix}
= -\begin{bmatrix} R(u,\lambda) \\ g(u,\lambda) \end{bmatrix},
$$

where $g$ is the control constraint. Fixed load control uses $g=\lambda-\lambda_{\text{target}}$, which pins $\lambda$ exactly, and the control column $\partial R/\partial\lambda$ is built here by a one-sided finite difference of step $10^{-7}$. This is the Riks–Crisfield arc-length framework (Riks 1979; Crisfield 1981) specialized to load control, and the $(n{+}1)$ system is solved by bordering / Schur-complement condensation of the extra row and column (Keller 1977).

## snes_hyperelastic

File: `tests/test_snes_hyperelastic.cpp`

**Implementation.** An end-to-end run of the full stack — `Domain → Model → ContinuumElement → KinematicPolicy → HyperelasticRelation → Material<>` type-erasure → `NonlinearAnalysis` (PETSc SNES) — on a single hex8 unit cube, $x=0$ face clamped, uniaxial tension on the $x=1$ face; SNES is configured `preonly`+`lu` (direct), `snes_rtol=1e-12`, `snes_atol=1e-14`. Seven tests: (1) `SmallStrain` + linear elastic converges in $\le 2$ iterations, gives positive and uniform x-displacement on the loaded face, and is stored as the reference; (2) `SmallStrain` + SVK through type-erasure matches the reference to $L_\infty$ relative error $<10^{-8}$; (3) `TotalLagrangian` + SVK and (4) `TotalLagrangian` + Neo-Hookean each converge and match the small-strain reference within $<10^{-3}$; (5) TL+SVK and (6) TL+Neo-Hookean under a $40\times$ larger force solve incrementally in 5 load steps to finite positive displacement; (7) the same problem run twice yields solutions agreeing to $L_\infty<10^{-14}$.

**Motivation.** A regression on the entire nonlinear FE pipeline through SNES. It fixes that all hyperelastic models collapse onto linear elasticity at small load (a check on consistent linearization and on the type-erasure boundary), that a linear problem costs one Newton iteration, that incremental loading is robust once geometric nonlinearity becomes significant, and — test 7 — that the refactored two-phase compute-then-inject assembly (the OpenMP-parallel path) is deterministic and self-consistent.

**Theory.** SNES is PETSc's Newton-based nonlinear solver, each iteration a KSP linear solve (here a direct LU); a linear residual is annihilated in a single step, hence the $\le 2$-iteration bound. The small-strain agreement across models is a work-conjugacy statement: Saint-Venant–Kirchhoff pairs the second Piola–Kirchhoff stress $S$ with the Green–Lagrange strain $E=\tfrac12(F^\top F-I)$, and as $F\to I$, $E\to\varepsilon$ so SVK reduces to Hooke's law. Every hyperelastic $W(F)$ shares the same tangent modulus at $F=I$, so SVK, Neo-Hookean and linear elasticity differ only at $O(\varepsilon^2)$ — the geometric-nonlinearity term that Total Lagrangian retains and small strain drops. The consistent (exact) linearization of the internal force is what delivers Newton's quadratic convergence (Bonet & Wood 2008; Belytschko et al. 2014; Bathe 2014). Test 7's determinism reflects a fixed, thread-order-independent assembly reduction.
