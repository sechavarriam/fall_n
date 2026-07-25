# Bordered mixed-control and arc-length solvers

This group covers the second-generation mixed-control continuation kernel and the continuation drivers built on top of it. The kernel solves an *augmented* (bordered) Newton system in which the physical equilibrium residual $R(u,\lambda)$ is closed simultaneously with a scalar control constraint $c(u,\lambda)$, so the load parameter $\lambda$ becomes a solved-for unknown rather than an imposed forcing. Two backends are tested for algebraic equivalence — a dependency-free dense Eigen kernel and its PETSc `Vec`/`Mat`/`KSP` counterpart — together with a lightweight observable-space arc-length wrapper and a diagnostic that ties the bordered tangent back to Schur condensation. The bordered algebra follows the continuation tradition of Keller (1977), Riks (1979) and Crisfield (1981); the optional near-singular crossing uses Levenberg (1944)/Marquardt (1963) damping.

## test_bordered_mixed_control_newton

File: `tests/test_bordered_mixed_control_newton.cpp`. Exercises the dense reference kernel in `src/analysis/BorderedMixedControlNewton.hh`.

**Implementation.** Three cases drive `solve_bordered_mixed_control_newton` with hand-written evaluators returning residual, tangent, load column, and the scalar constraint plus its gradients.

- *Linear displacement control.* Equilibrium $R = 10u - \lambda$, tangent $K = 10$, load column $\partial R/\partial\lambda = -1$; constraint $c = u - 2$ with $\partial c/\partial u = 1$, $\partial c/\partial\lambda = 0$. With line search disabled it asserts convergence, $u = 2$ to $10^{-12}$ (constraint enforced), and $\lambda = 20$ to $10^{-12}$ (the load parameter consistent with $10u-\lambda=0$).
- *Nonlinear mixed arc constraint.* Parabolic equilibrium $R = u^2 - \lambda$ ($K = 2u$) intersected with a circular constraint $c = (u-1)^2 + (\lambda-1)^2 - r^2$, $r = 0.25$, started at $(1.15,1.15)$ with line search on. It asserts both residuals close to $10^{-10}$: the point sits on the parabola *and* on the circle.
- *Invalid dimension.* An evaluator returns a length-2 residual against a length-1 state; the solver returns status `invalid_evaluation`.

**Motivation.** This is the algebraic ground truth for the whole seam. It guards that the bordered system is assembled and solved correctly for both linear and genuinely nonlinear constraints, that $\lambda$ is recovered as a dependent unknown, and that a malformed callback is rejected up-front rather than producing a silently wrong step. Because it has no PETSc dependency it stays cheap and keeps the PETSc backend honest.

**Theory.** One Newton iteration linearises the coupled system $\{R=0,\;c=0\}$ into the bordered form

$$
\begin{bmatrix} K & r_\lambda \\ g^{\mathsf T} & c_\lambda \end{bmatrix}
\begin{bmatrix} \Delta u \\ \Delta\lambda \end{bmatrix}
= -\begin{bmatrix} R \\ c \end{bmatrix},
\qquad r_\lambda = \tfrac{\partial R}{\partial\lambda},\;\; g = \tfrac{\partial c}{\partial u},\;\; c_\lambda = \tfrac{\partial c}{\partial\lambda}.
$$

The kernel forms the $(n{+}1)\times(n{+}1)$ matrix explicitly and factors it with a full-pivot LU, reporting `singular_augmented_system` when it is not invertible. When the constraint is a displacement condition ($g = e_k$, $c_\lambda = 0$) the border reduces to classical Dirichlet control; when it is quadratic in $(u,\lambda)$ it is the spherical arc-length constraint of Crisfield (1981). The optional line search damps $\alpha$ on the merit $m = \lVert R\rVert^2 + c^2$ with an Armijo-type sufficient-decrease test, which is what lets the nonlinear intersection converge from an off-path start.

## test_petsc_bordered_mixed_control_newton

File: `tests/test_petsc_bordered_mixed_control_newton.cpp`. Exercises the PETSc backend in `src/analysis/PetscBorderedMixedControlNewton.hh` against the same algebraic contract, plus a full arc-length traverse through a limit point.

**Implementation.** Evaluators build sequential PETSc `Vec`/`Mat` objects; `main` wraps everything in `PetscInitialize`/`PetscFinalize`.

- *Linear displacement constraint* ($R=10u-\lambda$, $c=u-2$): asserts $u=2$, $\lambda=20$, that the reused workspace counter `augmented_system_allocations == 4` (the bordered matrix and vectors are allocated once outside the Newton loop, not per iteration), and `evaluator_calls >= iterations`.
- *Fixed-control line search* ($c=\lambda-1$, so $g=0$, $c_\lambda=1$; $R=u^2-\lambda$) started at $u=0.1$ where $K=2u=0.2$ makes the raw Newton step overshoot wildly. With the `residual_only` merit the line search damps it; asserts $u\to1$, $\lambda$ held at $1$, and `evaluator_calls > iterations` (line-search trials cost extra evaluations).
- *Nonlinear constraint* ($c=u-3$): asserts $u=3$, $\lambda=u^2=9$.
- *Arc-length through a limit point* (run twice, `with_regularization` false then true). Toy path $\lambda = u^2$ with $K = 2u \to 0$ at the fold $(0,0)$. A secant predictor plus a spherical Crisfield constraint $c = \Delta u^2 + \psi^2\Delta\lambda^2 - \mathrm{d}s^2$ ($\psi=1$, $\mathrm{d}s=0.1$) is stepped from $u=+1$. Assertions: at least 15 accepted steps; a converged point lands in the singular-tangent zone $\lvert 2u\rvert<0.2$; $u_{\min} < -0.5$ (the fold is actually *crossed*, not stalled at); and every accepted point stays on the true path, $\max\lvert u^2-\lambda\rvert < 10^{-6}$.
- *Invalid evaluation*: a dimension mismatch returns status `invalid_evaluation`.

**Motivation.** This isolates the arc-length mathematics (bordered algebra + spherical constraint + secant predictor across a singular tangent) from the FEM assembly, the finite-difference load column, and penalty scaling, as the header banner states: if it fails the bug is in the kernel/formulation; if it passes, any downstream FEM failure is scaling or plumbing, not the arc-length math. The two regularization variants prove the fold is crossable both with a well-conditioned direct solve and with the adaptive damping the FEM driver relies on.

**Theory.** Under pure load control the tangent $K=\partial R/\partial u$ is singular at a limit (fold) point, so load-parameter Newton cannot pass it. Replacing the trivial constraint $\lambda=\text{const}$ with a spherical arc-length constraint keeps the bordered matrix regular through the fold, because the border row supplies curvature the vanishing $K$ block loses — the Riks (1979)/Crisfield (1981) mechanism. The regularized variant adds an iteration-level Levenberg–Marquardt shift $K \to K + \mu I$ with $\mu$ seeded at `regularization_mu_frac`$\cdot\lVert\operatorname{diag}K\rVert$, escalated (capped at `regularization_mu_max_frac`) whenever the linear solve is singular or the line search cannot reduce the merit, and relaxed after a clean full step. This lets the corrector cross the near-singular tangent without over-damping the well-conditioned regions.

::: note
`augmented_system_allocations == 4` is a performance-contract assertion, not a mathematical one: it certifies the augmented `Mat`/`Vec` workspace is reused across Newton iterations rather than reallocated each time.
:::

## test_mixed_control_arc_length

File: `tests/test_mixed_control_arc_length.cpp`. Exercises the observable-space continuation wrapper in `src/analysis/MixedControlArcLengthContinuation.hh`.

**Implementation.** A `FakeMixedControlSolver` models a checkpointable, steppable engine (`static_assert(CheckpointableSteppableSolver<...>)`): it advances a pseudo-time $p$ by an adaptive increment, refuses increments above $0.20$ (returns `StepVerdict::Stop`), and supports capture/restore of a checkpoint. A sampler returns three observables — control $=200p$, a snap-like reaction that kinks at $p=0.48$ (reaction $=p$ for $p<0.48$, else $p + 3(p-0.48)$), and an internal variable $\max(0, p-0.48)$. `run_mixed_control_arc_length_continuation` is driven to `target_p = 1` with `target_arc_length = 0.12`, `reject_arc_length_factor = 1.20`, and weights $w_c=w_r=1$, $w_i=0$, control scaled by $200$. The test asserts the run *completes*; that the accepted-step callback fires exactly `accepted_steps` times; that `rejected_arc_attempts > 0` (large observable jumps are rejected *even after the solver itself converged*); that every accepted record respects the bound `max_arc_length <= 0.12 * 1.20`; and that the last accepted target is exactly $p=1$.

**Motivation.** The XFEM reduced-column benchmark is driven by a prescribed control protocol (top-face motion plus axial load), which is *not* a load-proportional path. This wrapper keeps the imposed protocol but adds an adaptive step controller that rejects a converged step whose observable jump is too large — the mechanism that catches a snap-through the solver would otherwise accept silently. The test guards that rejection-and-cutback logic, the checkpoint restore on rejection, and the guarantee that the final control point is reached exactly.

**Theory.** The controller measures a *scaled observable arc length* rather than a state-space one:

$$
\lVert \Delta q\rVert_{\text{mix}}^2 =
w_c\!\left(\frac{\Delta\,\text{control}}{c_0}\right)^{2}
+ w_r\!\left(\frac{\Delta\,\text{reaction}}{r_0}\right)^{2}
+ w_i\!\left(\frac{\Delta\,\text{internal}}{i_0}\right)^{2},
$$

with per-observable scales $c_0,r_0,i_0$ and weights. A step whose $\lVert\Delta q\rVert_{\text{mix}}$ exceeds `target_arc_length`$\times$`reject_arc_length_factor` is rolled back and retried with a smaller increment; a comfortably small arc length grows the increment. This is the adaptive-step spirit of Crisfield (1981) arc-length control transplanted from the $(u,\lambda)$ state space to a physically weighted observable space, which is why it can flag the reaction snap at $p=0.48$ even though the underlying solve converged.

## test_phase4bis_schur_vs_bordered_diagnostic

File: `tests/test_phase4bis_schur_vs_bordered_diagnostic.cpp`. Compares the two routes to a homogenised tangent using `UpscalingResult` from `src/analysis/MultiscaleTypes.hh`.

**Implementation.** A synthetic SPD stiffness $K = A^{\mathsf T}A + 10^{-1} I$ (fixed seed) of size $18$ is partitioned into $n_B=6$ boundary and $n_I=12$ interior DOFs. `schur_condense` forms $D_{\text{hom}} = K_{BB} - K_{BI}K_{II}^{-1}K_{IB}$ via a Cholesky ($\mathrm{LL}^{\mathsf T}$) solve. `bordered_solve` recovers the same tangent column-by-column: for each probe $u_B = e_k$ it solves $K_{II}\,u_I = -K_{IB}u_B$ and sets column $k$ to $f_B = K_{BB}u_B + K_{BI}u_I$. Both fill an `UpscalingResult`. The test asserts both are well-formed and pass the guarded smoke gate (Frobenius residual $\le 0.005$, iteration budgets $1$ and $n_B$); that the relative Frobenius gap between the two tangents is $<10^{-9}$ and the peak absolute entry gap is $<10^{-9}$; and that the Schur tangent is symmetric to $<10^{-9}$.

**Motivation.** The FE² driver computes the homogenised tangent primarily through bordered mixed-control, while Schur condensation is the closed-form reference for the elastic (linear, no active-set) case. This diagnostic pins the two routes together to numerical precision, so a future regression in the bordered assembly cannot drift from the analytic condensation unnoticed. The symmetry check catches a broken border row or column ordering that would silently break tangent symmetry.

**Theory.** For the partitioned elastic system

$$
\begin{bmatrix} K_{BB} & K_{BI} \\ K_{IB} & K_{II} \end{bmatrix}
\begin{bmatrix} u_B \\ u_I \end{bmatrix}
= \begin{bmatrix} f_B \\ 0 \end{bmatrix},
$$

eliminating the free interior DOFs ($u_I = -K_{II}^{-1}K_{IB}\,u_B$) gives the Schur complement $D_{\text{hom}} = K_{BB} - K_{BI}K_{II}^{-1}K_{IB}$ — classical static condensation (Guyan 1965). The bordered mixed-control tangent imposes $u_B$ as control and solves for the reaction $f_B$; column $k$ is $f_B$ under probe $u_B=e_k$, which is *exactly* the $k$-th column of the Schur complement. For symmetric positive-definite $K_{II}$ the two are algebraically identical (agreement to round-off), and symmetry of $K$ forces $D_{\text{hom}}=D_{\text{hom}}^{\mathsf T}$. Any gap above machine level therefore signals an implementation defect, not a modelling difference.
