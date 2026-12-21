# solver_tuner: tuning a nonlinear solver with the cultural algorithm

The cultural algorithm of `fall_n::optim` (`optim::CulturalAlgorithm` over an
`optim::BoxSpace`, with normative and situational knowledge) tunes the options of
`solve::RegularizedNewton`, the shifted Newton continuation, on a finite-element problem
where the default options stall. The solver drives a `NonlinearAnalysis` through
`solve::AnalysisAdapter`, and every evaluation of the objective builds and runs a complete
analysis from the unloaded state.

Units: m, MN, MPa.

## Problem and reference

A cube of edge a = 1 m, meshed with 2 x 2 x 2 Hex8 cells (`mesh::make_box`), is made of a
Saint Venant–Kirchhoff material (`mat::SvkElastic<3>`, E = 10 MPa, ν = 0) with total
Lagrangian kinematics (`kin::TotalLagrangian`). The faces x = 0, y = 0 and z = 0 are
symmetry planes. A nominal traction P along z acts on the face z = a; its nodal forces are
computed once on the reference face, so the load is dead.

With ν = 0 the exact solution is a uniform stretch λ along z, with P the first Piola stress
of the Green strain (λ² − 1)/2 (Bonet and Wood, *Nonlinear Continuum Mechanics for Finite
Element Analysis*, 2008):

    u_x = u_y = 0,    u_z = (λ − 1) z,    P = E λ (λ² − 1) / 2.

The target λ = 2.5 gives P = 65.625 MPa. The field is linear in z, so the trilinear cells
reproduce it, and the computed displacements differ from it only by the tolerance of the
solver.

The response stiffens with λ. From the unloaded block the Newton step to the target predicts
λ = 1 + P/E ≈ 7.6, where the residual is larger, so the solver rejects it and multiplies its
shift μ by 4. With the default options μ starts at 0.01 MN/m and stops at
μ_max = 0.1 ‖diag K_T‖₂ ≈ 2.6 MN/m, which still overshoots. The step stalls after 12
rejected iterations, and the driver halves the load increment and tries again.

## What is tuned

A path takes the load in equal steps of the load factor p. A step that fails is halved and
retried, at most 6 times, and a path stops after 300 iterations. The cost of a path is the
number of iterations of every attempt, failed ones included; a path that stops short costs
1000 (2 − p_reached) more. The fitness is minus the cost.

The library calls the position of an individual its traits. The five traits and their box:

| trait                         | box           | default of the library |
|-------------------------------|---------------|------------------------|
| log10 of the initial shift μ₀ | [−3, 2]       | −2 (μ₀ = 0.01 MN/m)    |
| growth factor of μ            | [1.5, 10]     | 4                      |
| drop factor of μ              | [0.05, 0.9]   | 0.3                    |
| log10 of `shift_cap`          | [−2, 1]       | −1                     |
| number of equal load steps    | [1, 6]        | 1 (the whole load)     |

The algorithm runs 12 individuals for 20 generations from the seed 271828, which is
12 + 20 x 11 = 232 analyses.

## Checks

1. The tuned options reach the target in fewer iterations than the default options with
   their cheapest number of steps from 1 to 6. The default options need 44 iterations and 2
   cutbacks for the whole load in one step, and 20 iterations in 4 steps, the cheapest. The
   tuned options need 6 iterations in one step: μ₀ = 100 MN/m, growth 4.10, drop 0.158 and
   `shift_cap` = 1.35. A first shift of the order of the stiffness shortens the first
   iterations so that they do not overshoot, and the fast drop of μ returns to Newton steps
   near the solution. μ₀ sits at the edge of the box
   because the solver clamps μ to μ_max (about 35 MN/m here) before every solve, so every μ₀
   above μ_max gives the same path.
2. Every path ends at the exact field. The largest nodal error divided by the elongation
   (λ − 1) a must be at most 1e-4. A converged step ends with ‖R‖₂ ≤ 2.5e-5 MN, and the
   smallest eigenvalue of K_T at the end state is 0.46 MN/m, so the bound is 3.5e-5. The
   program reports 2.5e-8 for the default options and 1.2e-6 for the tuned options.
3. A second run of the algorithm with the same seed returns the same best traits and the
   same history of the best fitness, compared bit by bit.

## Running it

Configure with `-DFALL_N_BUILD_EXAMPLES=ON`, then build and run through CTest:

```
cmake --build build --target fall_n_example_solver_tuner
ctest --test-dir build -R "^example.solver_tuner$" --output-on-failure
```

The program prints the iterations, steps, cutbacks and error of the three paths, the best
traits and PASSED or FAILED, and returns 0 when every check passes and 1 otherwise. It
writes `solver_tuner.csv` in its working directory (`build/examples` under CTest).

Runtime: 5 to 8 s on one core, for two runs of the algorithm and seven more analyses.

## Output: solver_tuner.csv

One row per generation of the first run of the algorithm.

| column        | meaning                                                   | unit       |
|---------------|-----------------------------------------------------------|------------|
| `generation`  | generation, from 1                                        | -          |
| `best_cost`   | cost of the best individual so far                        | iterations |
| `mean_cost`   | mean cost of the population of the generation             | iterations |
| `shift_start` | initial shift μ₀ of the best individual so far            | MN/m       |
| `shift_grow`  | growth factor of μ of the best individual so far          | -          |
| `shift_drop`  | drop factor of μ of the best individual so far            | -          |
| `shift_cap`   | `shift_cap` of the best individual so far                 | -          |
| `num_steps`   | number of equal load steps of the best individual so far  | -          |
