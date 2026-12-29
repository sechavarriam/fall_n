# Tutorials

Each tutorial walks through one program of `examples/`. The listings come from the source
files, which CI compiles and runs (`ctest -L example`), so the code on these pages is the code
that runs. Every program checks its result against a reference and returns a nonzero exit code
when the check fails.

| Tutorial | Program | What it adds |
|---|---|---|
| {doc}`first-model` | `examples/cube_linear` | a mesh, a material, a model, constraints, a load and a linear solve |
| {doc}`frame` | `examples/cantilever_beam` | a mesh built node by node, beam elements and a section law |
| {doc}`space-truss` | `examples/space_truss` | a model of bars, the kinematic formulation of the bar and a load stepped up to a limit point |
| {doc}`material-point` | `examples/material_point` | material points driven through strain histories, without elements |
| {doc}`fiber-section` | `examples/fiber_section` | a reinforced-concrete fiber section and its moment–curvature response |
| {doc}`rc-column` | `examples/rc_column_cyclic` | fiber-section beams, a control law and a nonlinear analysis stepped one step at a time |
| {doc}`dynamic-frame` | `examples/dynamic_frame` | a mass, Rayleigh damping, initial velocities, a base excitation and a time integration |
| {doc}`column-stability` | `examples/column_stability` | a buckling load, load cases, and the natural frequencies of a loaded structure |
| {doc}`pile-wave` | `examples/pile_wave` | spectral cells, an explicit integration, a load with its history, and a run on several MPI ranks |
| {doc}`solver-tuning` | `examples/solver_tuner` | the regularized Newton solver driven step by step, with its options tuned by the cultural algorithm |
| {doc}`cohesive-crack` | `examples/xfem_notched_beam` | enriched elements with a cohesive crack plane, displacement control and an energy balance |
| {doc}`two-scales` | `examples/fe2_cantilever` | a two-scale analysis, one-way and two-way |
| {doc}`fe2-column` | `examples/fe2_column` | a two-scale column whose local model has cracking concrete and embedded bars |
| {doc}`discontinuous-galerkin` | `examples/dg_interior_penalty` | a term of the program on the faces of the mesh, for a displacement that jumps between cells |
| {doc}`meshfree-solid` | `examples/meshfree_efg` | a discrete problem of the program, without a mesh or a model |

{doc}`../guides/install` gives the toolchain. The examples build with
`-DFALL_N_BUILD_EXAMPLES=ON`; each one has the target `fall_n_example_<name>` and the CTest
name `example.<name>`.

```{toctree}
:maxdepth: 1
:hidden:

first-model
frame
space-truss
material-point
fiber-section
rc-column
dynamic-frame
column-stability
pile-wave
solver-tuning
cohesive-crack
two-scales
fe2-column
discontinuous-galerkin
meshfree-solid
```
