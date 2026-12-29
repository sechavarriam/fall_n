# A stress wave in a pile, on one rank or on several

This tutorial walks through `examples/pile_wave/main.cpp`. The program follows the wave that a
hammer blow sends down a pile. It uses the explicit analysis, a mesh of spectral cells, a load with
a history of its own, and a domain that divides itself between the MPI ranks of the run.

The program works in m, MN, MPa and s.

## The problem

A concrete pile stands on rigid rock and receives a blow on its head.

| Quantity | Value |
|---|---|
| Length $L$, section | 20 m, 0.40 m by 0.40 m |
| $E$, $\nu$, $\rho$ | 30 000 MPa, 0 and 2400 kg/m³ |
| Force of the hammer | $P(t) = P_0 \sin^2(\pi t / T)$, $P_0 = 1$ MN, $T = 4$ ms |
| Mesh | 10 cells of degree 4 along the pile |

The compression travels at $c = \sqrt{E/\rho} = 3536$ m/s and reaches the toe after 5.66 ms. The
rock does not move, so the wave comes back as a compression and the force on the rock is
$2 P(t - L/c)$, twice that of the hammer. At the free head the wave returns after $2L/c$ and lifts
it. With $I(t)$ the impulse of the hammer up to $t$, the settlement of the head is

$$
u(t) = \frac{I(t) - 2\, I(t - 2L/c)}{\rho c A}, \qquad t < 4L/c .
$$

With $\nu = 0$ the solid pile follows this one-dimensional solution, by d'Alembert, exactly.

## Mesh

```{literalinclude} ../../examples/pile_wave/main.cpp
:language: cpp
:start-at: // Every rank describes the whole pile
:end-before: 'Model model{domain'
:dedent: 4
```

`Cell` is `mesh::Spectral<3, 5, 5, 5>`, a hexahedron with five nodes per axis. It has its nodes at the Gauss–Lobatto points and its integration points
at the nodes. The mass matrix is then diagonal as it is, and an explicit step divides by it. A
wave crosses a cell of high degree with much less dispersion than a chain of linear cells with
the same number of nodes {cite:p}`KomatitschTromp1999_SpectralElement`.

The last argument is the communicator of the domain. With `PETSC_COMM_WORLD` each rank keeps a part
of the cells. Without it the domain lives on one rank.

## The blow

```{literalinclude} ../../examples/pile_wave/main.cpp
:language: cpp
:start-at: // The nodal forces of a unit push
:end-before: 'ExplicitAnalysis analysis{model};'
:dedent: 4
```

`apply_surface_traction` gives the consistent nodal forces of a push of 1 MN, and
`reference_force` writes them on the unknowns. The callable of `set_force_function` adds the force
at each time. A pattern with nodal loads and histories, `bc::Pattern`, is the other way to write an
action in time.

## Time integration

```{literalinclude} ../../examples/pile_wave/main.cpp
:language: cpp
:start-at: 'ExplicitAnalysis analysis{model};'
:end-before: // Every rank has the same readings
:dedent: 4
```

The central-difference method is stable below a step that `critical_time_step()` estimates. The
program takes 80 % of it. No system is solved, so a step costs one evaluation of the internal force.

The monitor runs after every step. `io::translation` and `io::reaction` give every rank the reading
of the whole model, whichever rank has the node. All the ranks must make these calls, and the monitor
does because it runs on all of them.

## Several ranks

```bash
mpiexec -n 4 build-release/fall_n_example_pile_wave
```

Only the first rank prints and writes the file. {doc}`../guides/ranks` explains what a program has
to respect to run on several ranks.

## Build and run

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_pile_wave
ctest --test-dir build-release -R "^example.pile_wave$" --output-on-failure
```

```text
pile_wave: concrete pile, L = 20 m, 10 spectral cells of degree 4
  wave speed       3535.5 m/s, 5.657 ms from the head to the toe
  head             1.4731e-03 m by the blow, largest error 1.9e-04 of it
  force on rock    2.00058 MN, reference 2.00000 MN, error +2.9e-04
  tolerance 2e-03; settlement of the head in pile_wave.csv
  PASSED
```

`pile_wave.csv` has one row per step, with the force of the hammer, the settlement of the head and
its reference.

:::{dropdown} Full listing of `examples/pile_wave/main.cpp`
```{literalinclude} ../../examples/pile_wave/main.cpp
:language: cpp
```
:::
