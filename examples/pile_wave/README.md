# pile_wave

Stress wave of a hammer blow in a concrete pile on rock, by explicit dynamics on spectral cells,
checked against the solution of d'Alembert. The program runs on one MPI rank or on several.

## What it shows

- `mesh::make_box<Cell>(spec, comm)` with `mesh::Spectral<3, 5, 5, 5>`: a mesh of cells with their nodes and
  their integration points at the Gauss–Lobatto points, divided between the ranks of the
  communicator.
- `ExplicitAnalysis` with the diagonal mass of those cells, and `critical_time_step()`, the
  estimate of its stability bound.
- `Model::set_force_function`, a load with a history written as a callable.
- `io::translation` and `io::reaction` inside a monitor. Every rank gets the reading of the whole
  model.

## Problem

Units: m, MN, MPa, s.

| Quantity | Value |
|---|---|
| Length L, section | 20 m, 0.40 m by 0.40 m |
| E, ν, density | 30 000 MPa, 0, 2400 kg/m³ |
| Hammer | P(t) = P₀ sin²(π t/T), P₀ = 1 MN, T = 4 ms |
| Mesh | 10 cells of degree 4 along the pile, 1025 nodes |
| Duration | 3.5 L/c, before the second reflection reaches the head |

## Reference

The wave travels at c = √(E/ρ) = 3535.5 m/s, 5.657 ms from the head to the toe. With
I(t) the integral of P from 0 to t, the settlement of the head and the force on the rock are

    u(t) = [I(t) − 2 I(t − 2 L/c)] / (ρ c A)        for t < 4 L/c
    F(t) = 2 P(t − L/c)                             for t < 3 L/c

The blow moves the head down by P₀ T / (2 ρ c A), and the wave that returns moves it up by twice
as much. With ν = 0 the solid follows these formulas exactly. The program passes when the largest
error of the settlement, over the movement of the blow, and the error of the largest force on the
rock are at most 2·10⁻³.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_pile_wave
    ctest --test-dir build -R "^example.pile_wave$" --output-on-failure

On several ranks:

    mpiexec -n 4 build/fall_n_example_pile_wave

Every rank returns 0 when the checks pass and 1 otherwise. The first one prints and writes the file.

Expected output:

    pile_wave: concrete pile, L = 20 m, 10 spectral cells of degree 4
      wave speed       3535.5 m/s, 5.657 ms from the head to the toe
      head             1.4731e-03 m by the blow, largest error 1.9e-04 of it
      force on rock    2.00058 MN, reference 2.00000 MN, error +2.9e-04
      tolerance 2e-03; settlement of the head in pile_wave.csv
      PASSED

## Output file

`pile_wave.csv` has one row per step.

| Column | Meaning | Unit |
|---|---|---|
| `t_s` | time | s |
| `force_MN` | force of the hammer | MN |
| `settlement_m` | settlement of the head, positive downwards | m |
| `settlement_reference_m` | that of the closed form | m |

## Runtime

About 9 s on one core (Release build).
