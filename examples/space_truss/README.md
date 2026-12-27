# space_truss

A shallow space truss of three bars under a load at its apex, followed with the corotational
bar up to nine tenths of its limit load and checked against the closed form.

## What it shows

- A truss mesh built in code: nodes in space and two-node line cells (`mesh::Lagrange<3, 2>`).
- A model of bars built from its domain, a uniaxial material and the area of the bars,
  `Model<Bar> model{domain, steel, A}`.
- The kinematic formulation of the bar as a template argument:
  `elem::Truss<3, 2, kin::truss::Corotational>` follows the motion exactly, and `elem::Truss<3>`
  keeps the small strain on the reference geometry.
- A nonlinear analysis under load control, stepped one step at a time with `begin_incremental`
  and `step`.
- Nodal displacements read back with `io::translation`.

## Problem

Units: m, MN, MPa.

| Quantity | Value |
|---|---|
| Supports | three, on a circle of radius r = 2.0 m in the plane z = 0, 120° apart |
| Apex | on the axis, at height h = 0.4 m |
| Bars | three, from each support to the apex, of length L = √(r² + h²) = 2.0396 m |
| E, A | 200 000 MPa and 5·10⁻⁴ m², so E A = 100 MN |
| Load | P downward at the apex, 0.9 of the limit load, in 10 equal steps |

## Reference

By symmetry the apex descends along the axis by v and every bar shortens from L to l. With the
engineering strain of the corotational bar, (l − L)/L, and a linear elastic steel
(Crisfield, Non-linear Finite Element Analysis of Solids and Structures, vol. 1):

    l(v) = √(r² + (h − v)²)
    P(v) = 3 E A (L − l)/L · (h − v)/l

P grows with v up to the limit load, 0.4441 MN at v = 0.1706 m, where the truss snaps through.
The program finds that maximum by golden-section search and the descent under each load by
bisection on the rising branch. The small-strain bar keeps the stiffness of the reference
geometry, 3 E A h²/L³ = 5.657 MN/m, and gives a descent proportional to the load.

The program passes when the descent of the corotational model is within 10⁻⁵ h of the closed
form at every step.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_space_truss
    ctest --test-dir build -R "^example.space_truss$" --output-on-failure

CTest runs the program in `build/examples`. The executable `build/fall_n_example_space_truss`
also runs on its own and writes its CSV to the working directory. It returns 0 when the check
passes and 1 otherwise.

Expected output (the largest gap is rounding and changes with the platform):

    space_truss: three bars, r = 2 m, h = 0.4 m, E A = 100 MN
      limit load             4.440776e-01 MN at a descent of 1.705711e-01 m
      applied load           3.996699e-01 MN in 10 steps
      descent, corotational  1.131161e-01 m
      descent, closed form   1.131161e-01 m
      descent, small strain  7.064805e-02 m
      largest gap            7.484e-11 h  (tolerance 1.0e-05)
      load and descents in space_truss.csv
      PASSED

At the applied load the truss has descended 0.113 m, 60 % more than the 0.071 m of the
small-strain bars.

## Output file

`space_truss.csv` has one row per load step (10 rows).

| Column | Meaning | Unit |
|---|---|---|
| `load_MN` | load at the apex after the step | MN |
| `descent_m` | descent of the apex with corotational bars | m |
| `descent_reference_m` | descent of the closed form under that load | m |
| `descent_small_strain_m` | descent of the apex with small-strain bars | m |

## Runtime

About 0.1 s on one core (Release build).
