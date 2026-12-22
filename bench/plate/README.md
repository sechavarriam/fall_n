# plate: simply supported square plate against the Navier series

Center deflection of a simply supported square plate under uniform pressure, computed with
the MITC4 and MITC9 shells on refined meshes and compared with the Navier series of plate
theory.

## Problem

A square plate of side a = 1 and thickness t = a / 100 is made of a linear elastic material
with E = 1.0e6 and ν = 0.3, so D = E t³ / (12 (1 − ν²)). It carries a uniform pressure q = 1
and is simply supported on its four edges: the deflection w and the rotation about the edge
normal vanish there (hard support), and the in-plane displacements are held on the edges to
remove the in-plane rigid motion, which does not couple with bending in a flat plate. The
consistent nodal forces of the pressure come from `bc::apply_traction`. The program solves
the plate with `LinearAnalysis` on N × N meshes, N = 4, 8 and 16, of MITC4 and of MITC9
elements, and reads the deflection of the center node.

## Reference

Kirchhoff plate theory gives the center deflection as a Navier double series (Timoshenko
and Woinowsky-Krieger 1959, Chapter 5):

    w_K = α q a⁴ / D,   α = 16/π⁶ Σ s / (m n (m² + n²)²),

over odd m and n, with s = (−1)^((m + n)/2 − 1) the sign of the mode (m, n) at the center.
The MITC shells are Reissner–Mindlin elements; under hard simple support they converge to
the Navier solution of first-order shear theory (Reddy 2007, Chapter 10), which adds a shear
part:

    w_M = w_K + β q a² / (κ G t),   β = 16/π⁴ Σ s / (m n (m² + n²)),   κ = 5/6.

`reference.csv` holds the partial sums of the two series over odd m and n up to the last
term, columns `last_term`, `alpha` and `beta`:

| last term | α | β |
|---|---|---|
| 1 | 0.004160645893183 | 0.082127858037475 |
| 3 | 0.004055402669219 | 0.072191401139114 |
| 9 | 0.004062468152495 | 0.073795377860581 |
| 19 | 0.004062348736793 | 0.073655588986202 |
| 99 | 0.004062352659371 | 0.073671224557900 |
| 199 | 0.004062352660634 | 0.073671337170995 |
| 999 | 0.004062352660675 | 0.073671353152531 |
| 1999 | 0.004062352660675 | 0.073671353265390 |

They were computed in double precision by a short script with the same loop as
`navier_center`, and the program sums the series again and compares. The terms
of α fall as k⁻⁶, so its last row is converged to all printed digits; those of β alternate
in sign and fall as k⁻⁴, so its last row is converged to about 1e-9 of its value, on a part that is
itself 0.05 % of the deflection. The last row gives the reference: α = 0.00406235 rounds to
the coefficient 0.00406 that Timoshenko and Woinowsky-Krieger tabulate for b / a = 1
(Table 8), which the program also checks, and w_K = 4.43609e-2, w_M = 4.43839e-2.

Sources: S. P. Timoshenko and S. Woinowsky-Krieger, Theory of Plates and Shells, 2nd ed.,
McGraw-Hill, 1959, and J. N. Reddy, Theory and Analysis of Elastic Plates and Shells, 2nd
ed., CRC Press, 2007, the entries `TimoshenkoWoinowsky1959_PlatesShells` and
`Reddy2007_PlatesShells` of `docs/references.bib`.

## Tolerance

- Partial sums, relative 1e-10: the summation order is fixed, and the rounding of up to a
  million terms stays below a million times the unit roundoff.
- α against the table, half a unit in its last digit, 0.5e-5.
- Deflection against w_K, relative 5 % on the 4 × 4 and 8 × 8 meshes and 1 % on the
  16 × 16 mesh. At a / t = 100 the shear part is 0.05 %, so the plate is thin and Kirchhoff
  theory applies. Two to four elements per half span of a MITC mesh are a few percent off;
  an element that locked in shear would be stiffer by a factor of order (h / t)², about 600
  on the coarsest mesh, and would miss by orders of magnitude.
- The error against w_M, the limit of the discretization, must fall at every refinement.

## Running it

The benchmarks are built when `FALL_N_BUILD_BENCH` is on, which is the default when fall_n
is the top-level project. CTest runs the program with the path of `reference.csv`:

```
cmake --build build --target fall_n_bench_plate
ctest --test-dir build -R "^bench.plate$" --output-on-failure
```

Run by hand, the program takes the path of `reference.csv` as its only argument and reads
`reference.csv` in the working directory without one. It prints the series, the table below
and PASSED or FAILED, writes `plate.csv` in the working directory (`build/bench` under CTest)
and returns 0 when every check passes and 1 otherwise. It takes about 0.5 s.

```
  element    mesh    w / w_K |w - w_M|/w_M tolerance
  MITC4       4x4   0.977561     2.295e-02        5%
  MITC4       8x8   0.995372     5.143e-03        5%
  MITC4     16x16   0.999254     1.263e-03        1%
  MITC9       4x4   1.002169     1.650e-03        5%
  MITC9       8x8   1.000615     9.717e-05        5%
  MITC9     16x16   1.000524     5.980e-06        1%
```

MITC4 approaches w_M from below at about the second order in h, and MITC9 faster; on the
finest MITC9 mesh the ratio to w_K is the ratio w_M / w_K = 1.000518 to within 6e-6.

## Output: plate.csv

One row per element and mesh.

| column | meaning |
|---|---|
| `element` | `mitc4` or `mitc9` |
| `cells_per_side` | N of the N × N mesh |
| `ratio_kirchhoff` | center deflection over w_K |
| `error_mindlin` | \|w − w_M\| / w_M |
| `tolerance` | bound on \|w / w_K − 1\| |

`tests/elem/plate.cpp` runs the same plate with MITC16 as well, checks the mirror symmetry
of the deflection and checks a 4 × 4 mesh at a / t = 10000, where a locking element fails.
