# mms: manufactured solution for 3D elasticity

Order of convergence in the mesh size h of the Hex8, Hex20 and Hex27 elements for a
manufactured solution of 3D linear elasticity on graded meshes of the unit cube, by the
method of manufactured solutions of Roache (2002).

## Problem

The manufactured field is

    u = (x³ − 3 x y²,  y³ − 3 x² y,  0).

Its components are harmonic and its divergence is zero, so it satisfies Navier's equations
μ ∇²u + (λ + μ) ∇(∇·u) = 0 for every λ and μ: the body force of the manufactured solution
is zero, and the program solves the regular problem without a source term. The material is
linear elastic with E = 1000 and ν = 0.3, a value that does not enter the exact solution.

`mesh::make_box` builds the cube [0, 1]³ with n × n × n cells, with the corner levels along
x and y given by the exponential maps

    x(s) = (e^(b s) − 1) / (e^b − 1),   s = i / n,   b = 0.5 along x and −0.4 along y,

and uniform levels along z. The cell sizes vary by factors of 1.65 and 1.49 across the cube,
so no two neighboring cells are equal and the superconvergence of uniform grids, which makes
Hex8 exact at the nodes for this field, stays out. Every cell remains a box, so the three
families keep the quadratic polynomials and the a priori estimates apply. The refinements
are nested: n = 2, 4, 8 and 16 for Hex8, n = 2, 4 and 8 for Hex20 and Hex27. The field is
prescribed at every node on a face of the cube, and `LinearAnalysis` solves for the others.

The program measures

- the L2 error ‖u_h − u‖ over the cube,
- the H1 seminorm error ‖∇u_h − ∇u‖ over the cube,

with a 4-point Gauss rule per direction, exact for these polynomial degrees on boxes, and the
observed order p = log(e_coarse / e_fine) / log 2 between successive meshes.

## Reference

Orders. Elements of degree k converge at the order k + 1 in L2 and k in H1 (Ciarlet 1978,
Section 3.2): 2 and 1 for Hex8, 3 and 2 for Hex20 and Hex27. The finest pair of meshes of
each family must show these orders within ±0.15.

Errors, in `reference.csv` (columns `family`, `n`, `l2_error`, `h1_error`, `source`):

- `closed_form`, Hex20 and Hex27. On boxes the quadratic interpolation of this field leaves
  only b(x) = x³ − I₂x³ in u_x and b(y) in u_y, since x y² and x² y lie in both quadratic
  spaces. On a cell of length h along x, b = (h/2)³ (t³ − t) with t in [−1, 1], whose mean
  square is (h/2)⁶ · 8/105 and whose derivative has the mean square (h/2)⁴ · 4/5. The error
  of the interpolant is orthogonal to every test function in the energy product, so the
  finite element solution is the interpolant and its errors are
  ‖e‖² = Σ |K| ((h_x/2)⁶ + (h_y/2)⁶) · 8/105 and |e|₁² = Σ |K| ((h_x/2)⁴ + (h_y/2)⁴) · 4/5,
  summed over the cells K of the graded mesh. The values in the file are these sums,
  evaluated in double precision. The two families share them.
- `recorded`, Hex8. No closed form exists on graded meshes. These are the errors that this
  program recorded on Windows with GCC 15 and PETSc 3.24 in a Release build; they guard the
  constant of the error as the orders guard its rate.

Sources: P. J. Roache, Code verification by the method of manufactured solutions, Journal of
Fluids Engineering 124 (2002) 4–10, doi:10.1115/1.1436090, and P. G. Ciarlet, The Finite
Element Method for Elliptic Problems, North-Holland, 1978, the entries
`Roache2002_ManufacturedSolutions` and `Ciarlet1978_EllipticFEM` of `docs/references.bib`.

## Tolerance

- Closed-form errors, relative 1e-10. The solution is the interpolant, so only rounding
  remains, about 1e-16 / h³ relative to the L2 error; the program reports at most a few
  times 1e-13.
- Recorded errors, relative 1e-6. Another compiler or linear algebra library changes the
  nodal values only by rounding, orders of magnitude below the bound, which still catches
  any change of the element or of the quadrature.
- Observed orders on the finest pair, ±0.15 around the asymptotic order.

## Running it

The benchmarks are built when `FALL_N_BUILD_BENCH` is on, which is the default when fall_n
is the top-level project. CTest runs the program with the path of `reference.csv`:

```
cmake --build build --target fall_n_bench_mms
ctest --test-dir build -R "^bench.mms$" --output-on-failure
```

Run by hand, the program takes the path of `reference.csv` as its only argument and reads
`reference.csv` in the working directory without one. It prints the table below and PASSED
or FAILED, writes `mms.csv` in the working directory (`build/bench` under CTest) and returns
0 when every check passes and 1 otherwise. It takes about 8 s on one core, most of it in the
Hex8 mesh with n = 16.

```
  family   n    L2 error  order    H1 error  order  reference   difference
  Hex8     2  7.7774e-02      -  1.0288e+00      -  recorded       1.4e-11
  Hex8     4  2.0253e-02  1.941  5.1578e-01  0.996  recorded       7.8e-12
  Hex8     8  5.1261e-03  1.982  2.5808e-01  0.999  recorded       1.6e-11
  Hex8    16  1.2856e-03  1.995  1.2907e-01  1.000  recorded       2.5e-11
  Hex20    2  6.8807e-03      -  8.3958e-02      -  closed_form    5.9e-15
  Hex20    4  8.8893e-04  2.952  2.1325e-02  1.977  closed_form    7.3e-14
  Hex20    8  1.1206e-04  2.988  5.3526e-03  1.994  closed_form    3.0e-13
  Hex27    2  6.8807e-03      -  8.3958e-02      -  closed_form    4.0e-15
  Hex27    4  8.8893e-04  2.952  2.1325e-02  1.977  closed_form    2.9e-14
  Hex27    8  1.1206e-04  2.988  5.3526e-03  1.994  closed_form    4.0e-14
```

`difference` is the larger relative difference of the two errors from `reference.csv`. The
recorded errors keep eleven significant digits, which sets the differences of the Hex8 rows.

## Output: mms.csv

One row per family and mesh.

| column | meaning |
|---|---|
| `family` | `hex8`, `hex20` or `hex27` |
| `n` | cells per side |
| `l2_error`, `h1_error` | L2 and H1 seminorm errors |
| `l2_order`, `h1_order` | observed orders against the previous mesh, empty on the coarsest |
| `l2_reference`, `h1_reference` | the errors of `reference.csv` |
| `source` | `closed_form` or `recorded` |

`tests/solve/mms.cpp` runs the same meshes and also checks that Hex20 and Hex27 reproduce a
quadratic field and that Hex8 is exact at the nodes of a uniform grid.
