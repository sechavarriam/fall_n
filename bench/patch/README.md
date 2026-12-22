# patch: solid patch test of MacNeal and Harder

The patch test of the solid elements on the distorted mesh of MacNeal and Harder (1985).
Each element family must reproduce a linear
displacement field exactly: at every node and, through the constant strain and stress of
the field, at every integration point.

## Problem

The unit cube [0, 1]³ is cut into seven hexahedra: an inner one through eight interior
nodes and six that join each face of the inner one to the facing face of the cube. The
interior nodes are those of MacNeal and Harder (Table 1):

| node | x | y | z |
|---|---|---|---|
| 1 | 0.249 | 0.342 | 0.192 |
| 2 | 0.826 | 0.288 | 0.288 |
| 3 | 0.850 | 0.649 | 0.263 |
| 4 | 0.273 | 0.750 | 0.230 |
| 5 | 0.320 | 0.186 | 0.643 |
| 6 | 0.677 | 0.305 | 0.683 |
| 7 | 0.788 | 0.693 | 0.644 |
| 8 | 0.165 | 0.745 | 0.702 |

The material is linear elastic with E = 1.0e6 and ν = 0.25. Every node on a face of the
cube carries the field of MacNeal and Harder,

    u_x = 1e-3 (2x + y + z) / 2,   u_y = 1e-3 (x + 2y + z) / 2,   u_z = 1e-3 (x + y + 2z) / 2,

and `LinearAnalysis` solves for the other nodes. The program runs five families:

| family | mesh | nodes |
|---|---|---|
| Hex8 | the seven hexahedra | 16 |
| Hex20 | the same cells, with straight edges | 48 |
| Hex27 | the same cells, with straight edges and face and body centers at the means of their corners | 79 |
| Tet4 | 168 tetrahedra: each face of a hexahedron split into four triangles through its center, each triangle joined to the center of the body | 47 |
| Tet10 | the same tetrahedra with the midpoints of their edges | 273 |

The faces of the seven cells are not planar. The two cells of an inner face use the same
center node, so the split into tetrahedra is conforming, and the program checks that the
volumes of the 168 tetrahedra add up to that of the cube.

## Reference

The field is linear, so every family whose space contains the linear functions reproduces
it, whatever the distortion of the cells. The exact strain and stress are constant, as
MacNeal and Harder give them:

    ε_xx = ε_yy = ε_zz = γ_yz = γ_xz = γ_xy = 1e-3,
    σ_xx = σ_yy = σ_zz = 2000,   τ_yz = τ_xz = τ_xy = 400.

`reference.csv` holds these values in the Voigt order of fall_n, one row per component,
with the columns `component`, `strain` and `stress`. They are the published values; the
program compares the strain and stress of every integration point with them and the nodal
displacements with the field above. No value of `reference.csv` comes from a run of the
program.

Source: R. H. MacNeal and R. L. Harder, A proposed standard set of problems to test finite
element accuracy, Finite Elements in Analysis and Design 1 (1985) 3–20,
doi:10.1016/0168-874X(85)90003-4, the entry `MacNealHarder1985_StandardProblems` of
`docs/references.bib`.

## Tolerance

The errors are relative to the largest component of their quantity.

- Nodal displacement, 1e-10. The field lies in every discrete space, so the only error is
  the rounding of the assembly and of the direct LU solve of a small, well-conditioned
  system.
- Strain and stress at the integration points, 1e-9. They difference nodal values over
  cells whose shortest edge is about 0.1, which multiplies the rounding of the nodal values
  by up to a decade.

The program reports errors between 1e-16 and 1e-13.

## Running it

The benchmarks are built when `FALL_N_BUILD_BENCH` is on, which is the default when fall_n
is the top-level project. CTest runs the program with the path of `reference.csv`:

```
cmake --build build --target fall_n_bench_patch
ctest --test-dir build -R "^bench.patch$" --output-on-failure
```

Run by hand, the program takes the path of `reference.csv` as its only argument and reads
`reference.csv` in the working directory without one. It prints the table below and PASSED
or FAILED, writes `patch.csv` in the working directory (`build/bench` under CTest) and
returns 0 when every error is within its tolerance and 1 otherwise. It takes about 0.2 s.

```
  family cells nodes points  nodal error strain error stress error
  Hex8       7    16     56     3.25e-16     5.64e-15     3.18e-15
  Hex20      7    48    189     3.47e-15     1.21e-13     2.65e-14
  Hex27      7    79    189     1.73e-15     3.71e-14     2.27e-14
  Tet4     168    47    672     5.42e-16     1.13e-14     5.57e-15
  Tet10    168   273    672     4.77e-15     8.93e-14     3.83e-14
```

The last digits depend on the compiler and the linear algebra library.

## Output: patch.csv

One row per family.

| column | meaning |
|---|---|
| `family` | `hex8`, `hex20`, `hex27`, `tet4` or `tet10` |
| `num_cells`, `num_nodes`, `num_points` | cells, nodes and integration points of the mesh |
| `nodal_error` | largest nodal error off the faces of the cube, relative to the largest nodal displacement |
| `strain_error` | largest strain error at the integration points, relative to 1e-3 |
| `stress_error` | largest stress error at the integration points, relative to 2000 |

The shells and beams have their own patch tests in `tests/elem/patch.cpp`.
