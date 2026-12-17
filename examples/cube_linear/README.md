# cube_linear: uniaxial tension of an elastic block

The smallest complete linear analysis with fall_n. The program builds a 1 m cube of
4 x 4 x 4 Hex8 cells in code (`mesh::make_box`), gives it an isotropic linear elastic
material, fixes it on three symmetry planes, loads one face with a uniform traction,
solves `K u = f` once (`LinearAnalysis`, direct LU by default) and compares every nodal
displacement with the exact solution.

Units: m, MN, MPa.

## Problem and reference

The block occupies [0, W] x [0, H] x [0, L] with W = H = L = 1 m, E = 200000 MPa and
ν = 0.3. A uniform traction σ = 100 MPa acts along +z on the face z = L. The faces x = 0,
y = 0 and z = 0 are symmetry planes: each holds only the displacement normal to it, so the
block contracts freely in the lateral directions.

The exact solution is a uniform uniaxial stress σ_zz = σ, with the displacement field

    u_x = −ν σ x / E,    u_y = −ν σ y / E,    u_z = σ z / E.

At the corner (W, H, L) this gives u_z = σ L / E = 5.0e-4 m and u_x = u_y = −ν σ W / E =
−1.5e-4 m. The field is linear in x, y and z, so the trilinear Hex8 cells reproduce it
exactly, and the discrete solution differs from it only by round-off. The check passes
when the largest nodal error, over every node and component, divided by σ L / E is at most
1e-8; the program reports about 3e-15.

## Running it

Configure with `-DFALL_N_BUILD_EXAMPLES=ON`, then build and run through CTest:

```
cmake --build build --target fall_n_example_cube_linear
ctest --test-dir build -R "^example.cube_linear$" --output-on-failure
```

The program prints the corner displacement against the exact values, the relative error
and PASSED or FAILED, and returns 0 when the check passes and 1 otherwise. It writes
`cube_linear.csv` in its working directory (`build/examples` under CTest).

Runtime: about 0.2 s on one core. The first run after a build can take a few seconds more
while the system loads the PETSc and VTK libraries.

## Output: cube_linear.csv

One row per node of the loaded face z = L (25 nodes).

| column                         | meaning                         | unit |
|--------------------------------|---------------------------------|------|
| `node`                         | node id                         | -    |
| `x`, `y`, `z`                  | node coordinates                | m    |
| `ux`, `uy`, `uz`               | computed displacement           | m    |
| `ux_exact`, `uy_exact`, `uz_exact` | exact displacement          | m    |
