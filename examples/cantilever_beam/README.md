# cantilever_beam

A cantilever of two-node Timoshenko beam elements under a transverse tip load, checked
against the closed-form tip deflection of Timoshenko beam theory.

## What it shows

- A frame mesh built in code: nodes on the x axis and two-node line cells
  (`mesh::Lagrange<3, 2>`), each with one Gauss-Legendre point (`gauss::Legendre<1>`).
- A linear elastic section law, `mat::ElasticSection3D`, from E, G, A, I_y, I_z, J and the
  shear correction factors, wrapped in a `Material` that takes its space from the law
  (`Material material{law}`).
- A `Model<elem::Beam<...>>` of beam elements (the frame element of the library, small
  rotations), clamped with `fix(bc::OnPlane{...})` and loaded at the tip with `add_load`.
- A linear static solve with `LinearAnalysis analysis{model}`, a direct LU factorization by
  default.
- Nodal displacements read back with `io::translation`.

## Problem

Units: m, MN, MPa.

| Quantity | Value |
|---|---|
| Span L | 3.0 m, along x, clamped at x = 0 |
| Section | solid rectangle, 0.30 m wide (y) and 0.50 m deep (z) |
| E, ν | 30 000 MPa, 0.2, so G = E / (2 (1 + ν)) = 12 500 MPa |
| Shear correction factor κ | 5/6 |
| Tip load P | 0.1 MN in +z, bending about the strong axis y |
| Mesh | 20 elements of length h = 0.15 m |

## Reference

Timoshenko beam theory adds the shear deformation of the section to the bending deflection
(Timoshenko and Gere, Mechanics of Materials; Timoshenko and Goodier, Theory of
Elasticity):

    w(x)  = P x² (3L − x) / (6 E I_y) + P x / (κ G A)
    δ     = w(L) = P L³ / (3 E I_y) + P L / (κ G A)
          = 9.600e-3 m (bending) + 0.192e-3 m (shear) = 9.792e-3 m

With one integration point per element the nodal deflections of the two-node element fall
short of w(x) by P x h² / (12 E I_y). At the tip that is 1 / (4 n²) of the bending part for
n elements, so the 20 elements give 9.786e-3 m, a relative error of 6.1e-4. The program
passes when the relative error is at most 1e-3.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_cantilever_beam
    ctest --test-dir build -R "^example.cantilever_beam$" --output-on-failure

CTest runs the program in `build/examples`. The executable `build/fall_n_example_cantilever_beam`
also runs on its own and writes its CSV to the working directory. It returns 0 when the check
passes and 1 otherwise.

Expected output:

    cantilever_beam: 20 two-node Timoshenko elements, L = 3 m, P = 0.1 MN
      tip deflection   9.786000e-03 m
      reference        9.792000e-03 m  (bending 9.600000e-03 m, shear 1.920000e-04 m)
      relative error   6.127e-04  (tolerance 1.0e-03)
      deflection along the axis in cantilever_beam.csv
      PASSED

## Output file

`cantilever_beam.csv` has one row per node, from the clamp to the tip (21 rows).

| Column | Meaning | Unit |
|---|---|---|
| `x_m` | position of the node on the axis, 0 at the clamp | m |
| `w_m` | computed deflection u_z of the node | m |
| `w_reference_m` | closed-form deflection w(x) | m |

## Runtime

About 0.4 s on one core (Release build).
