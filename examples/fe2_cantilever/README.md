# fe2_cantilever

The smallest two-scale (FE²) analysis of fall_n: an elastic beam cantilever whose section
response at two sites comes from a local continuum model. The example runs it one-way and
two-way.

## What it shows

- A macro cantilever of two-node Timoshenko beam elements (`elem::Beam`, one section point
  per element, at mid-span) with an elastic section. The model stores the beams by value,
  built from the domain and the section material like any other model, and
  `fe2::BeamBridge bridge{model}`, which takes its beam type from the model, reads and writes
  their sections.
- Downscaling: `fe2::BeamBridge::extract_ends` reads the end sections of a beam element, and
  `fe2::Coordinator` builds a hexahedral prism on that element. `fe2::ContinuumLocal` moves
  both end faces of the prism as rigid planes and solves it.
- Homogenization: the reactions of face B give the section forces, and static condensation of
  the prism stiffness onto the face motions gives the 6 × 6 section tangent.
  `fe2::ConjugateLocal` with `Station::midspan` carries both from face B to mid-span, where
  the macro element has its section point.
- `fe2::CoupledModel sites{bridge, std::move(locals)}` pairs each site with its local model.
  `fe2::Analysis`, built from the macro `NonlinearAnalysis`, the sites and its
  `fe2::AnalysisOptions`, runs the load steps with `SerialExecutor`, first one-way
  (`Coupling::one_way`: a macro step, then the local solves, and nothing returns to the macro
  scale), then two-way (`Coupling::two_way`: a staggered iteration until the macro and local
  forces agree within the tolerances `rtol`).

## Problem

Units: m, MN, MPa.

| Quantity | Value |
|---|---|
| Span L | 3.0 m along x, clamped at x = 0, 8 elements of 0.375 m |
| Section | 0.30 m wide (local z) × 0.50 m high (local y) |
| Material | E = 30 000 MPa, ν = 0 (G = 15 000 MPa), κ = 5/6 |
| Tip force | F_x = 0.5 MN, F_y = 0.05 MN, F_z = 0.02 MN, in two equal load steps |
| Sites | section points of element 0 (at the clamp) and element 4 |
| Local model | prism of the element, 2 × 2 × 4 hex27, isotropic linear elastic |

## Reference

1. Section stiffness. The homogenized tangent must give EA = E A, EI_y = E I_y and
   EI_z = E I_z within 1 %, 2 % and 2 %. The faces of the prism are rigid, so every face node
   takes the displacement of the plane end section of the beam. With ν = 0, uniform stretch
   and pure bending are exact solutions of 3D elasticity in which the section does not deform
   in its own plane. The rigid faces therefore do not restrain them, and quadratic hexahedra
   contain these fields exactly. The program gets the three stiffnesses to round-off. With
   ν > 0 the faces would hold back the Poisson contraction and stiffen the prism.
2. Equilibrium between scales. In both runs, N, M_y and M_z of each local model must match
   the macro section forces at its site within 1 %.
3. Tip deflection. In the two-way run the tip deflections along y and z must match the
   Timoshenko cantilever

       δ = P L³ / (3 E I) + P L / (κ G A)

   within 2 %, with (P, I) = (F_y, I_z) and (F_z, I_y): δ_y = 4.880e-3 m, δ_z = 5.365e-3 m.

The cantilever is statically determinate, so its section forces follow from equilibrium
alone. Because the homogenized EA and EI equal those of the beam, the curvatures are the same
in both runs as well, and the CSV rows of the two runs agree. The two runs differ only in the
shear strain of the two coupled elements. The prism resists a transverse motion of face B by
shear and by bending in double curvature, so the shear term of its tangent is smaller than
κ G A. The two-way run gives that term to the macro section, which raises the tip deflections
by less than 0.1 %, toward δ. The beam alone falls short of δ by 1/(4 n²) of the bending part
(about 0.38 % of δ for n = 8), and the two-way result lies 0.31 % below δ. Shear forces are
not compared: for the same reason, the shear force of the prism differs from the macro one
in the one-way run.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_fe2_cantilever
    ctest --test-dir build -R "^example.fe2_cantilever$" --output-on-failure

CTest runs the program in `build/examples`. The executable also runs on its own and writes
its CSV to the working directory. It returns 0 when every check passes and 1 otherwise.

Expected output:

    fe2_cantilever: L = 3 m, 8 beam elements, prisms of 2 x 2 x 4 hex27 at elements 0 and 4
      one_way  step 1: 1 staggered iteration(s)
      one_way  step 2: 1 staggered iteration(s)
      two_way  step 1: 1 staggered iteration(s)
      two_way  step 2: 1 staggered iteration(s)
      tip u_y: one-scale beam 4.861250e-03 m, two-way 4.864688e-03 m, closed form 4.880000e-03 m
      tip u_z: one-scale beam 5.344500e-03 m, two-way 5.349367e-03 m, closed form 5.365333e-03 m
      relative errors: EA 9.5e-15, EI_y 1.5e-14, EI_z 6.2e-15 (1e-2, 2e-2, 2e-2); N, M_y, M_z 1.7e-13 (1e-2); tip 3.1e-03 (2e-2)
      results per step and site in fe2_cantilever.csv
      PASSED

`fe2::ContinuumLocal` also logs the first ramp of each prism through `util::log` at the debug
level, which the default level (warning) hides; `fall_n::util::set_level(fall_n::util::Level::debug)`
in `main` shows those lines on std::cerr.

Each two-way step converges in one staggered iteration. The predictor of a step is the local
law of the last accepted state, and in the elastic case that law is already the fixed point.

## Output file

`fe2_cantilever.csv` has one row per run, load step and site (8 rows).

| Column | Meaning | Unit |
|---|---|---|
| `run` | `one_way` or `two_way` | - |
| `step` | load step, 1 or 2 | - |
| `site` | index of the site, 0 or 1 | - |
| `element` | macro element of the site | - |
| `x_m` | position of the site on the axis | m |
| `eps` | macro axial strain at the site | - |
| `kappa_y_1pm`, `kappa_z_1pm` | macro curvatures about local y and z | 1/m |
| `N_MN`, `My_MNm`, `Mz_MNm` | homogenized section forces of the local model | MN, MN m |
| `N_macro_MN`, `My_macro_MNm`, `Mz_macro_MNm` | macro section forces at the site | MN, MN m |
| `EA_MN` | homogenized axial stiffness | MN |
| `EIy_MNm2`, `EIz_MNm2` | homogenized bending stiffness about local y and z | MN m² |

## Runtime

About 2.5 s on one core (Release build); CTest reports about 4 s.
