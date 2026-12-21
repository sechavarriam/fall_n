# xfem_notched_beam: three-point bending of a notched beam with a cohesive crack

A plain-concrete beam with a central notch is bent in three points under displacement
control. One cohesive crack plane runs through the ligament above the notch, modeled with
the XFEM solid `xfem::Continuum` (small strain) and the cohesive law of `xfem` with linear softening.
The program checks the energy balance of the run at every step: the work of the load
equals the energy stored in the beam plus the energy dissipated by the cohesive law.

Units: m, MN, MPa. The summary and the CSV give mm, kN and J.

## What it shows

- A Hex8 mesh built in code with `Domain::add_node` and `Domain::add_cell`, with the cells
  of the notch left out.
- `xfem::Continuum<mat::Solid3D>` elements built from a cell, a material, an
  `xfem::PlaneLevelSet` and `xfem::CohesiveParameters`, in a `Model` of pre-built elements.
  Every element gets the plane; only the cells that it cuts enrich their nodes with a
  shifted Heaviside jump.
- `solve::DisplacementControl` on four nodes at once and `NonlinearAnalysis` stepped one
  step at a time (`begin_incremental`, `step`, `report`).
- Results read back with `io::reaction` for the load on the plate, and from the elements:
  `gather` and `internal_force` for the stored energy, `crack_records` for the jump at every
  crack point, `cut_report` for the crack area.

## Problem

The dimensions and the concrete are those usually taken for the notched beam tested by
Petersson (1981). The program does not compare its load with his measurements: the mesh is
coarse and the softening is linear, not the two-line curve of concrete.

| Quantity | Value |
|---|---|
| Beam | span S = 2.0 m (also the length), depth D = 0.2 m, thickness b = 0.05 m |
| Notch | depth a0 = 0.1 m at midspan, one cell (24.7 mm) wide; ligament b (D − a0) = 50 cm² |
| Concrete | linear elastic, E = 30 000 MPa, ν = 0.2 |
| Cohesive law | f_t = 3.33 MPa, G_f = 124 N/m, linear softening to zero at δ_f = 2 G_f / f_t = 74.5 µm; K_n = K_s = K_c = 10⁸ MPa/m, so the peak is at δ0 = f_t / K_n = 0.033 µm; consistent tangent |
| Mesh | 81 × 8 × 1 Hex8 cells of 24.7 × 25 × 50 mm without the 4 cells of the notch: 644 cells, 4 of them cut by the plane x = S/2 |
| Supports | u_y = 0 along both bottom end edges, u_x = 0 along the one at x = 0, u_z = 0 at one corner |
| Load | the four top nodes of the central column (a plate 24.7 mm wide) move down to δ = 1 mm in 100 steps of 10 µm |
| Solver | Newton with backtracking line search and a direct LU solve, up to 4 bisections per step |

The load P is the downward force that the elements need at the plate nodes to hold the
prescribed deflection δ.

## Check and reference

The program returns 1 unless every step converges and the energy balance holds at every
step.

**Energy balance.** At step n the external work is the trapezoidal sum of the
load–deflection curve,

    W_n = Σ_{i ≤ n} (P_i + P_{i−1}) (δ_i − δ_{i−1}) / 2,

and it must equal U_n + Γ_n, both computed from the converged state alone:

- U = ½ uᵀ f_int(u), summed over the elements, is the stored energy. The bulk is linear
  elastic, and the cohesive law is secant-elastic at its history (a damaged spring in
  tension, a penalty spring in contact), so ½ uᵀ f_int is the elastic energy of the bulk
  plus that of the crack.
- Γ = Σ_q A_q Γ(κ_q) is the energy dissipated by the law. κ_q is the largest effective
  opening √(⟨δ_n⟩² + |δ_t|²) that crack point q has reached at the converged steps, from the
  jump that `crack_records` gives. A_q is the area of the point: the plane cuts each ligament
  cell in a rectangle, which the element splits from its center into four triangles of
  equal area with three points each, so A_q is the cut area of the cell over 12. Per unit
  area the law has dissipated the work of its envelope up to κ less the energy κ t(κ) / 2
  that an unloading along the secant returns. With t(κ) = f_t (δ_f − κ) / (δ_f − δ0) on the
  softening branch this is

      Γ(κ) = f_t δ0 / 2 + ∫_δ0^κ t ds − κ t(κ) / 2 = G_f (κ − δ0) / (δ_f − δ0),

  zero below δ0 and G_f beyond δ_f.

**Tolerance.** U and Γ depend on the converged state alone, so the gap W − U − Γ is the
error of the trapezoidal sum. The residual that Newton leaves, of the order of 10⁻¹⁵ MN,
adds nothing visible. On a step of length h the trapezoidal rule errs by at most h² V / 8,
where V is the variation of the slope P' within the step, so it integrates a straight piece
of the curve exactly. Each sampled slope s_i = ΔP / Δδ is a mean of P' over its step, so where P' is
monotone over three steps, V ≤ |s_i − s_{i−1}| + |s_{i+1} − s_i|. The tolerance of step n
is the sum of these bounds up to n plus 10⁻⁹ W_n for round-off, which leaves about
10⁻¹² W in the elastic steps.

The discrete model is piecewise linear: the jump has no slip, by symmetry, and every crack
point follows a straight branch of its law (elastic, softening, unloading along the
secant, contact or fully open). The curve is therefore made of straight pieces, with a kink
whenever a point changes branch, and only the steps with a kink add to W − U − Γ. The
program gets a largest |W − U − Γ| of 1.0 × 10⁻⁴ J, about 2 × 10⁻⁴ of W, and at most 0.447
of the tolerance. With steps of 5 µm the gap falls to 1.4 × 10⁻⁵ J (0.65 of its tolerance),
with steps of 20 µm it is 2.2 × 10⁻⁴ J (0.39).

**Other results, not checked.** The peak load is 0.889 kN at δ = 0.54 mm. At δ = 1 mm the
load is 0.130 kN and Γ = 0.453 J, 73 % of G_f b (D − a0) = 0.620 J. The top of the ligament
is still in compression, so the crack has not separated the beam, and the dissipated energy
cannot yet be compared with G_f times the ligament area. The crack area that the four cut
cells report adds up to b (D − a0) = 50 cm².

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_xfem_notched_beam
    ctest --test-dir build -R "^example.xfem_notched_beam$" --output-on-failure

CTest runs the program in `build/examples`. The executable
`build/fall_n_example_xfem_notched_beam` also runs on its own and writes its CSV to the
working directory. It returns 0 when every check passes and 1 otherwise.

Expected output:

    xfem_notched_beam: 644 Hex8 cells, 4 cut by the crack plane over 50.00 cm^2 = b (D - a0); 100 of 100 steps converged, 139 Newton iterations
      peak load 0.8890 kN; at 1.00 mm: P = 0.1297 kN, W = 0.517705 J, U = 0.064833 J, Gamma = 0.452942 J = 73.1 % of G_f b (D - a0)
      energy balance: largest |W - U - Gamma| = 1.02e-04 J, at most 0.447 of the trapezoidal error bound (limit 1)
      wrote xfem_notched_beam.csv
    PASSED

## Output file

`xfem_notched_beam.csv` has one row per step, from step 0, the unloaded beam, to step 100
(101 rows).

| Column | Meaning | Unit |
|---|---|---|
| `step` | step number, 0 before the load | - |
| `deflection_mm` | deflection δ of the loading plate, positive downward | mm |
| `load_kN` | load P on the plate, positive downward | kN |
| `work_J` | external work W, trapezoidal sum of P over δ | J |
| `stored_J` | stored energy U = ½ uᵀ f_int(u) of the bulk and the crack | J |
| `dissipated_J` | energy Γ dissipated by the cohesive law | J |
| `tolerance_J` | tolerance of the balance \|W − U − Γ\| at this step | J |

## Runtime

About 15 to 20 s on one core (Release build): 139 Newton iterations, each with an assembly of
the tangent and an LU factorization for about 4 500 unknowns.

## References

- Hillerborg, A., Modéer, M. and Petersson, P. E. (1976). Analysis of crack formation and
  crack growth in concrete by means of fracture mechanics and finite elements. Cement and
  Concrete Research, 6(6), 773–782.
- Wells, G. N. and Sluys, L. J. (2001). A new method for modelling cohesive cracks using
  finite elements. International Journal for Numerical Methods in Engineering, 50(12),
  2667–2682.
- Petersson, P. E. (1981). Crack growth and development of fracture zones in plain concrete
  and similar materials. Report TVBM-1006, Division of Building Materials, Lund Institute of
  Technology, Lund, Sweden.
