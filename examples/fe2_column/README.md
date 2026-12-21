# fe2_column

A two-scale (FE²) analysis of a reinforced-concrete cantilever column. The column is a line of
beam elements, and the section response of its base element comes from a local continuum model
of that column segment, with concrete and bars. The column carries a constant axial load and
then a lateral drift that grows to 1 %, and the two scales are coupled two-way at every step.

## What it shows

- The macro column: eight two-node Timoshenko beams (`elem::Beam`, one section point at
  mid-length) of the reference column of the library, `rc::reference_column`. The seven upper
  elements keep the elastic fiber section of the column, `rc::make_elastic_section`.
- The local model of the base element. `fe2::BeamBridge::extract_ends` reads the end sections
  of the element and `fe2::Coordinator` builds a block on it with the section of the column and
  its eight bars (`fe2::LocalSpec::bars`, placed by `rc::place_bars`). `fe2::ContinuumLocal`,
  built from f'c, fills the block with Ko–Bathe concrete and Menegotto–Pinto bars tied to the
  hexahedra. Both end faces move as the rigid end sections of the beam. The reactions of face B
  give the section forces and the condensed stiffness gives the 6 × 6 section tangent, which
  `fe2::ConjugateLocal` with `Station::midspan` carries to the section point of the element.
- `fe2::Analysis` in `Coupling::two_way`. Each macro step is a staggered iteration: the macro
  solve with the injected section law, then the local solve at the macro state reached, until the
  macro and local section forces agree within `rtol.force` and the tangents within
  `rtol.tangent`. `report()` gives the stop reason and the staggered iterations of the step.
- A control law written as a lambda (`solve::make_control`) that applies the axial load and then
  drives the top displacement. The same law drives the two-scale run and the single-scale run.
- `mat::ElasticSection3D::set_matrix`, which turns the 6 × 6 homogenized tangent of the local
  model into a beam section for the single-scale reference run.

## Problem

Units: m, MN, MPa. The summary and the CSV give mm and kN.

| Quantity | Value |
|---|---|
| Column | `rc::reference_column`: 3.2 m along z, clamped at z = 0, 0.25 m × 0.25 m, eight 16 mm bars with centers 30 mm from the faces, f'c = 30 MPa |
| Macro mesh | 8 two-node Timoshenko beams of 0.4 m, one section point each, small rotations |
| Upper elements | elastic fiber section of the column, E_c = 30 000 MPa and E_s = 200 000 MPa |
| Local model | the base element, 0.25 m × 0.25 m × 0.4 m, 2 × 2 × 2 hex27; Ko–Bathe concrete for f'c = 30 MPa (initial E = 28 500 MPa, ν = 0.07, f_t = 2.9 MPa, crack band 200 mm); eight 3-node Menegotto–Pinto bars, f_y = 420 MPa, b = 0.01 |
| Local solve | Newton (PETSc SNES), converged when the residual has fallen to 10⁻³ of its initial value; a failed step is retried in sub-steps |
| Coupling | two-way, at most 20 staggered iterations, force tolerance 10⁻³, tangent tolerance 10⁻² |
| Axial load P | 0.10 f'c A_g = 187.5 kN, in 2 steps, then held |
| Drift | along x, from 0 to 1 % (32 mm) in 40 steps of 0.025 % |

The base shear is the reaction along x at the top node, which holds the prescribed drift,
read with `io::reaction`. No other lateral force acts, so equilibrium makes it the shear at the
base.

## Checks

The program returns 1 when a step does not converge or check 1 fails.

**1. Before the first crack.** The reference is an independent single-scale run of the same
column under the same loads. Its base element has an elastic section whose 6 × 6 matrix is D_P,
the homogenized tangent of the local model at the end of the axial load:
EA = 2044.7 MN and EI_y = 11.149 MN·m². The other elements keep the elastic fiber section
(EI_y = 11.78 MN·m²). The comparison runs over the lateral steps before the first crack of the
local model (every crack counts, whatever its opening).

The two runs do not agree to round-off, because the Ko–Bathe concrete is not linear before it
cracks: its secant bulk and shear moduli fall as the octahedral stresses grow (Ko and Bathe,
2026). Under P alone, EI_y of the local tangent falls from 11.36 MN·m² at P/2 to 11.15 MN·m², and
before the first crack it moves away from that value by up to 3.7 % (column `EIy_MNm2` of the
CSV). The program bounds the gap |V − V_ref| / V_ref by

    f δ + 10⁻³ + 10⁻³

- δ is the largest change |EI_y / EI_y,P − 1| of the local tangent since P. For a monotone path
  the secant bending stiffness of the base element lies between the tangents met, so it changes
  by at most δ.
- f = 0.343 is the share of the top drift due to the curvature of the base element. With one
  section point per element, at x_i, the moment there is V (L − x_i), so element i adds
  V (L − x_i)² L_e / EI_i to the drift. f is the term of the base element over the sum, and a
  change δ of its stiffness changes the base shear by f δ to first order. The shear flexibility,
  under 1 % of the drift, is left out.
- The first 10⁻³ is the local solve, which stops when its residual has fallen to 10⁻³ of its
  initial value and so leaves about that fraction of the force increment of the step in the
  local forces. The second 10⁻³ is the two-way loop, which accepts macro section forces within
  10⁻³ of the local ones.

| Drift | V | V_ref | EI_y of the local tangent | Gap | Bound |
|---|---|---|---|---|---|
| 0.025 % | 0.846 kN | 0.846 kN | 11.188 MN·m² | 1.04 × 10⁻³ | 3.20 × 10⁻³ |
| 0.050 % | 1.690 kN | 1.691 kN | 11.123 MN·m² | 3.6 × 10⁻⁴ | 3.20 × 10⁻³ |
| 0.075 % | 2.532 kN | 2.537 kN | 11.054 MN·m² | 1.85 × 10⁻³ | 4.92 × 10⁻³ |
| 0.100 % | 3.372 kN | 3.382 kN | 10.983 MN·m² | 3.05 × 10⁻³ | 7.11 × 10⁻³ |
| 0.125 % | 4.209 kN | 4.228 kN | 10.910 MN·m² | 4.34 × 10⁻³ | 9.35 × 10⁻³ |
| 0.150 % | 5.045 kN | 5.073 kN | 10.836 MN·m² | 5.65 × 10⁻³ | 1.16 × 10⁻² |
| 0.175 % | 5.877 kN | 5.919 kN | 10.741 MN·m² | 6.99 × 10⁻³ | 1.45 × 10⁻² |

The gap stays below half its bound at every step. A homogenized tangent off by a constant
factor, such as the element length of 0.4 m (×0.4 or ×2.5), would move the base shear of the
reference by more than 25 %, far above the bound.

**2. Convergence of the two-way loop.** Every step must end with the stop reason `converged`:
the force residual between the macro and local section forces at most 10⁻³ and the tangent
residual at most 10⁻², within 20 staggered iterations. A step accepted by a fallback regime
does not count. The steps before the first crack take 2 iterations, the cracking steps up to 8,
and the largest force residual at acceptance is 3.0 × 10⁻⁴. A few steps take 1 iteration: the
law of the last accepted step, which predicts the step, already meets both tolerances.

## Results

The first crack opens at 0.2 % drift (V = 6.56 kN). Past it the base element softens: at 1 %
drift the local tangent has EI_y = 4.51 MN·m², 40 % of EI_y,P, 144 material points have cracked,
and the base shear is 21.99 kN against 33.82 kN of the elastic single-scale column. The same
settings carry the run to 2 % drift, where the curve has flattened (28.1 kN), in about 48 s;
the example stops at 1 % to keep the run short. With the local solve converged to 10⁻⁴ instead
of 10⁻³ the base shear at 1 % drift changes by 0.01 %, but one cracking step needs sub-steps
and the run takes about twice as long.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_fe2_column
    ctest --test-dir build -R "^example.fe2_column$" --output-on-failure

CTest runs the program in `build/examples`. The executable also runs on its own and writes its
CSV to the working directory. It returns 0 when every check passes and 1 otherwise.

Expected output:

    fe2_column: L = 3.2 m, P = 187.5 kN, 8 beam elements, base element from a 2 x 2 x 2 hex27 block with 8 bars
      D_P: EA = 2044.7 MN, EI_y = 11.149 MN m^2; base element share of the drift f = 0.343
      check 1: 7 steps before the first crack, largest gap / bound 0.49
               at 0.175 % drift: base shear 5.877 kN, single-scale 5.919 kN, gap 6.99e-03, bound 1.45e-02
      check 2: staggered iterations per step [2, 2, 2, 2, 2, 2, 2, 2, 2, 5, 8, 4, 5, 5, 3, 2, 2, 2, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 3, 3, 2, 3, 2, 2, 2, 2, 2, 2, 2, 2]
               largest force residual 3.0e-04 (tolerance 1e-03)
      at 1.00 % drift: base shear 21.99 kN, single-scale 33.82 kN, local EI_y 4.51 MN m^2, 144 cracked points
      results per step in fe2_column.csv
      PASSED

## Output file

`fe2_column.csv` has one row per step, the two steps of the axial load included (42 rows).

| Column | Meaning | Unit |
|---|---|---|
| `step` | step, 1 and 2 for the axial load | - |
| `drift_pct` | drift 100 u_x / L of the top node | % |
| `top_displacement_mm` | lateral displacement u_x of the top node | mm |
| `base_shear_kN` | base shear of the two-scale model, positive along +x | kN |
| `reference_shear_kN` | base shear of the single-scale run with D_P at the base | kN |
| `EIy_MNm2` | EI_y = D(1,1) of the homogenized tangent of the local model | MN·m² |
| `iterations` | staggered iterations of the two-way loop | - |
| `force_residual` | force residual of the loop when the step was accepted | - |
| `cracked_points` | cracked material points of the local model | - |

## Runtime

About 20 to 30 s on one core (Release build), most of it in the cracking steps; CTest reports
up to 40 s on a loaded machine.

## References

- Ko, Y. and Bathe, K.-J. (2026). A new concrete material model embedded in finite element
  procedures. Computers & Structures, 321, 108079. doi:10.1016/j.compstruc.2025.108079
- Menegotto, M. and Pinto, P. E. (1973). Method of analysis for cyclically loaded R.C. plane
  frames including changes in geometry and non-elastic behaviour of elements under combined
  normal force and bending. IABSE Symposium, Lisbon.
- Feyel, F. and Chaboche, J.-L. (2000). FE² multiscale approach for modelling the
  elastoviscoplastic behaviour of long fibre SiC/Ti composite materials. Computer Methods in
  Applied Mechanics and Engineering, 183(3–4), 309–330. doi:10.1016/S0045-7825(99)00224-8
