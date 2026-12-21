# rc_column_cyclic

A reinforced-concrete cantilever column of fiber-section beam elements under a constant axial
load and a cyclic lateral drift at the top, solved with Newton's method under displacement
control. The program checks the initial stiffness, the convergence of every step, the
strength at 2 % drift and the stability of the hysteresis.

## What it shows

- The reference column of the library, `rc::reference_column`, turned into an `rc::ColumnSpec`
  with `rc::column_spec`.
- Its nonlinear fiber section, `rc::make_section`: Kent–Park concrete, confined in the core,
  and Menegotto–Pinto bars. Its elastic counterpart, `rc::make_elastic_section`, gives the
  reference bending stiffness.
- Four-node Timoshenko elements, `elem::TimoshenkoBeam<4>`, on `mesh::Lagrange<3, 4>` cells
  with three Gauss–Lobatto sections each (`gauss::Lobatto<3>`), so a section sits at the base.
- Two incremental runs of one analysis: the axial load under the default load control, then,
  from that equilibrium (`solve::Start::converged`), a control law written as a lambda
  (`solve::make_control`) that holds the load and drives the top displacement through the
  protocol `bc::cyclic_displacement`, with two cycles per drift level.
- `NonlinearAnalysis` stepped one step at a time (`begin_incremental`, `step`) and its
  `report()`, which tells a converged step from one accepted on a small residual.
- Results read back with `io::translation` and `io::reaction`.

## Problem

Units: m, MN, MPa. The CSV and the summary give millimeters and kilonewtons.

The specimen values are those documented for `rc::reference_column` (the default values of
`rc::ReferenceColumn` in `include/fall_n/rc/ColumnSpec.hh`). That column is a
representative column defined by the library, not a tested specimen from the literature. The
material laws follow Kent and Park (1971) for the concrete, with the confinement factor of
Scott, Park and Priestley (1982), and Menegotto and Pinto (1973) for the steel.

| Quantity | Value |
|---|---|
| Height L | 3.2 m, along z, clamped at z = 0 |
| Section | 0.25 m × 0.25 m, eight 16 mm bars (corners and mid-sides), 30 mm from each face to the bar centers |
| Concrete | f'c = 30 MPa, E_c = 1000 f'c = 30 000 MPa, f_t = 0.02 f'c with softening; core confined by ties at 80 mm, ρ_s = 0.015, f_yh = 420 MPa (K = 1.21) |
| Steel | E_s = 200 000 MPa, f_y = 420 MPa, hardening ratio b = 0.01 |
| Fibers | 84 concrete fibers and 8 bars per section |
| Axial load P | 0.10 f'c A_g = 187.5 kN, applied in a first run of 4 steps and then held |
| Protocol | `bc::cyclic_displacement`, two cycles 0 → +A → −A → 0 at drifts 0.25, 0.5, 1 and 2 % (A = 8, 16, 32, 64 mm), 16 steps per segment (A/16 from and to 0, A/8 from +A to −A), 384 lateral steps |
| Mesh | 4 elements of 4 nodes, 12 sections; small rotations, so no P-Δ effect |
| Solver | Newton with backtracking line search and a direct LU solve, up to 4 bisection levels per step |

The base shear is the reaction along x at the top node, which holds the prescribed drift,
read with `io::reaction`. No other lateral force acts, so equilibrium makes it the shear at the
base.

## Checks and reference values

The program returns 1 when any of the four checks fails.

**1. Initial stiffness.** The secant stiffness of the first lateral step (0.5 mm, before any
fiber cracks) must be within 5 % of the cantilever stiffness 3 EI / L³. EI is EI_y = Σ E_f A_f z_f²
of the elastic section `rc::make_elastic_section`, with the 92 fibers of the nonlinear section,
E_c for every concrete fiber and E_s for every bar: EI = 11.78 MN·m², so 3 EI / L³ = 1.0785 MN/m.
The model gives 1.0538 MN/m, a ratio of 0.977. The difference has two known parts: the shear
flexibility L / (κ G A) of the Timoshenko element (−0.5 %), and the tangent of the concrete
already compressed by P, which is below E_c on the Kent–Park parabola (about −1.8 %).

**2. Convergence.** Every step must end with SNES converged (`report().converged` and not
`report().by_residual`). The default solver profile has no small-residual acceptance, so no
step can pass without converging.

**3. Strength at 2 % drift.** The base shear at the first +2 % peak must lie between the
first-yield shear V_y = M_y / L and 1.5 V_n with V_n = M_n / L. Both moments come from the
section data by hand, with P = 187.5 kN, bar rows of 603 mm² at 30 mm and at 220 mm from the
compression face and 402 mm² at mid-depth (bar area 201.1 mm²), and moments taken about
mid-depth. As in the fiber section, the concrete area is not reduced by the bars.

- First yield: strains linear over the depth, ε_y = f_y / E_s = 0.0021 at the tension bars,
  elastic steel, and the Kent–Park parabola σ = f'c (2η − η²), η = ε / 0.002, without
  confinement or tension. For a top strain ratio η_t the concrete resultant is C = α f'c b c with
  α = η_t − η_t²/3, at γ c from the compression face with γ = 1 − (2η_t/3 − η_t²/4) / α.
  Equilibrium C + Σ A_i E_s ε_i = P gives c = 89.8 mm, η_t = 0.724, α = 0.550, γ = 0.360,
  C = 370.1 kN, and bar forces +116.4, −45.7 and −253.3 kN.
  M_y = 370.1 × 0.0927 + 116.4 × 0.095 + 253.3 × 0.095 = 69.4 kN·m, so **V_y = 21.7 kN**.
- Nominal capacity (ACI 318-19, rectangular stress block): ε_cu = 0.003, 0.85 f'c over
  a = β₁ c with β₁ = 0.85 − 0.05 (30 − 28)/7 = 0.836, elastic-perfectly plastic steel.
  Equilibrium gives c = 73.8 mm, a = 61.7 mm, C = 393.3 kN, and bar forces +214.8, −167.3 and
  −253.3 kN. M_n = 393.3 × 0.0942 + 214.8 × 0.095 + 253.3 × 0.095 = 81.5 kN·m, so
  **V_n = 25.5 kN** and 1.5 V_n = 38.2 kN.

The lower bound holds because 2 % drift (64 mm) is past first yield: the yield curvature
ε_y / (d − c) = 0.0161 1/m gives a yield displacement of at most about φ_y L² / 3 = 55 mm. The
upper bound leaves room for what the hand values leave out, the confined core and the strain
hardening of the steel. The model gives 24.3 kN.

**4. Stable hysteresis.** At each drift level, the largest |V| of the second cycle must be
within 15 % of that of the first. The model gives ratios 1.000, 1.000, 1.000 and 0.980.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_rc_column_cyclic
    ctest --test-dir build -R "^example.rc_column_cyclic$" --output-on-failure

CTest runs the program in `build/examples`. The executable
`build/fall_n_example_rc_column_cyclic` also runs on its own and writes its CSV to the working
directory. It returns 0 when every check passes and 1 otherwise.

Expected output:

    rc_column_cyclic: L = 3.2 m, P = 187.5 kN, 4 four-node fiber elements, 4 preload and 384 lateral steps
      initial stiffness 1.0538 MN/m, 3 EI/L^3 = 1.0785 MN/m, ratio 0.977 (5 %)
      every step converged, 1133 Newton iterations
      shear at the first +2 % peak 24.31 kN, bounds 21.70 and 38.25 kN
      cycle 2 / cycle 1 peak shear, 0.25 to 2 %: [1.000, 1.000, 1.000, 0.980] (15 %)
      hysteresis in rc_column_cyclic.csv
      PASSED

## Output file

`rc_column_cyclic.csv` has one row per lateral step, from step 0, the state after the axial
load, to step 384 (385 rows).

| Column | Meaning | Unit |
|---|---|---|
| `step` | lateral step, 0 after the axial preload | - |
| `drift_pct` | drift 100 u / L of the top node | % |
| `top_displacement_mm` | lateral displacement u_x of the top node | mm |
| `base_shear_kN` | base shear, positive along +x | kN |
| `converged` | 1 when the step converged, 0 for a failed step (the run stops there) | - |

A failed step has no state of its own, so its row gives the target displacement and a shear
of 0.

`examples/plot_hysteresis.py` draws the base shear against the drift of the converged steps
with matplotlib, for example from the build directory:

    py -3.12 ../examples/plot_hysteresis.py examples/rc_column_cyclic.csv --out hysteresis.png

## Runtime

About 3 s on one core (Release build), up to 8 s on a loaded machine.

## References

- Kent, D. C. and Park, R. (1971). Flexural members with confined concrete. Journal of the
  Structural Division, 97(ST7), 1969–1990.
- Scott, B. D., Park, R. and Priestley, M. J. N. (1982). Stress-strain behavior of concrete
  confined by overlapping hoops at low and high strain rates. ACI Journal, 79(1), 13–27.
- Menegotto, M. and Pinto, P. E. (1973). Method of analysis for cyclically loaded R.C. plane
  frames including changes in geometry and non-elastic behaviour of elements under combined
  normal force and bending. IABSE Symposium, Lisbon.
- ACI Committee 318 (2019). Building Code Requirements for Structural Concrete (ACI 318-19).
  American Concrete Institute.
