# dynamic_frame

Free vibration of a one-bay, one-story portal frame of two-node Timoshenko beam elements,
checked against the period of its sway mode and the logarithmic decrement of its Rayleigh
damping. A short base excitation follows, reported but not checked.

## What it shows

- A plane frame built in code in 3D: nodes up two columns, two-node line cells
  (`mesh::Lagrange<3, 2>`) with one Gauss-Legendre point, and one more cell for the girder.
- Elements made one by one, `std::vector<elem::Beam<mat::Timoshenko3D, 3>>`, so that the
  columns and the girder take different `mat::ElasticSection3D` sections, and a model made from
  them, `Model model{domain, std::move(elements)}`.
- Mass from the density of one element: only the girder has a density (`set_density`), and
  `elem::Beam` gives it its consistent translational mass.
- Supports from node selectors: `fix(bc::OnPlane{...})` clamps the bases and
  `prescribe(bc::OnPlane{...}, 2)` holds the vertical translation of the two top joints.
- `DynamicAnalysis` with its default integrator (PETSc TSALPHA2 with spectral radius 1, the
  trapezoidal rule), initial velocities from a `bc::Pattern` (`add_initial_condition`),
  Rayleigh damping from `solve::Rayleigh::modal`, a uniform base excitation
  (`bc::UniformExcitation` through `add_excitation`), and a monitor callback that reads
  the accepted displacement of the model (`io::nodal_dof_value`) after every step.

## Problem

Units: m, MN, MPa, s. Masses are in MN·s²/m (1 MN·s²/m = 1000 t).

| Quantity | Value |
|---|---|
| Story height h, bay width L | 3.0 m, 5.0 m |
| Columns | solid square 0.40 m × 0.40 m: A = 0.16 m², I = 2.133e-3 m⁴, κ = 5/6 |
| Material | E = 30 000 MPa, ν = 0.2, so G = 12 500 MPa |
| Girder | the column section with E and G multiplied by 1000, a rigid girder |
| Story mass m | 50 t = 0.05 MN·s²/m, the density m / (A L) of the girder |
| Supports | bases clamped; vertical translation of the two top joints held, which makes the columns axially rigid |
| Mesh | 32 elements per column, one girder element |
| Initial state | undeformed, both top joints moving at v0 = 0.1 m/s along x |
| Damping | Rayleigh, ζ = 5 % with both target frequencies at ω |
| Time step | T / 200, five periods (1000 steps) per run |
| Base excitation | a_g(t) = 1.0 m/s² · sin(ω t) for three periods, then zero, with the damping |

## Reference

With a rigid girder and axially rigid columns, the first mode is the sway of the girder on
two fixed-guided columns (A. K. Chopra, *Dynamics of Structures*, chapters 1 and 2).
Timoshenko beam theory adds the shear flexibility of a column to its bending flexibility:

    k = 2 · 12 E I / (h³ (1 + Φ)),   Φ = 12 E I / (κ G A h²) = 0.0512
      = 54.118 MN/m
    T = 2π √(m / k) = 0.190983 s

For Φ → 0 this is the 24 E I / h³ of Euler-Bernoulli theory. Started from rest at u = 0 with
velocity v0, the drift is u(t) = (v0 / ω) sin(ω t). With a damping ratio ζ it is
u(t) = (v0 / ω_d) e^(−ζ ω t) sin(ω_d t), ω_d = ω √(1 − ζ²), and two successive peaks differ by
the factor e^δ, with the logarithmic decrement

    δ = 2π ζ / √(1 − ζ²) = 0.314553

The program measures the period from the zero crossings of the undamped drift, located by
linear interpolation between steps, T = 2 (t_last − t_first) / (N − 1). It measures the
decrement over the positive peaks of the damped drift, each the vertex of a parabola through
three samples, δ = ln(p_first / p_last) / (N − 1).

The model departs from the closed forms in known ways:

- The two-node element with one integration point makes a column stiffer: for a fixed-guided
  column of n elements its flexibility is h³ (1 + Φ − 1/n²) / (12 E I). With n = 32 the period
  is 4.65e-4 shorter.
- The girder is not perfectly rigid; it lengthens the period by about 8e-6.
- The trapezoidal rule lengthens the period by (ω Δt)² / 12 = 8.2e-5 (T. J. R. Hughes, *The
  Finite Element Method*, section 9.3) and, by the same amplification factor, lowers the
  decrement by (ω Δt)² / 6 = 1.6e-4, at 200 steps per period.
- The Rayleigh coefficients use the closed-form ω, 4.65e-4 below the frequency of the model.
  With both target frequencies at ω the damping ratio has its minimum there, so it changes the
  ratio of the model by only about 1e-7.

The measured errors are the sums of these gaps: −3.75e-4 on the period and −1.64e-4 on the
decrement. The program passes when the relative error is at most 1e-3 on the period and 5e-4
on the decrement.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_dynamic_frame
    ctest --test-dir build -R "^example.dynamic_frame$" --output-on-failure

CTest runs the program in `build/examples`. The executable `build/fall_n_example_dynamic_frame`
also runs on its own and writes its CSV to the working directory. It returns 0 when both checks
pass and 1 otherwise.

Expected output:

    dynamic_frame: portal frame, h = 3 m, L = 5 m, m = 50 t, k = 54.1180 MN/m, phi = 0.0512, 32 elements per column
      period          1.909110e-01 s, reference 1.909826e-01 s, error -3.75e-04 (tolerance 1e-03)
      log decrement   3.145010e-01, reference 3.145527e-01, error -1.64e-04 (tolerance 5e-04)
      base excitation peak drift 5.640e-03 m, drift ratio 1.88e-03 (not checked)
      time histories in dynamic_frame.csv
      PASSED

## Output file

`dynamic_frame.csv` has one row per time level of the three runs, from t = 0 to five periods
(1001 rows). The drift is the x translation of the left top joint relative to the base.

| Column | Meaning | Unit |
|---|---|---|
| `t_s` | time | s |
| `drift_undamped_m` | drift in the undamped free vibration | m |
| `drift_undamped_reference_m` | closed form (v0 / ω) sin(ω t) | m |
| `drift_damped_m` | drift in the free vibration with Rayleigh damping | m |
| `drift_damped_reference_m` | closed form (v0 / ω_d) e^(−ζ ω t) sin(ω_d t) | m |
| `ground_acceleration_m_s2` | ground acceleration a_g(t) of the base excitation | m/s² |
| `drift_excited_m` | drift under the base excitation, with the damping | m |

## Runtime

About 3 s on one core (Release build), for the three runs of 1000 steps each.
