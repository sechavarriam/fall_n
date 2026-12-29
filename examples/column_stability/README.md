# column_stability

Buckling load of a slender column and its natural frequency under growing compression, checked
against the closed forms of Euler and of the vibrating beam under an axial force.

## What it shows

- `BucklingAnalysis buckling{model}` and `solve(1, combination)`: the factor that takes a load
  combination to buckling, with the model left as it was.
- A load case with a name, `model.load_case("axial")`, which a combination, a control law and
  `model.load_factor("axial")` refer to.
- `ModalAnalysis` with `set_stiffness(solve::Stiffness::tangent)`: the frequencies of the
  structure at its accepted state, after each step of a `NonlinearAnalysis`.
- `elem::Beam` with `kin::beam::Corotational`, whose tangent stiffness holds the axial force.

The program needs SLEPc. Without it CMake leaves it out.

## Problem

Units: m, MN, MPa, s.

| Quantity | Value |
|---|---|
| Height L | 4.0 m, clamped at the foot and free at the head |
| Section | solid rectangle, 0.20 m by 0.10 m |
| E, G | 200 000 MPa, E / 2.6 |
| Density | 7850 kg/m³ |
| Load | vertical at the head, up to 0.8 of the buckling load, in four steps |
| Mesh | 20 corotational beams |

## Reference

The buckling load is that of Euler, P_cr = π² E I / (4 L²) = 0.51404 MN.

The lateral vibration w(x) cos(ωt) under the load P obeys E I w'''' + P w'' = ω² ρ A w. With
p = P L²/(E I) and W = ω L² √(ρA/(E I)), the wave numbers of its solutions are

    a² = √(p²/4 + W²) + p/2,    b² = √(p²/4 + W²) − p/2

in cos(a x/L), sin(a x/L), cosh(b x/L) and sinh(b x/L). The foot has w = w' = 0, and the head
w'' = 0 and E I w''' + P w' = 0. The four conditions leave

    (b² cosh b + a² cos a) (a² b cosh b + b³ cos a)
        − (b² sinh b + a b sin a) (a² b sinh b − a b² sin a) = 0

Without load it is 1 + cosh a cos a = 0, whose first root gives W = 3.5160 and 5.096 Hz. At
P = P_cr the root is W = 0.

The model has shear flexibility and rotary inertia, which the reference leaves out. In this column
they lower the results by less than 0.1 %. The mesh raises the buckling load by 0.06 %. The
program passes when the buckling load and the five frequencies are within 0.5 % of the reference.

## How to run

From the root of the repository:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFALL_N_BUILD_EXAMPLES=ON -DBUILD_TESTING=ON
    cmake --build build --target fall_n_example_column_stability
    ctest --test-dir build -R "^example.column_stability$" --output-on-failure

It returns 0 when the checks pass and 1 otherwise.

Expected output:

    column_stability: clamped-free steel column, L = 4 m, 20 elements
      buckling load    5.143644e-01 MN, reference 5.140419e-01 MN, error +6.27e-04
       P/P_cr   f [Hz]     reference   error
       0.00     5.09576    5.09613     -7.31e-05
       0.20     4.59171    4.59171     +7.39e-07
       0.40     4.00770    4.00717     +1.33e-04
       0.60     3.29934    3.29796     +4.19e-04
       0.80     2.35356    2.35043     +1.33e-03
      tolerance 5e-03; frequencies in column_stability.csv
      PASSED

## Output file

`column_stability.csv` has one row per load (5 rows).

| Column | Meaning | Unit |
|---|---|---|
| `load_MN` | compression at the head | MN |
| `frequency_Hz` | first natural frequency of the model | Hz |
| `frequency_reference_Hz` | that of the closed form | Hz |

## Runtime

About 0.2 s on one core (Release build).
