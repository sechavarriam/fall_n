# Buckling and frequencies of a column

This tutorial walks through `examples/column_stability/main.cpp`. The program finds the buckling
load of a column, compresses the column up to 80 % of it, and follows its first natural frequency
on the way down. It uses three analyses over one model: `BucklingAnalysis`, `NonlinearAnalysis` and
`ModalAnalysis`. It needs SLEPc ({doc}`../guides/install`).

The program works in m, MN, MPa and s.

## The problem

A slender steel column is clamped at its foot and free at its head, where a vertical load $P$ of
constant direction compresses it.

| Quantity | Value |
|---|---|
| Height $L$ | 4.0 m |
| Section | solid rectangle, 0.20 m by 0.10 m, which sways about its weak axis |
| $E$, $\rho$ | 200 000 MPa and 7850 kg/m³ |
| Mesh | 20 two-node corotational beams |

The column buckles at the load of Euler, $P_{cr} = \pi^2 E I / (4 L^2) = 0.514$ MN. Its lateral
vibration $w(x) \cos \omega t$ under the load obeys

$$
E I\, w'''' + P\, w'' = \omega^2 \rho A\, w,
$$

with $w = w' = 0$ at the foot and $w'' = 0$, $E I\, w''' + P w' = 0$ at the head. The first
frequency is 5.10 Hz without load. It falls as the load grows, with $\omega^2$ close to a straight
line in $P$, and reaches zero at $P_{cr}$. A frequency that is measured on a structure therefore
says how far it is from buckling.

```{literalinclude} ../../examples/column_stability/main.cpp
:language: cpp
:start-at: /// Determinant of the end conditions
:end-before: // Builds and solves the model
```

## The model

```{literalinclude} ../../examples/column_stability/main.cpp
:language: cpp
:start-at: /// Beam that follows the rotation
:end-before: /// Determinant of the end conditions
```

`kin::beam::Corotational` makes the tangent stiffness hold the axial force. With
`kin::beam::SmallRotation` the tangent would be the one of the unloaded column at every step, and
the frequency would not change.

```{literalinclude} ../../examples/column_stability/main.cpp
:language: cpp
:start-at: 'Model<Column> model{domain, section};'
:end-before: // The load case is 1 MN
:dedent: 4
```

The density gives the mass of the modes. The load goes in a case with a name, so that each analysis
can say how much of it acts.

## The buckling load

```{literalinclude} ../../examples/column_stability/main.cpp
:language: cpp
:start-at: 'BucklingAnalysis buckling{model};'
:end-before: 'const double euler'
:dedent: 4
```

`solve(n, combination)` finds the $n$ smallest factors that take the combination to buckling. It
solves the combination, forms the geometric stiffness of its stresses and solves the eigenproblem.
The accepted state of the model does not change.

## The frequencies under load

```{literalinclude} ../../examples/column_stability/main.cpp
:language: cpp
:start-at: // The stiffness of the modes is the tangent
:end-before: 'if (!csv)'
:dedent: 4
```

`set_stiffness(solve::Stiffness::tangent)` takes the stiffness at the accepted state. The nonlinear
analysis loads the column in four steps, and after each one `modal.solve(1)` finds the frequency
again. `solve::LoadControl` with a combination grows that load case alone.

{doc}`../explanation/solvers` describes the two eigenvalue analyses, their options and their limits.
A real column has imperfections and yields, so it fails below $P_{cr}$.

## Build and run

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_column_stability
ctest --test-dir build-release -R "^example.column_stability$" --output-on-failure
```

```text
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
```

`column_stability.csv` has one row per load, with the frequency and its reference.

:::{dropdown} Full listing of `examples/column_stability/main.cpp`
```{literalinclude} ../../examples/column_stability/main.cpp
:language: cpp
```
:::
