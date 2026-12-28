# Dynamics: a portal frame in free vibration

This tutorial walks through `examples/dynamic_frame/main.cpp`. The program builds a one-bay,
one-story portal frame of two-node Timoshenko beams, puts the story mass on the girder and
integrates the equation of motion in time three times: in free vibration from an initial velocity
without damping, in free vibration with Rayleigh damping, and under a short base excitation with
the same damping. It measures the period of the sway mode in the first run and the logarithmic
decrement in the second, and compares both with the closed forms of a single-degree-of-freedom
oscillator. The third run is reported and not checked. The program builds on the frame model of
{doc}`the frame tutorial <frame>` and adds what a dynamic analysis needs, a mass, a damping model,
initial conditions, a ground acceleration and a time span.

The program works in m, MN, MPa and s. Masses are then in MN·s²/m, and 1 MN·s²/m is 1000 t.

## The problem

Two columns of height $h$, clamped at the base, carry a girder that holds the story mass $m$. The
girder has the section of the columns with $E$ and $G$ multiplied by 1000, and the vertical
translation of the two top joints is held, which makes the columns axially rigid. The first mode
is then the sway of the girder on two fixed-guided columns (Chopra, *Dynamics of Structures*,
chapters 1 and 2).

| Quantity | Value |
|---|---|
| Story height $h$, bay width $L$ | 3.0 m along $z$, 5.0 m along $x$ |
| Columns | solid square 0.40 m × 0.40 m, $A = 0.16$ m², $I = 2.133 \times 10^{-3}$ m⁴ about both axes, shear correction factor $\kappa = 5/6$ |
| Material | $E = 30\,000$ MPa, $\nu = 0.2$, so $G = 12\,500$ MPa |
| Girder | the column section with $E$ and $G$ multiplied by 1000 |
| Story mass $m$ | 50 t = 0.05 MN·s²/m, the density $m / (A L)$ of the girder |
| Supports | bases clamped, vertical translation of the two top joints held |
| Mesh | 32 elements per column and one girder element, one Gauss point each |
| Initial state | undeformed, both top joints moving at $v_0 = 0.1$ m/s along $x$ |
| Damping | Rayleigh, $\zeta = 5\,\%$ with both target frequencies at $\omega$ |
| Time step | $T / 200$, five periods (1000 steps) per run |
| Base excitation | $a_g(t) = 1.0\ \mathrm{m/s^2} \cdot \sin(\omega t)$ for three periods, then zero |

Timoshenko beam theory adds the shear flexibility of a column to its bending flexibility
{cite:p}`Timoshenko1921`. The lateral stiffness of the story, the circular frequency and the
period of the sway mode are

$$
k = \frac{2 \cdot 12\,E I}{h^3 (1 + \Phi)}, \qquad \Phi = \frac{12\,E I}{\kappa G A h^2}, \qquad
\omega = \sqrt{\frac{k}{m}}, \qquad T = \frac{2\pi}{\omega},
$$

which give $\Phi = 0.0512$, $k = 54.118$ MN/m and $T = 0.190983$ s. For $\Phi \to 0$, $k$ becomes
the $24 E I / h^3$ of Euler–Bernoulli theory. Started from rest at $u = 0$ with the velocity $v_0$,
the undamped drift is $u(t) = (v_0 / \omega) \sin \omega t$. With a damping ratio $\zeta$ it is

$$
u(t) = \frac{v_0}{\omega_d}\,e^{-\zeta \omega t} \sin \omega_d t, \qquad
\omega_d = \omega \sqrt{1 - \zeta^2},
$$

and two successive peaks differ by the factor $e^{\delta}$, with the logarithmic decrement

$$
\delta = \frac{2 \pi \zeta}{\sqrt{1 - \zeta^2}} = 0.314553 .
$$

The model departs from these closed forms in four ways, which the README of the example
quantifies.

- The two-node element with one integration point makes a column stiffer. For a fixed-guided
  column of $n$ elements its flexibility is $h^3 (1 + \Phi - 1/n^2) / (12 E I)$, so with $n = 32$
  the period is $4.65 \times 10^{-4}$ shorter.
- The girder is not rigid, which lengthens the period by about $8 \times 10^{-6}$.
- The trapezoidal rule lengthens the period by $(\omega\,\Delta t)^2 / 12 = 8.2 \times 10^{-5}$
  and lowers the decrement by $(\omega\,\Delta t)^2 / 6 = 1.6 \times 10^{-4}$ at 200 steps per
  period {cite:p}`Hughes2000_FEMlinearStaticDynamic`.
- The Rayleigh coefficients use the closed-form $\omega$, which lies $4.65 \times 10^{-4}$ below
  the frequency of the model. With both target frequencies at $\omega$ the damping ratio has its
  minimum there, so the gap changes the ratio of the model by only about $10^{-7}$.

Their sums, $-3.75 \times 10^{-4}$ on the period and $-1.64 \times 10^{-4}$ on the decrement, are
the errors that the program measures. The checks allow $10^{-3}$ on the period and
$5 \times 10^{-4}$ on the decrement.

## Headers and constants

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-after: 'Units: m, MN, MPa, s;'
:end-before: 'namespace {'
```

The headers are those of a frame model, with `fall_n/DynamicAnalysis.hh` in place of the linear
analysis, the patterns of time-dependent actions of `fall_n/bc/Pattern.hh` and the damping models
of `fall_n/solve/Damping.hh`.

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Synthetic record: three cycles of a sine'
```

The constants carry their units in comments. The Saint-Venant torsion constant `J` of a square is
an approximation, and torsion does not enter the sway mode. `left_top` and `right_top` are the ids
of the two top joints in the numbering that the mesh below uses. The last five constants evaluate
the closed forms, $\Phi$, $k$, $\omega$, $T$ and $\omega_d$, once at startup.

## The ground record and the history

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: '// Synthetic record: three cycles of a sine'
:end-before: '// Builds the frame, integrates five periods'
```

`ground_acceleration` is the base excitation of the third run, three cycles of a sine at the
period of the frame and then rest, a record that drives the frame at resonance. `History` holds
the drift of the story, the translation $u_x$ of the left top joint relative to the base, at every
time level of one run.

## The PETSc session

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in {doc}`the first tutorial <first-model>`, the session starts and finalizes PETSc. Every PETSc
object of a run lives in `integrate`, which `run` calls three times, so each run builds its own
domain, model and analysis and releases them before the next one starts.

## Nodes and cells

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: '// Nodes 0 to n go up the left column'
:end-before: '// Elastic sections; the girder has the column section'
:dedent: 4
```

`integrate` builds the frame in the plane $y = 0$ of a three-dimensional domain, node by node as in
{doc}`the frame tutorial <frame>`. Nodes 0 to $n$ go up the left column at $x = 0$ and nodes
$n + 1$ to $2n + 1$ up the right one at $x = L$. Cells 0 to $2n - 1$ are the two-node line cells
`fall_n::mesh::Lagrange<3, 2>` of the columns, each with the one-point rule
`fall_n::gauss::Legendre<1>`, and cell $2n$ is the girder from node $n$ to node $2n + 1$.

## Sections, elements and mass

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: '// Elastic sections; the girder has the column section'
:end-before: '// Clamped bases; the top joints keep their rotations'
:dedent: 4
```

The columns and the girder take different sections, so the program builds the elements itself,
as {doc}`the reinforced-concrete column tutorial <rc-column>` does, instead of letting the model
make one element per cell from a single material. `fall_n::mat::Section3DParameters` holds the
moduli, the area, the second moments of area, the torsion constant and the shear correction
factors of `fall_n::mat::ElasticSection3D`. The girder copies them with $E$ and $G$ multiplied by
`stiffening`. Each `fall_n::elem::Beam<mat::Timoshenko3D, 3>` takes its cell and the material of
its kind, and copies the material into its section.

`Beam::set_density` sets the mass density $\rho$ of one element. Only the girder gets one, the
density $m / (A L)$ that spreads the story mass over its volume, so the columns carry no mass. The
element assembles its consistent translational mass

$$
\mathbf M_e = \rho A L_0 \, \frac{1}{6}\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
$$

per direction, with the area $A$ that its section reports and no rotational inertia. The girder
moves as a rigid body in the sway mode, so its whole mass $\rho A L = m$ takes part in it.
`elem::Beam` has no lumped mass ({doc}`../explanation/limitations`), and
`fall_n::elem::TimoshenkoBeam` is the beam with lumped masses ({doc}`../explanation/elements`).

## Supports

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: '// Clamped bases; the top joints keep their rotations'
:end-before: 'DynamicAnalysis analysis{model};'
:dedent: 4
```

`fall_n::Model{domain, std::move(elements)}` deduces `Model<elem::Beam<mat::Timoshenko3D, 3>>`
from the vector of elements. `fix(bc::OnPlane{.axis = 2, .at = 0.0})` holds every degree of
freedom of the two base nodes. `prescribe(bc::OnPlane{.axis = 2, .at = h}, 2)` holds $u_z$ of the
two top joints at zero and leaves their rotations free. A column then keeps its length, and the
girder, far stiffer than the columns, keeps the top joints from rotating in the sway mode, which
makes each column fixed-guided ({doc}`../reference/api/bc`).

The last two calls give the model its damping and its actions in time, which the next section
describes.

## The dynamic analysis

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: 'DynamicAnalysis analysis{model};'
:end-at: 'return history;'
:dedent: 4
```

`fall_n::DynamicAnalysis` integrates the semi-discrete equation of motion for the displacement
$u$ relative to the base,

$$
M \ddot u + C \dot u + f_{int}(u) = f_{ext}(t) - M \hat g\, a_g(t),
$$

with the second-order interface of PETSc TS. Its default integrator is the generalized-α method
TSALPHA2 with the spectral radius 1, which is the trapezoidal rule, or average-acceleration Newmark
method, second order and without numerical dissipation. Each time step solves its residual
equation with the SNES of the TS, here for a linear model. The analysis assembles $M$
once in `setup()` from the element masses ({doc}`../explanation/solvers`,
{doc}`../reference/api/fall_n`).

The damping and the actions are of the model. `Model::set_damping` takes a
`fall_n::solve::Damping`, a callable that fills $C$ from $M$ and the initial stiffness $K_0$ of
the virgin material at $u = 0$. The analysis lends its $M$ and $K_0$ to the model once in
`setup()`, so $C$ stays constant during the run, and a model without damping has no $C$
({doc}`../reference/api/solve`).

`Model::set_pattern` takes the actions in time of a `fall_n::bc::Pattern<3>`, its nodal loads,
prescribed values and base excitations, and the model keeps a copy of it. The nodal loads of
`Model::add_load` enter a dynamic analysis at the load factor that the model holds, which is 0
here because no static analysis loaded the frame, so $f_{ext}$ comes from the pattern alone.
The analysis starts from the initial conditions of that pattern, which give $u$ and $\dot u$ at
the nodes they list, with every other node at rest at zero displacement
(`Model::initial_state`). A program that calls `set_initial_displacement` or
`set_initial_velocity` replaces them.

`set_monitor` registers a callback that runs after each converged step with the step number, the
time, $u$ and $\dot u$. This one records the time and the translation $u_x$ of the left top joint
in the accepted displacement of the model (`fall_n::io::nodal_dof_value`), prescribed values
included. The program keeps one sample
per time level of the run, the initial state included.

`solve` integrates over a `fall_n::solve::TimeSpan`, here from $t = 0$ to $5T$ with
$\Delta t = T / 200$, and returns false when the TS diverged. The program turns that into an
exception, which `main` reports.

## The three runs

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: '// Free vibration from the velocity v0 of both top joints'
:end-before: '// Zero crossings of the undamped drift'
:dedent: 4
```

The pattern `kick` holds one `fall_n::bc::InitialCondition` per top joint, with the velocity $v_0$
along $x$ and no initial displacement. `fall_n::solve::Rayleigh::modal` computes the coefficients
of Rayleigh damping $C = a_0 M + a_1 K_0$ that give the ratio $\zeta$ at the two target
frequencies. With both at $\omega$,

$$
a_0 = \zeta\,\omega, \qquad a_1 = \frac{\zeta}{\omega}, \qquad
\zeta(\omega') = \frac{a_0}{2\omega'} + \frac{a_1 \omega'}{2} =
\frac{\zeta}{2}\left(\frac{\omega}{\omega'} + \frac{\omega'}{\omega}\right),
$$

so the ratio of a mode at $\omega'$ has its minimum $\zeta$ at $\omega' = \omega$ and changes only
to second order in $\omega' - \omega$ {cite:p}`bathe2014_FiniteElementProcedures`. The first run
takes `fall_n::solve::none()`, the empty callable, and the second the Rayleigh damping, both from
the kick.

The pattern `shaking` holds one `fall_n::bc::UniformExcitation`, the ground acceleration along
the axis 0 ($x$). The analysis adds the effective force $-M \hat g\, a_g(t)$, where $\hat g$ holds 1
at the $x$ translation of every node, a rigid translation of the frame. The third run starts from
rest with the damping.

## Period and decrement

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: '// Zero crossings of the undamped drift'
:end-before: 'std::ofstream csv{"dynamic_frame.csv"};'
:dedent: 4
```

The three runs take the same time steps, which the program checks before it compares their
samples. It locates each zero crossing of the undamped drift by linear interpolation between two
time levels, and each positive peak of the damped drift as the vertex of the parabola through
three samples,

$$
u_{peak} = u_i - \frac{(u_{i+1} - u_{i-1})^2}{8\,(u_{i+1} - 2 u_i + u_{i-1})} .
$$

Two crossings lie half a period apart, so $N$ crossings give $T = 2 (t_N - t_1) / (N - 1)$. $N$
positive peaks give the decrement averaged over the measured cycles,
$\delta = \ln(u_1 / u_N) / (N - 1)$. The program passes when the relative errors of both against
the closed forms are within `period_tolerance` and `decrement_tolerance`. The peak drift of the
excited run is reported and not checked.

```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
:start-at: 'std::ofstream csv{"dynamic_frame.csv"};'
:end-before: 'std::println("dynamic_frame: portal frame'
:dedent: 4
```

The CSV file holds one row per time level, with the drift of each run and the closed forms of the
two free vibrations next to it.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_dynamic_frame
ctest --test-dir build-release -R "^example.dynamic_frame$" --output-on-failure
```

CTest runs the program under the name `example.dynamic_frame` in `build-release/examples`, where it
writes `dynamic_frame.csv`. The executable `build-release/fall_n_example_dynamic_frame` also runs on
its own and writes the file to its working directory. The program prints:

```text
dynamic_frame: portal frame, h = 3 m, L = 5 m, m = 50 t, k = 54.1180 MN/m, phi = 0.0512, 32 elements per column
  period          1.909110e-01 s, reference 1.909826e-01 s, error -3.75e-04 (tolerance 1e-03)
  log decrement   3.145010e-01, reference 3.145527e-01, error -1.64e-04 (tolerance 5e-04)
  base excitation peak drift 5.640e-03 m, drift ratio 1.88e-03 (not checked)
  time histories in dynamic_frame.csv
  PASSED
```

The measured period lies $3.75 \times 10^{-4}$ below the closed form and the decrement
$1.64 \times 10^{-4}$ below it, the sums of the gaps listed under [The problem](#the-problem).
Under the base excitation the drift peaks at 5.64 mm, a drift ratio of $1.88 \times 10^{-3}$.

`dynamic_frame.csv` has one row per time level of the three runs, from $t = 0$ to five periods
(1001 rows).

| Column | Meaning | Unit |
|---|---|---|
| `t_s` | time | s |
| `drift_undamped_m` | drift in the undamped free vibration | m |
| `drift_undamped_reference_m` | closed form $(v_0 / \omega) \sin \omega t$ | m |
| `drift_damped_m` | drift in the free vibration with Rayleigh damping | m |
| `drift_damped_reference_m` | closed form $(v_0 / \omega_d)\, e^{-\zeta \omega t} \sin \omega_d t$ | m |
| `ground_acceleration_m_s2` | ground acceleration $a_g(t)$ of the base excitation | m/s² |
| `drift_excited_m` | drift under the base excitation, with the damping | m |

:::{dropdown} Full listing of `examples/dynamic_frame/main.cpp`
```{literalinclude} ../../examples/dynamic_frame/main.cpp
:language: cpp
```
:::

{doc}`The solver-tuning tutorial <solver-tuning>` turns to the nonlinear solver itself and tunes
its options on a static problem where the default options stall.
