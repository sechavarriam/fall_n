# A fiber section

This tutorial walks through `examples/fiber_section/main.cpp`. The program builds a rectangular
reinforced-concrete fiber section in code, loads it with a constant axial compression and then
increases the curvature about one axis in equal steps. At each step Newton's method finds the
centroid strain that keeps the axial force equal to the load, and the section commits that state to
every fiber. The moment–curvature curve goes to `fiber_section.csv` and is checked against three
hand calculations. No element and no mesh take part. The section is a material point of a beam,
driven as the points of {doc}`the material-point tutorial <material-point>` are.

The program works in m, MN and MPa. Moments are printed and written in kN·m.

## The section

| Quantity | Value |
|---|---|
| width $b$ × depth $h$ | 300 × 500 mm |
| bars | four 20 mm bars at the top face and four at the bottom face, $A_s = 1257$ mm² per face |
| bar centers | 40 mm from each face, so $d' = 40$ mm and $d = 460$ mm |
| concrete | Kent–Park {cite:p}`KentPark1971_FlexuralMembersConfinedConcrete`, unconfined, $f'_c = 30$ MPa, peak strain $\varepsilon_{c0} = 0.002$, no tensile strength |
| steel | Menegotto–Pinto {cite:p}`MenegottoPinto1973_SteelHysteresis`, $f_y = 420$ MPa, $E_s = 200\,000$ MPa, hardening ratio $b_s = 0.01$, curvature $R_0 = 20$ |
| axial load $P$ | $0.1 f'_c A_g = 450$ kN, compression |

$E_s$ is the modulus of nonprestressed reinforcement of ACI 318-19 {cite:p}`ACI318_2019`,
`fall_n::rc::bar_modulus_MPa`. The concrete carries no tension, as flexural theory assumes.
$R_0 = 20$ is the default curvature of `fall_n::mat::MenegottoPinto`. No textbook worked example is
reproduced. The hand calculations follow the method of {cite:t}`ParkPaulay1975_RCStructures`.

Plane sections remain plane, so the fiber at $(y, z)$ has the strain
$\varepsilon_f = \varepsilon_0 - z\,\kappa_y + y\,\kappa_z$, with $\varepsilon_0$ the axial strain
at the centroid. Each fiber law returns its stress $\sigma_f$ and tangent $E_f$, and the section
sums them {cite:p}`Spacone1996_FibreBeamColumnModel`,

$$
N = \sum_f \sigma_f A_f, \qquad M_y = -\sum_f \sigma_f\,z_f\,A_f, \qquad
\mathbf D = \sum_f E_f A_f\,\mathbf b^{\mathsf T} \mathbf b, \quad
\mathbf b = [1, -z_f, y_f, 0, 0, 0].
$$

Compression is negative. A positive $\kappa_y$ compresses the top face $z = +h/2$, and $M_y$ is the
moment about the centroid of the gross section. The axial load comes first at zero curvature (step
0). Then 400 steps of $10^{-4}$ 1/m take the curvature to 0.04 1/m.

## Headers and constants

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: 'Moments are printed and written in kN·m.'
:end-before: 'namespace {'
```

`fall_n/rc/sections.hh` holds the helpers that place fibers and make the uniaxial materials of
reinforced concrete, and `fall_n/rc/modulus.hh` the elastic moduli of concrete and steel
({doc}`../reference/api/rc`).

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Fiber section: one concrete patch over the whole b x h'
```

`fall_n::rc::bar_area` gives the area $\pi d^2 / 4$ of a bar of diameter $d$. `SectionStrain` is the
generalized strain of the space `fall_n::mat::Timoshenko3D`, with the components
$(\varepsilon_0, \kappa_y, \kappa_z, \gamma_y, \gamma_z, \theta')$, and `Section` is one section
of that space: a point of the material of the section, which keeps the histories of its fibers.

## Building the section

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: '// one section, with history'
:end-before: 'on N(ε₀) = −P at fixed κ_y'
```

`fall_n::rc::make_concrete` returns a `fall_n::Material<fall_n::mat::Uniaxial>` with Kent–Park
concrete, a virgin history and the inelastic update, and `fall_n::rc::make_steel` does the same with
Menegotto–Pinto steel. The program wraps each call in a lambda because the placement helpers take a
factory and call it once per fiber, which gives every fiber a material and a history of its own.
Kent–Park reads an empty tensile strength as $f_t = 0.10 f'_c$, and $f_t = 0$ as a concrete without
tension, whose stress is zero at every positive strain.

`fall_n::rc::add_patch` divides a rectangle into `num_y` × `num_z` equal cells and appends one fiber
per cell, at its centroid, with the area of the cell. Under bending about $y$ the strain does not
vary across the width, so one column of 50 rows, each 10 mm deep, describes the concrete.
`fall_n::rc::place_bars` with a `fall_n::rc::FaceBars` spaces bars evenly along the faces of the
rectangle, at the cover inside each face: four on each face normal to $z$, and with `num_z = 2` only
the corner bars on the faces normal to $y$. `fall_n::rc::add_bars` appends one fiber per bar
position, all with one area and one role. The bars sit on top of the patch, which keeps its full
area, so a bar enters the section with $n A$ and not $(n - 1) A$.

The fibers resolve the axial force and the bending moments. Shear and torsion close elastically,
with $G$ from the Kent–Park modulus $E_c = 1000 f'_c$ and $\nu = 0.2$, the shear correction factors
$k_y = k_z = 5/6$ and the torsion constant of the rectangle. A `fall_n::mat::SectionLayout` with
`fall_n::mat::AxialFibers` and the closure `fall_n::mat::ShearTorsion` holds the fibers. It is
the material of the section, and one point of it is the section that keeps the fiber histories.
The concrete rows share one material and the bars another, so the section evaluates each of the
two over one law. The ready-made sections `fall_n::rc::make_section(fall_n::rc::ColumnSpec)` and
`fall_n::rc::make_section(fall_n::rc::BeamSpec)` build their own layouts from the same helpers
({doc}`../explanation/materials`).

## Axial equilibrium at fixed curvature

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: 'The committed fiber histories do not change. Returns false without convergence.'
:end-before: '// First-yield moment by strain compatibility'
```

At a fixed curvature the centroid strain must give $N(\varepsilon_0) = -P$. Newton's method updates
$\varepsilon_0$ with the slope $\mathrm dN / \mathrm d\varepsilon_0 = D_{00}$ of the section tangent
until the residual is at most $10^{-10} P$, in at most 50 iterations. `Material::stress` and
`Material::tangent` evaluate the fibers from their committed histories and change nothing, so the
iterations leave the section as it was.

## The hand value of first yield

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: 'returns M_y [MN·m] about the centroid.'
:end-before: 'int run()'
```

First yield is the point where the bottom bars reach $\varepsilon_y = f_y / E_s = 0.0021$. The hand
value comes from strain compatibility with the neutral axis at depth $c$ below the top face, the
Kent–Park parabola over the compression zone, the top bars elastic and no concrete in tension, with
$A_s$ the area of one row of bars:

$$
\kappa = \frac{\varepsilon_y}{d - c}, \qquad \varepsilon_{top} = \kappa\,c, \qquad
\eta = \frac{\varepsilon_{top}}{\varepsilon_{c0}} \le 1,
$$

$$
C_c = b f'_c c \left(\eta - \frac{\eta^2}{3}\right), \qquad
M_c = C_c \left(\frac h2 - c\right) + b f'_c c^2 \left(\frac{2\eta}{3} - \frac{\eta^2}{4}\right),
$$

$$
C_s = A_s E_s \kappa\,(c - d'), \qquad T = A_s \sigma_s, \qquad
\sigma_s = f_y \left[b_s + (1 - b_s)\,2^{-1/R_0}\right],
$$

$$
C_c + C_s - T = P, \qquad M_y = M_c + (C_s + T) \left(\frac h2 - d'\right).
$$

The Menegotto–Pinto curve rounds the corner at yield, so at $\varepsilon_y$ the bars carry
$\sigma_s = 0.966 f_y = 405.8$ MPa. The function solves the equilibrium equation for $c$ by
bisection while the top strain stays below $\varepsilon_{c0}$. The README of the example gives
$c = 167.9$ mm, $\kappa = 7.190 \times 10^{-3}$ 1/m, $\eta = 0.60$, $C_c = 728.8$ kN, $C_s = 231.2$
kN, $T = 510.0$ kN and $M_y = 138.8 + 155.6 = 294.5$ kN·m.

The linear cracked transformed section of Park and Paulay gives $c = 157.4$ mm and $M_y = 306.5$
kN·m, 4.1 % above. Its top concrete strain is about $0.55\,\varepsilon_{c0}$, where the linear law
gives 32.8 MPa, more than $f'_c$, and the parabola 23.8 MPa. That is why the program checks against
strain compatibility.

## The PETSc session

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: '} // namespace'
```

As in every example, `main` opens a `fall_n::petsc::Session` and turns the exceptions of the library
into the exit code 1 ({doc}`first-model`).

## Initial stiffness

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: 'Section section = make_rc_section();'
:end-before: '// Axial load at κ_y = 0'
:dedent: 4
```

`section.tangent(SectionStrain{})` is the tangent of the unloaded section. Its rows and columns
follow the order of the components of `SectionStrain`, so its entry $(1, 1)$, the one of
$\kappa_y$, is the flexural stiffness $EI$ of the fibers. The hand value is

$$
EI = E_c \frac{b h^3}{12} + E_s \sum_i A_i z_i^2 = 93.75 + 22.17 = 115.92 \text{ MN·m}^2,
$$

with $z_i = \pm 210$ mm and the Kent–Park modulus
$E_c = 2 f'_c / \varepsilon_{c0} = 1000 f'_c = 30\,000$ MPa (`fall_n::rc::kent_park_modulus`), which
the program also reads back from the axial stiffness of the section. The README of the example gives
a fiber $EI$ of 115.88 MN·m², 0.03 % low. The midpoint rule over each row misses the row's own
$b t^3 / 12$, which is $E_c b h t^2 / 12 = 0.0375$ MN·m² for $t = 10$ mm. With the ACI 318 modulus
$4700 \sqrt{f'_c} = 25\,743$ MPa (`fall_n::rc::aci_modulus`) the hand value would be 102.61 MN·m²,
11.5 % low. The program prints that value for comparison only.

## The curvature steps

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: 'const double EI_gap = std::abs(EI_fibers - EI_hand) / EI_hand;'
:end-before: '// Check 2: first-yield moment against strain compatibility.'
:dedent: 4
```

Step 0 applies $P$ at zero curvature, and each later step raises $\kappa_y$ by $\kappa_{max} / 400$.
After the axial equilibrium the program reads $M_y$ from the section resultants (`moment_y()`) and
calls `section.commit(e)`, which advances the history of every fiber to the converged strain. Each
row of the CSV file is written from the committed state.

The loop also follows two strains. The bottom bars, at $z = -(h/2 - d')$, give the first-yield step,
and the moment there is interpolated linearly in the bar strain between the two steps that bracket
$\varepsilon_y$. The extreme compression fiber gives the step at which the top face passes
$\varepsilon_{c0}$. Before that step the moment must not decrease. Up to that strain every fiber has
a nonnegative tangent, so $\mathbf D$ is positive semidefinite and at constant axial force the
moment grows with the slope $D_{11} - D_{01}^2 / D_{00} \ge 0$.

## The checks

```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
:start-after: '// Check 2: first-yield moment against strain compatibility.'
:end-before: 'return passed ? 0 : 1;'
:dedent: 4
```

The program passes when the four conditions of `passed` hold. The last column gives the result that
the README of the example reports.

| Check | Condition in the code | Result |
|---|---|---|
| 1. initial flexural stiffness | $\lvert EI_{fibers} - EI_{hand} \rvert / EI_{hand} \le 0.02$ | 115.88 against 115.92 MN·m² |
| 2. first yield is reached | `yield_step > 0` | step 72, $\kappa_y = 7.19 \times 10^{-3}$ 1/m |
| 2. first-yield moment | $\lvert M_y - M_{y,hand} \rvert / M_{y,hand} \le 0.05$ | 294.2 against 294.5 kN·m |
| 3. no softening before $\varepsilon_{c0}$ | `monotonic` | top face past 0.002 at step 178, $\kappa_y = 0.0178$ 1/m, $M_y = 319.6$ kN·m |

Beyond step 178 the moment still rises, to 330.3 kN·m at $\kappa_y = 0.04$ 1/m, since the steel
hardening and the deeper compression zone outweigh the descending branch of the top fibers. `run()`
returns 0 when every check passes and 1 otherwise.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_fiber_section
ctest --test-dir build-release -R "^example.fiber_section$" --output-on-failure
```

CTest runs the program under the name `example.fiber_section` in `build-release/examples`, where it
writes `fiber_section.csv`. The executable `build-release/fall_n_example_fiber_section` also runs on
its own and writes the file to its working directory. The program prints the modulus of the concrete
fibers next to the Kent–Park and ACI values, the two stiffnesses and their gap, the first-yield step
with the two moments and their gap, the step at which the top face passes 0.002, the final moment,
and `PASSED` or `FAILED`.

`fiber_section.csv` has one row per step, 401 rows. Row 0 is the section under $P$ at zero
curvature.

| Column | Meaning | Unit |
|---|---|---|
| `step` | step number, 0 to 400 | - |
| `curvature` | curvature $\kappa_y$, positive with the top face in compression | 1/m |
| `moment` | bending moment $M_y$ about the centroid | kN·m |
| `axial_strain` | axial strain $\varepsilon_0$ at the centroid, positive in tension | - |

:::{dropdown} Full listing of `examples/fiber_section/main.cpp`
```{literalinclude} ../../examples/fiber_section/main.cpp
:language: cpp
```
:::

{doc}`The column tutorial <rc-column>` puts a fiber section of this kind into the beam elements of a
column and drives it through cycles of lateral drift.
