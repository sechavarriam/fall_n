# Material points

This tutorial walks through `examples/material_point/main.cpp`. The program drives single material
points through prescribed strain histories, with no mesh and no element. Each point comes from a
`fall_n::Material`, the same handle that trusses, fibers and continuum elements take, so the program
shows what an element does with its points at every step. It evaluates the stress and the tangent at
a trial strain and then commits the converged strain. A second steel bar, seeded with the history of
a bar that yielded in tension, shows how a committed state passes from one point to another.

Strains are dimensionless and stresses are in MPa. Tension is positive.

## The points

| Point | Law | Strain history |
|---|---|---|
| `menegotto_pinto` | Menegotto–Pinto steel, uniaxial | cycles to ±2, ±4 and ±6 $\varepsilon_y$, then back to 0, in steps of $\varepsilon_y / 10$ |
| `menegotto_pinto_seeded` | the same steel, seeded with a history | the same path |
| `kent_park` | Kent–Park concrete, uniaxial | $0 \to 3 \times 10^{-4} \to -2 \times 10^{-3} \to 6 \times 10^{-4} \to -4 \times 10^{-3} \to 0$, in steps of $2.5 \times 10^{-5}$ |
| `ko_bathe_3d` | Ko–Bathe concrete, 3D | uniaxial compression to $-8 \times 10^{-3}$, in steps of $2 \times 10^{-5}$ |

The steel follows the law of {cite:t}`MenegottoPinto1973_SteelHysteresis` with the parameters of
{cite:t}`hystereticDeteriorarionRC_filippou1983`, $E_0 = 200\,000$ MPa, $f_y = 420$ MPa, $b = 0.01$,
$R_0 = 20$, $c_{R1} = 18.5$ and $c_{R2} = 0.15$, so $\varepsilon_y = f_y / E_0 = 0.0021$. The law
has no isotropic hardening unless its parameters ask for it. Each branch runs from the last reversal
$(\varepsilon_r, \sigma_r)$ toward the intersection $(\varepsilon_0, \sigma_0)$ of its elastic and
hardening asymptotes,

$$
\varepsilon^* = \frac{\varepsilon - \varepsilon_r}{\varepsilon_0 - \varepsilon_r}, \qquad
\sigma^* = \frac{\sigma - \sigma_r}{\sigma_0 - \sigma_r}, \qquad
\sigma^* = b\,\varepsilon^* + \frac{(1 - b)\,\varepsilon^*}{\left(1 + |\varepsilon^*|^R\right)^{1/R}},
$$

and its curvature $R = R_0 - c_{R1}\,\xi / (c_{R2} + \xi)$ decays with the plastic excursion $\xi$
of the earlier branches, which gives the Bauschinger effect.

The concrete fiber follows the law of {cite:t}`KentPark1971_FlexuralMembersConfinedConcrete`,
unconfined, with $f'_c = 30$ MPa. With $\eta = \varepsilon / \varepsilon_{c0}$ and
$\varepsilon_{c0} = -0.002$, the compression envelope rises along the parabola
$\sigma = -f'_c (2\eta - \eta^2)$ to the peak $-f'_c$ at $\varepsilon_{c0}$ and then descends
linearly to a floor of $0.2 f'_c$. The initial slope of the parabola is
$E_c = 2 f'_c / |\varepsilon_{c0}| = 30\,000$ MPa. In tension the law is elastic up to the tensile
strength $f_t = 0.10 f'_c = 3$ MPa at the cracking strain $\varepsilon_{cr} = f_t / E_c$, and then
softens linearly to zero over $10\,\varepsilon_{cr}$ (`softening = 10.0`). The tension branch
belongs to the law of the library.

The 3D point follows the law of {cite:t}`Ko-Bathe2026_NewConcreteMaterialModel` and is built from
$f'_c = 30$ MPa alone. The law fits its other coefficients from $f'_c$
(`fall_n::mat::KoBatheParameters`), which gives $E = 28\,524$ MPa and $\nu = 0.072$, and uses its
default crack policy.

## Headers and types

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'tension is positive.'
:end-before: 'namespace {'
```

The laws live in namespace `mat`, one header each. `fall_n/mat/Strain.hh` holds
`fall_n::mat::Strain<N>`, the small strain in Voigt notation, with one component for a uniaxial
point and six for a 3D point, and `fall_n/mat/uniaxial_stress.hh` the driver of a 3D point in
uniaxial stress.

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'namespace {'
:end-before: '// Converged strain [-], stress [MPa] and tangent [MPa] of a point at one step.'
```

`fall_n::Material<Space>` is a law of the constitutive space `Space`, without state, and
`fall_n::mat::MaterialPoint<Space>` is one point of it, with its own history. A uniaxial point is a
`MaterialPoint<fall_n::mat::Uniaxial>` and a 3D point a `MaterialPoint<fall_n::mat::Solid3D>`.

## Driving a point

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'using SolidPoint = fall_n::mat::MaterialPoint<fall_n::mat::Solid3D>;'
:end-before: '// Drives a 3D point in uniaxial stress along x.'
```

`strain_path` turns a list of corners into a strain history in equal steps. `drive` is the pattern
of every element at every material point. `stress(k)` and `tangent(k)` of a point evaluate
$\sigma(k)$ and $\mathbf D = \partial\sigma / \partial\varepsilon$ at the trial strain $k$ from the
committed internal variables, and change nothing. A solver may call them at as many trial strains as
its iterations need. `commit(k)` accepts the converged strain: the point advances its internal
variables and stores $k$.
{doc}`The page on state <../explanation/state>` describes this split between trial and committed
state.

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'condensed from the 6×6 tangent.'
:end-before: 'int run()'
```

A 3D law needs a driver to load it in uniaxial stress, `fall_n::mat::uniaxial_stress`. At each axial
strain $\varepsilon_{xx}$ it solves the five other strain components, in the Voigt order
$(xx, yy, zz, yz, xz, xy)$, at which their stresses vanish, by Newton's method on the 5 × 5 block of
the tangent from the strain of the step before. It evaluates the point and commits nothing, so the
driver commits the strain it returns. The tangent that it records is
$\mathrm d\sigma_{xx} / \mathrm d\varepsilon_{xx}$ with the other five stresses held at zero,
condensed from the 6 × 6 tangent,

$$
D_{xx} = D_{11} - \mathbf D_{1r}\,\mathbf D_{rr}^{-1}\,\mathbf D_{r1},
$$

where $r$ stands for the five other components.

## The PETSc session

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: '} // namespace'
```

`main` opens a `fall_n::petsc::Session` and catches the exceptions of the library, as every example
does ({doc}`first-model`).

## Laws and points

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: '// Laws with their parameters.'
:end-before: '// A material is built from its law and takes its space from it.'
:dedent: 4
```

Each law is built from its parameter structure, `fall_n::mat::MenegottoPinto` from
`fall_n::mat::MenegottoPintoParameters` and `fall_n::mat::KentPark` from
`fall_n::mat::KentParkParameters`. `fall_n::mat::KoBathe3D` also has a constructor that takes $f'_c$
in MPa and fits the rest. Its second argument, a `fall_n::mat::KoBathe3DOptions`, selects in
`tangent` the tangent that the Ko–Bathe law returns, fixed when the law is built. It is the
secant matrix of the fracturing moduli by default. `fall_n::mat::Tangent::consistent` asks
for the derivative of the stress, with the plastic return, for a point without cracks, which the
condensed uniaxial tangent needs ({doc}`../explanation/materials`, {doc}`../reference/api/mat`).

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'const KoBathe3D solid_law{fc, {.tangent = fall_n::mat::Tangent::consistent}};'
:end-before: '// History to seed:'
:dedent: 4
```

A `Material` holds a copy of its law and nothing else. Its space comes from the law, and a copy of
it is the same material. `point()` gives one virgin point, which keeps its committed internal
variables and the strain of its last commit. `steel` and `seeded` are points of one material. They
share its law and each one keeps its own history.

## Seeding a history

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-at: '// History to seed:'
:end-before: '// Steel cycles of 2, 4 and 6'
:dedent: 4
```

The committed internal variables of a point can be put into another point from outside, the route
by which a history passes between scales. A third point of the steel, `donor`, follows
$0 \to 4\varepsilon_y \to 0$ and commits every strain. Its variables are those of a bar that
yielded in tension and was pushed back to its length. `takes_variables()` tells whether a point
accepts internal variables from outside, and `set_variables` copies them in. `variables()` gives a
`fall_n::mat::StateRef`, a non-owning reference that carries the type of the variables, here
`fall_n::mat::MenegottoPintoVariables`. `set_variables` throws a `fall_n::Error` when that type is not
the one of the law of the point, or when the law keeps no variables.

## The strain histories

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'seeded.set_variables(donor.variables());'
:end-before: 'std::ofstream csv{"material_point.csv"};'
:dedent: 4
```

Both bars follow the same steel path. The concrete fiber cracks in tension, is crushed past its peak
and reopens. The 3D point is compressed past its strength.

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'drive_uniaxial_stress(solid, strain_path({-8.0e-3}, 2.0e-5));'
:end-before: '// Menegotto–Pinto: on every branch'
:dedent: 4
```

The CSV file holds one row per step and point, from step 0, the point at zero strain before the
first increment.

## Reversals of the steel

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'The table shows the reversal points.'
:end-before: '// Kent–Park: peak compressive stress'
:dedent: 4
```

On every branch of the steel, with $d = \pm 1$ the direction of the strain, the stress stays on one
side of two lines, $d\,(\sigma - \text{line}) \le 0$. One is the elastic line
$\sigma_r + E_0 (\varepsilon - \varepsilon_r)$ through the last reversal, the other the hardening
asymptote $d f_y + E_h (\varepsilon - d\,\varepsilon_y)$ with $E_h = b E_0$. The loop tracks the
last reversal and keeps the largest excess over either line. It also prints the virgin and the
seeded stress at every reversal.

The README of the example gives the result of the seeding. The seeded bar starts at $-356.7$ MPa. At
$+2\varepsilon_y$ it reaches 271 MPa, against 424 MPa for the virgin bar, because the branch that it
continues is already rounded by the Bauschinger effect. The two responses converge once the cycles
go well past the seeded excursion.

## Tension of the cracked concrete

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: 'print(steel_rows.size() - 1);'
:end-before: '// Each checked value must lie in [low, high].'
:dedent: 4
```

The program finds the peak compressive stress of the concrete and the range of the tensile stresses
once the strain has reached the cracking strain $\varepsilon_{cr}$ (`KentPark::cracking_strain()`).

## The checks

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-after: '// Each checked value must lie in [low, high].'
:end-before: 'return passed ? 0 : 1;'
:dedent: 4
```

Each check passes when its value lies in a closed interval $[\text{low}, \text{high}]$, as the code
states them. The last column gives the result that the README of the example reports.

| Check | Interval | Result |
|---|---|---|
| Menegotto–Pinto stress at $\varepsilon_y$, step 10 of the first branch | $\sigma(\varepsilon_y) \pm 0.01 f_y$ with $\sigma(\varepsilon_y) = f_y [b + (1 - b)\,2^{-1/R_0}] = 405.84$ MPa | 405.84 MPa |
| Menegotto–Pinto excess over either line, all branches | $[0, 10^{-6}]$ MPa | $7 \times 10^{-15}$ MPa |
| Kent–Park peak stress | $[-1.01 f'_c, -0.99 f'_c]$ | $-30.000$ MPa |
| Kent–Park strain at the peak | $[-2.0 \times 10^{-3} - 10^{-5},\; -2.0 \times 10^{-3} + 10^{-5}]$ | $-0.002$ |
| Kent–Park smallest tension once cracked | $[0, f_t]$ | 0.0625 MPa |
| Kent–Park largest tension once cracked | $[0, f_t (1 + 10^{-9})]$ | 2.925 MPa |
| Ko–Bathe 3D strength in uniaxial compression | $[0.92 f'_c, 1.08 f'_c]$ | 30.69 MPa at $\varepsilon = -0.0032$ |

On the first branch $\varepsilon^* = \varepsilon / \varepsilon_y$, and the curve does not pass
through $(\varepsilon_y, f_y)$. That point is the corner where the two asymptotes meet. At
$\varepsilon^* = 1$ the curve lies at $\sigma^* = b + (1 - b)\,2^{-1/R_0}$, which is $0.966 f_y$ for
$R_0 = 20$, and it reaches $f_y$ a little past $\varepsilon_y$. OpenSees Steel02 implements the same
first branch {cite:p}`Mazzoni2006_OpenSeesManual`. The Ko–Bathe strength compares with the peak of
the uniaxial curves of {cite:t}`Ko-Bathe2026_NewConcreteMaterialModel`, within 8 % of $f'_c$.
`run()` returns 0 when every check passes and 1 otherwise.

## Build and run

From the root of the repository, with the toolchain of
{doc}`the installation guide <../guides/install>`:

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_material_point
ctest --test-dir build-release -R "^example.material_point$" --output-on-failure
```

CTest runs the program under the name `example.material_point` in `build-release/examples`, where it
writes `material_point.csv`. The executable `build-release/fall_n_example_material_point` also runs
on its own and writes the file to its working directory. The program prints the steel stresses at
the reversals, one line per check with its value, its interval and `ok` or `FAILED`, and finally
`PASSED` or `FAILED`.

`material_point.csv` holds one row per step and point. Step 0 is the point at zero strain before the
first increment, which for the seeded bar carries its seeded stress.

| Column | Meaning | Unit |
|---|---|---|
| `law` | point: `menegotto_pinto`, `menegotto_pinto_seeded`, `kent_park` or `ko_bathe_3d` | - |
| `step` | step index along the strain history of that point | - |
| `strain` | prescribed strain; the axial strain $\varepsilon_{xx}$ for `ko_bathe_3d` | - |
| `stress` | stress at that strain; $\sigma_{xx}$ for `ko_bathe_3d` | MPa |
| `tangent` | tangent $\mathrm d\sigma / \mathrm d\varepsilon$ returned by the point; for `ko_bathe_3d` the condensed $\mathrm d\sigma_{xx} / \mathrm d\varepsilon_{xx}$ | MPa |

:::{dropdown} Full listing of `examples/material_point/main.cpp`
```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
```
:::

{doc}`The fiber-section tutorial <fiber-section>` gathers such uniaxial points into the fibers of a
reinforced-concrete section.
