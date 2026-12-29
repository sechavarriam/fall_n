# A space truss: bars that follow the motion

This tutorial walks through `examples/space_truss/main.cpp`. The program builds a truss of three
bars in space, loads its apex up to nine tenths of the load at which it snaps through, and checks
the descent of the apex against the closed form at every load step. It follows
{doc}`the frame tutorial <frame>` and adds what a truss needs: a model of bars built from a
material and an area, and the kinematic formulation of the bar.

The program works in m, MN and MPa.

## The problem

Three supports lie on a circle of radius $r$ in the plane $z = 0$, 120° apart, and three equal bars
join them to an apex at height $h$ on the axis. A load $P$ pushes the apex down.

| Quantity | Value |
|---|---|
| Supports | three, on a circle of radius $r = 2.0$ m |
| Apex | on the axis, at height $h = 0.4$ m |
| Bars | of length $L = \sqrt{r^2 + h^2} = 2.0396$ m |
| $E$, $A$ | 200 000 MPa and $5 \cdot 10^{-4}$ m², so $E A = 100$ MN |
| Load | $P$ downward at the apex, 0.9 of the limit load, in 10 equal steps |

By symmetry the apex descends along the axis by $v$ and every bar shortens from $L$ to $l$. With
the engineering strain $(l - L)/L$ and a linear elastic steel
{cite:p}`Crisfield1991_NLFEA_Vol1`,

$$
l(v) = \sqrt{r^2 + (h - v)^2}, \qquad
P(v) = 3 E A\, \frac{L - l}{L}\, \frac{h - v}{l}.
$$

$P$ grows with $v$ up to a limit load, where the truss snaps through. The response is not linear
well before any bar yields: the geometry changes, and the stiffness $3 E A h^2 / L^3$ of the
reference geometry does not hold.

## Two bars

```{literalinclude} ../../examples/space_truss/main.cpp
:language: cpp
:start-after: 'constexpr double tolerance = 1.0e-5;'
:end-before: 'double reference_length()'
```

`fall_n::elem::Truss<Dim, NNodes, KinematicPolicy, PointsType>` is the bar element. Its third
argument is its kinematic formulation, a `fall_n::kin::truss::Formulation`. The default,
`kin::truss::SmallStrain`, measures the strain on the reference axis and holds for small
displacements. `kin::truss::Corotational` measures the engineering strain $\lambda - 1$ along the
current axis, with $\lambda$ the stretch of the bar, so a rotation of the bar leaves its strain
unchanged, and it adds the geometric stiffness to the tangent. `kin::truss::TotalLagrangian`,
`kin::truss::Logarithmic` and `kin::truss::UpdatedLagrangian` follow the same motion with other
pairs of strain and stress ({doc}`../explanation/elements`, {doc}`../reference/api/kin`). The
strains of this truss stay near 1 %, where the four differ by about that fraction of the load. The
closed form above is the one of the engineering strain, the measure of the corotational bar.

## The closed form

```{literalinclude} ../../examples/space_truss/main.cpp
:language: cpp
:start-after: '// Load P(v) of the closed form at a descent v of the apex [MN].'
:end-before: '// Three supports on the circle and the apex, with one line cell per bar.'
```

`reference_load` is $P(v)$. `limit_descent` finds its maximum, the limit load, and
`reference_descent` inverts it on the rising branch for the load of each step.

## Nodes and cells

```{literalinclude} ../../examples/space_truss/main.cpp
:language: cpp
:start-after: '// Three supports on the circle and the apex, with one line cell per bar.'
:end-before: '// Solves the truss of bars of type Bar under the load at the apex in num_steps equal steps.'
```

A bar is a line cell of two nodes, `mesh::Lagrange<3, 2>`, in three dimensions. Each node of a bar
carries three translations and no rotation, so a truss needs enough bars at every free node to
hold it: here three bars that do not lie in one plane.

## The model and the analysis

```{literalinclude} ../../examples/space_truss/main.cpp
:language: cpp
:start-after: '// Returns the descent of the apex after every step, or nothing when a step does not converge.'
:end-before: 'bool run()'
```

`Model<Bar> model{domain, steel, A}` makes one bar per line cell of the domain, each from its cell,
the material and the area. The model names its element type because the bar is not the default
one. For small-strain bars of two nodes the type is deduced, `Model model{domain, steel, A}`. The
material is any law of the uniaxial space: `mat::LinearElastic1D` here, and `mat::MenegottoPinto`
for a steel that yields.

The load goes in after `setup()`. `begin_incremental` splits it in equal steps and `step` solves
one of them by Newton's method with the tangent of the bars, which for the corotational bar
includes the geometric stiffness. `io::translation` reads the displacement of the apex after
every step ({doc}`rc-column` describes the stepping in detail).

## The check

```{literalinclude} ../../examples/space_truss/main.cpp
:language: cpp
:start-after: 'bool run()'
:end-before: '} // namespace'
```

The program solves the truss twice, with corotational bars and with small-strain bars, and writes
both descents next to the closed form. It passes when the corotational descent is within
$10^{-5} h$ of the closed form at every step.

```text
space_truss: three bars, r = 2 m, h = 0.4 m, E A = 100 MN
  limit load             4.440776e-01 MN at a descent of 1.705711e-01 m
  applied load           3.996699e-01 MN in 10 steps
  descent, corotational  1.131161e-01 m
  descent, closed form   1.131161e-01 m
  descent, small strain  7.064805e-02 m
  largest gap            7.484e-11 h  (tolerance 1.0e-05)
  load and descents in space_truss.csv
  PASSED
```

At nine tenths of the limit load the truss has descended 0.113 m, 60 % more than the 0.071 m that
small-strain bars give. Past the limit load the equilibrium path turns back, and following it
needs displacement control or `solve::ArcLength` ({doc}`../explanation/solvers`).
