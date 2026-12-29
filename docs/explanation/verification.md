# Verification

This page states what the tests and examples of fall_n check, in the terms of the ASME guide
for verification and validation in computational solid mechanics {cite:p}`ASME_VV10_2006`.
The guide separates three activities.

- **Code verification** shows that the program solves its mathematical model correctly. Its
  references are exact. They are closed-form solutions, manufactured solutions, finite
  differences of the code's own response and theoretical orders of convergence.
- **Solution verification** estimates the numerical error of one computation, for example the
  discretization error of a mesh or of a time step.
- **Validation** measures how well the mathematical model represents the physical system, by
  comparison with experiments.

Most tests of the release are code verification. A few measure the discretization error of a
fixed problem under refinement, which is solution verification of that problem. None is
validation. The {doc}`../reference/tests` lists every test, and the
{doc}`../reference/benchmarks` present the patch test, the manufactured solution and the plate
as programs that print their tables against the references. This page explains what the checks
mean and gives the references and tolerances of the main ones.

## How a check is written

A test lives in `tests/<ns>/<topic>.cpp` and is registered in `tests/CMakeLists.txt` with
`fall_n_test(<ns> <topic>)`, which gives it the CTest name `<ns>.<topic>`. Each check compares
a computed quantity with a reference under a tolerance. The tolerance is a named constant next
to a comment that justifies its size, usually by the rounding of the computation it bounds.
The tolerances on this page are those constants.

The tests of the table below that compare numbers also write every checked quantity as one
JSON object per line in `verification/<id>.jsonl`, under the working directory of the test,
which is the top of the build tree. They are `elem.big_rotation`, `elem.patch`, `elem.plate`,
`fe2.consistency`, `gauss.exactness`, `kin.beam_corotational`, `kin.finite_strain`,
`mat.menegotto_pinto`, `mat.state`, `mat.tangents`, `rc.section`, `solve.mms` and
`solve.time_order`. Each object holds the quantity, the observed value, the reference, the
tolerance and the source of the reference. `tools/verification_table.py` gathers these files
into the page {doc}`../reference/verification-results`, whose values are rounded so that it is
the same on every platform, and the Linux job of the continuous integration checks after its
tests that the committed page equals the records of its run.

## Code verification

The checks fall into the kinds that the guide lists for code verification.

Patch tests
: Every element family reproduces a linear displacement field exactly on a distorted mesh.
  Beams reproduce rigid motion, stretching, bending and twist. Shells reproduce a membrane
  field and a constant-curvature field.

Exactness of quadrature
: Every quadrature rule integrates monomials up to its declared degree p exactly and misses at
  degree p + 1 by the amount that its remainder formula predicts.

Tangents against finite differences
: The tangent D of each constitutive law is compared with a central difference of the law's
  own stress. Each law declares a class. An *exact* tangent must match the difference. A
  *secant* tangent is secant on purpose. It is checked for symmetry, positive definiteness and
  D ε = σ, and against the difference only where the secant is also the derivative. The
  tangent K_T of the corotational beam is compared with a central difference of its internal
  force in the same way.

Manufactured solutions and observed order
: Harmonic displacement fields solve Navier's equations without body force. The test
  prescribes them on the boundary of graded meshes and compares the observed order of
  convergence with the a priori estimates {cite:p}`Ciarlet1978_EllipticFEM`.

Order of time integration
: The default integrator of `fall_n::DynamicAnalysis` is compared with the exact discrete
  solution of the trapezoidal rule on a linear oscillator
  {cite:p}`Hughes2000_FEMlinearStaticDynamic`.

Closed-form nonlinear states
: Homogeneous finite-strain states, rigid rotations and the roll-up of a cantilever by an end
  moment have exact solutions that the discrete model contains or approaches.

State discipline
: Evaluating a law at a trial strain leaves its committed history untouched, and a step that
  fails and is retried reproduces the direct path bit for bit.

Compile-time rejection
: Combinations that the library does not support fail to compile with a stated diagnostic
  (see [below](#compile-time-rejection)).

| Test | Quantity checked | Reference | Tolerance |
|---|---|---|---|
| `elem.patch` | Interior nodal values under a linear field, for Hex8, Hex20, Hex27, Tet4, Tet10, two- and three-node trusses, the two-node beam, Timoshenko beams of two to four nodes, and MITC4, MITC9 and MITC16 shells | The prescribed field, which lies in every discrete space | $10^{-10}$ of the displacement (or rotation) scale |
| `elem.patch` | Strain and stress at every integration point | The constant strain and stress of the field | $10^{-9}$ of the strain or stress scale |
| `gauss.exactness` | Error of monomials up to degree p for Gauss–Legendre (1 to 20 points), Gauss–Lobatto and Gauss–Radau (1 to 10), tensor-product cells, the simplex rules and the Stroud conical products | $2/(k+1)$ on $[-1, 1]$ for even k and 0 for odd k, $a!\,b!\,c!/(a+b+c+D)!$ on the reference simplex | $10^{-14}$ of $\int\lvert f\rvert$ |
| `gauss.exactness` | Error at degree p + 1 of the line and cell rules | Remainder terms of Abramowitz and Stegun, 25.4.29, 25.4.31 and 25.4.32 | relative $10^{-4}$ |
| `gauss.exactness` | Error at degree p + 1 of the simplex rules | A miss, larger than rounding | above $10^{-6}$ |
| `mat.tangents` | D of the laws of class exact. These are linear elastic (uniaxial and 3D), the elastic beam sections (2D and 3D), the elastic shell section, Saint Venant–Kirchhoff, neo-Hookean, Menegotto–Pinto on every branch, Kent–Park on its smooth branches, J2 plasticity with the radial and the Newton return (3D and uniaxial stress), Ko–Bathe 3D without cracks in consistent mode, plane Ko–Bathe, finite-strain damage and the fiber section | Central difference of the stress, step $10^{-7}$ times the strain scale of the law | relative Frobenius gap $10^{-6}$ |
| `mat.tangents` | D of the laws of class secant, `mat::CyclicCrackBand3D` and `mat::FixedCrackBand3D` on loading branches and Ko–Bathe 3D with a crack | Symmetry, positive definiteness, D ε = σ | asymmetry $10^{-10}$, relative gap of D ε to σ $10^{-10}$ |
| `mat.tangents` | D of Kent–Park on its constant-stress branches | $10^{-6} E_c$, which keeps the global matrix regular | relative $10^{-12}$ |
| `mat.tangents` | D of `mat::CyclicCrackBand3D` in its finite-difference tangent mode | Central difference | relative $10^{-5}$ |
| `mat.menegotto_pinto` | Stress at 19 points of a cyclic path of 256 steps | Stresses of `tests/data/menegotto_reference.py`, which evaluates the equations of {cite:t}`hystereticDeteriorarionRC_filippou1983` | relative $10^{-10}$ |
| `mat.menegotto_pinto` | Stress with f_y halved, on a path given in multiples of ε_y | Half the stress | relative $10^{-12}$ |
| `mat.state` | Stress and tangent at a trial strain after an evaluation at another strain, after `revert()` and after restoring a copy, through the handle `fall_n::Material`, for Menegotto–Pinto, Kent–Park, J2 plasticity (three variants), the two crack-band laws, the two Ko–Bathe laws, finite-strain damage and a fiber section | The first evaluation | bitwise equality |
| `mat.state` | Displacement of two bilinear J2 bars in parallel, and the same step after a failure, retried by bisection and by step cutback | The closed form 0.014, then the direct path | $10^{-15}$, then bitwise equality |
| `solve.mms` | Nodal and $L^2$ error of Hex20 and Hex27 for the quadratic field $u = (x^2 - y^2, -2xy, 0)$ on graded meshes | Zero, since the field lies in the discrete space | $10^{-10}$ of the displacement scale |
| `solve.mms` | Observed order of the $L^2$ error of Hex8 for the cubic field $u = (x^3 - 3xy^2, y^3 - 3x^2y, 0)$, meshes of 8 and 16 cells per side | 2 {cite:p}`Ciarlet1978_EllipticFEM` | $\pm 0.15$ |
| `solve.mms` | Observed order of the largest and the root-mean-square nodal error of Hex8 | 2 (supercloseness on boxes) | $\pm 0.25$ |
| `solve.mms` | Observed order of the $L^2$ error of Hex20 and Hex27 for the cubic field, 4 and 8 cells per side | 3 {cite:p}`Ciarlet1978_EllipticFEM` | $\pm 0.15$ |
| `solve.mms` | $L^2$ error of Hex20 and Hex27 for the cubic field | Closed-form interpolation error | relative $10^{-10}$ |
| `solve.time_order` | Default TSALPHA2 parameters α_m, α_f, γ, β | 1/2, 1/2, 1/2, 1/4, which give the trapezoidal rule | exact equality |
| `solve.time_order` | Energy-norm state error of a one-degree-of-freedom oscillator at t = 1, for Δt from $2^{-6}$ to $2^{-9}$ | Exact error of the trapezoidal rule, $2\lvert\sin((\omega t - n\theta)/2)\rvert$ with $\theta = 2\arctan(\omega\,\Delta t/2)$ | $10^{-10}$ |
| `solve.time_order` | Observed order in Δt | 2 | at least 1.9 |
| `solve.time_order` | Relative period elongation, and energy drift | $\omega\,\Delta t/\theta - 1$, and zero | $10^{-10}$, and $10^{-12}$ |
| `solve.time_order` | Free vibration of a cube from its first discrete mode φ | $u_0 \varphi \cos(\omega_h t)$, and $u_0 \varphi \cos(n\theta)$ | $10^{-3} u_0$, and $10^{-12} u_0$ |
| `solve.arc_length` | Load factor at every step of the path of a shallow arch of two bars, through its two limit points and back, with the two constraints | $E A\,(h^2 - z^2)\,z / L^3$ at the height z of the apex | $10^{-7}$ of the limit load |
| `solve.arc_length` | The same arch under a soft column, whose path snaps back | The same force, and that of the column | $10^{-7}$ of the limit load |
| `kin.finite_strain` | S (total Lagrangian) and σ (updated Lagrangian) at every integration point of a distorted Hex8 under uniaxial stress and simple shear, with and without a superposed rotation, for the Saint Venant–Kirchhoff and neo-Hookean laws | Closed forms {cite:p}`Holzapfel2000,BonetWood2008` | relative $10^{-9}$ |
| `kin.finite_strain` | Internal force and tangent of the two formulations for the same motion, and the force on a box element | Each other, and the nodal reaction $P a_I$ with $P = F S$ | relative $10^{-9}$ |
| `kin.finite_strain` | Stress and internal force under rigid rotations of 30 and 90 degrees about a skew axis | Zero | $10^{-12} E$ |
| `kin.finite_strain` | Interior node of a 2 × 2 × 2 block, and the reported strain (E or e) and stress (S or σ) | The homogeneous motion | relative $10^{-9}$ |
| `kin.beam_corotational` | K_T of `kin::beam::Corotational` with a synthetic local response, in 2D and 3D, at large rotations and after a commit | Central difference of the global force | relative $10^{-8}$ |
| `elem.truss_kinematics` | K_T of a bar of two and of three nodes, in 2D and 3D, under each exact formulation of `kin::truss` and under one written in the test, at a stretched, rotated and bent state | Central difference of the internal force, and its own transpose | relative $2 \cdot 10^{-6}$, and relative $10^{-10}$ |
| `elem.truss_kinematics` | Strain and internal force of those bars under a rigid rotation about a skew axis with a translation | Zero | $10^{-13}$, and $10^{-9} E A$ |
| `elem.truss_kinematics` | End forces and point strains of a bar stretched by λ = 1.08 and rotated | N = A c σ(s) s′ along the rotated axis, and s(λ) | relative $10^{-9}$, and relative $10^{-12}$ |
| `elem.truss_kinematics` | Apex force of a shallow two-bar arch of corotational bars taken through its limit point and its flat position, and its descent under a load below the limit | P = 2 E A (l − L)/L (h − v)/l in closed form | relative $10^{-10}$, and relative $10^{-5}$ |
| `kin.beam_corotational` | Local degrees of freedom of a rigid motion, a 2D rotation of 1.5π and a 3D rotation about a skew axis, also beyond π in two steps | Zero | $10^{-12}$ |
| `kin.beam_corotational` | Force after a commit at the current configuration, and force under a superposed rotation Q | Unchanged, and Q f | relative $10^{-12}$, and relative $10^{-10}$ |
| `elem.big_rotation` | Tip of a cantilever of twenty two-node corotational beams (2D and 3D) rolled up by an end moment, up to a full circle | Circular arc of curvature κ = M/EI | $0.005 L$ in each coordinate |
| `elem.plate` | Center deflection of a simply supported square plate under uniform pressure, MITC4, MITC9 and MITC16, a/t = 100 | Navier series of Kirchhoff plate theory, summed by the test | 1 % on the 16 × 16 mesh, 5 % on 4 × 4 and 8 × 8 |
| `elem.plate` | Center deflection on a 4 × 4 mesh at a/t = 10 000, where a locking element would fail | Navier series | 5 % |
| `elem.plate` | Mirror symmetry of the deflection on an 8 × 8 mesh | Exact for a symmetric mesh and load | $10^{-9}$ of the center deflection |
| `rc.section` | EA of the fiber section of `rc::make_section` at zero strain, on four fiber grids | Transformed section, with each bar counted as n A | relative $10^{-12}$ |
| `rc.section` | First-yield moments, uncracked ($M_y$, $M_z$) and cracked ($M_y$ and the neutral-axis depth) | Hand calculation, with the cracked transformed section of {cite:t}`ParkPaulay1975_RCStructures` | 1 % |
| `fe2.consistency` | EA, EI_y, EI_z, the zero off-diagonal terms and the section forces homogenized from an elastic prism of Hex27 with ν = 0 | E A and E I, exact for uniform stretch and pure bending | relative $10^{-8}$ |
| `fe2.consistency` | Shear and torsion terms of the same tangent | Energy bounds, from $1/(L^2/(12EI) + 1/(\kappa G A))$ to $(12EI/L^2)\,n^2/(n^2-1)$ in shear and from $GJ$ to $G I_p$ in torsion | the bounds widened by $10^{-8}$ |
| `fe2.consistency` | Local section forces and macro strains of a two-way elastic cantilever under end moments and axial force | The single-scale beam | $10^{-8}$ of an energy scale |
| `fe2.consistency` | Hill–Mandel condition, the macro work against $\int \sigma : \Delta\varepsilon \, dV$ over the prism, and the energy stored by the tangent | Equal | relative $10^{-8}$ |
| `io.schema` | Every label table, VTK legend, CSV column list, option prefix and schema id that the library writes | `tests/data/schema.txt`, line by line | exact text |

`io.schema` is not a numerical check. It pins the strings of the output files, so that a
change to them is a declared change.

The patch tests solve through `fall_n::NonlinearAnalysis` with one Newton step on elastic
materials. `bc.constraints` runs the same kind of check through `fall_n::LinearAnalysis`.

## Solution verification

The library has no estimator of the discretization error of a model. Solution verification of
an analysis built with it is a refinement study that the user runs. Some tests and examples
measure the discretization error of a fixed problem and show how such a study reads.

- `solve.mms` measures the nodal and $L^2$ errors of Hex8, Hex20 and Hex27 on meshes of 2 to
  16 cells per side. It computes the observed order
  $p = \log(e_\text{coarse}/e_\text{fine})/\log 2$ from the two finest meshes.
- `elem.plate` measures the error of the center deflection against the value of first-order
  shear theory, which is the limit of the discretization. The error must fall at each
  refinement from 4 × 4 to 8 × 8 to 16 × 16.
- `rc.section` measures the error of EI_y and EI_z of a fiber section on four fiber grids. The
  midpoint rule in each patch makes it exactly $C/m^2$ for a grid refined m times, and the test
  checks the observed order 2 to within $10^{-6}$.
- `solve.time_order` measures the error in time on four step sizes, as in the table above.
- `elem.big_rotation` bounds its discretization error by analysis. In equilibrium the nodes of
  the discrete arc lie on a circle of radius $(\phi/\sin\phi)/\kappa$ with
  $\phi = \kappa L/(2N)$, so twenty elements stay within 0.08 % of L of the exact tip.
- The `meshfree_efg` example measures the $L^2$ error of a meshfree discretization on three
  clouds of nodes, and the observed order.
- The `dg_interior_penalty` example measures the $L^2$ error of a discontinuous Galerkin
  discretization on three meshes, and the observed order.
- The `cantilever_beam` and `fe2_cantilever` examples give the discretization error of the
  two-node beam in closed form. With one integration point per element it is $1/(4n^2)$ of the
  bending part of the tip deflection for n elements.

## Validation

The release makes no validation claim. No test or example compares a result with a
measurement of a physical specimen. The column of the `rc_column_cyclic` example is a column
defined by the library, not a tested specimen, and its checks are hand calculations. Where an
example compares a law with its source, as the Ko–Bathe point of `material_point` does with the
uniaxial strength of {cite:t}`Ko-Bathe2026_NewConcreteMaterialModel`, the reference is the
published model.

## Compile-time rejection

The library rejects some combinations of element, formulation, law, quadrature and solver at
compile time. Each rejection is a source under `tests/<ns>/rejects/` registered with
`fall_n_compile_fail` in `tests/CMakeLists.txt`. The test `<ns>.rejects_<case>` builds the
source and passes only when the build fails with the expected diagnostic. A regular expression
in the format of GCC matches that diagnostic, so an unrelated error does not count. Each family
also has a source registered with `fall_n_compile_pass`, the positive control, which must
compile. `cmake/FallNTesting.cmake` documents both helpers. The checks carry the labels
`compile`, `api` and their namespace.

| Family | Rejected combinations | Positive control |
|---|---|---|
| `kin` | A continuum element with a shell formulation, a beam with a type that is not a formulation or with `kin::TotalLagrangian`, a shell with a type that is not a formulation or with `kin::beam::Corotational`, `kin::shell::Corotational` on any shell, and an XFEM continuum with a beam formulation. `kin::Corotational` warns as deprecated with the word "experimental", and its check builds with `-Werror=deprecated-declarations`. | `kin.rejects_continuum_ok`, `kin.rejects_beam_ok`, `kin.rejects_shell_ok`, `kin.rejects_xfem_ok` |
| `elem` | A truss outside 2D and 3D, with other than two or three nodes, or with a continuum formulation as its kinematics, and `elem::TimoshenkoBeam` with one node | `elem.rejects_ok` |
| `mat` | `mat::Plasticity` on a plane space, `mat::RadialReturn` with a hardening modulus that varies, a site without `commit`, a strain type without `set_strain` or `set_components`, and a local Newton solver with zero iterations | `mat.rejects_ok` |
| `gauss` | Gauss–Legendre orders outside 1 to 20, Gauss–Lobatto and Gauss–Radau orders outside 1 to 10 or with zero points, a simplex rule without a default for its dimension and order, a conical product outside dimensions 1 to 3, and an integrand that returns nothing | `gauss.rejects_ok` |
| `solve` | A control law that does not model `solve::Control` | `solve.rejects_ok` |
| `fe2` | `OpenMPExecutor` with a local model that is not declared thread safe, and two-way coupling over a macro solver that does not model `solve::TrialControllable` | `fe2.rejects_ok` |
| `io` | The frame VTK exporter with elements other than 3D beams and shells, section outlines and shell thickness profiles that do not model their concepts, and a thickness profile with fewer than two samples | `io.rejects_ok` |

## Examples

Each program in `examples/` builds its model in code, checks the result against a reference,
writes a CSV file and returns 0 when every check passes. CTest runs it as `example.<name>`.
The tolerances below are those of each `main.cpp`. The README of each example derives its
reference values.

| Example | Quantity checked | Reference | Tolerance |
|---|---|---|---|
| `cube_linear` | Every nodal displacement of an elastic cube of 4 × 4 × 4 Hex8 under uniaxial traction | The exact linear field $u_z = \sigma z/E$, $u_x = -\nu\sigma x/E$, $u_y = -\nu\sigma y/E$ | $10^{-8}$ of $\sigma L/E$ |
| `cantilever_beam` | Tip deflection of a cantilever of twenty two-node Timoshenko elements | $PL^3/(3EI) + PL/(\kappa G A)$ {cite:p}`Timoshenko1921` | relative $10^{-3}$ |
| `material_point` | Menegotto–Pinto stress at ε_y on the first branch | $f_y[b + (1-b)\,2^{-1/R_0}]$ | 1 % of f_y |
| `material_point` | Menegotto–Pinto stress against the elastic line through the last reversal and against the hardening asymptote | Never crosses either | $10^{-6}$ MPa |
| `material_point` | Kent–Park peak stress and its strain | −f'c at −0.002 {cite:p}`KentPark1971_FlexuralMembersConfinedConcrete` | 1 % of f'c, strain $\pm 10^{-5}$ |
| `material_point` | Kent–Park tensile stress once cracked | Between 0 and f_t | bounds |
| `material_point` | Ko–Bathe 3D strength in uniaxial compression | f'c {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel` | 8 % of f'c |
| `fiber_section` | Initial flexural stiffness of a reinforced-concrete fiber section | $E_c b h^3/12 + E_s \sum A_i z_i^2$ | 2 % |
| `fiber_section` | Moment at first yield of the bottom bars under constant axial load | Strain compatibility with the Kent–Park parabola | 5 % |
| `fiber_section` | Moment before the top face reaches the strain 0.002 | Nondecreasing | every step |
| `rc_column_cyclic` | Secant stiffness of the first lateral step of a fiber-beam column | $3EI/L^3$ of the elastic section | 5 % |
| `rc_column_cyclic` | Convergence of every step | SNES converged, not accepted on a small residual | every step |
| `rc_column_cyclic` | Base shear at the first +2 % drift peak | Between $V_y = M_y/L$ (first yield, by hand) and $1.5 V_n$ (stress block of {cite:t}`ACI318_2019`) | bounds |
| `rc_column_cyclic` | Largest base shear of the second cycle against the first, at each drift | Equal | 15 % |
| `dynamic_frame` | Period of the sway mode of a portal frame of two-node Timoshenko beams in undamped free vibration | $2\pi\sqrt{m/k}$ with the stiffness $k = 24EI/(h^3(1+\Phi))$ of two fixed-guided Timoshenko columns | relative $10^{-3}$ |
| `dynamic_frame` | Logarithmic decrement of the same frame with Rayleigh damping | $2\pi\zeta/\sqrt{1-\zeta^2}$ | relative $5 \times 10^{-4}$ |
| `solver_tuner` | Iterations of `solve::RegularizedNewton` with the options that the cultural algorithm finds, on a Saint Venant–Kirchhoff cube stretched to λ = 2.5 by a dead load | The default options with their cheapest number of equal steps from 1 to 6 | fewer |
| `solver_tuner` | Every nodal displacement at the end of each path | The uniform stretch $u_z = (\lambda - 1) z$, $u_x = u_y = 0$ {cite:p}`BonetWood2008` | $10^{-4}$ of $(\lambda - 1) a$ |
| `solver_tuner` | Best traits and best-fitness history of a second search with the same seed | Those of the first search | bit for bit |
| `xfem_notched_beam` | Energy balance of a notched beam with one cohesive crack plane (`xfem::Continuum`) at every step | External work $W$ (trapezoidal sum) = stored energy $U$ + energy $\Gamma$ dissipated by the cohesive law | trapezoidal error bound of $W$ plus $10^{-9} W$ |
| `xfem_notched_beam` | Convergence of every step | Newton converged, not accepted on a small residual | every step |
| `meshfree_efg` | Displacement and stress of a patch of irregular nodes discretized by the element-free Galerkin method {cite:p}`Belytschko1994_ElementFreeGalerkin`, a problem without a mesh | The linear field on its boundary | relative $10^{-10}$ |
| `meshfree_efg` | Tip deflection of an elastic cantilever in plane strain, and the order of the $L^2$ error of its displacement | The closed form of the theory of elasticity, order 2 | relative $2 \times 10^{-3}$, order above 1.8 |
| `meshfree_efg` | Deflection that the tip of an elastoplastic cantilever recovers when it is unloaded | The deflection of the elastic body | relative $10^{-6}$ |
| `dg_interior_penalty` | Displacement of a patch of distorted cells that share no node, discretized by the symmetric interior penalty method {cite:p}`Arnold1982_InteriorPenalty` | The linear field on its boundary, without jumps | relative $10^{-10}$ |
| `dg_interior_penalty` | Order of the $L^2$ error of the displacement of an elastic cube {cite:p}`Riviere2003_DiscontinuousElasticity` | The gradient of a harmonic function, order 2 | order above 1.9 |
| `fe2_cantilever` | EA, EI_y and EI_z homogenized from the local prisms | E A, E I_y, E I_z | 1 %, 2 %, 2 % |
| `fe2_cantilever` | N, M_y and M_z of each local model against the macro section forces | Equilibrium | 1 % |
| `fe2_cantilever` | Tip deflections of the two-way run | $PL^3/(3EI) + PL/(\kappa G A)$ | 2 % |
| `fe2_column` | Base shear of a two-way FE² column before the first crack of its local model | A single-scale run with the homogenized tangent D_P at the base | $f\delta + 10^{-3} + 10^{-3}$, derived in the README of the example |
| `fe2_column` | Stop reason of every two-way step | `converged`: force residual ≤ $10^{-3}$, tangent residual ≤ $10^{-2}$ | every step |

## What the release does not verify

Some parts of the release are experimental or have only minimal tests. The
{doc}`limitations` page lists them with the other known limitations.

- `kin::Corotational`, the corotational continuum formulation, is experimental and unverified.
  No test checks its results. Each use warns at compile time, which
  `kin.rejects_corotational_warns` checks, and `Model::setup` logs a warning for a model that
  holds such an element.
- `kin::shell::Corotational` fails to compile on a shell element, which
  `kin.rejects_shell_corotational` checks. Shells use `kin::shell::SmallRotation`.
- `xfem::Continuum` beyond small strain is experimental.
- The section tangent that a continuum local model returns to the macro scale is the condensed
  stiffness in chord coordinates. `fe2.consistency` checks it in those coordinates on an
  elastic local model.

## Running the checks

The tests carry a cost label and the label of their namespace. A `unit` test takes under 3 s
on its own in a Release build, an `integration` test 3 to 60 s, and a `slow` test longer. No
test of 0.1.0 takes longer than 60 s, so the label `slow` and the target `fall_n_slow_tests`
are empty. The compile checks carry `compile`, the examples `example` and the reference
benchmarks `bench`.
The tests that run on two and three ranks with `mpiexec` carry `mpi`, and the consumer project of
`tests/consumer` carries `consumer`. The aggregate targets `fall_n_unit_tests`,
`fall_n_integration_tests` and `fall_n_slow_tests` build the executables of their label.

On Linux, with the presets of `CMakePresets.json`:

```bash
cmake --preset debug
cmake --build build --target fall_n_unit_tests fall_n_integration_tests
ctest --preset unit
ctest --test-dir build -L "^(unit|integration)$" --output-on-failure
```

The test presets are `unit`, `fast` (unit and integration) and `all`. The compile checks build
their own sources. The examples are the targets `fall_n_example_<name>` and the benchmarks
the targets `fall_n_bench_<name>`, which exist when fall_n is the top-level project and which
the default build target includes:

```bash
ctest --test-dir build -L "^compile$" --output-on-failure --parallel 4
cmake --build build
ctest --test-dir build -L "^example$" --output-on-failure
ctest --test-dir build -L "^bench$" --output-on-failure
```

Each test checks its own references, and the continuous integration runs the tests and the
examples on every change. It does not compare the outputs of a change with those of the
commit before it. The maintainers make that comparison before a change lands. They run the
tests and the examples on both commits and compare the two output trees with
`tools/golden/compare.py`, which masks only the fields that `tools/golden/volatile.json` lists,
each with its reason. A change that moves a number is declared in the changelog as
**Changes results**. A weekly lane of the continuous integration that builds the base and the
tip and compares their outputs is planned for 0.2.

`CONTRIBUTING.md` gives the same steps for Windows and the rules for adding a test.
