# Materials

The materials module holds the constitutive models and the machinery that
integrates them. Its organising idea is a strict separation between three
responsibilities, composed through concepts:

1. a **constitutive relation** — the stress/strain law,
2. a **constitutive integrator** — how the relation is advanced over a step,
3. a **type-erased wrapper** (`Material<Policy>`) — a uniform interface so a
   heterogeneous container can hold materials of different laws.

The borrowed views `MaterialConstRef` / `MaterialRef` provide non-owning
erased access for the assembly hot path.

## State discipline

Every constitutive law advances committed state only when a step is accepted.
The chain is explicit: **trial → commit → (or) rollback → checkpoint**. A
diverged solve calls `restore_checkpoint` and retries; it never leaves
half-updated internal variables behind. This is what lets the nonlinear
drivers bisect, switch Newton↔LM, or run arc-length continuation on a
softening material without corrupting its history.

New constitutive laws must implement this chain. See {doc}`contributing`.

## Concrete

**Ko–Bathe 3D concrete** (`KoBatheConcrete3D`) is the flagship law: a triaxial
concrete model with octahedral invariants, crack-band regularization and
cyclic crack opening/closure {cite}`KoBathe2026`. The octahedral shear stress
is $\tau_o = \sqrt{2J_2/3}$; the cracking envelope, softening and closure are
driven from the octahedral invariants of the trial state.

:::{warning}
`KoBatheConcrete3D` reads a family of `KOBATHE_*` environment variables that
alter physical results (formation-anchor cap, closure stiffness fraction,
viscous ratchet). They are latched per process on first use. Any executable
that instantiates this material — including FE² submodels — is affected. See
the full table in {doc}`configuration`.
:::

The smeared-crack models regularize localization with the **crack-band
theory** {cite}`BazantOh1983`, scaling the softening branch by the element
size so the dissipated fracture energy is mesh-objective. The optional
fixed multi-directional crack variant follows {cite}`deBorstNauta1985`, with
an angular threshold to avoid the stress locking of forced orthogonality
{cite}`RotsBlaauwendraad1989`.

Companion concrete laws include `FixedCrackBandConcrete3D`,
`CyclicCrackBandConcrete3D` and `KentParkConcrete` (confined concrete,
{cite}`KentPark1971`).

## Steel

**Menegotto–Pinto** (`MenegottoPintoSteel`) provides the cyclic reinforcing
steel law with Bauschinger rounding {cite}`MenegottoPinto1973`, used both as a
uniaxial fiber material and inside the reinforced sections.

## Finite-strain damage

`FiniteStrainDamageRelation` is the library's first finite-strain inelastic
continuum law: an elastic finite-strain response degraded by a scalar
isotropic damage variable. Its semantics, verified against the code, are:

- driving force $Y = \lVert \mathbf{E}_+ \rVert$, the norm of the positive
  (tensile) spectral part of the Green–Lagrange strain $\mathbf{E}$;
- history $\kappa_{n+1} = \max(\kappa_n, Y)$ — rate-independent, irreversible;
- damage $d = 1 - \exp\!\big(-(\kappa - \kappa_0)/\kappa_f\big)$ for
  $\kappa > \kappa_0$;
- degradation $g(d) = r + (1-r)(1-d)^2$ with residual stiffness $r$;
- effective stress $\mathbf{S} = g(d)\,\mathbf{S}_0(\mathbf{E})$.

The work-conjugate pair it degrades is $(\mathbf{E},\ \text{2nd
Piola–Kirchhoff } \mathbf{S})$; $\kappa_0$ and $\kappa_f$ carry
strain-equivalent units.

## Fiber sections

`FiberSection` composes uniaxial materials (concrete, steel) over a
cross-section to produce a beam/column section response by numerical
integration of the fiber stresses. `RCSectionBuilder` and
`FiberSectionFactory` assemble reinforced-concrete sections (patches and
rebar layers) from geometric parameters.

:::{important}
Only the **axial–flexural** response goes through the fibers. For a 6-component
section, the shear ($V = k\,GA\,\gamma$) and torsion ($T = GJ\,\theta'$)
contributions are **linear-elastic and uncoupled** from fiber yielding — they
are added from constant $k\,GA$ / $GJ$ terms, not from the fiber integration.
Consequently `FiberSection::young_modulus()` returns `0` as a
concept-satisfying sentinel (a section has no single modulus), not a physical
value; use `shear_modulus()` / `torsional_constant()` for the elastic terms.
:::

## Local return map

Continuum constitutive laws that need a local nonlinear solve (plastic return
mapping, damage consistency) use `NewtonLocalSolver` over a
`LocalNonlinearProblem`. Two contract details matter for callers:

- Its convergence test is an **absolute** residual-norm tolerance
  (`tolerance_ = 1e-12`), so it is unit-dependent — a model posed in Pa and one
  in MPa are not judged on the same scale.
- The solve advances committed state only after the surrounding integrator
  accepts the step (the commit/rollback chain above); a non-converged local
  solve is surfaced through the integrator, not by throwing.

## Voigt conventions

Symmetric tensors are carried in Voigt form (`VoigtVector<N>`). The component
order is load-bearing and shared across the library:

| $N$ | dim | order |
|---|---|---|
| 1 | 1 | $[xx]$ |
| 3 | 2 | $[xx,\ yy,\ xy]$ |
| 6 | 3 | $[xx,\ yy,\ zz,\ yz,\ xz,\ xy]$ |

`VoigtVector::matrix()` rebuilds the symmetric tensor placing each
off-diagonal directly, with **no** $\tfrac12$ factor — i.e. it assumes
stress-like components. `Strain<N>` stores engineering shear
$\gamma_{ij} = 2\varepsilon_{ij}$, so `matrix()` is tensor-correct for stress,
not for engineering strain.
