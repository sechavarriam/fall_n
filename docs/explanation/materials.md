# Material theory

A constitutive law maps the strain of one point to its stress and to the tangent D = ∂σ/∂ε.
This page states, for each law of the release, what it models, its parameters, its equations
with their source, the tangent it returns and every place where the code departs from the
source. The symbols are those of {doc}`../reference/notation`. The members of each type are in
{doc}`../reference/api/mat`, and {doc}`../guides/add-material` shows how to write a law.

A law reads its parameters in whatever consistent units the model uses, unless this page says
otherwise. The concrete laws whose coefficients come from empirical fits need stresses in MPa
(Kent–Park, Ko–Bathe and the crack-band laws). {doc}`../reference/units` lists the unit
systems.

## Strain and stress in Voigt form

Strains and stresses are symmetric tensors stored as Voigt vectors, `fall_n::mat::Strain<N>`
and `fall_n::mat::Stress<N>`, both built on `fall_n::mat::VoigtVector<N>`
{cite:p}`Belytschko2014_NonlinearFEM`. The component order is shared by every law, element
and exporter.

| N | Dimension | Order |
|---|---|---|
| 1 | 1 | (xx) |
| 3 | 2 | (xx, yy, xy) |
| 6 | 3 | (xx, yy, zz, yz, xz, xy) |

The normal components of a strain are the tensor components ε_ii. Its shear components are
engineering strains γ_ij = 2ε_ij, so that the Voigt product σ · ε equals σ : ε. A stress
holds tensor components, without a factor on the shear entries. `VoigtVector::matrix()`
places each component in a symmetric matrix as it is. For a stress the result is the stress
tensor. For a strain its off-diagonal entries are γ_ij, so it is not the strain tensor.

A fourth-order tensor `fall_n::math::Tensor4<dim>` stores the component ℂ_ijkl once per pair
of Voigt indices, with no factor on shear rows or columns. The double contraction ℂ : ε is
then the matrix product with the engineering-shear vector, and its result holds tensor
components. The isotropic tensor has μ on each shear diagonal entry, so σ₁₂ = μ γ₁₂ = 2μ ε₁₂.
Every tangent D of the library follows this mixed form. It maps an increment of engineering
strain to an increment of tensor stress. The tests `math.tensors` (contraction with shear) and
`mat.voigt_vector` check the convention.

## Constitutive spaces

A constitutive space is a tag type that pairs a strain measure with its work conjugate. A law
declares its space as `space_type`, and elements and material points are written against the
space. The spaces of the release are in `mat/spaces.hh`.

| Space | Strain | Work conjugate |
|---|---|---|
| `mat::Uniaxial` | ε_xx | σ_xx |
| `mat::Plane2D` | (ε_xx, ε_yy, γ_xy) | (σ_xx, σ_yy, σ_xy) |
| `mat::Solid3D` | (ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy) | (σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy) |
| `mat::Timoshenko3D` | (ε, κ_y, κ_z, γ_y, γ_z, θ′) | (N, M_y, M_z, V_y, V_z, T) |
| `mat::Timoshenko2D` | (ε, κ, γ) | (N, M, V) |
| `mat::EulerBernoulli2D` | (ε, κ) | (N, M) |
| `mat::Shell3D` | (ε₁₁, ε₂₂, γ₁₂, κ₁₁, κ₂₂, κ₁₂, γ₁₃, γ₂₃) | (N₁₁, N₂₂, N₁₂, M₁₁, M₂₂, M₁₂, Q₁, Q₂) |

The first three are continuum spaces, `mat::ContinuumSpace<N>`. Whether `mat::Plane2D` holds
plane stress or plane strain is a property of the law, not of the space. The beam spaces
follow the shear-deformable beam of {cite:t}`Timoshenko1921`, and the shell space the
Mindlin–Reissner section {cite:p}`zienkiewicz2`. In the shell space γ₁₂ and κ₁₂ are
engineering components, twice the tensor component. {doc}`elements` describes which element
uses which space.

## Laws, materials and points

### The law

A law is a functional and keeps no state. The concept `mat::ConstitutiveLaw` asks for
`space_type` and for `respond(in, out)` on a const law. From the strain ε and the committed
internal variables αₙ of a point, `respond` gives the stress σ, the variables αₙ₊₁ after the
increment and, when asked, the tangent D = ∂σ/∂ε. It never changes αₙ, so the trial state of a
step is computed from the committed history
{cite:p}`SimoHughes1998_ComputationalInelasticity`.

A law declares only the parts that it has.

- `variables_type` names the internal variables α. A law without it has no memory.
- `measures_type` names the kinematic carrier, for a law that reads it besides the strain.
- `host_context_type` names what the law reads from the host of the point, such as the band
  width of a cell. A source that goes with the law computes it, and the elements know nothing
  of it. A material without a source gives every point the neutral context of its law.
- `linearize` gives the tangent of a trial that `respond` already solved, and the law then
  models `mat::LinearizableLaw`.

One law object serves every point of its material, in any number of threads.
{doc}`../guides/add-material` shows how to write one.

### The material and its points

`fall_n::Material<Space>` holds one law behind a virtual interface. It applies the external
polymorphism pattern {cite:p}`Cleeland1997_ExternalPolymorphism` as value-semantic type erasure
{cite:p}`Iglberger2023_DesignPrinciplesCpp`, so elements of different laws can share one
container. Built from a law, `Material{law}` deduces its space from the law. A material is
immutable and has no state, and a copy of it is the same material.

The state belongs to the points. The state of a point is the pair of its strain and its
committed internal variables. An element or a section asks its material for all its points at
once and keeps them in one block, which stores the committed α of each point and one trial.
`Material::point()` gives one point on its own, a `mat::MaterialPoint`. The point of a typed
material, `mat::LawMaterial{law}.point()`, is the same class over the typed set: it evaluates
the law without a virtual call and returns its variables by their type.

A point offers the same operations for every law.

- `stress(ε)` and `tangent(ε)` evaluate at ε with the committed internal variables. Nothing
  changes.
- `commit(ε)` accepts a converged strain, and `revert()` discards what was not committed. The
  point promotes the trial that it evaluated at ε, or evaluates there when its last trial was
  elsewhere.
- `initial_tangent()` is D₀, the tangent of the virgin point. It does not change when the point
  commits. Elements assemble their initial stiffness K_0 from it, so Rayleigh damping built on
  K_0 does not depend on a preload (tests `mat.initial_tangent`, `elem.linear_stiffness`,
  `xfem.linear_stiffness` and `solve.dynamic_analysis`).
- `variables()` reads the committed internal variables and `set_variables(mat::AnyRef)`
  replaces them with those of another point. `takes_variables()` says whether the point keeps
  any (test `mat.state_injection`).
- A copy of a point is an independent state.

`mat::LawMaterial<Law>` is the material with the type of its law visible, and its points are a
`mat::PointBlock<Law>`. `Model{domain, law}` deduces elements with such points, where the law
is evaluated with no virtual call. A material can also carry a failure criterion that follows
the accepted increments of each point, `material.with(criterion)`.

A continuum element evaluates its points with the history that each one committed. It
passes the kinematic state of the point, `kin::Measures`, to a law that reads it, and the
active Voigt strain to any other law. {doc}`state` describes the commit and revert of a whole
model, and {doc}`elements` the strain and stress measures of each kinematic formulation.

The example `material_point` builds materials from three laws and asks each one for its points.
The space of a material comes from its law.

```{literalinclude} ../../examples/material_point/main.cpp
:language: cpp
:start-at: // Laws with their parameters
:end-before: // History to seed
:dedent: 4
```

### Local Newton solves

Laws that solve a nonlinear equation at the point (the plastic return, the damage update)
use `mat::Newton` {cite:p}`Deuflhard2011_NewtonMethods`. It stops with convergence when the
residual norm drops below max(atol, rtol · scale), where scale is the residual scale that the
problem declares, atol = 10⁻¹² and rtol = 10⁻¹⁴. Its cap is 20 iterations by default. The step
control is the full Newton step, or `mat::Backtracking`, which halves the step until the
residual passes the Armijo sufficient-decrease test {cite:p}`Armijo1966_Minimization`.

An iterate left at the cap is accepted only when it stalled on round-off, that is when the
residual is finite and the last Newton correction is at most 10⁻⁸ times the norm of the unknown
(`mat::step_rtol`, the default `-snes_stol` of PETSc {cite:p}`PETScUsersManual2026`). Otherwise
the evaluation throws `fall_n::DomainError`, and the global solver cuts the step instead of
accepting the point. The commit of a converged step keeps the last iterate and does not throw.
The test `mat.plasticity` checks both cases.

## Linear elasticity

`fall_n::mat::LinearElastic3D` takes the Young's modulus E [F/L²] and the Poisson's ratio ν.
With the Lamé constants λ = Eν/((1 + ν)(1 − 2ν)) and μ = G = E/(2(1 + ν)) it returns
σ = λ tr(ε) I + 2μ ε {cite:p}`Hughes2000_FEMlinearStaticDynamic`. In Voigt form D has λ + 2μ on
the normal diagonal, λ off it and μ on the three shear diagonal entries. D is positive definite
for E > 0 and −1 < ν < ½. The law does not check ν, and ν = ½ divides by zero.
`mat::LinearElastic1D` is the uniaxial law σ = E ε. Both are linear laws with a constant D.

`mat::ElasticSection3D` builds a Timoshenko section from `mat::Section3DParameters`: E, G, the
area A, the second moments I_y and I_z, the torsional constant J and the shear correction
factors k_y and k_z (5/6 by default, the factor of a solid rectangle). Its tangent is diagonal
{cite:p}`Timoshenko1921`,

$$
D = \operatorname{diag}(EA,\; EI_y,\; EI_z,\; k_y GA,\; k_z GA,\; GJ).
$$

The diagonal form holds when y and z are principal axes through the centroid and the shear
center coincides with the centroid. `set_matrix()` replaces D with any 6 × 6 matrix for a
section without that symmetry. `mat::ElasticSection2D` has D = diag(EA, EI, kGA) with k = 5/6
by default. Every other field is 0 by default, which gives D = 0.

`mat::ElasticShellSection` builds a homogeneous isotropic shell section from
`mat::ShellParameters`: E, ν, the thickness t and the transverse shear factor k (5/6 by default,
which matches the shear energy of a parabolic distribution through the thickness). With
C₀ = [1 ν 0; ν 1 0; 0 0 (1 − ν)/2] {cite:p}`Oñate2013_StructuralFEM2`,

$$
D = \operatorname{blkdiag}\!\left(\frac{E t}{1-\nu^2} C_0,\;
\frac{E t^3}{12(1-\nu^2)} C_0,\; k G t\, I_2\right).
$$

There is no membrane–bending coupling, which holds for a section symmetric about its
mid-surface. `set_matrix()` replaces D for a laminate.

## Plasticity

`fall_n::mat::Plasticity` is rate-independent small-strain plasticity composed from parts
given as template arguments: a yield criterion, a hardening law, a flow rule, a yield function
and a return algorithm. `mat::J2Plasticity<Space>` names the von Mises composition
(`mat::VonMises`, `mat::LinearIsotropicHardening`, `mat::AssociatedFlow`, the yield function
f = q − σ_y and `mat::RadialReturn`). Its constants are `mat::PlasticityParameters`: E, ν, the
initial yield stress σ_y0 and the hardening modulus H, all zero by default. The law implements
the elastic predictor, the plastic corrector and the consistent tangent of J₂ flow theory with
isotropic hardening {cite:p}`SimoHughes1998_ComputationalInelasticity,SimoTaylor1985_ConsistentTangent`.

In three dimensions, with the committed plastic strain εᵖ and equivalent plastic strain ε̄ᵖ,

$$
\sigma_\mathrm{tr} = D^e(\varepsilon - \varepsilon^p),\qquad
s = \operatorname{dev}\sigma_\mathrm{tr},\qquad
q = \sqrt{\tfrac32}\,\lVert s\rVert,\qquad
f_\mathrm{tr} = q - (\sigma_{y0} + H\,\bar\varepsilon^p),
$$

where ‖s‖² = s₁² + s₂² + s₃² + 2(s₄² + s₅² + s₆²) is the tensor norm. The step is elastic for
f_tr ≤ 0. Otherwise the multiplier, the flow direction and the update are

$$
\Delta\gamma = \frac{f_\mathrm{tr}}{\sqrt{2/3}\,(3G + H)},\qquad
\hat n = \frac{s}{\lVert s\rVert},\qquad
\sigma = \sigma_\mathrm{tr} - 2G\,\Delta\gamma\,\hat n,\qquad
\bar\varepsilon^p \leftarrow \bar\varepsilon^p + \sqrt{\tfrac23}\,\Delta\gamma .
$$

The plastic strain grows by Δγ n̂ with its shear components doubled. The tangent is the
derivative of this discrete update, not of the rate equations,

$$
D = D^e - (2G)^2\frac{\Delta\gamma}{\lVert s\rVert}\,P_\mathrm{dev}
+ (2G)^2\left(\frac{\Delta\gamma}{\lVert s\rVert} - \frac{1}{2G + \tfrac23 H}\right)\hat n\otimes\hat n ,
$$

which is symmetric. In the uniaxial space the state is uniaxial stress. The lateral strains are
free, the elastic stiffness is E, q = |σ|, the multiplier uses E + H instead of 3G + H and
D = EH/(E + H). The plane space fails to compile (compile check
`mat.rejects_plasticity_plane`). Plane strain needs the out-of-plane stress, which three Voigt
components do not carry, and plane stress needs a return whose flow direction turns during the
correction.

Two return algorithms solve the consistency condition.

- `mat::RadialReturn` uses the closed-form multiplier above. It is the root only where f is
  linear in Δγ, so it accepts linear hardening only, and another hardening law fails to compile
  (compile check `mat.rejects_radial_return`).
- `mat::NewtonReturn` solves r(Δγ) = 0 by `mat::Newton`, from the closed-form multiplier. It
  serves any hardening law σ_y(ε̄ᵖ). The residual scale is max(σ_y, f_tr), so convergence is
  relative to the yield stress and does not depend on the stress unit. Its Jacobian is
  analytic by default. `mat::FdJacobian` differentiates by finite differences with the step
  Δγ₀/10⁶, where Δγ₀ is the multiplier that takes the trial stress to the hydrostatic axis. It
  uses a one-sided formula near Δγ = 0, so no negative multiplier is evaluated.

The constructor throws `fall_n::Error` of kind `input` unless E > 0, −1 < ν < ½ (in three
dimensions) and 3G + H > 0 (E + H > 0 in uniaxial stress). Softening as steep as the elastic
unloading leaves the consistency condition without a root.

The header states three known limitations. The closed forms hold for the von Mises criterion,
associated flow and a yield function with unit slopes, and other compositions fail to compile.
The hardening is isotropic only, because the evolution of a back stress does not receive the
flow direction. Softening (H < 0) localizes and depends on the mesh.

The test `mat.plasticity` checks the return and compares the closed-form and Newton returns.
The test `mat.tangents` compares the tangent of both returns with central differences of the
stress.

## Hyperelasticity

`fall_n::mat::Hyperelastic<Model>` puts a stored-energy function W(E) of the
Green–Lagrange strain E behind the law interface, with S = ∂W/∂E and ℂ = ∂²W/∂E²
{cite:p}`BonetWood2008,Holzapfel2000`. `mat::SvkElastic<dim>` and `mat::NeoHookeanElastic<dim>`
name the two models of the release.

`mat::SaintVenantKirchhoff<dim>` is Hooke's law written in E and S,

$$
W = \tfrac{\lambda}{2}(\operatorname{tr}E)^2 + \mu\,E : E,\qquad
S = \lambda(\operatorname{tr}E)\,I + 2\mu E,\qquad
\mathbb{C} = \lambda\, I\otimes I + 2\mu\,\mathbb{I}^\mathrm{sym}.
$$

ℂ is constant, so the relation is a linear law. W stays bounded as det F → 0, so the model does
not resist total compression. It suits large rotations with moderate strains.

`mat::NeoHookean<dim>` is the compressible model with a logarithmic volumetric term. With
C = I + 2E and J = det F = √(det C), in three dimensions,

$$
W = \tfrac{\mu}{2}(\operatorname{tr}C - 3) - \mu\ln J + \tfrac{\lambda}{2}(\ln J)^2,\qquad
S = \mu(I - C^{-1}) + \lambda(\ln J)\,C^{-1},
$$

$$
\mathbb{C}_{IJKL} = \lambda\, C^{-1}_{IJ} C^{-1}_{KL}
+ (\mu - \lambda\ln J)\left(C^{-1}_{IK} C^{-1}_{JL} + C^{-1}_{IL} C^{-1}_{JK}\right).
$$

W grows without bound as det F → 0⁺, and the model assumes det F > 0. At E = 0 both tangents
equal the isotropic linear one. For dim < 3 both models are the three-dimensional ones in plane
strain or uniaxial strain.

Each model is built from λ and μ, or from E and ν by `from_E_nu`, which throws `fall_n::Error`
of kind `input` unless −1 < ν < ½. Given an engineering Voigt strain, the relation reads it as E
and returns S and ℂ. Given a `kin::Measures` that asks for the Cauchy stress, it returns the
Piola push-forward σ = (det F)⁻¹ F S Fᵀ and the spatial tangent 𝕔 = (det F)⁻¹ φ_*(ℂ). The tangent
is the exact derivative in the mixed Voigt form (tests `mat.hyperelastic` and `mat.tangents`).

## Finite-strain damage

`fall_n::mat::FiniteStrainDamage<Model, Driver, Evolution>` degrades the second Piola–Kirchhoff
stress of a hyperelastic model by a scalar damage {cite:p}`JirasekBazant2002_InelasticAnalysis`.
`mat::NeoHookeanDamage<dim>` and `mat::SvkDamage<dim>` use the default driver
`mat::PositiveStrainNorm` and the default evolution `mat::ExponentialDamage`. For the state
α = (κ, d) of one point,

$$
Y = \lVert E_+\rVert,\qquad
\kappa_{n+1} = \max(\kappa_n, Y),\qquad
d = d(\kappa_{n+1}),\qquad
S = g(d)\,S_0(E),
$$

where E₊ keeps the positive principal values of E, so only tensile principal strains drive
damage. The evolution law is

$$
d(\kappa) = 1 - \exp\!\left(-\frac{\kappa - \kappa_0}{\kappa_f}\right)\ \text{for}\ \kappa > \kappa_0,
\qquad g(d) = r + (1 - r)(1 - d)^2,
$$

with the constants `mat::DamageParameters`: the threshold κ₀ (10⁻⁴ by default), the softening
scale κ_f (5 · 10⁻³) and the residual stiffness ratio r (10⁻⁸), in the units of Y. The defaults
are not calibrated to a material.

The stress at a trial strain carries the damage that this strain produces, and the tangent is
its derivative {cite:p}`SimoTaylor1985_ConsistentTangent`,

$$
\frac{\partial S}{\partial E} = g(d)\,\mathbb{C}_0(E) + g'(d)\,d'(\kappa)\,S_0(E)\otimes\frac{\partial Y}{\partial E}
$$

at a loading point, and g(d) ℂ₀ on unloading. The damage term makes the tangent nonsymmetric in
general. Through a `kin::Measures` the law returns S or the push-forward σ, as the
hyperelastic relation does. A driver that receives a strain object sees the deformation
gradient F = (I + 2E)^½ of a point without rotation.

Deviation from {cite:t}`JirasekBazant2002_InelasticAnalysis`, as the header declares it. The
isotropic damage models there degrade the stress by 1 − d. This law degrades it by the
quadratic function g(d), so the fraction of stiffness lost is 1 − g(d) and not d.

The header states one known limitation. The law has no regularization, so softening localizes
in one element and the dissipated energy depends on the mesh {cite:p}`BazantOh1983_CrackBandConcrete,PijaudierCabotBazant1987_NonlocalDamage`.
The test `mat.finite_strain_damage` checks the tangent against finite differences of the
integrated stress.

## Concrete

### Kent–Park

`fall_n::mat::KentPark` is a uniaxial cyclic concrete law for fibers. Strain and stress are
positive in tension, and f'c and f_t are positive inputs. Its constants are
`mat::KentParkParameters`.

| Field | Meaning | Default |
|---|---|---|
| `fc` | compressive strength f'c of the unconfined concrete, in MPa | 0, must be set |
| `ft` | tensile strength f_t ≥ 0; 0 is concrete without tension | 0.10 f'c |
| `rho_s` | volume of hoops over volume of the confined core ρ_s | 0, unconfined |
| `fy_hoop` | yield stress f_yh of the hoops | 0 |
| `h_core` | width h′ of the confined core | 0 |
| `s_hoop` | spacing s_h of the hoops | 0 |
| `softening` | length of the tension softening line in units of ε_cr = f_t/E_c | 0, a cut-off |
| `residual_tangent` | tangent on the zero-stress tension branch over E_c | 10⁻⁶ |
| `transition` | rounding of the tension peak, in [0, 1] | 0, a corner |

The compression envelope is that of Kent and Park
{cite:p}`KentPark1971_FlexuralMembersConfinedConcrete,ParkPaulay1975_RCStructures`, with
η = ε/ε_c0,

$$
\sigma = -K f'_c\,(2\eta - \eta^2)\quad (\varepsilon_{c0} \le \varepsilon \le 0),\qquad
\sigma = -K f'_c \max\!\big(1 - Z(\varepsilon_{c0} - \varepsilon),\ 0.2\big)\quad (\varepsilon < \varepsilon_{c0}),
$$

$$
Z = \frac{0.5}{\varepsilon_{50u} + \varepsilon_{50h} - |\varepsilon_{c0}|},\qquad
\varepsilon_{50u} = \frac{3 + 0.29 f'_c}{145 f'_c - 1000},\qquad
\varepsilon_{50h} = 0.75\,\rho_s\sqrt{h'/s_h},
$$

with f'c in MPa in ε_50u. Confined concrete takes K = 1 + ρ_s f_yh/f'c and ε_c0 = −0.002 K, the
modification of Scott, Park and Priestley (1982). Unconfined concrete takes K = 1,
ε_c0 = −0.002 and ε_50h = 0. The initial modulus is E_c = 2K f'c/|ε_c0|, the slope of the
parabola at the origin, which is 1000 f'c for unconfined concrete.

In tension the stress follows E_c ε up to ε_cr = f_t/E_c, then a softening line to zero at
ε_t0 = ε_cr (1 + softening), and zero beyond it. With `transition` > 0 a parabolic arc tangent
to both lines rounds the peak. Its largest stress stays f_t and the stress still vanishes at
ε_t0. f_t = 0 cuts the tension off: the stress is zero and the tangent the residual one at every
positive strain, whatever the softening length and the rounding, as flexural theory assumes.
The test `mat.kent_park_tension` checks the rounded peak, the continuity of its tangent, the
cut-off of f_t = 0 and the cyclic rules below.

The cyclic rules are tested in this order.

1. A strain at or below the most compressive committed strain ε_min follows the compression
   envelope.
2. A tensile strain below the largest committed tensile strain ε_t,max, once the envelope has
   left the elastic line, follows the chord σ = σ_t,max ε/ε_t,max to the origin, on unloading
   and on reloading. A crack that has softened to zero carries no tension again.
3. Any other tensile strain follows the tension envelope.
4. Between ε_pl = ε_min − σ_min/E_c and zero the stress is zero, the open compression gap.
5. Between ε_min and ε_pl the stress follows the unloading line of slope E_c.

The tangent is the derivative dσ/dε of these branches. On the residual plateau, in the open gap
and on a fully open crack the stress is constant and the tangent is a small positive fraction of
E_c instead of zero (10⁻⁶ E_c on the plateau and in the gap, `residual_tangent` times E_c on the
open crack). The test `mat.tangents` checks the tangent on the smooth branches against central
differences.

Deviation from {cite:t}`KentPark1971_FlexuralMembersConfinedConcrete`, as the header declares
it. The reference gives the monotonic compression envelope only. The unloading line, the
tension branch with its rounded peak and the chord belong to this law. The chord ends at the
origin, where the tension envelope starts, so a closed strain cycle never returns more work
than it took. The flat branches carry the small tangents above.

### Ko–Bathe

`fall_n::mat::KoBathe3D` is the plastic-fracturing concrete law of
{cite:t}`Ko-Bathe2026_NewConcreteMaterialModel` in three dimensions. Stresses and moduli are in
MPa, because the fits of the source take f'c in MPa. Every coefficient comes from
`mat::KoBatheSpec` through `mat::KoBatheParameters`.

| Field of `mat::KoBatheSpec` | Meaning | Default |
|---|---|---|
| `fc_MPa` | compressive strength f'c, in MPa | 0, must be set |
| `ft_ratio` | t_p = f_t/f'c, clamped to [0.01, 0.10] | clamp(0.3 f'c^(−1/3), 0.05, 0.10) |
| `Gf_Nmm` | fracture energy G_f, in N/mm | 0.06 |
| `lb_mm` | length l_b over which the crack band spreads G_f, in mm, of a point whose host gives none | 100 |

The initial moduli are K_e = 11000 + 3.2 f'c and G_e = 9224 + 136 f'c + 3296 · 10⁻¹⁵ f'c^8.273,
in MPa (App. A of the source). The other coefficients of the fits switch at f'c = 31.7 MPa.

**Secant law.** The stress is σ = D_s(K_s, G_s) ε^e with ε^e = ε − ε^p, where D_s is the
isotropic matrix of a bulk and a shear modulus. The secant moduli follow the octahedral peaks of
the stress (Eqs. (9) to (11) of the source). With r_σ = −σ_o/f'c and r_τ = τ_o/f'c,

$$
K_s = \frac{K_e}{1 + A\,r_\sigma^{\,b-1}}\ \ (0 < r_\sigma \le 2),\qquad
G_s = \frac{G_e}{1 + c\,r_\tau^{\,d-1}},
$$

with a second branch of K_s past r_σ = 2 that keeps it continuous. K_s = K_e while σ_o ≥ 0 and
G_s = G_e while τ_o = 0. Every modulus is floored at 1 % of its initial value, a guard of the
implementation that keeps the matrices positive definite. The relation is implicit in σ_o and
τ_o, and a Newton iteration with the tangent moduli K_c and G_c solves it.

**Plastic return.** In compression the elastic strain returns to three surfaces. With the
principal elastic strains ε₁ ≥ ε₂ ≥ ε₃, the compression coordinates (Eq. (14)) are

$$
e_1 = \frac{|\varepsilon_1 + \varepsilon_2 + \varepsilon_3|}{\sqrt3},\qquad
e_2 = \frac{\varepsilon_1 + \varepsilon_2 - 2\varepsilon_3}{\sqrt6},\qquad
e_3 = \frac{\varepsilon_1 - \varepsilon_2}{\sqrt2},
$$

and surface j is f_j = e_j − f'c fp_j(ê_pj), with its own effective plastic strain ê_pj.
Associated flow gives three scalar equations
e_j − Δλ_j − f'c fp_j(ê_pj + √(2/3) Δλ_j) = 0 with Δλ_j ≥ 0 (Eqs. (15) and (27) to (30)). Each
is solved by Newton's method inside the bracket [0, e_j] of its root. A step that leaves the
bracket, or a slope that is not negative (a softening branch steeper than −1/√(2/3)), is
replaced by bisection. The Lode angle keeps its trial value.

The shape of fp₂ and fp₃ depends on ê_p1 through the fits of Eq. (C.1), which start at
ê_p1 = 0.45/K_e and 2.17/K_e with the powers 0.25 and 0.315. Their slope is unbounded at the
start: 10⁻⁹ of ê_p1 past it doubles the peak of fp₂. In a step that crosses one of those two
values the law keeps the flow that the step gathers before the crossing, a deviation from the
source. Without it the stress of a trial strain jumps by several MPa at the crossing, which
every compressed point passes once, and the Newton iteration of a model alternates between the
two sides.

At a cracked point the strain of the concrete between the cracks depends on the stress, so the
plastic strain of the step m is found together with the crack strains. With ε_i that strain,
w = ε_i + m the same strain without the flow of the step and Π(w) the plastic part of the
return of w from the state that starts the step,

$$
m = \Pi\bigl(w(m)\bigr),\qquad w(m) = \varepsilon_i(\varepsilon - \varepsilon^p_c - m) + m .
$$

The multipliers of the step are then those of one return from that state, and a step that flows
leaves the point on its surfaces, as the consistency conditions Δλ_j ≥ 0, f_j ≤ 0, Δλ_j f_j = 0
ask {cite:p}`SimoHughes1998_ComputationalInelasticity`. The law closes the gap m − Π(w(m)) by
substitution while that halves it, and then by Newton's method with a Jacobian by forward
differences and the step regularized as in the Levenberg–Marquardt method
{cite:p}`Levenberg1944_LeastSquares,Marquardt1963_Algorithm`: open cracks that keep little shear
take the strain that the flow releases and leave the Jacobian close to singular. Where the
solve from m = 0 stalls, which a large step does, the trial strain is applied in 4, 16 and then
64 equal parts, each started from the plastic strain of the one before
{cite:p}`Deuflhard2011_NewtonMethods`. It is a deviation from the source, which returns once
per step with the cracks of the last iteration.
A return that repeats on the excess of each pass and keeps every multiplier leaves the flow of
a pass that a later one relieves, as a crack that opens or closes does; the point ends inside
its surfaces and the stress depends on the order of the passes. The law repeats the return in
that way only where the solve finds no solution, which a trial strain far from the state of the
step can be.

**Cracks.** After the return, the integrated stress decides the next crack, up to three
cracks orthogonal to each other. The crack envelope is
g = τ_o − 0.944 f'c (t_p − σ_o/f'c)^0.724/w (Eq. (16)), with w the elliptic function of the
Lode angle of the Menetrey–Willam surface, and a crack forms where g > 0. Past σ_o = f_t, where
the source leaves g undefined, the law uses g = τ_o + (σ_o − f_t). Each crack adds its opening
and slip to the strain {cite:p}`RotsBlaauwendraad1989_CrackModels`. The stress across an open
crack descends along the tension band of Eqs. (22) and (23), from f_t at ε_TP = f_t/(K_e + 4G_e/3)
to zero at ε_TU = 2G_f/(f_t l_b), so that the band dissipates G_f/l_b per unit volume
{cite:p}`BazantOh1983_CrackBandConcrete`. Where l_b is too large for the band to exist, f_t is
lowered to √(2G_f (K_e + 4G_e/3)/l_b). The opening and the two slips of every crack act as
springs in series with the concrete, and the crack strains of a point are solved together, so
the stress does not depend on the order in which its cracks formed. A crack is open or closed
by its contact traction, the normal traction that its plane carries without its own opening and
with the strains of the other cracks: the opening of one crack compresses the planes of the
others through the lateral contraction of the concrete. The set of open cracks is the solution
of a linear complementarity problem with a symmetric positive definite matrix, which makes it
unique and the stress continuous where a crack closes. A closed crack keeps φ_c of its contact
traction. The shear stiffness keeps 1 − α · damage · (1 − η_S), with α the open fraction of the
crack: its contact traction over the one at its largest opening, between 0 and 1, so the shear
across a crack rises along its whole closure.
The band length l_b belongs to the place of the point. The law reads it from its host as a
`mat::BandLength`, in mm: `Material{law, source}` gives each point the band that the source
measures in its cell, for example `mat::LargestSideBand{1.0e3}` for a mesh in m, and a material
without a source gives every point the `lb_mm` of the parameters. The continuum local models of
two-scale analysis set `lb_mm` from the largest nominal side of their cells.

The header states that with f'c from 21 to 35 MPa the uniaxial compressive strength is within
8 % of f'c and the equal biaxial strength is about 1.35 f'c, above the 1.16 f'c of tests. The
test `mat.ko_bathe_compression` checks the uniaxial strength within 10 % of f'c for f'c = 21, 30
and 35 MPa, a descending branch after the peak, and a biaxial over uniaxial ratio between 1.10
and 1.40. The tests `mat.ko_bathe`, `mat.ko_bathe_fracture` and `mat.ko_bathe_tangent` cover the
coefficients, the cracks and the tangents.

**Options and crack regularization.** `mat::KoBathe3DOptions` holds the crack switches in its
group `crack` and the crack regularization in its group `stabilization`.

- `crack.angle_deg` (empty by default, experimental) lets a further crack follow the major
  principal stress when that direction is at least that angle away from every crack, the fixed
  multi-directional cracking of {cite:t}`deBorstNauta1985`. Empty keeps cracks 2 and 3
  orthogonal to the first.
- `crack.closure_stiffness` is φ_c, the fraction of the normal stiffness recovered across a
  closed crack (1 by default, experimental).
- `crack.viscous_ratchet_beta` is the relaxation factor of the crack-opening ratchet, clamped to
  [0, 1], where 1 (the default) is rate independent.
- `stabilization` holds the residual normal stress η_N in units of f_t, the shear retention η_S,
  the switch of the closure ramp that makes the shear follow the opening, with its least width
  δ_c, and a cap on the growth of the crack strain within one step.

| Options | η_N | η_S | Closure | Rate cap |
|---|---|---|---|---|
| `KoBathe3DOptions{}`, the default of `KoBathe3D` | 0.20 | 0.50 | follows the opening, δ_c = 10⁻⁵ | none |
| `KoBathe3DOptions::paper()`, the default of `KoBathePlaneStress` | 10⁻⁴ | 0.1 | abrupt switch | none |

**Tangent.** The member `tangent` of `KoBathe3DOptions` selects the tangent among the values of
`mat::Tangent`. The law takes its options when it is built and keeps that tangent, so
`KoBathe3D{30.0, {.tangent = mat::Tangent::consistent}}` is a law with the derivative of its
stress. `KoBathePlaneStress` takes the same options, and a caller that changes the tangent
starts from `KoBathe3DOptions::paper()` to keep the regularization of its default.

- `secant`, the default, is the matrix of the fracturing moduli without the plastic return. It
  is symmetric and positive definite.
- `consistent` is the derivative of the stress, with the plastic return, for a point without
  cracks. It is not symmetric while the point flows and not positive definite on the
  descending branch. A cracked point returns the secant matrix.
- `forward_fd`, `central_fd` and `central_fallback` are finite differences of the stress with
  the step h = 10⁻⁴ · max(|ε_j|, 10⁻⁵), at least 10⁻⁸. The first two are symmetrized. The
  third keeps the column of the evaluation's own tangent unless its estimates agree with it.

`fall_n::mat::KoBathePlaneStress` evaluates the 3D law at (ε_xx, ε_yy, ε_zz, 0, 0, γ_xy), where
ε_zz solves σ_zz = 0 by a bracketed Newton iteration from the committed value. It returns the
in-plane stress and the condensed tangent D_pp − D_pz D_zp/D_zz of the selected 3D tangent. In
the finite-difference modes (`forward_fd`, `central_fd` and `central_fallback`) it condenses the
differences of the 3D stress before it symmetrizes, so the tangent approximates the symmetric
part of the derivative of the plane stress; the 3D derivative is not symmetric while the point
flows, and condensing its symmetric part would depart from it. A failed condensation throws `fall_n::DomainError`.

Deviations from {cite:t}`Ko-Bathe2026_NewConcreteMaterialModel`, as the header declares them.

- The default crack regularization retains more stiffness across open cracks (η_N = 0.20 and
  η_S = 0.50 instead of 10⁻⁴ and 0.1) and replaces the abrupt closure by a ramp. It keeps the
  Newton iterations of the continuum local models of two-scale analysis convergent. The
  options `KoBathe3DOptions::paper()` restore the values of the source.
- The source evaluates K_s and G_s at the last converged stress, with K_e and G_e in tension,
  and adds the stress increment to the last stress (Eq. (26)). This law takes K_s and G_s at
  the present stress and keeps them on unloading, also into tension. The stress is then a
  continuous function of the strain within a step and does not depend on the step size
  without flow.
- The source sets the normal stiffness of the crack frame to η_N λ_a or −C_TS and removes its
  couplings with the other normal components (Eqs. (21) and (23)), which makes the stress jump
  when a crack forms or closes under lateral stress. Here a fully open crack leaves the
  plane-stress stiffness.
- The source lets the point flow when σ_o < 0 and τ_o passes its past maximum. Here flow
  follows from the surfaces alone, so the response can descend after the peak and stays
  continuous where σ_o changes sign. In tension, which cracks limit to f_t, the flow is about
  1 % of the strain. The confinement stress σ_id, which the source uses in the predictor, only
  labels the solution mode. A plane without tension opens no crack, so the crushing of a point
  (a fourth crack with zero stress) does not occur.

### Crack-band laws

`fall_n::mat::FixedCrackBand3D` and `fall_n::mat::CyclicCrackBand3D` are smeared-crack laws for
3D continua. Both read `mat::CrackBandParameters`, whose defaults describe a concrete of
f'c = 30 MPa in the N–mm–MPa system.

| Field | Meaning | Default |
|---|---|---|
| `fc` | compressive strength f'c, in MPa | 30 |
| `E` | modulus of the undamaged material | 30000 |
| `nu` | ν, which sets G = E/(2(1 + ν)) only | 0.20 |
| `ft` | tensile strength f_t | 0.6 |
| `Gf` | fracture energy G_f | 0.06 |
| `band_width` | band width h of a point whose host gives none | 100 |
| `tension_floor` | lower bound r_t of the retained tensile stiffness 1 − d | 10⁻⁶ |
| `compression_transfer` | fraction ρ of compression carried across an open crack | 0.05 |
| `peak_strain` | strain ε_c0 at the compressive peak | −0.002 |
| `residual_strength` | residual compressive strength over f'c, r_c | 0.20 |

f'c must be in MPa because the slope Z of the descending branch comes from the Kent–Park
formula. The band width h is the characteristic length of the element at the point. Both laws
read it from their host as a `mat::BandLength`, in the length unit of G_f/f_t. With a source,
`Material{law, mat::LargestSideBand{1.0}}`, each point takes the band of its own cell, so one
material serves a mesh with cells of several sizes. Without a source every point takes
`band_width`.

Both laws soften a normal stress by the damage of an exponential crack-band curve
{cite:p}`BazantOh1983_CrackBandConcrete`,

$$
d(\kappa) = 1 - \frac{f_t}{E\kappa}\exp\!\left(-\frac{\kappa - \varepsilon_{cr}}{\varepsilon_f}\right)
\ \ (\kappa > \varepsilon_{cr}),\qquad
\varepsilon_{cr} = \frac{f_t}{E},\qquad
\varepsilon_f = \frac{G_f}{f_t\,h},
$$

clamped to [0, 1 − r_t]. A normal strain ε ≥ 0 carries max((1 − d)E, r_t E) ε. A compressive
strain carries c σ_KP(ε), where σ_KP is the unconfined Kent–Park envelope with residual r_c f'c.
The closure factor c = ρ + (1 − ρ) s(−ε/ε_cl), with ε_cl = max(κ − ε_cr, m ε_cr) and
s(t) = t²(3 − 2t), moves from ρ to 1 as the crack closes. The normal stresses have no Poisson
coupling.

`FixedCrackBand3D` fixes up to three crack normals in the material at initiation
{cite:p}`RotsBlaauwendraad1989_CrackModels`. A principal strain above ε_cr starts a crack along
its direction when |cos θ| ≤ 0.35 with every stored normal. The stress is computed per axis of
the crack basis R and rotated back, σ = R σ′ Rᵀ, with the shear stress
τ′_ab = max(√(β_a β_b), √((1 − d_a)(1 − d_b))) G γ′_ab. When the second crack turns the two
uncracked axes, their history turns like a normal strain. The tangent is the secant stiffness,
the diagonal of local secant moduli rotated to the global axes. It is symmetric positive
definite and satisfies D ε = σ, and it is not the consistent tangent.

`CyclicCrackBand3D` uses one scalar damage driven by an equivalent tensile strain, which
`mat::CrackBandOptions::driver` selects. The choices are the strain of Mazars (the default), the
modified von Mises strain of de Vree, Brekelmans and van Gils (1995), and the strain of Mazars
shielded by the most compressive principal strain. The normal stresses act per coordinate
axis. The crack normal rotates with the largest principal strain while that strain is tensile,
and stress and commit apply the same rule. The shear stress is τ = β G γ, with β from the crack
shear retention. The tangent is the diagonal secant stiffness by default.
`mat::CrackBandTangent::central_fd` and `central_fallback` select central differences of the
stress with the relative step `h_rel` = 10⁻⁴.

Deviation from {cite:t}`BazantOh1983_CrackBandConcrete`, as both headers declare it. The
softening branch is exponential instead of linear. ε_f sets the area beyond ε_cr to G_f/h, so
the energy dissipated per unit volume at full softening is G_f/h + f_t²/(2E).

The headers state these known limitations. Compression has no history, so unloading retraces
the Kent–Park envelope and dissipates no energy. The slope of that envelope at the origin,
2 f'c/|ε_c0|, equals E only when E is chosen so. In `CyclicCrackBand3D` the damage degrades the
tensile stiffness of every coordinate axis in tension, not only across the crack. In
`FixedCrackBand3D` with one crack, the second axis of the crack basis comes from a global axis
and not from the strain, so the response depends on the orientation of the global axes and not
only on the crack normal and the strain. The tests are
`mat.fixed_crack_band` and `mat.cyclic_crack_band`.

### Shear retention of a crack

`mat::ShearRetention` gives the fraction β of the elastic shear modulus that a crack keeps,
for the crack-band laws and for the cohesive law of XFEM
{cite:p}`RotsBlaauwendraad1989_CrackModels,Walraven1981_AggregateInterlock`. The opening floor
decays with the opening w as aggregate interlock does,

$$
\beta_o(w) = \beta_\infty + (\beta_0 - \beta_\infty)\exp(-w/w_d).
$$

`mat::RetentionKind` selects the floor.

- `constant` keeps β₀.
- `exponential`, the default, is β_o.
- `closure_gated` raises β_o toward a closed-crack target while the strain across the crack is
  compressive.
- `stirrup_floor` adds to β_o a constant floor of the transverse reinforcement, capped at 1.

The retained fraction is β = max(β_floor, 1 − d). An optional strut shield raises it while the
most compressive principal strain is below −ε_sh. The defaults are β₀ = β_∞ = 0.20, so the
default law keeps 0.20. The tests are `mat.shear_retention`, `mat.shear_retention_stirrup` and
`mat.shear_retention_strut`.

## Steel: Menegotto–Pinto

`fall_n::mat::MenegottoPinto` is a uniaxial cyclic steel law for fibers and bars. Its
constants are `mat::MenegottoPintoParameters`.

| Field | Meaning | Default |
|---|---|---|
| `E` | initial modulus E₀ | 0, must be set |
| `fy` | initial yield stress f_y | 0, must be set |
| `b` | hardening ratio E_h/E₀ | 0 |
| `R0` | curvature R₀ of the virgin branch | 20 |
| `cR1` | curvature degradation amplitude c_R1 | 18.5 |
| `cR2` | curvature degradation constant c_R2 | 0.15 |
| `a1` | isotropic hardening amplitude, off when ≤ 0 | 0 |
| `a2` | isotropic hardening saturation strain | 1 |

With (ε_r, σ_r) the last reversal and (ε₀, σ₀) the intersection of the asymptotes of the active
branch {cite:p}`MenegottoPinto1973_SteelHysteresis`,

$$
\varepsilon^* = \frac{\varepsilon - \varepsilon_r}{\varepsilon_0 - \varepsilon_r},\qquad
\sigma^* = \frac{\sigma - \sigma_r}{\sigma_0 - \sigma_r},\qquad
\sigma^* = b\,\varepsilon^* + \frac{(1 - b)\,\varepsilon^*}{\left(1 + |\varepsilon^*|^R\right)^{1/R}},
$$

and the tangent is the exact derivative
D = (σ₀ − σ_r)/(ε₀ − ε_r) · [b + (1 − b)(1 + |ε*|^R)^(−1/R−1)]. The curvature decays with the
plastic excursion of earlier branches {cite:p}`hystereticDeteriorarionRC_filippou1983`,

$$
R(\xi) = R_0 - \frac{c_{R1}\,\xi}{c_{R2} + \xi},\qquad
\xi = \frac{|\varepsilon_{pl} - \varepsilon_0|}{\varepsilon_y},
$$

where ε_pl is the extreme strain of an earlier reversal on the side toward which the active
branch moves, at least ε_y = f_y/E₀ in magnitude. OpenSees Steel02 writes
R = R₀(1 − c_R1 ξ/(c_R2 + ξ)) {cite:p}`Mazzoni2006_OpenSeesManual`, so its c_R1 is c_R1/R₀ of the
one used here.

The branch rules are those of Steel02. The virgin branch starts at the origin and follows the
curve toward the asymptote intersection (±f_y,eff/E₀, ±f_y,eff) on the side of the first strain.
A strain that moves against the active branch starts a branch at the last committed point,
whose target is the intersection of the elastic line through that point with the hardening
asymptote. Stress and tangent detect the reversal on a copy of the state, and commit records
it. The test `mat.menegotto_pinto` compares a cyclic path with stresses computed independently
from the equations of Filippou et al., and `mat.tangents` checks the tangent on every branch.

Deviations from {cite:t}`hystereticDeteriorarionRC_filippou1983`, as the header declares them.

- Their isotropic hardening, and that of Steel02, shifts the hardening asymptote with the
  strain range of earlier cycles. This law scales the yield stress by a saturating function,
  f_y,eff = f_y [1 + a₁ ε_p,max/(a₂ + ε_p,max)] with ε_p,max = max |ε − σ/E₀|. It is off by
  default (a₁ = 0).
- R is bounded below by 1, which keeps the curve defined when c_R1 ≥ R₀. With the default
  parameters R tends to R₀ − c_R1 = 1.5 and the bound does not act.

## Fiber section

`fall_n::mat::SectionLayout<Space, Closure, Maps...>` is the fiber section as a material of
the space of its element. It integrates the laws of its fibers over a cross-section under the
plane-sections hypothesis {cite:p}`Spacone1996_FibreBeamColumnModel,Li2013_FiberSectionTimoshenkoElementOpenSees`.
A family of fibers has a kinematic map, which says in which space its fibers live and how
their stress enters the resultants, and `mat::AxialFibers` is the map of uniaxial fibers. Each
`mat::SectionFiber` holds its place, the position (y, z) from the centroid and the area A_f,
and its material. Fibers that received the same material, or a copy of it, are evaluated
together on one law. In three dimensions,

$$
\varepsilon_f = \varepsilon_0 - z\,\kappa_y + y\,\kappa_z,\qquad
N = \sum_f \sigma_f A_f,\qquad
M_y = -\sum_f \sigma_f z_f A_f,\qquad
M_z = \sum_f \sigma_f y_f A_f,
$$

and the tangent is D = Σ_f E_f A_f bᵀb with b = [1, −z, y, 0, 0, 0] and E_f the tangent of the
fiber law. In two dimensions ε_f = ε₀ + y κ and M = Σ σ_f y_f A_f. The fibers do not resolve
shear or torsion, which close elastically with `mat::ShearTorsion` (G, k_y, k_z and J), as
V_y = k_y G A γ_y, V_z = k_z G A γ_z and T = G J θ′, with A = Σ A_f. The tangent is consistent
when the fiber tangents are.

The layout keeps no state, so one layout serves every station of every beam. The state of a
station is the state of its fibers, which the points of the section keep and give fiber by
fiber. `initial_tangent()` sums the virgin fiber moduli. `mat::make_section<Space>(closure,
fibers)` builds a layout from the fibers of one family. The functions of `fall_n::rc` build
reinforced-concrete fiber sections from Kent–Park concrete and Menegotto–Pinto steel
({doc}`../reference/api/rc`). The test `mat.fiber_section` checks the elastic section
stiffness, the plastic moment and the modulus.

## Cohesive law of the XFEM crack

`fall_n::xfem::evaluate_cohesive_law` returns the traction of a crack surface from the
displacement jump ⟦u⟧ = δ_n n + δ_t and the committed largest effective separation κ
{cite:p}`HillerborgModeerPetersson1976_FictitiousCrack,Wells2001_StrongDiscontinuityCohesive`.
With δ_eff = √(⟨δ_n⟩² + β²|δ_t|²) and κ′ = max(κ, δ_eff),

$$
t = k_n\,\delta_n\,n + k_t\,\delta_t,\qquad
k_n = \begin{cases}(1 - d(\kappa'))\,K_n & \delta_n \ge 0\\ K_c & \delta_n < 0\end{cases},\qquad
k_t = \min\!\left(\beta_s K_s,\ \frac{\tau_\mathrm{max}}{|\delta_t|}\right),
$$

where β_s is the shear retention above and τ_max a cap on the shear traction. The damage is
written t = (1 − d) K_n κ on the envelope, which peaks at f_t for δ₀ = f_t/K_n.
`xfem::CohesiveSoftening::linear`, the default, descends to zero at δ_f = 2G_f/f_t.
`two_line` has a kink at the traction ψ f_t and the separation kink_factor · G_f/f_t, by default
the two-line curve of Petersson (1981) with ψ = 1/3 and kink_factor = 0.8. For both shapes the
area under the whole curve is G_f. `xfem::make_crack_band` sets K_n = sE/h, K_s = sG/h and
K_c = s_c E/h for a band of width h {cite:p}`BazantOh1983_CrackBandConcrete`.

`xfem::CohesiveParameters::tangent_mode` selects the tangent.

- `secant`, the default, is k_n n nᵀ + k_t (I − n nᵀ).
- `consistent` is the closed-form derivative, with the damage term on loading, the retained
  shear and the shear cap.
- `fd` and `fd_fallback` are central differences.

`xfem::validate_cohesive_law` throws `fall_n::Error` of kind `input` for parameters without a
response. The test `xfem.enrichment` checks the law and its tangents.

## Bond-slip of embedded bars

`fall_n::rc::BondSlip` is the law of the penalty ties that attach embedded bar nodes to their
host cells. The gap of a tie is g = u_b − Σ_a N_a u_a in each Cartesian component. By default
the force is the linear penalty f = α g. With `saturating` set,

$$
f(g) = \alpha\left[r\,g + (1 - r)\,s\tanh(g/s)\right],\qquad
\frac{\mathrm{d}f}{\mathrm{d}g} = \alpha\left[r + (1 - r)\operatorname{sech}^2(g/s)\right],
$$

with s the slip scale (5 · 10⁻⁴ by default, in the length unit of the model) and r the residual
ratio (0.2). With `adaptive` also set, s grows and r falls with |g|. The tie tangent is the
exact derivative df/dg. The law regularizes the tie and is not a calibrated bond stress–slip
relation such as that of {cite:t}`Eligehausen1983_LocalBondStressSlip`. The penalty method
follows {cite:t}`Wriggers2006_ComputationalContactMechanics`.

Deviation from {cite:t}`ElwiHrudey1989_CurvedEmbeddedReinforcement`, as `rc::RebarTie`
declares it. The bar keeps its own nodes and degrees of freedom, and a penalty at each bar node
replaces the elimination of the bar degrees of freedom by host interpolation. Every bar node
gets the same α, so α is a stiffness per node [F/L], not per unit bar length. The test
`rc.bond_slip` checks the law.

## Summary of the laws

| Law | Space | Memory | Tangent | Source |
|---|---|---|---|---|
| `mat::LinearElastic3D`, `mat::LinearElastic1D` | `Solid3D`, `Uniaxial` | none | constant | {cite:p}`Hughes2000_FEMlinearStaticDynamic` |
| `mat::ElasticSection3D`, `mat::ElasticSection2D` | `Timoshenko3D`, `Timoshenko2D` | none | constant | {cite:p}`Timoshenko1921` |
| `mat::ElasticShellSection` | `Shell3D` | none | constant | {cite:p}`Oñate2013_StructuralFEM2` |
| `mat::J2Plasticity` | `Solid3D`, `Uniaxial` | internal variables | consistent (algorithmic) | {cite:p}`SimoHughes1998_ComputationalInelasticity` |
| `mat::SvkElastic`, `mat::NeoHookeanElastic` | continuum | none | exact | {cite:p}`BonetWood2008` |
| `mat::FiniteStrainDamage` | continuum | internal variables | consistent | {cite:p}`JirasekBazant2002_InelasticAnalysis` |
| `mat::KentPark` | `Uniaxial` | internal variables | exact on smooth branches | {cite:p}`KentPark1971_FlexuralMembersConfinedConcrete` |
| `mat::MenegottoPinto` | `Uniaxial` | internal variables | exact | {cite:p}`MenegottoPinto1973_SteelHysteresis` |
| `mat::KoBathe3D` | `Solid3D` | internal variables | secant by default | {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel` |
| `mat::KoBathePlaneStress` | `Plane2D` | internal variables | condensed 3D tangent | {cite:p}`Ko-Bathe2026_NewConcreteMaterialModel` |
| `mat::FixedCrackBand3D` | `Solid3D` | internal variables | secant | {cite:p}`BazantOh1983_CrackBandConcrete` |
| `mat::CyclicCrackBand3D` | `Solid3D` | internal variables | secant by default | {cite:p}`BazantOh1983_CrackBandConcrete` |
| `mat::SectionLayout` | beam spaces | that of its fibers | sum of fiber tangents | {cite:p}`Spacone1996_FibreBeamColumnModel` |
| `xfem::evaluate_cohesive_law` | crack surface | function of the jump | secant by default | {cite:p}`HillerborgModeerPetersson1976_FictitiousCrack` |
| `rc::BondSlip` | tie gap | function of the gap | exact | {cite:p}`Wriggers2006_ComputationalContactMechanics` |

{doc}`verification` lists the tests and tolerances of the tangent checks, and {doc}`limitations`
the limits of the release.
