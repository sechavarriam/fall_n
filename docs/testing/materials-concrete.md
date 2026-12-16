# Concrete and crack-band constitutive tests

This group exercises the concrete-oriented constitutive relations in `fall_n`: the Ko–Bathe plastic-fracturing continuum model, the family of crack-band-regularized damage/plasticity laws (tensile-only, cyclic, fixed-crack, and componentwise Kent–Park variants), the piecewise-linear orthotropic proxies used as cheap concrete surrogates, and the standalone aggregate-interlock shear-transfer laws. Every test is a self-contained material-point program (no mesh, no PETSc, except the FE2 kinematic-variant smoke test) that drives a single Gauss point through prescribed strain histories and checks the resulting stress, damage, crack bookkeeping, and consistent tangent. Collectively they pin down the uniaxial/biaxial envelopes, the irreversibility and closure of cracks, the mesh-objectivity of softening via crack-band regularization, and the analytical correctness of the material Jacobians on which the global Newton solver depends.

## ko_bathe_concrete

File: `tests/test_ko_bathe_concrete.cpp`.

**Implementation.** Checks the coefficients that `KoBatheParameters` derives from $f'_c$ (Appendix A of the source), the elastic response at small strain, the order of magnitude of the plane-stress response in compression and tension, the equality of the owned and the external state, the hydrostatic return, the effect of each field of `KoBathe3DOptions`, and the scalar solver `surface_multiplier` on regular and steep softening branches.

**Motivation.** Guards the parameters, the two state paths that the local models rely on, and the scalar solver of the plastic return.

## ko_bathe_compression

File: `tests/test_ko_bathe_compression.cpp`.

**Implementation.** Drives one 3D point with stress-free lateral faces. The uniaxial curves for $f'_c$ = 21, 30 and 35 MPa are compared with points read from Fig. 9 of the source, within 20 %, and the strength must lie within 10 % of $f'_c$ and be followed by a descending branch. Equal biaxial compression must be 1.1 to 1.4 times as strong as uniaxial compression. The other cases check that the curve does not depend on the step, that previous compression does not raise the tensile strength, that a closed crack recovers the compression curve, that the stress is a continuous function of the trial strain from states that visited tension, cracks, flow and the descending branch, that closed strain cycles take work, and that the consistent tangent equals the central difference of the stress.

**Motivation.** These are the properties that the equilibrium of a cyclic column needs from the law. A bound of $[0.3, 3]\,f'_c$ on the peak, for example, lets a law without a compressive strength through.

**Theory.** The elastic strain returns to three surfaces $f_j = e_j - f'_c f_{pj}(\hat e_{pj})$ in the compression coordinates $e_1 = |D_1|/\sqrt3$, $e_2 = \sqrt{2D_2}\cos(\pi/3-\theta)$, $e_3 = \sqrt{2D_2}\sin(\pi/3-\theta)$ of Ko and Bathe (2026), and the stress follows with the secant moduli $K_s(\sigma_o)$ and $G_s(\tau_o)$. The printed equations give an ascending branch up to 18 % stiffer than the figure.

## ko_bathe_fracture

File: `tests/test_ko_bathe_fracture.cpp`.

**Implementation.** Checks the two branches of $K_s$ at $\sigma_o = -2f'_c$, the crack envelope against its formula, its onset at $1.21f_t$ for one tension and $1.17f_t$ for two, and its tensile vertex; the softening of an open crack along the band, with the energy $G_f/l_b$ within 5 %, and its unloading to the origin; one crack per direction of tension whatever the axes; the objectivity of the cracked response under a rotation of the axes; and the onset of a second crack at $f_t$ across the largest tension left.

**Motivation.** A law that decides later cracks with the stress of the uncracked point opens three cracks in one direction of tension, and its response then depends on the axes.

## ko_bathe_analytical_tangent

File: `tests/test_ko_bathe_analytical_tangent.cpp`.

**Implementation.** Compares the consistent tangent of the plane-stress law with central differences in tension, along compression to past the peak and for three lateral ratios, within $10^{-4}E$, and checks that the secant tangent is symmetric, positive definite and exact on unloading.

**Motivation.** `Tangent::consistent` is the derivative of the stress of a point without cracks; `Tangent::secant` trades that for symmetry and positive definiteness.

## test_kobathe_kinematic_variants

File: `tests/test_kobathe_kinematic_variants.cpp`.

**Implementation.** A PETSc-initialized smoke test that wraps a Ko–Bathe hex27 continuum sub-model (built by a `MultiscaleCoordinator` on one critical beam element with a $0.5\times0.5$ section, quadratic hexes) inside a `SeismicFE2LocalModel` of family `continuum_kobathe_hex27`. It instantiates the model with four evolvers — `NonlinearSubModelEvolver`, and the Total-Lagrangian, Updated-Lagrangian, and Corotational variants — each `static_assert`ed to satisfy `LocalModelAdapter`. For each it checks that the reported family and `continuum_kinematics()` tag match the expected `SeismicFE2ContinuumKinematics` enum, and that `capture_checkpoint()` stores the evolver's own typed checkpoint (via `std::holds_alternative`). It also verifies the CLI string labels `"small"`, `"tl"`, `"ul"`, `"corotational"`.

**Motivation.** Protects the FE2 wiring that lets the same Ko–Bathe continuum material be driven under four geometric-nonlinearity settings without losing its family tag or checkpoint type — a regression here would silently misroute state capture/restore during seismic runs.

**Theory.** The four kinematic descriptions differ in the strain measure and reference configuration used to feed the material: small-strain uses $\varepsilon=\tfrac12(\nabla u+\nabla u^\top)$; Total-Lagrangian uses the Green–Lagrange strain $E=\tfrac12(F^\top F-I)$ referred to the undeformed body with 2nd Piola–Kirchhoff stress; Updated-Lagrangian refers the same measures to the last converged configuration; corotational filters out rigid-body rotation via a per-element frame so a small-strain law sees only the stretch. The material law is identical across all four — only the work-conjugate stress/strain pair fed to it changes.

## test_tensile_crack_band_damage_concrete_proxy_3d

File: `tests/test_tensile_crack_band_damage_concrete_proxy_3d.cpp`.

**Implementation.** Drives `TensileCrackBandDamageConcreteProxy3D` (constructed with modulus $30000$, tensile/compression proxy ratios, softening slope, tensile ratio, and crack-band length $100$) through a `Strain<6>` history. Pure compression ($\varepsilon_{zz}=-10^{-3}$) keeps $\sigma_{zz}\approx-30$ with zero damage and zero cracks; subcritical tension ($\varepsilon_{xx}=2\times10^{-4}$) stays undamaged with $\sigma_{xx}\in(0.55,0.65)$; post-peak tension ($\varepsilon_{xx}=3\times10^{-3}$) drives scalar damage $>0.90$, exports exactly one crack normal with positive opening strain, and softens $\sigma_{xx}<1$. Unloading to $2\times10^{-4}$ confirms damage is monotone (irreversible) and stiffness stays degraded; a compressive excursion ($-10^{-3}$) recovers $\sigma_{xx}\approx-30$ and flags `crack_closed[0]`. A final block compares band lengths $50$ vs $200$ at fixed strain and asserts the longer band accumulates more damage.

**Motivation.** Pins the tension-only proxy: damage must trigger only in tension, be irreversible, permit stiffness recovery on crack closure (unilateral effect), and — the headline property — soften faster for a longer crack band so that dissipated energy is mesh-objective.

**Theory.** This is Bažant & Oh 1983 crack-band regularization: smeared cracking localizes into a band of width $h$, and the softening modulus is scaled with $h$ so the fracture energy $G_f=h\!\int\!\sigma\,d\varepsilon^{\text{cr}}$ is constant regardless of $h$. Consequently a larger $h$ steepens the stress–strain softening (more damage at a given strain), exactly the asserted trend. The unilateral compression recovery encodes that a closed crack transmits normal compression at the intact modulus while remaining damaged in tension.

## test_cyclic_crack_band_concrete_3d

File: `tests/test_cyclic_crack_band_concrete_3d.cpp`.

**Implementation.** Exercises `CyclicCrackBandConcrete3D`, which couples a Kent–Park compression envelope with crack-band tensile softening. Compression to $\varepsilon_{zz}=-2\times10^{-3}$ reaches $\sigma_{zz}\approx-30$ (peak $f_{pc}$ at $\varepsilon_0$) with no damage; subcritical tension gives $\sigma_{xx}\approx1$ on the full elastic slope; tension to $10^{-3}$ produces damage $>0.95$, one crack, softened $\sigma_{xx}<0.25$, an objective `equivalent_crack_opening_mm > 0.09`, and a retained-shear ratio at least the residual floor. Unloading confirms irreversibility; a near-zero compressive strain leaves a wide crack essentially open, while $-2\times10^{-3}$ closes it and restores the compression envelope. Further blocks verify: band-length $50$ vs $200$ softening ordering; a confined build whose peak reaches $K f_{pc}\approx-36.3$ at $\varepsilon_0(K)$ with the stored Kent–Park descent slope $Z$; shear retention that decays with crack opening (`tangent(3,3)` smaller at $4\times10^{-2}$ than at $4\times10^{-3}$) toward a lower large-opening floor; and an `AdaptiveCentralDifference` consistent tangent matching an independent finite-difference Jacobian to $<5\times10^{-3}$ relative error, staying finite, capturing negative $C_{00}$ during active softening, and remaining finite under the secant-fallback mode.

**Motivation.** The most comprehensive crack-band test: it guards cyclic behavior (open/close transitions), confinement scaling, aggregate-interlock shear decay, objective crack-opening reporting, and the numerical soundness of the consistent tangent (including a negative diagonal during snap-back softening) that the equilibrium solver must handle.

**Theory.** The confined branch reproduces the modified Kent–Park (Scott, Park & Priestley 1982) envelope: peak stress $Kf'_c$ at $\varepsilon_0=K\cdot0.002$, with the descending slope
$$Z=\frac{0.5}{\varepsilon_{50u}+\varepsilon_{50h}-\varepsilon_0},\qquad \varepsilon_{50u}=\frac{3+0.29 f'_c}{145 f'_c-1000},\quad \varepsilon_{50h}=\tfrac34\rho_s\sqrt{b''/s_h},$$
which the test computes explicitly and compares to `kent_park_z_slope()`. Tension follows crack-band softening; shear across an open crack decays because aggregate interlock diminishes with crack width $w$, and a negative material tangent during softening is the material-level signature of strain localization requiring the crack-band length to keep $G_f$ finite.

::: note
The tangent block uses two modes — `AdaptiveCentralDifference` and `AdaptiveCentralDifferenceWithSecantFallback` — precisely because the closed-form derivative of the cracked return map is expensive; the difference-based tangents are validated here against an independent central difference.
:::

## test_fixed_crack_band_concrete_3d

File: `tests/test_fixed_crack_band_concrete_3d.cpp`.

**Implementation.** Tests `FixedCrackBandConcrete3D`, where crack normals are frozen at initiation. Compression to $-2\times10^{-3}$ reaches $f_{pc}$ with $d=0$ and no cracks; subcritical tension stays elastic ($\sigma_{xx}\approx1$). Axial tension to $10^{-3}$ stores one crack with normal aligned to $x$ ($|n_x|\approx1$), damage $d>0.95$, softened $\sigma_{xx}\in(0,0.25)$; adding shear then shows the open crack degrading local shear transfer (`tangent(5,5) < 0.25` of the intact $G=E/2(1+\nu)$); a compressive excursion closes the crack and recovers the compression envelope with `crack_closed[0]`. A transverse tensile reversal ($\varepsilon_{yy}=10^{-3}$) can store a second, orthogonal crack (`num_cracks>=2`). A rotated pure-shear-plus-normal state whose principal tensile direction is $n=(1,1,0)/\sqrt2$ produces one crack whose stored normal aligns with $n$ (dot $>0.95$) and a nonzero global shear stress after transforming the crack-local response back to global axes.

**Motivation.** Guards the fixed-crack bookkeeping: normals must lock onto the principal tensile direction at initiation, support multiple orthogonal cracks, degrade shear across open cracks, close correctly under compression, and correctly rotate the crack-local constitutive response into global coordinates.

**Theory.** The fixed smeared-crack model (Rots 1988; Rashid 1968) fixes the crack coordinate frame at the instant the principal tensile stress reaches $f_t$, so subsequent shear across the crack is carried by a reduced (retained-shear-factor $\beta$) stiffness rather than a rotating principal frame. Because the frame is fixed, a non-aligned strain state generates crack-local shear that must be pushed forward to global axes via $\sigma_{\text{global}}=T^\top\sigma_{\text{local}}T$, which the rotated-tension assertion checks. Storing a second orthogonal normal models the physically observed formation of a conjugate crack under reversed principal tension.

## test_componentwise_kent_park_concrete_3d

File: `tests/test_componentwise_kent_park_concrete_3d.cpp`.

**Implementation.** Compares `ComponentwiseKentParkConcrete3D` against the reference 1D `KentParkConcrete` sharing the same `KentParkConcreteTensionConfig` (tensile strength $0.02 f_c$, softening multiplier, residual tangent ratio, crack-transition multiplier). Both are driven through an identical strain history (tension below/above cracking, return to zero, compression to $-2\times10^{-3}$ and back, then re-tension). On the loaded $x$-axis the 3D normal stress must equal the 1D law to rounding (`close` with $10^{-10}$ scaled tolerance); the 3D tangent $C_{00}$ must stay strictly positive (a global-Newton-friendly policy) yet reproduce the 1D tangent exactly whenever the 1D tangent is itself positive. State checks confirm the loaded axis records `cracked=true`, the two transverse axes stay independent and uncracked, and `num_cracks==1`. A pure-shear block ($\gamma_{yz}=10^{-3}$) yields positive $\sigma_{yz}$ with all normal stresses zero.

**Motivation.** Ensures the componentwise 3D wrapper is a faithful, axis-decoupled lift of the validated 1D Kent–Park law — matching stresses and positive tangents on the active axis, keeping unloaded axes independent, and never manufacturing spurious normal stress from shear.

**Theory.** The componentwise construction applies the 1D Kent–Park stress–strain relation independently along each material normal axis and treats shear elastically, an inexpensive orthotropic surrogate. The "positive-tangent policy" deliberately clamps the reported tangent positive even where the true Kent–Park post-peak slope is negative: a negative diagonal can stall or diverge a global Newton iteration, so the exact (possibly softening) tangent is preserved only where it is already positive, trading local Jacobian exactness for global robustness.

## test_orthotropic_bilinear_concrete_proxy

File: `tests/test_orthotropic_bilinear_concrete_proxy.cpp`.

**Implementation.** Validates `OrthotropicBilinearConcreteProxy` (C25/30-like: $E_c=30000$, $f_c=25$, post-compressive ratio $h_c=0.05$, tensile ratio $E_t=E_c$, $f_t=2.5$, residual $h_t=0.01$, $\nu=0.20$) against an `OrthotropicBimodularConcreteProxy` reference. Seven blocks check: pre-yield tangent parity with the bimodular proxy in both tension and compression; stress continuity across the tensile knee at $\varepsilon_{yt}=f_t/E_c$ with $\sigma=f_t$ there; post-yield tensile slope equal to $h_t E_c$ and compressive slope equal to $h_c E_c$ (the latter also matched to the closed-form $-f_c+h_cE_c(\varepsilon+\varepsilon_{yc})$); a tangent that stays at $E_c$ just below the knee and drops to $h_t E_c$ just above; linear-elastic shear ($\sigma_{xy}=G\gamma_{xy}$) fully decoupled from the normal stresses; and path-independence of a cyclic tension–compression–tension excursion.

**Motivation.** Locks the piecewise-linear proxy's geometry — knee location, stress continuity, exact post-yield slopes, correct tangent branch selection, shear decoupling — and confirms it degenerates to the bimodular elastic proxy before yield and remains path-independent (it is nonlinear-elastic, carrying no plastic memory).

**Theory.** A bimodular material (Ambartsumyan) has distinct moduli in tension and compression, $E_t\neq E_c$, selected by the sign of the axial strain. The bilinear extension adds a second slope past each yield surrogate: $\sigma=f_t+h_tE_c(\varepsilon-\varepsilon_{yt})$ in tension and $\sigma=-f_c+h_cE_c(\varepsilon+\varepsilon_{yc})$ in compression. Because the law is a single-valued function of current strain with no internal variable, cyclic excursions return to the same stress — path-independence — distinguishing this cheap proxy from the damage/plasticity crack-band models above.

## crack_report

File: `tests/test_crack_report.cpp`.

**Implementation.** Adds crack records to a `CrackReport` with `mat::accumulate` and checks the counts, the largest current opening against the largest opening reached, the cracks beyond `num_cracks` that must not be read, and that damage and fracture history count only for records that carry them.

**Motivation.** The continuum and the XFEM collectors summarized openings with different meanings, and no collector wrote the current opening.

## test_crack_shear_transfer_law

File: `tests/test_crack_shear_transfer_law.cpp`.

**Implementation.** Unit-tests the free functions `retained_crack_shear_floor` and `retained_crack_shear_ratio` in `fall_n::fracture` for two `CrackShearTransferLawKind`s. An `opening_exponential` law (residual $0.20$, large-opening $0.05$, decay strain $0.010$) returns exactly the residual $0.20$ at crack onset (zero opening) and decays below $0.051$ toward the large-opening floor when wide open ($\varepsilon_{\text{open}}=0.10$). A `compression_gated_opening` law with the same parameters returns a higher retained fraction when the normal strain is compressive ($-0.10$) than when open ($+0.10$), recovering the bounded closed-crack target $1.0$ on closure. Finally, `retained_crack_shear_ratio` for a partially damaged open crack ($d=0.30$) returns $0.70$, showing the ratio never falls below the intact fraction $1-d$.

**Motivation.** Isolates the aggregate-interlock shear-transfer kernel used by the crack-band concrete models, guaranteeing the floor starts at the residual ratio, decays monotonically with opening, gates on compression to restore shear on closure, and is bounded below by the undamaged material fraction.

**Theory.** Across a smeared crack, shear is carried by aggregate interlock, whose effectiveness falls as the crack opening $w$ grows — captured by an exponential decay of the retained-shear factor from a residual value toward a small large-opening floor. The compression-gated variant encodes the unilateral (crack-closure) effect: when the normal strain turns compressive the crack faces re-contact and shear transfer is restored toward unity. The lower bound $\max(\beta,\,1-d)$ ties the retained fraction to the scalar damage $d$, so a lightly damaged crack ($d=0.30$) retains at least $0.70$ of the intact shear stiffness.

::: note
These are pure functions of a `CrackShearTransferInput` (opening strain, normal strain, damage, onset strain), which is why the test needs no material state, mesh, or history — it verifies the closed-form retention curves directly.
:::
