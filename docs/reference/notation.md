# Notation

One symbol per quantity, on every page of this site, in the comments of the headers (in
Unicode) and in the locals of numerical kernels (the code column). The table is the notation
of the naming norm, {doc}`../dev/style`, rule N13.

`tools/naming/check.py` keeps its own list of the code symbols, `NOTATION_SYMBOLS`, which it
accepts as names of locals and fields without a case rule. That list and the code column of
this page must agree. A change of one is a change of the other, in the same commit.

## Symbols

| Quantity | In text and comments | In code | Not used in code |
|---|---|---|---|
| natural coordinates | ξ, η, ζ | `xi`, `eta`, `zeta` | |
| shape functions and their gradients | N, ∂N/∂X (material), ∂N/∂x (spatial) | `N`, `dN`, `dNdX` | |
| Jacobian of the reference map and its determinant | J, det J | `J`, `detJ` | `Jdet` |
| integration weight and volume measure | w, dV | `w`, `dV` | |
| integration point | | `gp`, `n_gp` | |
| displacement | u | `u`, `u_e`, `du` | |
| deformation gradient and its determinant | F, det F (written det F wherever J would be ambiguous) | `F`, `detF` | `J` for det F |
| right Cauchy–Green and Green–Lagrange tensors | C = FᵀF, E = ½(C − I) | `C`, `E_gl` | `E` for a strain |
| Almansi strain | e = ½(I − b⁻¹), with b = FFᵀ | | |
| small strain | ε | `eps` | `epsilon` |
| strain–displacement matrix and its nonlinear part | B, B_NL | `B`, `B_nl` | `B_NL` |
| rotation and stretch | R (polar factor or corotated frame), U | `R` | |
| stresses | σ Cauchy, S second Piola–Kirchhoff, P first Piola–Kirchhoff, τ Kirchhoff | `sigma`, `S`, `P`, `tau` | `sig` |
| material (constitutive) tangent | D | `D` | `C_t`, `C_tangent` |
| stiffness | K, K_T (tangent), K_0 (initial), K_σ (geometric, initial stress) | `K`, `K_T`, `K_0`, `K_e`, `K_sig` | |
| mass | M | `M` | |
| elastic and material constants | E, ν, G, λ, μ, ρ, f'c, f_y, E_c, E_s | `E`, `nu`, `G`, `lam`, `mu`, `rho`, `fc`, `fy`, `Ec`, `Es` | |
| internal and external forces, residual | f_int, f_ext, r | `f_int`, `f_ext`, `r` | |
| rotation vector and its maps | θ, exp and log on SO(3), T_s the tangent operator of exp | | |
| time and time integration | t, Δt, β, γ, α_m, α_f | `t`, `dt`, `beta`, `gamma`, `alpha_m`, `alpha_f` | |

The code list also holds symbols that the laws write as their sources do: `sigma_o` and
`tau_o` (octahedral normal and shear stress), `alpha`, `dgamma` (increment of the plastic
multiplier), `d` (damage), `delta_n` and `delta_t` (normal and tangential opening of a crack),
`omega` (relaxation factor) and `R0` (the curvature parameter R₀ of the Menegotto–Pinto law).

## Dimensions

Comments state the dimension of a quantity in brackets, independent of any unit system
({doc}`units`).

| Tag | Dimension |
|---|---|
| `[-]` | dimensionless |
| `[L]` | length |
| `[F]` | force |
| `[F/L²]` | stress, pressure, modulus |
| `[rad]` | angle |
| `[T]` | time |

Combinations follow from these, for example `[F·L]` for a moment and `[L/T]` for a velocity.

## Voigt form

Symmetric tensors are stored as Voigt vectors in the order (xx) in one dimension, (xx, yy, xy)
in two and (xx, yy, zz, yz, xz, xy) in three. A strain stores the engineering shear γ = 2ε of
each pair of indices and a stress stores the tensor component, so the Voigt product σ · ε
equals σ : ε. {doc}`../explanation/materials` gives the consequences for tangents and
fourth-order tensors.
