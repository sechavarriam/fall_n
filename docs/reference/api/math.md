# fall_n::math

`fall_n::math` provides the tensor algebra of the library: general, symmetric and
fourth-order tensors of ℝ^dim, the strain measures computed from a deformation gradient F,
the transformations between stress measures, one-dimensional Lagrange bases, and static
condensation of dense and sparse partitioned systems. It depends on Eigen and knows nothing of
elements or PETSc. It is layer 3 of the layer table of {doc}`../../dev/style`. The umbrella
header is `<fall_n/math.hh>`.

## Tensors

`Tensor2` is a dense dim × dim tensor held by value in a fixed-size Eigen matrix, used for F,
a rotation R, the velocity gradient L and the first Piola–Kirchhoff stress P.
`SymmetricTensor2` stores a symmetric tensor as a Voigt vector of `voigt_size<dim>()`
components with tensor shear (no factor 2), used for strains and for σ and S. `Tensor4` is a
fourth-order tensor with minor symmetries stored as a Voigt matrix, used for the material
tangent ℂ = ∂S/∂E and the spatial tangent. The concept `Embeddable` restricts the spatial
dimension to 1, 2 or 3, for which the Voigt maps and closed-form determinants are written.
Free functions give the common operations: `trace`, `det`, `inv`, `dev`, `sym`, `skw`,
`transpose`, `double_contract`, `dyadic`, `contract` and `outer_product`.

```{doxygenclass} fall_n::math::Tensor2
:members:
```

```{doxygenclass} fall_n::math::SymmetricTensor2
:members:
```

```{doxygenclass} fall_n::math::Tensor4
:members:
```

```{doxygenconcept} fall_n::math::Embeddable
```

```{doxygenfunction} fall_n::math::voigt_size
```

## Strain measures and stress transformations

The functions of `<fall_n/math/strain.hh>` take F = ∂x/∂X and return C = FᵀF
(`right_cauchy_green`), b = FFᵀ (`left_cauchy_green`), the polar decomposition F = RU = VR
(`polar_decompose`), the Lagrangian strains (`green_lagrange`, `hencky`, `biot`,
`seth_hill`), the Eulerian strains (`almansi`, `eulerian_hencky`), the small strain ε and
rotation (`infinitesimal`, `infinitesimal_rotation`) and the rate measures
(`velocity_gradient`, `rate_of_deformation`, `spin_tensor`) {cite:p}`BonetWood2008,Holzapfel2000`.
The functions of `<fall_n/math/stress.hh>` convert between σ, P, S and τ with F
(`cauchy_stress`, `first_piola`, `second_piola`, `kirchhoff_stress`), form the Mandel stress
(`mandel_stress`), push the material tangent forward (`spatial_tangent`) and evaluate
`von_mises`, `mean_stress` and `triaxiality`.

```{doxygenfunction} fall_n::math::green_lagrange
```

```{doxygenfunction} fall_n::math::almansi
```

```{doxygenfunction} fall_n::math::polar_decompose
```

```{doxygenfunction} fall_n::math::cauchy_stress
```

```{doxygenfunction} fall_n::math::first_piola
```

```{doxygenfunction} fall_n::math::spatial_tangent
```

```{doxygenfunction} fall_n::math::von_mises
```

## Lagrange bases on a line

`LagrangeBasis1D` is the one-dimensional Lagrange basis on a given number of nodes, and
`LagrangeInterpolator1D` interpolates nodal values with it. Both are declared in
`<fall_n/geom/LagrangeBasis.hh>`, next to their tensor products `geom::LagrangeBasis` and
`geom::LagrangeInterpolator` ({doc}`geom`).

```{doxygenclass} fall_n::math::LagrangeBasis1D
:members:
```

```{doxygenclass} fall_n::math::LagrangeInterpolator1D
:members:
```

## Static condensation

For a dense system partitioned as [K_ee K_ei; K_ie K_ii] with the external degrees of freedom
first, `condense` forms K̂ = K_ee − K_ei K_ii⁻¹ K_ie and, when a load is given,
f̂ = f_e − K_ei K_ii⁻¹ f_i {cite:p}`Guyan1965`. `recover` returns the internal unknowns once the
reduced system is solved. For a sparse matrix, `apply_condensed_operator` forms the product
S T of the Schur complement S = K_cc − K_cf K_ff⁻¹ K_fc with a transfer matrix T without
forming S. `SchurWorkspace` keeps the sparse LU solver and the pattern of K_ff between calls,
and `SchurStatus` with `SparseSchurResult` report the outcome.

```{doxygenstruct} fall_n::math::CondensedSystem
:members:
```

```{doxygenstruct} fall_n::math::CondensedStiffness
:members:
```

```{doxygenfunction} fall_n::math::condense(const Eigen::MatrixXd &K_full, const Eigen::VectorXd &f_full, std::size_t n_ext)
```

```{doxygenfunction} fall_n::math::condense(const Eigen::MatrixXd &K_full, std::size_t n_ext)
```

```{doxygenfunction} fall_n::math::recover
```

```{doxygenclass} fall_n::math::SchurWorkspace
:members:
```

```{doxygenstruct} fall_n::math::SparseSchurResult
:members:
```

```{doxygenenum} fall_n::math::SchurStatus
```

```{doxygenfunction} fall_n::math::apply_condensed_operator
```
