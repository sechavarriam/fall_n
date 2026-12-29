# A solid without a mesh

This tutorial presents `examples/meshfree_efg/main.cpp`. The program discretizes a plane solid by the
element-free Galerkin method. It has no mesh, no `Domain` and no `Model`. It writes a discrete
problem of its own, and `LinearAnalysis` and `NonlinearAnalysis` solve it with the laws of
`fall_n::mat`. The README of the example has the derivation of the method and of its checks, and
{doc}`../guides/add-problem` goes through the interface of the problem, operation by operation.

## The method

The displacement is $u(x) = \sum_I N_I(x)\, u_I$ over the nodes near $x$, with moving least squares
shape functions of linear basis {cite:p}`Belytschko1994_ElementFreeGalerkin`. They reproduce every
linear field and are not 1 at their node, so a coefficient $u_I$ is not the displacement of the
node. The displacement of a side is imposed in the weak form by the method of Nitsche
{cite:p}`FernandezHuerta2004_EssentialMeshfree`.

The integrals use rectangular zones that do not know where the nodes are. Each zone has one material
point, at the mean of the strain over the zone {cite:p}`Chen2001_ConformingNodalIntegration`.

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: /// The shape functions that are not zero at a point
:end-before: /// Nodes in the plane with moving least squares
```

## The problem

The class `Body` keeps the zones, their material points and the state in two slots. After it the
program states what an analysis may ask of it:

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: // What the two analyses ask of a problem.
:end-before: '// ---------------------------------------------------------------------------------------------'
```

The residual evaluates each zone with its material point:

```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
:start-at: /// r(u) = f_int(u) - lambda f
:end-before: /// K_T(u), the derivative
:dedent: 4
```

The material enters as `Material<mat::Solid3D>`, so any law of the solid space works. The program
runs an elastic one and `mat::J2Plasticity`.

## Checks and run

A patch of irregular nodes holds a linear field to round-off. A cantilever converges to the
closed form with the square of the spacing of the nodes. The same cantilever with a yield stress
is loaded and unloaded, and recovers the elastic deflection.

```bash
cmake --preset release -DFALL_N_BUILD_EXAMPLES=ON
cmake --build --preset release --target fall_n_example_meshfree_efg
ctest --test-dir build-release -R "^example.meshfree_efg$" --output-on-failure
```

```text
  elastic cantilever: closed-form tip deflection 1.831050e-02 m
    spacing D/4   tip 1.858177e-02 m, relative error 1.48e-02; field error 1.47e-02
    spacing D/8   tip 1.837984e-02 m, relative error 3.79e-03; field error 3.79e-03, order 1.96
    spacing D/16  tip 1.832796e-02 m, relative error 9.54e-04; field error 9.52e-04, order 1.99
```

:::{dropdown} Full listing of `examples/meshfree_efg/main.cpp`
```{literalinclude} ../../examples/meshfree_efg/main.cpp
:language: cpp
```
:::
