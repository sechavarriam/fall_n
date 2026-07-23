# The External Polymorphism pattern

`fall_n` uses runtime polymorphism sparingly and *non-intrusively*. Where a
container must hold heterogeneous objects (a mesh of different element
geometries, a model of different materials), it uses the **External
Polymorphism** pattern rather than requiring the concrete types to inherit a
base class. This page documents the pattern in full, because understanding it
unlocks every type-erased boundary in the codebase.

Read {doc}`../adr/0001-concepts-over-inheritance` and
{doc}`../adr/0005-type-erasure-boundaries` for *why* the pattern is used only at
these seams.

## The idea

A concrete type — say a `LagrangeElement<3,2,2,2>` — knows nothing about any
interface. It is a plain value type with the members it naturally has. The
polymorphic interface is imposed **from the outside** by three collaborators
that live in the library, not in the concrete type:

| Role | What it is | In `ElementGeometry` |
|---|---|---|
| **Concept** | an abstract base class declaring the interface (pure virtual) | `impl::ElementGeometryConcept<dim>` |
| **Model** | a class template that *adapts* one concrete type to the Concept, owning it and forwarding each call | `impl::OwningModel_ElementGeometry<ElementType, IntegrationStrategy>` |
| **Wrapper** | a value-semantic handle holding a `unique_ptr<Concept>`; the only type users name | `ElementGeometry<dim>` |

The concrete type never inherits anything. Adding a new one requires **no
change to the Concept, Model or Wrapper** — you write a value type with the
right members and it plugs in.

:::{note}
The word "Concept" here is the pattern's abstract-base-class role (Iglberger's
terminology), *not* a C++20 `concept`. `fall_n` uses both: C++20 concepts
constrain the compile-time paths ({doc}`../adr/0001-concepts-over-inheritance`),
and the External-Polymorphism *Concept* base type erases the few runtime seams.
:::

## The worked example: `ElementGeometry`

### 1. The Concept — the interface

`impl::ElementGeometryConcept<dim>` is a pure-virtual base. It declares exactly
what any element geometry must provide — node access, the reference↔physical
map, the Jacobian, shape functions, quadrature, face topology — plus a
`clone()` so the Wrapper can have value semantics:

```cpp
template <std::size_t dim>
class ElementGeometryConcept {
public:
    virtual ~ElementGeometryConcept() = default;
    virtual std::unique_ptr<ElementGeometryConcept<dim>> clone() const = 0;

    virtual std::size_t num_nodes() const = 0;
    virtual JacobianMatrix evaluate_jacobian(LocalCoordView X) const = 0;
    virtual double differential_measure(LocalCoordView X) const = 0;
    virtual double H(std::size_t i, LocalCoordView X) const = 0;
    // … node access, quadrature, face topology …
};
```

### 2. The Model — the adapter

`impl::OwningModel_ElementGeometry<ElementType, IntegrationStrategy>` inherits
the Concept, **owns** one concrete element and one quadrature strategy by value,
and forwards each virtual call to them. This is where the concrete type's
interface meets the abstract one:

```cpp
template <typename ElementType, QuadratureStrategy IntegrationStrategy>
class OwningModel_ElementGeometry : public ElementGeometryConcept<ElementType::dim> {
    ElementType         element_;
    IntegrationStrategy integrator_;
public:
    std::size_t num_nodes() const override { return ElementType::num_nodes; }
    double H(std::size_t i, LocalCoordView X) const override {
        return element_.H(i, to_natural(X));       // forward to the concrete type
    }
    double weight(std::size_t i) const override {
        return integrator_.weight(i);              // forward to the quadrature
    }
    std::unique_ptr<ElementGeometryConcept<dim>> clone() const override {
        return std::make_unique<OwningModel_ElementGeometry>(*this);
    }
    // …
};
```

Two things the Model buys that a naive vtable does not:

- **Zero-cost topology dispatch.** `differential_measure` chooses $|\det J|$,
  arc length, or surface metric with `if constexpr` on the *compile-time*
  topological dimension — the branch is resolved per instantiation, not at run
  time.
- **A stack-allocated Jacobian.** The Jacobian type is a fixed-max-size Eigen
  matrix, so crossing the virtual boundary does not heap-allocate.

### 3. The Wrapper — the value handle

`ElementGeometry<dim>` is the only type users name. It holds a
`unique_ptr<ElementGeometryConcept<dim>>` and gives it **value semantics** —
copy clones the pimpl, move is defaulted — so a `std::vector<ElementGeometry<dim>>`
works naturally:

```cpp
template <std::size_t dim>
class ElementGeometry {
    std::unique_ptr<impl::ElementGeometryConcept<dim>> pimpl_;
public:
    // Erasing constructor: accept ANY (element, quadrature) pair and wrap it.
    template <typename ElementType, typename IntegrationStrategy>
        requires (!std::same_as<std::remove_cvref_t<ElementType>, ElementGeometry> &&
                  QuadratureStrategy<std::remove_cvref_t<IntegrationStrategy>>)
    ElementGeometry(ElementType&& element, IntegrationStrategy&& integrator) {
        using Model = impl::OwningModel_ElementGeometry<
            std::remove_cvref_t<ElementType>, std::remove_cvref_t<IntegrationStrategy>>;
        pimpl_ = std::make_unique<Model>(std::forward<ElementType>(element),
                                         std::forward<IntegrationStrategy>(integrator));
    }

    double differential_measure(LocalCoordView X) const { return pimpl_->differential_measure(X); }
    ElementGeometry(const ElementGeometry& o) : pimpl_{o.pimpl_ ? o.pimpl_->clone() : nullptr} {}
    // move defaulted; copy clones
};
```

Constructing one erases the concrete pair in a single line:

```cpp
auto integrator = GaussLegendreCellIntegrator<2,2,2>{};
ElementGeometry<3> geo{ LagrangeElement<3,2,2,2>{tag, node_ids}, std::move(integrator) };
```

### The payoff: non-virtual template methods on the Wrapper

Because the Wrapper is a concrete type, it can carry **non-virtual template**
methods that never cross the vtable. `ElementGeometry::integrate` takes the
integrand as a template parameter (no `std::function`, no allocation) and does
$\int f \, \mathrm{d}\Omega = \sum_i w_i\,|\!\operatorname{measure}(\xi_i)|\,f(\xi_i)$:

```cpp
template <std::invocable<LocalCoordView> F>
auto integrate(F&& f) const {
    auto result = /* zero of f's return type */;
    for (std::size_t i = 0; i < num_integration_points(); ++i) {
        auto xi = reference_integration_point(i);
        result += weight(i) * differential_measure(xi) * f(xi);
    }
    return result;
}
```

## Where the pattern recurs

The same three roles appear at every runtime seam. When you meet one, look for
the Concept/Model/Wrapper triple:

| Wrapper (you name this) | Concept (abstract base) | Erases |
|---|---|---|
| `ElementGeometry<dim>` | `impl::ElementGeometryConcept<dim>` | element geometry + quadrature |
| `Material<Policy>` | `impl::MaterialConcept<Policy>` | a constitutive law + its integrator |
| `MaterialConstRef` / `MaterialRef` | `impl::MaterialConstConcept<Policy>` | a **borrowed** (non-owning) view of a material |
| `StructuralElement` | its element concept base | a beam/shell/… element for a heterogeneous mesh |

`Material` refines the pattern in two ways worth knowing (see
{doc}`adding-a-material`): the Concept is split into a read-only
`MaterialConstConcept` and a mutating `MaterialConcept` that derives from it, and
`MaterialConstRef` / `MaterialRef` are **non-owning** wrappers that clone the
Model into in-place storage to avoid a heap allocation on the assembly hot path.

`StateRef` (in `materials/Material.hh`) is a deliberately *minimal* variant for
FE² state transfer: a `const void* + std::type_info*` with a checked
`as<T>()` — type erasure without the Concept/Model machinery, when all you need
is to pass an opaque state across a boundary and recover its type once.
