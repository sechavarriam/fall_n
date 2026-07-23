# Implementing a new material

The materials module is the most carefully layered part of `fall_n`, because a
constitutive law sits in the innermost loop (per Gauss point × per Newton
iteration × per step) and because its *state* must survive failed solver steps
intact. This guide documents the whole architecture, then shows how to add a
law.

Prerequisites: {doc}`external-polymorphism`,
{doc}`../adr/0003-state-discipline`.

## The ontology

Six roles, from the physics outward to the storage boundary. Keep them
distinct — conflating them is what makes constitutive code unmaintainable.

| Role | Responsibility | Type / concept |
|---|---|---|
| **Policy** | bundles the associated types | `MaterialPolicy` (`StateVariableT`, `StressT`, `dim`) |
| **Constitutive relation** | the physics: $\boldsymbol\sigma(\boldsymbol\varepsilon)$ and its tangent | models the `ConstitutiveRelation` concept |
| **Constitutive state** | the internal variables (plastic strain, damage, crack history) | `StateVariableT` and the relation's `InternalVariablesT` |
| **Constitutive integrator** | *how* the relation is advanced over a step (return mapping, commit/revert) | models `ConstitutiveIntegratorConcept` |
| **Concrete material** | a relation + parameters + current state | a value type exposing `MaterialPolicy`, `current_state()`, `update_state()` |
| **Type-erased material** | uniform interface for heterogeneous storage | `Material<Policy>`, and the borrowed views `MaterialConstRef` / `MaterialRef` |

## The key separation: relation vs integrator

The single most important design decision here is that **the physics (relation)
and the numerics of advancing it (integrator) are separate objects**. The
`OwningMaterialModel<MaterialType, IntegratorT>` (the External-Polymorphism
Model) owns *both* and routes every call through the integrator:

```cpp
StressT compute_response(const StateVariableT& k) const override {
    return integrator_.compute_response(material_, k);
}
MatrixT tangent(const StateVariableT& k) const override {
    return integrator_.tangent(material_, k);
}
void commit(const StateVariableT& k) override {
    integrator_.commit(material_, k);
}
```

The payoff: **the same relation can be integrated different ways.** An elastic
relation is driven by a trivial `ElasticUpdate` (evaluate and return); an
inelastic one by an `InelasticUpdate` that runs a local return-mapping Newton
solve (→ {doc}`../materials`, "Local return map"). The relation does not know or
care which integrator advances it.

## The `ConstitutiveRelation` concept

A relation is the physics. The concept (in `materials/ConstitutiveRelation.hh`)
requires the work-conjugate types and the two evaluations:

```cpp
template <typename R>
concept ConstitutiveRelation = requires {
    typename R::KinematicT;    // strain measure
    typename R::ConjugateT;    // work-conjugate stress measure
    typename R::TangentT;      // the tangent operator type
} &&
    ConjugatePair<typename R::KinematicT, typename R::ConjugateT> &&
    requires(const R r, const typename R::KinematicT& k) {
        { r.compute_response(k) } -> std::same_as<typename R::ConjugateT>;
        { r.tangent(k)          } -> std::same_as<typename R::TangentT>;
    };
```

The `ConjugatePair` requirement is not decoration: it enforces at compile time
that the strain and stress measures are actually work-conjugate
(→ {doc}`../adr/0002-semantics-as-compile-time-metadata`). A refinement,
`ElasticConstitutiveRelation`, adds an argument-free `tangent()` for
path-independent laws — a semantic marker that lets callers assemble the
stiffness once and skip history tracking.

## State discipline (non-negotiable)

Every material advances its internal state through the commit / rollback /
checkpoint chain (→ {doc}`../adr/0003-state-discipline`). The mutating
`MaterialConcept` exposes exactly the operations the solvers rely on:

```cpp
virtual void update_state(const StateVariableT&) = 0;   // trial
virtual void commit(const StateVariableT&)       = 0;   // accept
virtual void revert()                            = 0;   // roll back
```

A `compute_response`/`tangent` call must **not** mutate committed history — it
evaluates the trial. Only `commit()` promotes it; `revert()` restores the last
accepted state. Get this wrong and the first bisected step corrupts the run.

## Worked example — a linear-elastic-like relation

A minimal relation only needs the three types and the two evaluations:

```cpp
template <std::size_t N>
struct MyElasticRelation {
    using KinematicT = Strain<N>;
    using ConjugateT = Stress<N>;
    using TangentT   = Eigen::Matrix<double, N, N>;

    TangentT C_;                                  // constant stiffness

    ConjugateT compute_response(const KinematicT& eps) const {
        Stress<N> s; s.set_components(C_ * eps.components()); return s;
    }
    TangentT tangent(const KinematicT&) const { return C_; }
    TangentT tangent()                  const { return C_; }   // elastic marker
};
static_assert(ElasticConstitutiveRelation<MyElasticRelation<6>>);
```

For a *history-dependent* law you additionally carry a `StateVariableT` /
`InternalVariablesT` (plastic strain, damage, crack state), expose
`current_state()` / `update_state()`, and pair the relation with an integrator
that runs the return mapping and implements `commit`/`revert`. Look at
`MenegottoPintoSteel`, `KentParkConcrete` and the flagship `KoBatheConcrete3D`
for real laws; `ElasticRelation` / `IsotropicRelation` for the elastic case.

Once written, the relation is erased into a `Material<Policy>` by pairing it
with an integrator — you never write a virtual override yourself; the
`OwningMaterialModel` does the forwarding:

```cpp
Material<MyPolicy> m{ MyMaterial{relation, params}, InelasticUpdate{} };
```

## State injection for FE² (`StateRef`)

Two-way FE² transfers local internal state across the macro↔micro boundary.
Rather than a heap-allocating `std::any`, materials expose a **`StateRef`** — a
`const void*` plus a `std::type_info*` with a checked `as<T>()`:

```cpp
StateRef ref = StateRef::from(some_state);   // zero-copy, non-owning
const auto& s = ref.as<MenegottoPintoState>(); // throws on type mismatch
```

A material opts in by overriding `inject_internal_state(StateRef)` and
`supports_state_injection()`; the default throws, so a law that does not support
transfer fails loudly rather than silently. The capability is detected at
compile time through the `HasSetInternalState` / `WrapsInjectableRelation`
helper concepts.

## Where to look

- Type-erasure + integrator routing: `materials/Material.hh`
  (`OwningMaterialModel`, `Material`, `MaterialConstRef`/`MaterialRef`).
- The concept hierarchy: `materials/ConstitutiveRelation.hh`.
- Update strategies (integrators): `materials/update_strategy/`.
- Local return-map solve: `materials/local_problem/`.
- Real laws: `materials/constitutive_models/`.
