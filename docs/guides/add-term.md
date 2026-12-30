# Add a term

A model is the sum of its terms. The elements are most of them, and a contribution that is not an
element enters with `Model::add_term`: a spring to the ground, a tie between two bodies, a stop, the
flux through the faces of a discontinuous method. Every analysis then evaluates it with the
elements. This guide writes a stop that a node meets when it closes a gap, and that crushes above a
force. The code is that of `tests/api/own_analysis.cpp`.

A contribution with nodes, integration points and a material is an element, and {doc}`add-element`
covers it. A discretization without a `Domain` is a problem ({doc}`add-problem`).

## The five operations

`elem::ResidualTerm` is the concept.

| Operation | What it does |
|---|---|
| `add_K(K)` | adds the linear stiffness, the tangent at u = 0 of the virgin term |
| `add_internal_force(u, f)` | adds the internal force at u |
| `add_K_T(u, K)` | adds the tangent at u |
| `commit(u)` | accepts u, and the history with it |
| `revert()` | discards the trial state |

A term adds and does not assemble: the model zeroes the vector or the matrix, asks each term and
assembles once. The vectors u and f are fields of the degrees of freedom, with the prescribed values
in u, so a term reads and writes them with the local indices of the mesh.

```{literalinclude} ../../tests/api/own_analysis.cpp
:language: cpp
:start-at: // The gap is open at u = 0
:end-at: void revert() const {}
:dedent: 4
```

The force is a function of u and of the accepted history alone, and only `commit` writes the
history. An evaluation that the analysis rejects then leaves no trace, and `revert` has nothing to
do. A term that keeps a trial state writes it in `add_internal_force`, accepts it in `commit` and
drops it in `revert`. {doc}`../explanation/state` gives the rules.

## Its unknowns

The model numbers its unknowns in `Model::setup()`. A term with `index_dofs(map)`
(`elem::DofIndexing`) is asked then to read its indices, or in `add_term` when it comes later. The
map gives them by the id of the node and the field.

```{literalinclude} ../../tests/api/own_analysis.cpp
:language: cpp
:start-at: // The unknowns of the term
:end-before: // The gap is open at u = 0
:dedent: 4
```

`num_couplings()` and `dofs(i)` (`elem::DofCoupling`) list the groups of unknowns that the term
relates to each other, so that the matrices have room for them. A tie between two nodes that no
element shares gives both in one list. The two are optional. A term without them works, and each of
its new entries costs an allocation when it enters a matrix.

## In the model

```cpp
model.add_term(Stop{1, {.gap = 4.0e-3, .k = 500.0, .crush = 1.5}});
```

The model keeps a copy. It evaluates the terms after the elements, in the order in which they came,
one at a time. A checkpoint of the model holds the terms with their history, and the restore gives
it back.

A term that lists its history can also go to the file of a run that is resumed ({doc}`resume`). The
list is a member with the fields that `commit` writes, and it serves to write and to read. For the
stop it is the crushed length.

```{literalinclude} ../../tests/api/own_analysis.cpp
:language: cpp
:start-at: // The history of the term
:end-before: "};"
:dedent: 4
```

On several ranks a term belongs to one rank, that which has all its nodes ({doc}`ranks`).

## Tests

- `static_assert` the concepts after the class. A missing member shows there.
- Compare the tangent with the differences of the force, on each side of every corner.
- Take a path with a closed form that goes out and comes back, so that the history shows. The test
  pulls a bar against the stop, releases it and pulls it again.
