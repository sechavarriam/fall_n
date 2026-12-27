# ADR 0020 — A material without a source gives its points the neutral host context

**Status:** proposed

Amends [ADR 0018](0018-host-context-from-a-source.md).

## Context

ADR 0018 made the source of a host context part of the material and required one for every law
that declares `host_context_type`. That rule was written when only laws of the tests read a
context. The first laws of the library to read one are the laws with a crack band, `KoBathe3D`,
`KoBathePlaneStress`, `CyclicCrackBand3D` and `FixedCrackBand3D`, whose band width was a
parameter. Under the rule of ADR 0018 every program that builds one of them would have to name a
source, also on a uniform mesh, where one band serves every cell, and so would a point on its
own, which has no cell at all.

A law with a host context already gives a neutral context, the one at which the tangent of the
virgin material is evaluated, and a point without a host already reads it.

## Decision

The source is optional. `Material{law}` and `mat::LawMaterial{law}` are valid for every law, and
without a source every point reads the neutral context of the law, `neutral_host_context()`, in
any host. `Material{law, source}` gives each point the context that the source computes from its
host, as in ADR 0018.

The four laws with a crack band declare `host_context_type = mat::BandLength`. Their neutral
context is the band width of their parameters, which is now the band of a point whose host gives
none. A program of 0.1 or of the first 0.2 compiles unchanged and computes the same bits.

The library gives the sources of a band from the mesh cell of the point, `mat::LargestSideBand`,
`mat::EquivalentSideBand` and `mat::AxisBand`. Each is built with the length of a length unit of
the mesh in the length unit of the law, with no default, because the library keeps no units in
the mesh.

## Consequences

- **Easier:** a law gains a host context without breaking the programs that build it.
- **Easier:** one law object serves a mesh with cells of several sizes, each point with the band
  of its cell.
- **Harder:** the compiler no longer tells that a law with a host context was given no source.
  Forgetting it gives the neutral context at every point.
- **Harder:** a point of these laws keeps its band, and the storage keeps the band of its trial:
  16 bytes more per point, 32 for `KoBathePlaneStress`. A point of `KoBathe3D` goes from 944 to
  960 bytes.

## Alternatives considered

- **Keep the source mandatory and take the band out of the parameters.** Rejected: 83
  constructions of the four laws would change, and calibrating a law at a point with another band
  would take a source.
- **Two forms of each law, one with the band as a parameter and one that reads it from the
  host.** Rejected: four more public types and two types of points per law.
