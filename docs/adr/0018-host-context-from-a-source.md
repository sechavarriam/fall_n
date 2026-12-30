# ADR 0018 — What a law reads from its host comes from a source that goes with the law

**Status:** accepted; amended by {doc}`0020-neutral-host-context-without-a-source`

## Context

Some laws need a number that belongs to the place of the point and not to the material, such
as the width of the band in which a crack localizes, which comes from the cell. In 0.1 the code
that built a model computed that number and wrote it into the parameters of the law, one law
per cell. With one law object per material that route is closed. A law could instead ask the
element, but then every new kind of context would add a member to every element of the
library.

## Decision

A law that reads something from the host of its points declares `host_context_type` and reads
`in.host_context`. The material is built from the law and a source, `Material{law, source}`,
and the source computes the context of each point from what the host is: the cell and the
point, or the fiber. The elements present themselves as hosts and know no context. The
combination of a law and a source is checked at compile time for a typed host and once, at the
creation of the points, for an erased one. A law with a host context also gives a neutral
context, at which the tangent of the virgin material is evaluated.

## Consequences

- **Easier:** a new context is written outside the library, next to the law that reads it.
- **Easier:** the context is plain local data, neither state nor a parameter, so one law serves
  cells of any size.
- **Harder:** the author of a law with a context also writes, or chooses, its source.

## Alternatives considered

- **Each element offers the contexts it knows.** Rejected: a context that the library did not
  foresee would mean editing every element.
- **Both, with the source overriding the element.** Rejected: two routes to maintain and a rule
  of precedence to explain.
