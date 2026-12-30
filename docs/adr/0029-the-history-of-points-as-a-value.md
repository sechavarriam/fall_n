# ADR 0029 — The accepted history of a set of points is a value

**Status:** proposed

## Context

A step is undone with a copy of the points, which carries everything a point keeps: the
committed internal variables, the trial, the host context and, in the erased set, the pointer to
the law. Three uses need less than that, and one of them cannot use a copy at all.

- **From an element to another.** When a model is built again on the same cells, its elements
  take the history of the old ones and keep their own materials. `set_variables` replaces the
  variables of the law and leaves out what a failure criterion keeps, such as the envelope of
  `mat::Envelope`. A copy of the set carries the envelope and brings the old law with it.
- **A checkpoint in memory.** An analysis takes one per step. The trial, the context and the law
  are not part of the accepted state, and copying them costs memory and time.
- **A checkpoint in a file.** A run that resumes needs the accepted state as bytes, and the
  host of the points does not know their law.

Criteria stack, `material.with(a).with(b)`, and each layer keeps its own variables and demand,
so access to "the variables of the criterion" of a point does not cover them.

## Decision

A set of points gives its accepted history as a value, and another set takes it.

- `points.history()` gives the committed α of each point and, for each criterion of the
  material, its variables and its demand. The law, the parameters of the criteria, the host
  context and the trial are not in it.
- `points.take_history(history)` replaces the accepted state and discards the trials. What is
  not in the history stays as the points had it. It returns false, and changes nothing, when the
  history is of another number of points, or of variables or criteria of other types.
- A typed set gives a typed value. `mat::Block` gives a `mat::History`, which holds any of them
  behind one type, so a host that does not know the law can keep it. `history(out)` fills a value
  again in the memory that it has.
- `mat::MaterialPoint`, the point outside any host, gives and takes the history of its set of one
  point. The strain that it keeps for `strain()` is not in it, as it is not in `set_variables`:
  whoever resumes the point gives it back with `set_strain`.
- `History::write` and `History::read` are its form as bytes. A hash of the types and of the order
  of the fields goes with them, and `read` throws when it is not the one of the points that read.
- Variables that are plain numbers have that form without more. A type that holds anything else,
  such as a matrix, lists its fields in an optional member `each_variable(visit)`. A law whose
  variables do neither works as any other in memory, and `History::unwritable_law()` names it before
  anything is written. `mat::check_law` reads back what the list writes (`LawRule::archived`).

## Consequences

- **Easier:** one value serves the three uses, and a criterion with memory is in all of them.
- **Easier:** the elements that take a history keep their own law and limits.
- **Easier:** a law written outside the library needs nothing to be kept in memory, and one
  short member to be kept in a file.
- **Harder:** `each_variable` can miss a field, which the compiler does not see. `check_law`
  reports it when the field changes along its path.
- **Harder:** a set of points written outside the library gives no history until it declares
  `history_type`, `history(out)`, `can_take_history` and `take_history`. Its block gives an empty
  one, and the host copies the points.
- **Harder:** the bytes are those of one program on one machine. They resume a run and do not
  exchange data.
- Fiber f of a section takes the history of fiber f. The sizes of the groups are compared and the
  places of the fibers are not.

## Alternatives considered

- **Everything through bytes.** One function writes or reads the points, and the copy in memory
  is a buffer. Rejected: a law that lists no fields could then not be kept in memory without a
  copy of the whole element, law included.
- **Access to the variables of each criterion, by point and layer.** Rejected: whoever passes a
  history would walk points, fibers and layers, and a checkpoint in memory would still copy the
  sets.
- **A copy of the points.** Rejected for these uses: it carries the law and the trial. It stays
  as the way to copy a set of points as such.
