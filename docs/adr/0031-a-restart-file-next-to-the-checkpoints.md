# ADR 0031 — A restart file next to the checkpoints in memory

**Status:** accepted

## Context

An analysis takes a checkpoint before each step and goes back to it when the step fails. Until 0.2
the checkpoint copied the elements whole, with their cells, laws and trial states. In a local model
of 54 elements with J2 plasticity that was about 1 MB in 162 allocations, where the accepted
history needs 56 bytes per point.

A long run that was cut started again from the beginning. The state could not go to a file, because
a copy of an element has no form as bytes.

## Decision

- An element or a term lists the fields that it keeps between steps in a member
  `each_variable(visit)`, the form that the internal variables of a law already have
  ({doc}`0029-the-history-of-points-as-a-value`). The list serves to copy the state, to put it back,
  to write it and to read it.
- `elem::SavedState` is the state of a sequence of elements and terms. `Model::checkpoint` holds one,
  and `Model::restore` gives the state back and leaves the law, the cell and the data of the elements.
- An object without the list is copied whole. It works in memory and cannot go to a file.
- The checkpoints with which an analysis undoes a step stay in memory. The speed of a disk does not
  enter the cost of a step.
- A file serves to resume a run and nothing else. The program asks for it with `set_restart`, and
  `resume` goes on from it. It is written every few accepted steps, beside the file of the write
  before, and takes its place when it is complete.
- Each rank writes its own file. A header says the analysis, the step, the rank and the number of
  ranks, and a hash of the bytes finds a file that was cut or changed.
- A state without a form as bytes is a usage error of `set_restart`, with the name of the type.

## Consequences

- **Easier:** a run goes on after a power cut, with the same bits. On several ranks they are those of
  two runs without a cut, which differ by rounding when MUMPS factorizes.
- **Easier:** several combinations start from one state of gravity that was solved once.
- **Easier:** a checkpoint copies the histories and not the elements.
- **Harder:** a list can miss a field, which the compiler does not see. For the variables of a law
  `mat::check_law` looks for it, and for an element its own test has to.
- **Harder:** the program builds the same model again before it resumes. The file does not hold the
  mesh, the laws or the options, and a change of a parameter that keeps the form is not seen.
- **Harder:** the file is of one program on one kind of machine, and of one number of ranks.
- **Changes behaviour:** a density or another data of an element that is set after a checkpoint stays
  after the restore. 0.2 put back the copy of the element.

## Alternatives considered

- **One setting for every checkpoint, in memory or in files.** It frees memory with thousands of
  sites. Rejected by the author: each step and each cut would wait for the disk, and with the
  histories alone a thousand sites fit in memory.
- **The bytes of any type, without a list.** Nothing to write in a law. Rejected: the standard does
  not promise it for a type that holds a matrix, and a type with a `std::vector` would write an
  address.
- **HDF5 or another format to exchange.** Readable by other programs. Rejected for this use: it is a
  dependency, and the state of a law means nothing without the law.
