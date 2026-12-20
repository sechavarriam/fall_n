# ADR 0011 — Keep three separate written records

**Status:** superseded by {doc}`0015-conventions-of-v0-1-0`. Before that, an
amendment of 2026-12-11 recorded that the development log (`doc/`) and the
former `CHANGELOG.md` were removed from the public history before the first
release and are kept in the author's archive (see `docs/history.md`).

## Context

A research code accumulates three very different kinds of prose, and early on
they were conflated: the README had grown to thousands of lines of
architecture-evolution narrative, and the LaTeX manuscript was being treated as
if it were the code's manual. A reader could not tell "how do I use this?" from
"how did this come to be?" from "what changed last week?".

## Decision

Maintain **three deliberately-separate records**, each with one job:

1. **Development log / research bitácora** (`doc/`, LaTeX) — the chronological
   account of theory, formulations and validation campaigns; *how the code came
   to be*. It tracks the doctoral research and is **not** a usage manual.
2. **Changelog** (`CHANGELOG.md`) — the near-commit history of architectural and
   validation milestones (this absorbed the old README narrative).
3. **User & developer documentation** (`docs/`, this site) — task-oriented:
   *how to use and extend the library*.

## Consequences

- **Easier:** each audience finds the right register; the manuscript is freed to
  be a thesis, not a manual; the README is a concise front door.
- **Harder:** three records to keep coherent; a shared bibliography (`.bib`) is
  used so citations do not fork between the thesis and the docs.

## Alternatives considered

- **One document to rule them all.** Rejected: it served none of the three
  audiences and grew unmaintainable.
- **Auto-generate the manual from the manuscript.** Rejected: their structures
  and audiences differ; the overlap is the bibliography, which *is* shared.
