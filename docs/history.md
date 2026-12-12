# History of this repository

The public history of fall_n was rewritten on 11 December 2026, before the first public
release. This page says what changed, what did not, and how to check it.

## What was removed

These paths were removed from every commit:

- compiled binaries, build trees and test output;
- run outputs under `data/output/`, meshes under `data/input/`, and logs and VTK files
  written at the repository root;
- the LaTeX development log under `doc/`, except the 164 JSON and CSV evidence files under
  `doc/figures/validation_reboot/` that appendix A4 of the doctoral thesis cites;
- the pointer to the thesis repository (the `PhD_Thesis` submodule);
- internal working documents: two audit notes, `CHANGELOG.md` and
  `docs/DOCUMENTATION_STRATEGY.md`;
- editor settings, editor backups (`*.bak`) and one local helper script.

Personal paths inside files were replaced by neutral ones (`$HOME/`, `C:\Users\user`).
51 commits touched only removed paths and disappeared with them.

Eighteen commit messages and the annotation of the tag `campaigns-2026-09` were reworded.
The commits they describe are unchanged apart from the removals listed here.

The author's name spellings and institutional e-mail address were mapped to one name and
a GitHub noreply address. The one commit by another contributor keeps its name and
address.

## What did not change

- Each of the 726 kept commits keeps its author, its author date, its committer date and
  its place in the history.
- In every kept commit, every file under `src/` has the same content as before, with three
  exceptions:
  - `src/post-processing/VTK/VTKdataContainer.hh`, where one comment held a personal path;
  - `src/validation/ReducedRCColumnContinuumBaseline.cpp`, where two comment lines were
    reworded without changing the line count;
  - `src/materials/constitutive_models/non_lineal/KoBatheConcrete.hh.bak`, an editor backup
    that was removed.
- Outside `src/`, sixteen files had a personal path replaced in some of their older
  versions: `main.cpp`, `main_seismic.cpp`, twelve test files, one launcher script and one
  evidence JSON file. In the drivers and tests these paths were string literals that pointed
  to files on the author's machine.
- At the tips of `main` and `master` and at the tag, only three files differ from the
  original: the `.cpp` file above, the launcher script and the evidence file.

## Age of the history

The first commit is dated 16 August 2022. GitHub registered the original
repository on 16 August 2022 at 17:08:21 UTC, one second before the author date of that
commit. The original repository is kept, private, as the author's archive.

Commits per year, by author date:

| Year | Before the rewrite | After |
|---|---|---|
| 2022 | 1 | 1 |
| 2023 | 96 | 96 |
| 2024 | 218 | 217 |
| 2025 | 37 | 37 |
| 2026 | 425 | 375 |

## Commit identifiers

Every commit identifier changed. The branches and the tag map as follows.

| Reference | Before | After |
|---|---|---|
| `main` (development; it was the branch `feature/algorithms-metaheuristics`) | 942efbd | df3dbcc |
| `master` (frozen; the state the doctoral thesis links to) | da9284a | 6c1bcf1 |
| `campaigns-2026-09` (code used by the research campaigns of the companion papers) | 05879a5 | fab022c |

Commits cited in the doctoral thesis or in the companion papers:

| Before | After | Author date |
|---|---|---|
| c48b501 | 2d37ed3 | 2026-05-02 |
| 786797f | d9ec6d7 | 2026-05-05 |
| b471330 | c0b29bf | 2026-05-08 |
| 3149857 | e00f965 | 2026-05-09 |
| f85facb | aea4b3b | 2026-05-09 |
| 756896f | 46b0052 | 2026-05-11 |
| 433b3b1 | 8581b55 | 2026-05-12 |
| af95383 | 3ffd2c3 | 2026-05-13 |
| d8c9900 | bf9c5e8 | 2026-05-19 |
| 94d3850 | 7be9c8b | 2026-07-15 |
| 36fbc0c | 3becc3f | 2026-07-15 |
| 77ce87c | 6e3f2e3 | 2026-07-15 |
| 0852f10 | cfb2eca | 2026-07-15 |
| 8cc82f8 | 706c773 | 2026-07-16 |
| 4a166e4 | 93114a1 | 2026-07-16 |
| 53fbff8 | 723678d | 2026-07-17 |
| 2beed37 | 2f9c104 | 2026-07-17 |
| 220e187 | c61dcf2 | 2026-07-18 |
| 78a7133 | a1eb6a7 | 2026-07-18 |
| 7959039 | e8fb11c | 2026-07-18 |
| 14cc4ea | faedfcd | 2026-07-18 |
| 226013f | 9a4c34b | 2026-07-19 |
| 4f18922 | 8c2c0c8 | 2026-07-19 |
| da9284a | 6c1bcf1 | 2026-07-25 |
| 60e7060 | 868505b | 2026-09-13 |
| a7955a7 | 17e4bbf | 2026-09-13 |
| 694139e | 4fe838e | 2026-09-13 |
| 986ec40 | 490b78d | 2026-09-13 |
| 05879a5 | fab022c | 2026-09-13 |
| 0f6a8d5 | 617bf87 | 2026-09-28 |
| 535f589 | c3f99d2 | 2026-09-28 |
| dd07d5f | 004b68f | 2026-09-28 |
| c83ffe8 | d1fd7c2 | 2026-09-29 |
| cf9fb85 | ae6be52 | 2026-12-03 |
| fb678ab | 0595334 | 2026-12-03 |
| 7c7a4f5 | a0efde3 | 2026-12-03 |

The complete map has one row per original commit:
[history/commit-map.tsv](history/commit-map.tsv). Its columns are the old identifier, the new
identifier (empty when the commit was removed), the author date, and whether the commit is
cited.

## How to check

Given a copy of the original history, compare an old commit with its new image:

```bash
git ls-tree -r <old> -- src > old.txt   # in the original history
git ls-tree -r <new> -- src > new.txt   # in this repository
diff old.txt new.txt
```

The only lines that differ are the three files listed above. The `src/` tree identifier
itself (`git rev-parse <commit>:src`) is unchanged in the 307 commits of 2023 and 2024 that
carry `src/`.

The original history is kept by the author and can be made available to journal editors on
request.

## What a reader will not find

- The development chapters that the thesis cites as `doc/ch07_architecture.tex` and
  `doc/ch03_negative_weights.tex` are kept in the author's archive.
- The figures named by the evidence files live in the thesis repository. Run outputs under
  `data/output/` were never versioned, except 16 small XFEM progress files that a unit test
  reads.
- Some older commit messages describe documentation or figures that the rewrite removed
  from those commits.
- Commits before fe2edd2 carry a long development narrative in `README.md`. It later
  moved to the removed `CHANGELOG.md`.
- Identifiers written inside files were not rewritten. `tests/benchmarks/bench_assembly.cpp`
  cites two commits (9f70300, 1c6f754) that were never part of the public history, and some
  scripts write the old identifier of the tag commit (05879a5) into their run logs. The map
  resolves it.

## Branches

- `main` carries development.
- `master` is frozen. It keeps the state that the doctoral thesis links to and will not move.
- The tag `campaigns-2026-09` marks the code used by the research campaigns.
