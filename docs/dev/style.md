<!-- SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña -->
<!-- SPDX-License-Identifier: MPL-2.0 -->

# Naming and comment norm

This page is the norm for names and comments in fall_n. One numbering, N1 to N33, covers
every rule. `tools/naming/check.py` checks the names, `tools/lint/comments.py` the
comments and `tools/naming/check_layers.py` the include layers; each section says which part
of a rule a tool enforces and which part only review enforces. Decision record
[0015](../adr/0015-conventions-of-v0-1-0.md) adopts the norm.

The goal is code that people read easily: short names that say what an entity is, made of
whole words, and type chains that stay short enough to read.

## Namespaces and layers

All public code lives in namespace `fall_n`. The root holds the most used nouns, `Domain`,
`Node`, `Material`, `Element`, `FiniteElement`, `DofMap`, `Model` and its alias
`FrameModel<dim>`, and the analyses, `LinearAnalysis`, `NonlinearAnalysis`, `DynamicAnalysis`,
`ExplicitAnalysis`, `ModalAnalysis` and `BucklingAnalysis`. It also holds the function
`transfer_state`, which joins two models. Every other entity lives in one namespace of a closed
list. Each namespace is a layer, and a header includes only headers of its own layer or of a lower
one.

| Rank | Namespace | Content |
|---|---|---|
| 0 | `util` | utilities, the message log, timers, the error type and the version |
| 1 | `petsc` | RAII wrappers over PETSc objects and the PETSc session |
| 2 | `optim` | metaheuristics (cultural algorithm, CMA-ES) |
| 3 | `math` | tensors, interpolation bases, static condensation |
| 4 | `gauss` | quadrature rules |
| 5 | `geom` | reference cells, integration points, section shapes |
| 6 | `mesh` | nodes, cells, the DMPlex mesh and the MSH reader (`Domain`, `Node`) |
| 7 | `bc` | loads, constraints, selectors and accelerograms |
| 8 | `kin` | kinematic formulations (`kin::beam`, `kin::shell`) |
| 9 | `mat` | constitutive laws, material instances and sections (`Material`) |
| 10 | `rc` | reinforced-concrete sections and moduli |
| 11 | `elem` | elements and the frame builder (`Element`, `FiniteElement`) |
| 12 | `xfem` | the cracked continuum and its cohesive laws |
| 13 | model | `Model` and the other headers at the root of `include/fall_n/` |
| 14 | `solve` | solver controls, profiles, continuation (`solve::bordered`) and the analyses |
| 15 | `io` | VTK (`io::vtk`), CSV and recorders |
| 16 | `fe2` | two-scale analysis (`fe2::history`) |

The subnamespaces are `beam`, `shell`, `truss`, `msh`, `vtk`, `bordered`, `history` and `detail`.
`detail` holds what is not public; the API reference leaves it out.

`check_layers.py` reads the layer of each header from its directory under `include/fall_n/`
(the root headers have the layer that the table gives in parentheses, `version.hh` and
`Error.hh` are in `util`, and `fall_n.hh` stands above every layer, so it may include any). It
reports upward includes and cycles between namespaces, and with `--strict` it fails on either.

## Rules

"Checked" says what `check.py` reports, with the rule code it prints in brackets. A part
that no tool checks is enforced in review.

| # | Rule | Example | Checked |
|---|---|---|---|
| N1 | A namespace comes from the closed list, in lower case, at most 6 letters. | `kin::beam` | the closed list and the subnamespaces [N1]; under `tests/` also `fall_n::test` and `fall_n_test` |
| N2 | A final name does not repeat its namespace. No namespace declares a name equal to a root noun (`Model`, `Element`, `FiniteElement`, `Material`, `Node`, `Domain`). | `io::vtk::ModelExporter` | types, enumerations, concepts and aliases only: a root noun declared in a namespace, and a first word equal to the innermost namespace of the list [N2] |
| N3 | Types are `UpperCamel` nouns of one to three whole words, at most 20 characters, 21 to 24 only with a registered reason, never more than 24. A qualified name should stay within 32. | `mat::KoBathe3D` | case [CASE], length [LEN] and [LEN?], at most three words [WORDS], and a `T` suffix after a lower-case letter on a type, alias or local alias [N3]; an alias in a function body or a block is `UpperCamel` or ends in `_type` [CASE]; whole words and the qualified length are not checked |
| N4 | The same final name in two namespaces only for interchangeable things. | `elem::Continuum`, `xfem::Continuum` | not checked |
| N5 | A type-erased wrapper over an open set takes the noun of the role. A closed `std::variant` takes the role plus `Variant`. | `Element`, `fe2::LocalVariant` | not checked |
| N6 | A concept is a role noun or adjective, without `Concept`, `Like`, `Policy` or `T`. Concepts of laws end in `Law`. A concept never takes the name of a member alias or of a parameter role of its namespace. | `mat::ConstitutiveLaw`, `kin::Formulation` | the four suffixes [N6]; the rest is not checked |
| N7 | A function is a `snake_case` verb phrase of at most three words and 24 characters, without the name of a backend or of a type (overloads do that). Factories are `make_x`. Presets are named static constructors. | `solve::bordered::newton`, `solve::Profile::newton_backtracking()` | case [CASE], length [LEN], words [WORDS], and a backend word (`petsc`, `vtk`, `eigen`, `mumps`, `snes`, `ksp`, `tao`) that is not an enclosing namespace, outside `petsc` [N7] |
| N8 | No free function is named like a namespace or a customization point of `std` (`solve`, `mesh`, `size`, `swap`). Generic verbs are members. | `CohesiveLaw::evaluate` | not checked |
| N9 | Accessors are nouns without `get_`. Mutators are `set_x`. Predicates are `is_`, `has_`, `can_`. | `model.domain()` | `get_` [N9] |
| N10 | Counts are `num_x` in every function and public field, `n_x` only in locals. `ndof` per node, `num_dofs()` in total. | `rule.num_points()` | not checked |
| N11 | Public fields are `snake_case`, at most 20 characters. Three or more fields with one prefix become a substructure. | `report.last.ksp_type` | case [CASE] and length [LEN]; the prefix rule is not checked |
| N12 | Private data members end in an underscore. Private functions do not. | `domain_` | a public data member, by its access label or the class key, that ends in `_` [N12]; a private member that ends in `_` is checked with the limits of a private data member, and a member without `_` with those of a public field; a private member without `_` is not reported |
| N13 | Locals of numerical kernels use the symbol of the notation table, at most 6 characters, one symbol per quantity. | `K_e`, `B`, `detJ`, `w`, `eps`, `sigma` | a local, field or function that reads as a symbol (`NUMERIC_SYMBOL`) or is listed in `NOTATION_SYMBOLS` takes no case rule; the choice of symbol is not checked |
| N14 | Orchestration locals are words, at most 16 characters. In examples, tests, documents and public parameters they never equal a namespace. | `material`, not `mat` | length [LEN] and case [CASE]; a camelCase function parameter [CASE], and a parameter named like its type when the type is written unqualified [N14]; the clash with a namespace is not checked |
| N15 | `constexpr` constants are `snake_case`, without a `k` prefix or capitals. | `max_cell_nodes` | `kName` and `ALL_CAPS` [N15], unless the name is a notation symbol |
| N16 | An enumeration type is the singular noun of the choice. Enumerators are `snake_case`, one or two words, at most 16 characters. | `fe2::Coupling::two_way` | type case and length; enumerator case [CASE], length [LEN] and at most three words [WORDS] |
| N17 | A type template parameter is one role word in `UpperCamel`; `<Noun>Type` when the role is a root noun. A parameter that receives a policy is `<Role>Policy`. `Space` is a parameter that only selects a constitutive space, and `Profile` or `Options` names only a bundle of settings. Value parameters are lower case. A parameter never equals a type or concept of its namespace. | `Space`, `Kinematics`, `MITCPolicy`, `ElementType`, `dim`, `ndof` | a `T` suffix after a lower-case letter, `MaterialPolicy`, `BeamPolicy` or `ShellPolicy` where `Space` is meant, and a parameter named like its concept [N17]; a camelCase value parameter [CASE]; length 20 [LEN]; the rest is not checked |
| N18 | Template parameters without a default come first, then `Space`, `Kinematics`, sizes and `Storage`. | `elem::TimoshenkoBeam<n, Space>` | not checked |
| N19 | Member aliases end in `_type`. Nested classes are `UpperCamel`. | `space_type`, `Model::Checkpoint` | `_type` or `UpperCamel`, no `T` suffix [N19]; `type` alone is the trait idiom and passes |
| N20 | A type nested in a template that does not use its parameters moves to the namespace. | `solve::StepReport` | not checked |
| N21 | One main type per file, and the file is named after it. A file of functions only has a lower-case topic name. `#pragma once`. No two paths differ only in case. | `mat/KoBathe3D.hh`, `math/condense.hh` | include guards (`*_HH`, `*_H`, `*_HPP`) [N21], and a header whose name is not all lower case and that declares types, none of them named like the file [N21]; the case of paths is not checked |
| N22 | Macros start with `FALL_N_`, are upper case, at most three words, and never change the physics. | `FALL_N_PETSC_CHECK` | the prefix under `include/` [N22]; under `tests/` the assertion macros `CHECK_*` and `REQUIRE_*` keep their spelling |
| N23 | The only `using namespace` directive is `using namespace fall_n;` in a `.cpp` file. None in headers. | | not checked |
| N24 | Reserved final names: `Vec`, `Mat`, `IS`, `DM`, `KSP`, `SNES`, `TS`, `PC`, `Tao`, `Matrix`, `Vector`, `Array`, `Map`, `Ref`, `Index`, `near`, `far`, `small`, `DOMAIN`, `ERROR`, `IN`, `OUT`. | `math::Vector6` | [N24] |
| N25 | Inside `fall_n::io` the VTK namespace is written `::vtk::`. No namespace `gmsh` is declared. | | `gmsh` is outside the closed list [N1]; the spelling `::vtk::` is not checked |
| N26 | CMake targets are `fall_n::fall_n`, `fall_n_example_<name>` and `test_<ns>_<topic>`. | `fall_n_example_cube_linear` | by the CMake helpers `fall_n_example` and `fall_n_test` |
| N27 | CTest names are `<ns>.<topic>`, at most 32 characters, with a level label and a namespace label. | `mat.ko_bathe` | by `fall_n_test`; the length is not checked |
| N28 | Command-line options are kebab-case, at most three words, unit last. | `--drift-mm` | not checked |
| N29 | CSV and JSON keys and labels are `snake_case`, at most 24 characters, with a unit suffix in SI spelling. | `base_shear_MN` | the labels of enumerations by the test `io.schema` against `tests/data/schema.txt`; keys are not checked |
| N30 | Internal names carry no unit. A unit suffix appears only at input and output boundaries and in fields of a `Spec`. | `fc` inside, `fc_MPa` in a specification | not checked |
| N31 | English with American spelling. Process words are forbidden (see below). | `homogenize`, `fiber`, `linear` | forbidden words [FORBIDDEN], abbreviations [ABBREV], phrases [PHRASE] and retired vocabulary [VOCAB]; spelling is not checked |
| N32 | A type with two or more namespace levels used more than once in a scope gets a local `using` alias in the narrowest scope: class or function in headers (never at namespace scope, which would add a public name), file in `.cpp` files. The alias is a role word under N3 and hides no public name of its namespace. | `using Exporter = io::vtk::ModelExporter;` | not checked |
| N33 | The operators of the discrete problem carry their symbol, also in members and functions: the stiffness `K`, `K_T`, `K_0`, the mass `M` and the damping `C`. Constitutive and section tangents are `tangent` (D). | `add_K_T`, `assemble_K_T`, `assemble_M`, `assemble_C` | `K`, `K_T`, `K_0`, `K_e`, `K_sig`, `M` and `C` count as one word inside a `snake_case` name |

Besides the rules, `check.py` reports [GLOBAL] for a type, enumeration, concept, alias or
variable that a header under `include/` declares outside namespace `fall_n`, and [PLACE] for
a namespace entity that a header under `include/fall_n/<ns>/` declares outside `fall_n::<ns>`,
its `detail` namespace and the closed subnamespaces below it. A qualified definition, such as
`void Profile::write(KSP) const` or the specialization `struct util::Labels<E>`,
declares nothing new.

### Length limits

The limits that `check.py` applies, in characters. A name between the two limits needs an
entry in `exceptions.toml` ([LEN?]); a name over the hard limit always fails ([LEN]).

| Kind | Soft | Hard |
|---|---|---|
| type, concept, alias, local alias, enumeration | 20 | 24 |
| member alias | 20 | 24 |
| private data member | 20 | 24 |
| function, constant, function parameter | 24 | 24 |
| public field, template parameter | 20 | 20 |
| enumerator, local variable | 16 | 16 |

Macros are not measured. Every other kind has at most three words ([WORDS]), except a local,
field or function that reads as a notation symbol.

## Abbreviations

Inside a name an acronym is written as a word: `Dof`, `Fd`, `Xfem`, `Vtk`, `Pvd`, `Msh`,
`CmaEs`, `Csv`, `Json`. These keep their spelling: `MITC4`, `MITC9`, `MITC16`, the cell
labels (`Line2`, `Tri3`, `Quad4`, `Hex8`, `Hex20`, `Hex27`, `Tet4`, `Tet10`, `Wedge6`), the
PETSc spellings inside `petsc` (`OwnedKSP`), `J2`, `2D` and `3D`. Proper names are written
whole: `KoBathe`, `KentPark`, `MenegottoPinto`, `NeoHookean`, `VonMises`, `Aitken`.

`check.py` splits names into words at case changes and underscores. It keeps `MITC4`,
`MITC9`, `MITC16`, `2D`, `3D`, `J2` and `CmaEs` whole. A proper name counts as two words
(`KoBathe` is `Ko` and `Bathe`), so a name such as `KoBathe3DOptions` has a registered
exception for [WORDS]. The spelling of other acronyms is not checked.

## Forbidden words

No identifier contains, as one of its words:

- the process and history words `legacy`, `new`, `old`, `v2`, `fase`, `plan`, `reboot`,
  `canonical`, `representative`, `promoted`, `guarded`, `probe`, `publication`, `thesis`,
  `campaign`, `audit`, `catalog`, and the project name written as one word, `falln`
  [FORBIDDEN];
- the abbreviations `GP`, `TL`, `UL`, `LM`, `RVE` and `Elem` [ABBREV];
- the retired words of the vocabulary below that `check.py` lists: `settings` and `config`
  (use `Options`), `outcome`, `assessment` and `summary` (use `Result`), `diagnostics` (use
  `Report`), `subscale`, `submodel` and `evolver` (use `local`), `upscaling` (use
  `homogenization`) [VOCAB]. `subscale`, `submodel` and `upscal` are found inside a word as
  well (`SubModelSolver`, `sub_models_`, `upscaled`), `Relation` in the name of a type, alias,
  concept or template parameter (use `Law`), and `ConstitutiveSite` and `ConstitutiveHandle`
  (use `Instance` and `Material`). Inside a string literal, `check.py` reports the retired
  prefix `nlsub_` (use `local_`).

`phase` names only the phases of an analysis (`solve::AnalysisDirector`) and `stage` only
the logging stages of PETSc; this is not checked.

No identifier is a phrase. A name of more than three words fails [WORDS]. The words `and`,
`for`, `from`, `with` and `to` may not appear between two other words of any name, and may
not appear after the first word of a function, a field or a local [PHRASE].

## Closed vocabulary

One concept, one word. The words in the last column are retired; `check.py` flags those
listed in the previous section, and review flags the rest.

| Concept | Word | Retired |
|---|---|---|
| model of the fine scale | `local`, only in `fe2` | subscale, submodel, subproblem, micro, RVE, evolver |
| macro point that hosts a local model | `site`, only in `fe2` | a constitutive "site" |
| constitutive object at a point | `instance` | ConstitutiveSite, MaterialInstance |
| numerical knobs | `Options` | Settings, Config |
| named bundle of solver settings | `Profile` | data structures named Policy |
| physical input and constants of a law | `Spec` and `Parameters` | RunSpec, Layout, Config |
| outputs | `Result` (a run), `Report` (a step), `Record` (a written row), `Snapshot` (a read-only copy) | Outcome, Assessment, Diagnostics, Summary, Row |
| restorable state | `Checkpoint`, `checkpoint()`, `restore()` | capture_*, restore_checkpoint |
| trial state of a material | `commit()`, `revert()` | revert_state, commit_material_state |
| tolerances and limits | `rtol`, `atol`, `<quantity>_rtol`, `max_iter`, `max_steps`, `max_cuts` | tol_abs, gatol, max_it, max_newton |
| counts | `num_x`, `n_x`, `ndof`, `num_dofs()` | x_count, NDOF, ndofs, dofs_per_node |
| Voigt size | `num_components` | N, NV, nvoigt, num_strains |
| load parameter | `time` (pseudo-time), `time_start`, `time_target`, `time_reached`, `load_factor`, `lambda` (continuation unknown) | p, p_start, p_target, control |
| finite-difference step, faces of the local model | `h`, `h_rel`, `min_h`, `face_a`, `face_b` | h_pert, relative_perturbation, kin_A, min_z, MaxZ |
| iterations | `num_iter`, with the limit `max_iter` | num_iterations, iters, snes_iterations |
| step cut and growth | `cut_factor`, `grow_factor` | shrink, growth, cutback_factor |
| previous value | `prior_x` | prev_x, previous_x |
| norm of a residual | `residual_norm` | residual alone |
| integration points | `point`, `num_points`, `point_fields` | gauss_points, gauss_field |
| commit rule | `commit_rule`, with `solve::CommitRule {automatic, manual}` | auto_commit, commit_mode |
| reinforcing bars | `bar`, `num_bar_nodes`, `bar_id` | rebar_line, rebar_sieve |
| polynomial degree | `degree` | order |
| homogenization and downscaling | `homogenization`, `downscaling` | upscaling, drive |
| crack history | `max_strain`, `max_opening` | strain_max, peak_opening |
| operators | `tangent` (D) in materials and sections; `K`, `K_T` and `K_0` in elements and the global system | inject_K, stiffness, tangent_matrix |
| constraints | `fix` (zero value), `prescribe` (given value) | constrain_*, fix_x |
| shapes | `Lagrange` (interpolation), `Lagrangian` (kinematics), `box` (hexahedral block) | LagrangianCell, prismatic |
| section forces and constitutive relation | `Resultants`, `Law` | SectionForces, Relation |
| time dependence | `TimeFunction`, and `Accelerogram` for a sampled record | TimeSeries |

`check.py` also reports [VOCAB] for a type, enumeration, concept or alias that contains
`local` outside `fe2`. A file under `tests/fe2/`, and an example or a test outside the
namespace directories that names `fe2`, may use it; the same holds for the backend words of
N7 in files that name `petsc`.

## Variables

Variables follow the norm at three levels.

1. **Public fields and parameters** are API. They follow N10, N11, N14 and N30.
2. **Locals of numerical kernels** use the symbols of the notation table below.
3. **Orchestration locals and private members** are words, under N12 and N14.

`check.py` reports locals and private members like any other declaration.
`--write-debt` writes their findings to `tools/naming/debt.csv`, which serves as a ratchet:
it must not grow, and it is empty.

## Notation

One symbol per quantity, in comments (Unicode) and in code (the name of a local). The code
symbols are the ones that `check.py` accepts as notation (N13).

| Quantity | Comment | Code | Retired in code |
|---|---|---|---|
| natural coordinates | ξ, η, ζ | `xi`, `eta`, `zeta` | |
| shape functions and gradients | N, ∂N/∂X (material), ∂N/∂x (spatial) | `N`, `dN`, `dNdX` | |
| Jacobian and its determinant | J, det J | `J`, `detJ` | `Jdet` |
| weight and volume measure | w, dV | `w`, `dV` | |
| displacements | u | `u`, `u_e`, `du` | |
| deformation gradient | F, J = det F (write det F where J is ambiguous) | `F`, `detF` | `J` for det F |
| right Cauchy–Green and Green–Lagrange | C = FᵀF, E = ½(C − I) | `C`, `E_gl` | `E` for a strain |
| Almansi strain | e = ½(I − b⁻¹) | | |
| small strain and strain–displacement matrix | ε, B, B_NL | `eps`, `B`, `B_nl` | `epsilon`, `B_NL` |
| rotation and stretch | R (polar or corotated frame), U | `R` | |
| stresses | σ Cauchy, S second Piola–Kirchhoff, P first Piola–Kirchhoff, τ Kirchhoff | `sigma`, `S`, `P`, `tau` | `sig` |
| material tangent | D | `D` | `C_t`, `C_tangent` |
| stiffness | K, K_T (tangent), K_0 (initial), K_σ (geometric) | `K`, `K_T`, `K_0`, `K_e`, `K_sig` | |
| mass | M | `M` | |
| constants | E, ν, G, λ, μ, ρ, f'c, f_y, E_c, E_s | `E`, `nu`, `G`, `lam`, `mu`, `rho`, `fc`, `fy`, `Ec`, `Es` | |
| forces and residual | f_int, f_ext, r | `f_int`, `f_ext`, `r` | |
| integration point | | `gp`, `n_gp` | |
| rotation vector and its maps | θ, exp and log on SO(3), T_s the tangent operator of exp | | |
| time and time integration | t, Δt, β, γ, α_m, α_f | `t`, `dt`, `beta`, `gamma`, `alpha_m`, `alpha_f` | |

`check.py` also accepts as symbols `sigma_o`, `tau_o`, `alpha`, `dgamma`, `d`, `delta_n`,
`delta_t`, `omega` and `R0` (the curvature parameter R_0 of Menegotto–Pinto), and any short
name of the form letters, an optional digit and up to two `_suffix` parts for a local, a
field or a function that is not `snake_case`.

## Strings written to files

The strings that the library writes or reads are a schema apart from the identifiers: VTK
array names, CSV headers, manifest keys, `to_string` labels and option prefixes.

- Labels are `snake_case` with a unit suffix in SI spelling (`base_shear_MN`) and one
  fallback value, `unknown`. Integers that encode a choice are written as labels.
- Each enumeration has a `constexpr` table of enumerator and label pairs that feeds
  `to_string`, `from_string` and the documentation.
- Each output family carries `"schema": "fall_n.<family>/1"`.
- The test `io.schema` prints every label and compares the list with
  `tests/data/schema.txt`.
- No output string carries a C++ type name or a file name.
- After 0.1.0, a change of a string raises the version of its schema and has an entry under
  "Changed (output)" in `CHANGELOG.md`.

## Comments

### Files

A header starts with the two SPDX lines, `#pragma once` and one `/// \file` paragraph of at
most six lines that says what the file provides, its main types and the bibliography keys
it implements. No authors, dates or decoration. A source file starts with the SPDX lines and
a plain comment on what the program does.

### Documentation comments

Documentation comments use `///` and Doxygen commands, in this order:

1. a summary of at most 100 characters;
2. behavior and invariants;
3. the equation in Unicode with the symbols of the notation table, and its source as
   `[Key, Eq. n]` or `[Key, Sec. s]`, where the key exists in the bibliography;
4. `\tparam` with the concept that the argument must model;
5. `\param` with the meaning, the dimension (`[-]`, `[L]`, `[F]`, `[F/L²]`, `[rad]`) and the
   ownership of pointers;
6. `\return`;
7. `\pre` and `\post`, each saying whether it is checked (`(checked)`, `(not checked)`);
8. `\throws`.

Every public type, function, member, alias, enumerator and constant has a comment; a member
of a struct may use one `///<` line with its meaning and dimension. Doxygen runs with
`WARN_IF_UNDOCUMENTED` and warnings as errors over `include/`, leaving out `detail`.

**Deviation rule.** Where the code differs from the cited formula, the comment says so where
it is implemented: `Deviation from [Key]: what and why.`

### What a comment says

A comment may state why, invariants, dimensions, preconditions, references, the
justification of constants and tolerances, and known limitations. It is written in plain
English with American spelling, in the present tense for behavior.

A comment does not contain history (`legacy`, `old`, `new`, `now`, `previously`), dates,
names of research campaigns or phases, chapters of a thesis, plan names, names of people
other than cited authors, editorial words (`honest`, `canonical`), line numbers of other
files, absolute paths, performance claims or Spanish. Code is not commented out: an example
goes in a `\code` block, and the same use exists in an example or a test that compiles. A
pending item is written `TODO(#123): sentence` with the number of an issue. A comment that
contradicts the code is a defect, and the fix makes it say what the code does.

### What `comments.py` checks

`tools/lint/comments.py` reads every comment line of the C++ files and reports:

| Rule | Finds |
|---|---|
| CAMPAIGN | campaign codes and the word campaign |
| PHASE | `phase`, `fase` or `stage` followed by a number |
| THESIS | thesis, chapter, appendix numbers |
| DATE | ISO dates and a month name followed by a year |
| HISTORY | `legacy`, `previously`, `used to`, `no longer`, `old` or `new` before `code`, `path`, `version` or `api`, `now` before `uses`, `returns`, `takes` or `is`, `reboot`, `canonical`, `honest`, `promoted`, `representative`, `v2` |
| VOCAB | `evolver`, retired for the local model of `fe2` |
| PROCESS | `audit` and its forms, `software paper` and `NOTES.md` |
| TODO | `TODO`, `FIXME`, `XXX` or `HACK` without `(#n)` |
| PATH | drive paths and home directories |
| LINEREF | `file.ext:line` references |
| SPANISH | lines that read as Spanish |
| CODE | lines that read as a C++ statement, unless they start with `\code`, `@code` or `e.g.` |

`tools/lint/test_comments.py` holds a case that each rule must report and one it must not.
`--extra-rules FILE` adds rules kept outside the repository, one per line as a name, a tab
and a regular expression. The order of a documentation comment, the length of the `\file`
paragraph, names of people, performance claims and the deviation rule are not checked; the
presence of documentation is checked by Doxygen.

## Formatting

C++ files follow `.clang-format` (LLVM base, indent 4, 100 columns, includes not sorted,
comments not reflowed), checked with the clang-format version pinned in
`tools/requirements.txt`. Comments that hold formulas are aligned by hand within the 100
columns.

## Tools

### `tools/naming/check.py`

The checker is lexical: it strips comments and literals, follows namespace and class scopes
by their braces, and classifies each declaration as a namespace, type, concept, alias,
enumeration, enumerator, template parameter, function, field, local, constant or macro. The
detection of functions and locals is heuristic. It does not replace a compiler.

```
py -3.12 tools/naming/check.py --paths include tests examples [--strict] [--csv FILE] [--write-debt]
```

- Without `--strict` it prints a summary by rule, kind and module and exits 0. With
  `--strict` it exits 1 on any finding that `exceptions.toml` does not excuse, and on any
  exception that matches nothing. CI runs it on `include`, `tests`, `examples`, `bench` and
  `perf`.
- Vendored files are not read. [GLOBAL] and [N22] apply under `include/` only; tests and
  examples are user code.
- An explicit instantiation and a specialization of a `std` template declare no name.
- The scanner reads the access labels and the class key of each class, the aliases of a
  function body or a block, the type and value template parameters, the parameters of
  functions, and the string literals for the retired prefixes. Files under a build directory
  (`build*`, `_deps`) are not read.

### `tools/naming/exceptions.toml`

Each `[[exception]]` names the `rule` it excuses and a `reason`, and narrows the match with
any of `name`, `kind`, `scope` (a suffix of the enclosing namespace) and `path` (a glob on
the file path). An entry matches a finding when every key it gives matches. An entry
without use fails `check.py --strict`, so the file never holds a stale exception.

```toml
[[exception]]
name = "LinearIsotropicHardening"
rule = "LEN?"
reason = "Name used in the plasticity literature; any shorter form loses a word."
```

### `tools/lint/comments.py`

```
py -3.12 tools/lint/comments.py --paths include tests examples [--strict] [--csv FILE] [--extra-rules FILE]
```

Without `--strict` it prints counts by rule and module and exits 0; with `--strict` it exits
1 on any finding.

### `tools/naming/check_layers.py`

```
py -3.12 tools/naming/check_layers.py --strict
```

It exits 1 on an upward include or a cycle between namespaces.

### `tools/lint/type_chains.py`

```
py -3.12 tools/lint/type_chains.py
```

It checks the budget of the type chains that a user writes or copies. In the C++ files of
`examples/` and `tests/support/`, the C++ code blocks of the pages under `docs/` and the
regions of `tests/` that those pages show, a written template argument list holds at most two
arguments, written argument lists nest at most two levels, and a written type, a qualified
name with its template arguments, is at most 100 characters. A chain stays within the budget
through deduction, an alias or `auto`. A case that needs more is listed in
`tools/lint/type_chains.toml` with its reason, as `exceptions.toml` does for names, and an
entry that matches nothing fails the check. It exits 1 on any finding, and CI runs it after
its self-test `tools/lint/test_type_chains.py`.

The budget applies to the written form. `tools/naming/type_names.cpp`, the test
`tools.type_names`, prints the demangled full names of six composite types and their lengths.
Those names are the record of the composite types before and after the renaming of this
release, not a budget.

### Criteria without a checker

Type chains do not repeat arguments that the compiler deduces. Collisions of final names
between namespaces (N4) and the interface shape of functions (no `bool` parameter, no run of
more than two arithmetic parameters of the same type, `[[nodiscard]]` on results) are
reviewed by hand.
