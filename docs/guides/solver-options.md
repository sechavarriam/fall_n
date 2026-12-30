# Solver options and PETSc prefixes

The nonlinear analyses solve each step with a PETSc SNES. A `fall_n::solve::Profile` holds
the settings of that SNES and of its linear solver, and an analysis tries a list of
profiles. The PETSc options of the user (command line, `PETSC_OPTIONS`, `.petscrc`) apply on
top of the first profile of the list. The solvers that the library creates for its own use
read only the options with their own prefix. The concepts behind the solvers are in
{doc}`../explanation/solvers`, and the declarations in {doc}`../reference/api/solve`.

## A profile

`solve::Profile` is an aggregate. Its fields and their defaults, as `Profile.hh` declares
them:

| Field | Default | Meaning |
|---|---|---|
| `label` | `"newton_backtracking"` | name in the trace and in the step report |
| `method` | `Method::newton` | nonlinear method, one PETSc SNES type |
| `line_search` | `LineSearch::backtracking` | line search, one PETSc line-search type |
| `snes_type`, `line_search_type` | empty | PETSc type names that replace `method` and `line_search` when not empty |
| `rtol` | 1e-8 | relative residual tolerance |
| `atol` | 1e-10 | absolute residual tolerance, in the units of the residual |
| `step_rtol` | 1e-12 | relative step tolerance on ‖Δu‖₂ / ‖u‖₂ |
| `dtol` | `PETSC_DETERMINE` | divergence tolerance, off with `PETSC_UNLIMITED` |
| `max_iter` | 100 | nonlinear iterations per solve |
| `max_evals` | `PETSC_DEFAULT` | residual evaluations per solve, by default the value that the SNES holds |
| `ksp_type`, `pc_type` | `preonly`, `lu` | one direct LU solve per iteration |
| `factor_solver_type` | empty | factorization package of LU or Cholesky, such as `mumps`. Empty takes that of PETSc on one rank, and on several MUMPS or, without it, one LU of the whole matrix on every rank ({doc}`ranks`) |
| `linear_tuning` | | KSP tolerances, ordering and fill of factorizations, ASM, the options prefix of the KSP, the subdomain solvers of ASM, preconditioner reuse and the SNES lags |
| `acceptance` | off | `solve::ResidualAcceptance`, a rule that accepts an attempt that did not converge and whose ‖R‖₂ is below an absolute limit |

An attempt converges when ‖R‖₂ ≤ `atol` or ‖R‖₂ ≤ `rtol` ‖R₀‖₂. SNES stops too when ‖Δu‖₂ ≤
`step_rtol` ‖u‖₂, a test of the step alone. An attempt that ends there has failed, and the
analysis goes on to the next profile or to a shorter step. To accept it when the residual is
small enough, give the limit and admit the reason:

```cpp
profile.acceptance = {.atol = 1.0e-4, .admitted = {.step_size = true}};
```

`step_rtol` = 0 turns the test off. A field of
`linear_tuning` at its "leave" value (an empty string, −1, `false` or 0) writes nothing, so it
keeps what an earlier profile wrote into the same solver. The four KSP tolerances are always
written.

The methods and line searches are enumerations with one PETSc type each.

| `solve::Method` | PETSc type | `solve::LineSearch` | PETSc type |
|---|---|---|---|
| `newton` | `newtonls` | `none` | none set, the SNES keeps its own |
| `trust_region` | `newtontr` | `basic` | `basic`, the full step |
| `dogleg` | `newtontrdc` | `backtracking` | `bt` |
| `quasi_newton` | `qn` | `l2`, `secant` | `l2`, named `secant` from PETSc 3.24 on |
| `ngmres` | `ngmres` | `ncg_linear` | `ncglinear` |
| `ncg` | `ncg` | `critical_point` | `cp` |
| `anderson` | `anderson` | `error_oriented` | `nleqerr` |
| `richardson` | `nrichardson` | | |

## Named profiles

Five static constructors of `fall_n::solve::Profile` return a ready profile. Each takes the
label as an optional argument.

| Constructor | Label | Settings |
|---|---|---|
| `Profile::newton_backtracking` | `newton_backtracking` | Newton, backtracking, direct LU (the default) |
| `Profile::newton_basic` | `newton_basic` | Newton with full steps, direct LU |
| `Profile::newton_l2` | `newton_l2` | Newton with the secant line search on ‖R‖₂², direct LU |
| `Profile::newton_gmres_asm` | `newton_l2_gmres_asm` | as `newton_l2`, with FGMRES preconditioned by additive Schwarz |
| `Profile::newton_gmres_gamg` | `newton_l2_gmres_gamg` | as `newton_l2`, with FGMRES preconditioned by algebraic multigrid |

`newton_gmres_asm` sets the KSP tolerances to 1e-8 relative and 1e-12 absolute, no divergence
test and at most 1000 iterations, one layer of overlap with the basic ASM variant, the KSP
options prefix `asm_`, and an exact LU solve on each subdomain. The test `solve.profile`
checks these values. `newton_gmres_gamg` asks 1e-10 relative of the KSP in at most 1000
iterations, with the options prefix `gamg_`. It suits a large mesh on several ranks whose tangent
stays positive definite. The analysis gives the multigrid the rigid motions of the model
(`Model::rigid_motions`), also when `-pc_type gamg` chooses it. A problem written outside the
library gives its own with `rigid_motions()` (`solve::RigidMotionListing`).
`Profile::defaults()` is the list that an analysis uses when it is
given none, the single profile of `newton_backtracking`.

Any other method is written as an aggregate with designated initializers. The test
`solve.dynamic_stepping` gives a `fall_n::DynamicAnalysis` a trust-region profile:

```{literalinclude} ../../tests/solve/dynamic_stepping.cpp
:language: cpp
:start-at: 'dyn.set_profiles({fall_n::solve::Profile{.label = "dynamic_trust_region",'
:end-at: '.factor_solver_type = ""}});'
:dedent: 4
```

## A list of profiles

`fall_n::NonlinearAnalysis::set_profiles` takes the profiles in the order they are tried. The
first is the primary. On an interval where the primary fails, the analysis reverts the trial
state and tries the next profile from the same start, and so on until one attempt is
accepted. In the incremental path, a sub-increment on which every profile fails is bisected,
up to `solve::Steps::max_bisections` levels (4 by default). An empty list selects
`Profile::defaults()`.

`DynamicAnalysis::set_profiles` declares the profiles of the SNES of its TS. One of them is
active at a time, `select_profile(index)` makes another one active, and the profile at index 0
is the primary.

The test `solve.user_options` gives a `NonlinearAnalysis` a primary and a fallback, then makes
the primary fail through the options of the user:

```{literalinclude} ../../tests/solve/user_options.cpp
:language: cpp
:start-at: auto primary = fall_n::solve::Profile::newton_backtracking("primary");
:end-at: CHECK(tolerances.max_it == 30);
:dedent: 4
```

## Options of the user

The PETSc options database holds the options of the command line, of the environment
variable `PETSC_OPTIONS` and of `.petscrc` files. A program reads its command line when it
starts PETSc with `fall_n::petsc::Session session{argc, argv}`. The constructor without
arguments passes no command line.

Before each attempt of the primary profile, the analysis writes the profile into the SNES
and then applies the options database on top of it with `SNESSetFromOptions`. An option such
as `-snes_type`, `-snes_rtol`, `-snes_linesearch_type`, `-ksp_type` or `-pc_type` therefore
wins over the primary profile. The fallbacks are written without the options on top, so a
fallback runs the method and tolerances of its profile.

A fallback resets what a profile writes: the SNES type, the SNES tolerances, the divergence
tolerance, the options prefix, type and tolerances of the KSP, the PC type, the line-search
type when the profile names one, and the factorization, ASM, lag and reuse settings that the
profile sets. Everything else survives from the attempts before it, such as monitors and
viewers, the parameters of the line search and the settings of the method and of the PC that
no field of the profile covers.

The library writes the global options database in one place, the subdomain settings of an
ASM profile with PETSc 3.24 or later. The first `PCSetUp` of the PC as PCASM creates the
subdomain solvers, and before they read their options a hook of the PC writes each setting
that is not empty as `-<prefix>sub_ksp_type`, `-<prefix>sub_pc_type` or
`-<prefix>sub_pc_factor_mat_solver_type`, where `<prefix>` is the options prefix of the PC.
When the options of the user apply on top of the profile (the primary), an option that the
user has set is left as it is. A second hook runs once the subdomain solvers have read their
options and puts back the value each option held before, or removes it. If the setup fails
between the two hooks, the options are put back when the PC is destroyed or receives another
profile. Later setups write nothing until the PC receives another profile. Before PETSc 3.24
the settings go to the subdomain solvers directly and the database is not written. The test
`solve.user_options` checks that the database holds the same entries before and after such a
solve. Two solvers set up at the same time on different threads could see each other's staged
options ({doc}`../explanation/limitations`).

## Options prefixes

A solver that the user drives reads the options without a prefix. A solver that the library
creates for its own use reads only the options that start with its prefix, which win over
the settings of the library in the same way. This table follows the calls to
`SNESSetOptionsPrefix` and `KSPSetOptionsPrefix` in `include/`.

| Solver | Owner | Options prefix |
|---|---|---|
| SNES and line search | `NonlinearAnalysis`, and `DynamicAnalysis` for the SNES of its TS | none |
| KSP and PC of that SNES | the same | the prefix of the SNES, then `linear_tuning.prefix` of the profile |
| ASM subdomain KSP and PC | a profile with `pc_type` ASM | the prefix of the KSP, then `sub_` |
| KSP of the tangent predictor | `NonlinearAnalysis` | the prefix of the SNES, then `predictor_`, then `linear_tuning.prefix` |
| SNES of each local model, its KSP and PC | `fe2::ContinuumLocal` | `local_` |
| SNES of the analyses inside the local models | the regularized engine of `fe2::ContinuumLocal`, `fe2::XfemPatch` | `local_` |
| KSP | `LinearAnalysis`, `solve::ArcLength`, `solve::bordered::newton` | none |
| EPS of SLEPc, its ST, KSP and PC | `ModalAnalysis` | `modal_`, then `eps_` or `st_` |
| the same | `BucklingAnalysis`, whose reference load a `LinearAnalysis` solves | `buckling_`, then `eps_` or `st_` |

The two prefixes of the library are the constants `solve::local_options_prefix` (`local_`)
and `solve::predictor_options_prefix` (`predictor_`). The constructor
`NonlinearAnalysis(model, prefix)` gives the SNES of an analysis a prefix, which then comes in
front of every other prefix of its rows. The library builds its internal analyses with
`local_`. A `DynamicAnalysis` has no prefix of its own.

The options apply on top of the primary profile before each of its attempts, on top of the
settings of a local model once when it creates its solver, on top of the direct LU of
`LinearAnalysis` and `solve::ArcLength` at their setup, and on top of the bordered settings at
each bordered solve. `solve::RegularizedNewton` and `solve::EnergyMinimizer` do not read the
options database.

An analysis built with the prefix `local_` reads `-local_snes_type` and leaves
`-snes_type` to the solvers without a prefix:

```{literalinclude} ../../tests/solve/user_options.cpp
:language: cpp
:start-at: 'const ScopedOptions options{{"-snes_type", "ksponly"}, {"-local_snes_type", "newtontr"}};'
:end-at: fall_n::NonlinearAnalysis nl{*cube.model, fall_n::solve::local_options_prefix};
:dedent: 4
```

The KSP prefix `asm_` of `newton_gmres_asm` keeps its subdomain options apart from those
of other solvers. With an empty prefix the subdomain solvers would read `-sub_ksp_type` and
`-sub_pc_type`, which every solver without a prefix reads too. A user option with the full
prefix wins over the subdomain settings of the profile:

```{literalinclude} ../../tests/solve/user_options.cpp
:language: cpp
:start-at: 'const ScopedOptions options{{"-asm_sub_pc_type", "ilu"}};'
:end-at: CHECK(asm_subdomain_types(ksp).second == PCILU);
:dedent: 4
```

## The shift of the regularized engine

`solve::RegularizedNewton` takes its options as structures and not from the options database.
Its shift schedule `solve::LevenbergMarquardt` starts every step at μ₀ = `start`, an absolute
shift in the units of the stiffness, 10⁻² by default, while `RegularizedOptions::shift_cap`
bounds μ relative to ‖diag K_T‖₂. The default `start` does not scale with the model, and for a
structural model in N–mm or MN–m it is far below the diagonal entries of K_T. A run of
rejected iterations multiplies μ by at most `grow` to the power `max_stall`, 4¹² ≈ 1.7 × 10⁷
with the defaults, before the stall rule stops the step, so from a start that small the shift
can stay negligible until the step stalls. Choose `start` from the stiffness of the model, for
example a fraction of a typical diagonal entry of K_T ({doc}`../explanation/solvers`).

## The step report

`NonlinearAnalysis::report()` returns the record of the last requested step. Its fields
count the accepted sub-increments, the bisection depth, the SNES iterations, the failures and
the attempts, and say whether the step converged and whether the small-residual rule
accepted its last attempt. Its member `last` describes the last attempt: the profile as it
was given, the SNES reason and ‖R‖₂, and what ran, read back from PETSc after the attempt.

| Field of `last` | Read back with |
|---|---|
| `snes_type` | `SNESGetType` |
| `line_search_type` | `SNESLineSearchGetType`, which a method without a line search holds unused |
| `ksp_type`, `pc_type` | `KSPGetType`, `PCGetType` |
| `atol`, `rtol`, `step_rtol`, `max_iter`, `max_evals` | `SNESGetTolerances` |
| `ksp_reason`, `ksp_num_iter` | the reason and iterations of the last linear solve |

Because the values come from PETSc, they include the options of the user. In this case of
`solve.user_options` the options change four settings, and the others keep the values of the
default profile:

```{literalinclude} ../../tests/solve/user_options.cpp
:language: cpp
:start-at: 'const ScopedOptions options{{"-snes_rtol", "1e-9"},'
:end-at: CHECK(report.last.step_rtol == 1.0e-12);
:dedent: 4
```

The analyses also write a trace of each step, its attempts and its cuts through `util::log`.
It appears with `util::set_level(util::Level::info)`.

```{note}
Two behaviors depend on the PETSc version. The secant line search is `l2` before PETSc 3.24
and `secant` from 3.24 on, and `LineSearch::secant` writes the name that the installed PETSc
knows. Before PETSc 3.24 the ASM subdomain solvers read the options of the user with their
prefix on top of the settings of every profile, fallbacks included.
```
