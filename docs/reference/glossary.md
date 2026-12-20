# Glossary

fall_n uses one word for one concept, in names, comments and these pages. The table is the
closed vocabulary of the naming norm ({doc}`../dev/style`). The words of the last column are
retired. `tools/naming/check.py` reports those that its vocabulary rule lists (`settings`,
`config`, `outcome`, `assessment`, `summary`, `diagnostics`, `subscale`, `submodel`, `evolver`
and `upscaling`), and review catches the others.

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

Two words have one meaning each without a checker: `phase` names only the phases of an
analysis (`solve::AnalysisDirector`), and `stage` only the logging stages of PETSc.

Abbreviations inside names are written as words (`Dof`, `Fd`, `Xfem`, `Vtk`, `Csv`), except
the spellings that the norm keeps (`MITC4`, the cell labels such as `Hex8`, `J2`, `2D`, `3D`).
The symbols of {doc}`notation` are not words of this list: `K_T`, `D` and `B` are symbols.
