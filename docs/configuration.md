# Configuration

## `KOBATHE_*` environment variables

The Ko–Bathe concrete material and the reduced RC-column continuum validation
driver read a family of `KOBATHE_*` switches: 3 compile-time macros and 94
environment variables. Unset variables always fall back to the documented
defaults, which reproduce the committed baseline behaviour bit for bit.

Two kinds of knob exist and must not be confused:

- **Compile-time macros** — passed as `-DNAME=value`; they change the
  material law itself and require a rebuild.
- **Environment variables** — read at runtime. The material-level ones are
  latched per process on first use; changing them mid-run has no effect.

:::{warning}
The material-level variables (`KOBATHE_ANCHOR_CAP_RATIO`,
`KOBATHE_CLOSURE_STIFF_FRAC`, `KOBATHE_VISCOUS_RATCHET_BETA`) alter physical
results silently. Any executable that instantiates `KoBatheConcrete3D` is
affected, including FE² submodels.
:::

The full reference table — name, type, default, effect and reading module —
lives in [`kobathe_env_vars.md`](kobathe_env_vars.md).

```{toctree}
:hidden:

kobathe_env_vars
```

## Build options

| CMake option | Default | Effect |
|---|---|---|
| `FALL_N_WERROR` | `ON` | Treat compiler warnings as errors. Turn off when building with a third-party compiler that emits its own diagnostics. |
| `FALL_N_ENABLE_COMMON_PCH` | `ON` | Shared precompiled headers for the heavy targets. |
| `FALL_N_ENABLE_HEADER_FILES_DIAGNOSTICS` | `OFF` | Emit a compile-time message wherever the legacy `header_files.hh` umbrella is included, to support its migration. |
