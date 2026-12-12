# Configuration

## `KOBATHE_*` environment variables

The reduced RC-column continuum validation driver and the other campaign
drivers read a family of 94 `KOBATHE_*` environment variables. Unset
variables always fall back to the documented defaults, which reproduce the
committed baseline behaviour bit for bit.

The Ko–Bathe material law reads neither the environment nor build macros.
Its switches are the fields of `KoBathe3DOptions`, passed to the
`KoBatheConcrete3D` constructor. A build that still defines one of the
former macros (`KOBATHE_MULTI_CRACK`, `KOBATHE_CRACK_ANGLE_DEG`,
`KOBATHE_ANCHOR_FT`) stops with an `#error` naming the field that replaces
it.

:::{warning}
The former material-level variables (`KOBATHE_ANCHOR_CAP_RATIO`,
`KOBATHE_CLOSURE_STIFF_FRAC`, `KOBATHE_VISCOUS_RATCHET_BETA`) still alter
physical results in the executables whose drivers pass
`kobathe3d_options_from_environment()` to the material. Executables that
rely on library defaults ignore them.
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
