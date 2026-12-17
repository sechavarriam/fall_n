# Configuration

## Ko–Bathe concrete options

The Ko–Bathe material law reads neither the environment nor build macros. Its switches
are the fields of `KoBathe3DOptions`, passed to the `KoBatheConcrete3D` constructor. A
build that still defines one of the former macros `KOBATHE_MULTI_CRACK` and
`KOBATHE_CRACK_ANGLE_DEG` stops with an `#error` naming the field that replaces it.

## Build options

| CMake option | Default | Effect |
|---|---|---|
| `FALL_N_WERROR` | `ON` | Treat compiler warnings as errors. Turn off when building with a third-party compiler that emits its own diagnostics. |
| `FALL_N_ENABLE_COMMON_PCH` | `ON` | Shared precompiled headers for the heavy targets. |
