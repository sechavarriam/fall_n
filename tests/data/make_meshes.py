# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Regenerate the test meshes of tests/data from their .geo files.

Usage: python tests/data/make_meshes.py

Needs the gmsh Python module (pip install gmsh). Each <name>.geo next to this script is
meshed in 3D and written as <name>.msh in MSH 4.1 ASCII. The SHA-256 of every output is
printed so tests/data/README.md can be updated. Line ends are written as LF on every
platform, so the digest matches a checkout. Different gmsh versions may order entities
differently; the tests only rely on the geometry and the element count.
"""
from __future__ import annotations

import hashlib
import pathlib

import gmsh

HERE = pathlib.Path(__file__).resolve().parent


def mesh(geo: pathlib.Path) -> pathlib.Path:
    out = geo.with_suffix(".msh")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(geo))
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.write(str(out))
    finally:
        gmsh.finalize()
    out.write_bytes(out.read_bytes().replace(b"\r\n", b"\n"))
    return out


def main() -> None:
    print(f"gmsh {gmsh.__version__}")
    for geo in sorted(HERE.glob("*.geo")):
        out = mesh(geo)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        print(f"{out.name}  {out.stat().st_size} bytes  sha256 {digest}")


if __name__ == "__main__":
    main()
