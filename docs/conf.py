# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

"""Sphinx configuration of the fall_n documentation site.

Build, from the root of the repository:
    python -m pip install -r docs/requirements.txt
    cd docs && doxygen Doxyfile && cd ..    # XML for Breathe, HTML for /api-full/
    sphinx-build -W --keep-going -b html docs docs/_build/html
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# -- Paths -------------------------------------------------------------------

DOCS_DIR = Path(__file__).parent.resolve()
REPO_ROOT = DOCS_DIR.parent
DOXYGEN_XML = DOCS_DIR / "_doxygen" / "xml"
# The complete Doxygen index, which the built site serves at api-full/.
DOXYGEN_HTML = DOCS_DIR / "_doxygen" / "html"

# -- Project information -----------------------------------------------------

project = "fall_n"
author = "Sebastián Echavarría Montaña"
copyright = f"2022–2026, {author}"  # noqa: A001 - Sphinx expects this name
release = "0.1.0"
version = "0.1"

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "breathe",
    "sphinxcontrib.bibtex",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
    "sphinx_design",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
master_doc = "index"
exclude_patterns = ["_build", "_doxygen", "Thumbs.db", ".DS_Store"]
language = "en"

# The C++ domain of Sphinx parses the default value of every member that Breathe renders. It
# does not parse designated initializers ({.E = 200000.0}) or immediately invoked lambdas, so
# for those it prints the value as text through its fallback parser and warns. The warning
# type covers only that fallback; missing symbols and unresolved references still fail the
# build.
suppress_warnings = ["source_code_parser.cpp"]

# -- MyST (Markdown) ---------------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "dollarmath",
    "colon_fence",
    "deflist",
    "fieldlist",
    "linkify",
    "substitution",
]
myst_heading_anchors = 3

# -- Bibliography ------------------------------------------------------------

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
bibtex_reference_style = "author_year"

# -- Breathe (Doxygen bridge) ------------------------------------------------

breathe_projects = {"fall_n": str(DOXYGEN_XML)}
breathe_default_project = "fall_n"
breathe_default_members = ()
breathe_show_include = True

# -- HTML output -------------------------------------------------------------

html_theme = "furo"
html_title = f"fall_n {version}"
html_static_path = ["_static"] if (DOCS_DIR / "_static").exists() else []
html_theme_options = {
    "source_repository": "https://github.com/sechavarriam/fall_n/",
    "source_branch": "main",
    "source_directory": "docs/",
}

# -- Doxygen -----------------------------------------------------------------


def _maybe_run_doxygen(_app) -> None:
    """Run Doxygen when its XML is missing, so that a bare sphinx-build still has the API."""
    if DOXYGEN_XML.exists():
        return
    try:
        subprocess.run(["doxygen", "Doxyfile"], cwd=DOCS_DIR, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover
        raise RuntimeError(f"fall_n docs: Doxygen failed ({exc})") from exc


def _copy_doxygen_html(app, exception) -> None:
    """Copy the Doxygen HTML index to api-full/ of an HTML build."""
    if exception is not None or app.builder.format != "html" or not DOXYGEN_HTML.exists():
        return
    shutil.copytree(DOXYGEN_HTML, Path(app.outdir) / "api-full", dirs_exist_ok=True)


def setup(app):
    app.connect("builder-inited", _maybe_run_doxygen)
    app.connect("build-finished", _copy_doxygen_html)
