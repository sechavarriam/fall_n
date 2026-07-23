"""Sphinx configuration for the fall_n user & developer documentation.

This site documents *how to use and extend* the library. It is deliberately
distinct from the two other written records of the project:

* the LaTeX development log / research bitácora under ``doc/``, and
* ``CHANGELOG.md`` at the repository root.

Build:
    py -3 -m pip install -r docs/requirements.txt
    doxygen docs/Doxyfile          # emits XML consumed by Breathe
    sphinx-build -b html docs docs/_build/html
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# -- Paths -------------------------------------------------------------------

DOCS_DIR = Path(__file__).parent.resolve()
REPO_ROOT = DOCS_DIR.parent
DOXYGEN_XML = DOCS_DIR / "_doxygen" / "xml"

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
    "sphinx.ext.intersphinx",
    "sphinx.ext.todo",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
master_doc = "index"
exclude_patterns = ["_build", "_doxygen", "Thumbs.db", ".DS_Store"]
language = "en"

# Keep the strategy note out of the published site: it is a decision record,
# not user documentation.
exclude_patterns.append("DOCUMENTATION_STRATEGY.md")

todo_include_todos = True

# -- MyST (Markdown) ---------------------------------------------------------

myst_enable_extensions = [
    "amsmath",
    "dollarmath",      # $...$ and $$...$$ for the continuum-mechanics equations
    "colon_fence",     # ::: fenced directives
    "deflist",
    "fieldlist",
    "linkify",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3

# -- Bibliography ------------------------------------------------------------
#
# One .bib is the single source of truth for citations. Keep it in sync with
# (or generated from) the thesis bibliography.

bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
bibtex_reference_style = "author_year"

# -- Breathe (Doxygen bridge) ------------------------------------------------

breathe_projects = {"fall_n": str(DOXYGEN_XML)}
breathe_default_project = "fall_n"
breathe_default_members = ("members",)
breathe_show_include = True

# -- HTML output -------------------------------------------------------------

html_theme = "furo"
html_title = f"fall_n {version}"
html_static_path = ["_static"] if (DOCS_DIR / "_static").exists() else []
html_theme_options = {
    "source_repository": "https://github.com/sechavarriam/fall_n/",
    "source_branch": "master",
    "source_directory": "docs/",
}

# -- Intersphinx -------------------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- Run Doxygen automatically on Read the Docs / CI -------------------------


def _maybe_run_doxygen(_app) -> None:
    """Generate the Doxygen XML if it is missing.

    Locally you normally run ``doxygen docs/Doxyfile`` yourself; on RTD/CI
    there is no separate step, so generate it on the fly when absent.
    """
    if DOXYGEN_XML.exists():
        return
    doxyfile = DOCS_DIR / "Doxyfile"
    if not doxyfile.exists():
        return
    try:
        subprocess.run(["doxygen", str(doxyfile)], cwd=DOCS_DIR, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover
        print(f"[fall_n docs] Doxygen unavailable ({exc}); "
              "API reference pages will be empty.")


def setup(app):
    app.connect("builder-inited", _maybe_run_doxygen)
