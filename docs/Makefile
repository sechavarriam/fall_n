# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Documentation build helper for fall_n (POSIX).
#
#   make -C docs html     # Doxygen XML + Sphinx HTML
#   make -C docs clean

SPHINXBUILD ?= sphinx-build
SOURCEDIR    = .
BUILDDIR     = _build

.PHONY: html doxygen clean help

help:
	@echo "html    - build the HTML site (runs doxygen first when available)"
	@echo "doxygen - regenerate only the Doxygen XML consumed by Breathe"
	@echo "clean   - remove generated output"

doxygen:
	@if command -v doxygen >/dev/null 2>&1; then \
		doxygen Doxyfile; \
	else \
		echo "[fall_n docs] doxygen not found; API reference pages will be empty."; \
	fi

html: doxygen
	$(SPHINXBUILD) -b html $(SOURCEDIR) $(BUILDDIR)/html $(SPHINXOPTS)
	@echo "Build finished. Open $(BUILDDIR)/html/index.html"

clean:
	rm -rf $(BUILDDIR) _doxygen
