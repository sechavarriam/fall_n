# SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
# SPDX-License-Identifier: MPL-2.0

# Documentation build helper for fall_n (POSIX), with the commands of the docs job of CI.
#
#   make -C docs html     # Doxygen, then Sphinx with warnings as errors
#   make -C docs clean

SPHINXBUILD ?= sphinx-build
SOURCEDIR    = .
BUILDDIR     = _build

.PHONY: html doxygen clean help

help:
	@echo "html    - build the HTML site (Doxygen first)"
	@echo "doxygen - regenerate only the Doxygen XML and HTML"
	@echo "clean   - remove generated output"

doxygen:
	doxygen Doxyfile

html: doxygen
	$(SPHINXBUILD) -W --keep-going -b html $(SOURCEDIR) $(BUILDDIR)/html $(SPHINXOPTS)
	@echo "Build finished. Open $(BUILDDIR)/html/index.html"

clean:
	rm -rf $(BUILDDIR) _doxygen
