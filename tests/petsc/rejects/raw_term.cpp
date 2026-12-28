// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

// A term whose operations take a raw Vec, the signature of fall_n 0.2, does not model
// elem::ResidualTerm: the concept asks for petsc::DofField.

#include <petsc.h>

#include <fall_n/elem/Term.hh>

namespace {

struct RawTerm {
    void add_K(Mat) {}
    void add_internal_force(Vec, Vec) {}
    void add_K_T(Vec, Mat) {}
    void commit(Vec) {}
    void revert() {}
};

} // namespace

static_assert(fall_n::elem::ResidualTerm<RawTerm>);
