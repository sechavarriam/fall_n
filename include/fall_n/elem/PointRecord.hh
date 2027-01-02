// SPDX-FileCopyrightText: 2022-2027 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::PointRecord, the owned copy of the state of one integration point (stress, strain and
/// the fields of its law) that an element returns from its member fields(u) for output.

#include <fall_n/mat/FieldSink.hh>
#include <fall_n/mat/FieldSnapshot.hh>

#include <vector>

namespace fall_n::elem {

/// Field data of one integration point for export, meant to outlive the element that made it.
///
/// An element returns one record per integration point, in rule order, from its member
/// fields(u); the type-erased element forwards that call. A record holds its data by value, so
/// it does not depend on the constitutive state and stays valid after the element changes or is
/// destroyed.
struct PointRecord {
    /// Stress at the point in Voigt notation as the element reports it [F/L²]; a truss writes
    /// six components with the axial stress first.
    std::vector<double> stress;
    /// Strain at the point in Voigt notation with engineering shear [-]; a truss writes six
    /// components with the axial strain first.
    std::vector<double> strain;
    /// Fields of the law at the point that the named record has (damage, cracks, plastic
    /// strain, ...).
    mat::FieldSnapshot fields;
    /// Fields that the law writes under any other name, in the order of writing. See
    /// mat::is_named_field.
    mat::FieldSink extra;
};

} // namespace fall_n::elem
