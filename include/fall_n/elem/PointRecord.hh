// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// elem::PointRecord, the owned copy of the state of one integration point (stress, strain,
/// plastic strain and the mat::FieldSnapshot of its internal fields) that an element returns
/// from its member fields(u) for output.

#include <fall_n/mat/FieldSnapshot.hh>

#include <span>
#include <vector>

namespace fall_n::elem {

/// Field data of one integration point for export, meant to outlive the element that made it.
///
/// An element returns one record per integration point, in rule order, from its member
/// fields(u); the type-erased element forwards that call. An element that exports plastic
/// strain copies it into the member plastic_strain and points the span fields.plastic_strain at
/// that copy, so the record does not depend on the constitutive state. A copy views its own
/// storage and a move hands the storage over, so such a record stays valid after its source is
/// destroyed. A span that views other storage (for example the state of a law) is copied as it
/// is and is valid only while that storage lives.
struct PointRecord {
    /// Stress at the point in Voigt notation as the element reports it [F/L²]; a truss writes
    /// six components with the axial stress first.
    std::vector<double> stress;
    /// Strain at the point in Voigt notation with engineering shear [-]; a truss writes six
    /// components with the axial strain first.
    std::vector<double> strain;
    /// Owned copy of the plastic strain components, viewed by fields.plastic_strain [-]; empty
    /// when the element exports no plastic strain.
    std::vector<double> plastic_strain;
    /// Internal fields of the law at the point (damage, cracks, plastic strain view, ...).
    mat::FieldSnapshot fields;

    /// Empty record.
    PointRecord() = default;
    /// Destructor.
    ~PointRecord() = default;

    /// Copies the data. A span fields.plastic_strain that views other.plastic_strain becomes a
    /// view of the plastic_strain of the copy; any other span is copied as it is.
    PointRecord(const PointRecord& other)
        : stress(other.stress),
          strain(other.strain),
          plastic_strain(other.plastic_strain),
          fields(other.fields)
    {
        auto& view = fields.plastic_strain;
        if (view && view->data() == other.plastic_strain.data()) {
            view = std::span<const double>{plastic_strain.data(), view->size()};
        }
    }
    /// Copies the data as the copy constructor does.
    PointRecord& operator=(const PointRecord& other)
    {
        if (this != &other) {
            *this = PointRecord{other};
        }
        return *this;
    }

    /// Takes the storage of the source, which the view keeps pointing at.
    PointRecord(PointRecord&&) noexcept = default;
    /// Takes the storage of the source, which the view keeps pointing at.
    PointRecord& operator=(PointRecord&&) noexcept = default;
};

} // namespace fall_n::elem
