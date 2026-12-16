#pragma once

/// \file
/// elem::PointRecord, the copy of the state of one integration point (stress, strain and the
/// mat::FieldSnapshot of its internal fields) that an element returns for output.

#include <fall_n/mat/FieldSnapshot.hh>

#include <span>
#include <vector>

namespace fall_n::elem {

/// Field data of one integration point for export, self-contained.
///
/// Elements fill it in collect_gauss_fields through the type-erased element interface. The
/// span plastic_strain of the snapshot views pstrain_storage, so the record does not depend on
/// the constitutive state. A copy views its own storage and a move hands the storage over, so
/// the record is valid after its source is destroyed. A view of other storage is copied as it is.
struct PointRecord {
    /// Stress at the point in Voigt notation as the element reports it [F/L²]; a truss writes
    /// six components with the axial stress first.
    std::vector<double>     stress;
    /// Strain at the point in Voigt notation with engineering shear [-]; a truss writes six
    /// components with the axial strain first.
    std::vector<double>     strain;
    /// Owned copy of the plastic strain components, viewed by snapshot.plastic_strain [-].
    std::vector<double>     plastic_strain;
    /// Internal fields of the material point.
    mat::FieldSnapshot fields;

    /// Empty record.
    PointRecord() = default;
    /// Destructor.
    ~PointRecord() = default;

    /// Copies the data. A plastic strain view of the storage of other becomes a view of the
    /// storage of the copy.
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
    PointRecord& operator=(const PointRecord& other) {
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


}  // namespace fall_n::elem
