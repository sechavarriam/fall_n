// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::FieldSink, where the internal variables of a material point write the fields that they
/// export, each under a name. A law publishes a field by writing it: no list of fields in the
/// library names it. mat::FieldSnapshot, the record of the fields that the library has always
/// exported, writes them into a sink under the names of the output files.

#include <concepts>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <fall_n/Error.hh>
#include <fall_n/mat/FieldSnapshot.hh>

namespace fall_n::mat {

/// One field of a point: its name and its components.
struct FieldEntry {
    /// Name of the field, without the prefix that an output file adds.
    std::string_view name;
    /// Components of the field. Valid until the sink is cleared or written again.
    std::span<const double> values;
};

/// The fields that one material point exports.
///
/// The variables of a law write into it through a free function next to them:
///
/// \code
/// void fields(const MyVariables& a, mat::FieldSink& out)
/// {
///     out.scalar("damage", a.damage);
///     out.vector("fiber_axis", a.fiber_axis);
/// }
/// \endcode
///
/// A point may leave out a field that another point of the same law writes, such as a crack that
/// has not formed. A sink is reused from point to point: clear() keeps its memory, so that
/// writing the fields of the next point allocates nothing.
class FieldSink {
public:
    /// Writes a field of one component.
    ///
    /// \param name   name of the field
    /// \param value  its value; an integer or a flag goes as a number
    /// \throws fall_n::Error of kind usage when the point already wrote a field of that name
    void scalar(std::string_view name, double value) { vector(name, std::span{&value, 1}); }

    /// Writes a field of several components, in the order given.
    ///
    /// \param name        name of the field
    /// \param components  its components
    /// \throws fall_n::Error of kind usage when the point already wrote a field of that name
    void vector(std::string_view name, std::span<const double> components)
    {
        if (find(name)) {
            throw Error{ErrorKind::usage,
                        std::format("fall_n::mat::FieldSink: the field '{}' is written twice for "
                                    "one point",
                                    name)};
        }
        if (num_fields_ == records_.size()) {
            records_.emplace_back();
        }
        Record& record = records_[num_fields_++];
        record.name.assign(name);
        record.first = values_.size();
        record.count = components.size();
        values_.insert(values_.end(), components.begin(), components.end());
    }

    /// Writes a field from an object with data() and size(), such as an Eigen vector or an array.
    ///
    /// \param name        name of the field
    /// \param components  its components, contiguous
    template <class Components>
        requires requires(const Components& c) {
            { c.data() } -> std::convertible_to<const double*>;
            { c.size() } -> std::convertible_to<std::size_t>;
        }
    void vector(std::string_view name, const Components& components)
    {
        vector(name, std::span<const double>{components.data(),
                                             static_cast<std::size_t>(components.size())});
    }

    /// Forgets the fields written and keeps the memory, for the next point.
    void clear() noexcept
    {
        num_fields_ = 0;
        values_.clear();
    }

    /// Number of fields written since the last clear().
    [[nodiscard]] std::size_t num_fields() const noexcept { return num_fields_; }

    /// Field i in the order of writing.
    [[nodiscard]] FieldEntry field(std::size_t i) const noexcept
    {
        const Record& record = records_[i];
        return {record.name, std::span{values_}.subspan(record.first, record.count)};
    }

    /// Components of the field of a name, or empty when the point did not write it.
    ///
    /// \param name  name of the field
    [[nodiscard]] std::optional<std::span<const double>> find(std::string_view name) const noexcept
    {
        for (std::size_t i = 0; i < num_fields_; ++i) {
            if (records_[i].name == name) {
                return field(i).values;
            }
        }
        return std::nullopt;
    }

private:
    struct Record {
        std::string name;
        std::size_t first{0};
        std::size_t count{0};
    };

    // records_ keeps the names of earlier points so that a name is assigned without allocating.
    std::vector<Record> records_;
    std::size_t num_fields_{0};
    std::vector<double> values_;
};

/// Internal variables that write their fields into a sink through fields(variables, sink).
///
/// \tparam Variables  type of the variables
template <class Variables>
concept FieldWriter =
    requires(const Variables& variables, FieldSink& out) { fields(variables, out); };

/// Writes the fields of the named record under the names of the output files.
///
/// Only the fields that the record holds are written. The peaks of the fracture history take
/// the names of their measure: max_principal_peak and max_shear_peak, or sigma_o_peak and
/// tau_o_peak.
///
/// \param named  record that the variables of a law filled
/// \param out    sink that receives its fields
inline void fields(const FieldSnapshot& named, FieldSink& out)
{
    if (named.plastic_strain) {
        out.vector("plastic_strain_voigt", *named.plastic_strain);
    }
    if (named.eps_bar_p) {
        out.scalar("equivalent_plastic_strain", *named.eps_bar_p);
    }
    if (named.damage) {
        out.scalar("damage", *named.damage);
    }
    if (named.num_cracks) {
        out.scalar("num_cracks", static_cast<double>(*named.num_cracks));
    }
    for (std::size_t i = 0; i < named.cracks.size(); ++i) {
        const auto& crack = named.cracks[i];
        const std::size_t number = i + 1;
        if (crack.normal) {
            out.vector(std::format("crack_normal_{}", number), *crack.normal);
        }
        if (crack.strain) {
            out.scalar(std::format("crack_strain_{}", number), *crack.strain);
        }
        if (crack.max_strain) {
            out.scalar(std::format("crack_strain_max_{}", number), *crack.max_strain);
        }
        if (crack.closed) {
            out.scalar(std::format("crack_closed_{}", number), *crack.closed);
        }
    }
    if (named.peak_normal && named.peak_shear) {
        const bool principal = named.peak_measure == PeakMeasure::principal_peak;
        out.scalar(principal ? "max_principal_peak" : "sigma_o_peak", *named.peak_normal);
        out.scalar(principal ? "max_shear_peak" : "tau_o_peak", *named.peak_shear);
    }
    if (named.solution_mode) {
        out.scalar("solution_mode", static_cast<double>(*named.solution_mode));
    }
    if (named.trial_sigma_o) {
        out.scalar("trial_sigma_o", *named.trial_sigma_o);
    }
    if (named.trial_tau_o) {
        out.scalar("trial_tau_o", *named.trial_tau_o);
    }
    if (named.kent_park_branch) {
        out.scalar("kent_park_branch", static_cast<double>(*named.kent_park_branch));
    }
    const auto optional = [&out](std::string_view name, const std::optional<double>& value) {
        if (value) {
            out.scalar(name, *value);
        }
    };
    optional("min_strain", named.uniaxial.min_strain);
    optional("min_stress", named.uniaxial.min_stress);
    optional("closure_strain", named.uniaxial.closure_strain);
    optional("max_tensile_strain", named.uniaxial.max_tensile_strain);
    optional("max_tensile_stress", named.uniaxial.max_tensile_stress);
    optional("committed_strain", named.uniaxial.committed_strain);
    optional("committed_stress", named.uniaxial.committed_stress);
    if (named.uniaxial.cracked) {
        out.scalar("cracked", *named.uniaxial.cracked ? 1.0 : 0.0);
    }
}

/// The named record that the internal variables of a law fill through
/// fields(variables, FieldSnapshot&), empty when they fill none. Its spans point into the
/// variables.
///
/// \param variables  internal variables of a point
template <class Variables>
[[nodiscard]] FieldSnapshot named_record([[maybe_unused]] const Variables& variables)
{
    FieldSnapshot named;
    if constexpr (FieldSource<Variables>) {
        fields(variables, named);
    }
    return named;
}

/// Writes the fields of the internal variables of a law, when they export any.
///
/// Variables with fields(variables, sink) write through it. Variables that only fill the named
/// record, fields(variables, FieldSnapshot&), write the fields of that record. Others write
/// nothing.
///
/// \param variables  internal variables of a point
/// \param out        sink that receives their fields
template <class Variables>
void write_fields([[maybe_unused]] const Variables& variables, [[maybe_unused]] FieldSink& out)
{
    if constexpr (FieldWriter<Variables>) {
        fields(variables, out);
    } else if constexpr (FieldSource<Variables>) {
        fields(named_record(variables), out);
    }
}

} // namespace fall_n::mat
