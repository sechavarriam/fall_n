// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// mat::FieldSink, where the internal variables of a material point write the fields that they
/// export, each under a name. A law publishes a field by writing it: no list of fields in the
/// library names it. mat::FieldSnapshot, the record of the fields that the library has always
/// exported, writes them into a sink under the names of the output files, and named_record reads
/// it back from a sink: a field means the same whichever way a law writes it.

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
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
    /// A sink without fields.
    FieldSink() = default;
    /// Copies the fields.
    FieldSink(const FieldSink&) = default;
    /// Copies the fields.
    FieldSink& operator=(const FieldSink&) = default;
    /// Takes the fields of the source, which is left without any.
    FieldSink(FieldSink&& other) noexcept
        : records_{std::move(other.records_)},
          num_fields_{std::exchange(other.num_fields_, 0)},
          values_{std::move(other.values_)}
    {
        other.values_.clear();
    }
    /// Takes the fields of the source, which is left without any.
    FieldSink& operator=(FieldSink&& other) noexcept
    {
        records_ = std::move(other.records_);
        num_fields_ = std::exchange(other.num_fields_, 0);
        values_ = std::move(other.values_);
        other.values_.clear();
        return *this;
    }
    /// Destructor.
    ~FieldSink() = default;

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

namespace detail {

/// The members of the named record, as a sink names them.
enum class NamedField {
    plastic_strain,
    eps_bar_p,
    damage,
    num_cracks,
    crack_normal,
    crack_strain,
    crack_strain_max,
    crack_closed,
    tension_peak,
    shear_peak,
    sigma_o_peak,
    tau_o_peak,
    solution_mode,
    trial_sigma_o,
    trial_tau_o,
    kent_park_branch,
    min_strain,
    min_stress,
    closure_strain,
    tensile_strain,
    tensile_stress,
    committed_strain,
    committed_stress,
    cracked
};

/// A member of the named record and, for a field of a crack, which crack: 0 to 2.
struct NamedSlot {
    NamedField field;
    std::size_t crack{0};
};

/// The member of the named record that a sink writes under a name, or empty when the record has
/// none of that name.
[[nodiscard]] constexpr std::optional<NamedSlot> named_slot(std::string_view name) noexcept
{
    using enum NamedField;
    constexpr std::array<std::pair<std::string_view, NamedField>, 20> plain{{
        {"plastic_strain_voigt", plastic_strain},
        {"equivalent_plastic_strain", eps_bar_p},
        {"damage", damage},
        {"num_cracks", num_cracks},
        {"max_principal_peak", tension_peak},
        {"max_shear_peak", shear_peak},
        {"sigma_o_peak", sigma_o_peak},
        {"tau_o_peak", tau_o_peak},
        {"solution_mode", solution_mode},
        {"trial_sigma_o", trial_sigma_o},
        {"trial_tau_o", trial_tau_o},
        {"kent_park_branch", kent_park_branch},
        {"min_strain", min_strain},
        {"min_stress", min_stress},
        {"closure_strain", closure_strain},
        {"max_tensile_strain", tensile_strain},
        {"max_tensile_stress", tensile_stress},
        {"committed_strain", committed_strain},
        {"committed_stress", committed_stress},
        {"cracked", cracked},
    }};
    for (const auto& [text, field] : plain) {
        if (text == name) {
            return NamedSlot{field};
        }
    }
    // A field of a crack ends in the number of the crack, 1 to 3.
    constexpr std::array<std::pair<std::string_view, NamedField>, 4> per_crack{{
        {"crack_normal_", crack_normal},
        {"crack_strain_", crack_strain},
        {"crack_strain_max_", crack_strain_max},
        {"crack_closed_", crack_closed},
    }};
    for (const auto& [stem, field] : per_crack) {
        if (name.size() == stem.size() + 1 && name.starts_with(stem) && name.back() >= '1' &&
            name.back() <= '3') {
            return NamedSlot{field, static_cast<std::size_t>(name.back() - '1')};
        }
    }
    return std::nullopt;
}

/// Stores a field of a sink in the member of the named record that has its name.
///
/// \throws fall_n::Error of kind usage when the field does not have the components of the
///         member, when a count or an enumerator is not one of its values, or when the sink
///         holds the fracture peaks of two measures
inline void store_named(NamedSlot slot, const FieldEntry& entry, FieldSnapshot& named)
{
    const auto refuse = [&entry](std::string_view reason) {
        return Error{ErrorKind::usage,
                     std::format("fall_n::mat::named_record: the field '{}' belongs to the named "
                                 "record, which {}",
                                 entry.name, reason)};
    };
    const auto number = [&]() -> double {
        if (entry.values.size() != 1) {
            throw refuse(std::format("keeps it as one number, and it has {} components",
                                     entry.values.size()));
        }
        return entry.values[0];
    };
    // A count or an enumerator: a whole number from 0 to limit - 1.
    const auto whole = [&](std::size_t limit) -> int {
        const double value = number();
        if (!(value >= 0.0 && value < static_cast<double>(limit) && value == std::floor(value))) {
            throw refuse(
                std::format("takes a whole number from 0 to {}, and it is {}", limit - 1, value));
        }
        return static_cast<int>(value);
    };
    const auto measured = [&](PeakMeasure measure) {
        if (named.peak_measure && *named.peak_measure != measure) {
            throw refuse("keeps the fracture peaks of one measure, and the point wrote those of "
                         "two");
        }
        named.peak_measure = measure;
    };
    auto& crack = named.cracks[slot.crack];
    using enum NamedField;
    switch (slot.field) {
    case plastic_strain:
        named.plastic_strain = VoigtComponents{entry.values};
        break;
    case eps_bar_p:
        named.eps_bar_p = number();
        break;
    case damage:
        named.damage = number();
        break;
    case num_cracks:
        named.num_cracks = whole(named.cracks.size() + 1);
        break;
    case crack_normal:
        if (entry.values.size() != 3) {
            throw refuse(std::format("keeps the normal of a crack as three components, and it "
                                     "has {}",
                                     entry.values.size()));
        }
        crack.normal = std::array{entry.values[0], entry.values[1], entry.values[2]};
        break;
    case crack_strain:
        crack.strain = number();
        break;
    case crack_strain_max:
        crack.max_strain = number();
        break;
    case crack_closed:
        crack.closed = number();
        break;
    case tension_peak:
        measured(PeakMeasure::principal_peak);
        named.peak_normal = number();
        break;
    case shear_peak:
        measured(PeakMeasure::principal_peak);
        named.peak_shear = number();
        break;
    case sigma_o_peak:
        measured(PeakMeasure::octahedral_peak);
        named.peak_normal = number();
        break;
    case tau_o_peak:
        measured(PeakMeasure::octahedral_peak);
        named.peak_shear = number();
        break;
    case solution_mode:
        named.solution_mode = static_cast<KoBatheMode>(whole(labels(KoBatheMode{}).size()));
        break;
    case trial_sigma_o:
        named.trial_sigma_o = number();
        break;
    case trial_tau_o:
        named.trial_tau_o = number();
        break;
    case kent_park_branch:
        named.kent_park_branch =
            static_cast<KentParkBranch>(whole(labels(KentParkBranch{}).size()));
        break;
    case min_strain:
        named.uniaxial.min_strain = number();
        break;
    case min_stress:
        named.uniaxial.min_stress = number();
        break;
    case closure_strain:
        named.uniaxial.closure_strain = number();
        break;
    case tensile_strain:
        named.uniaxial.max_tensile_strain = number();
        break;
    case tensile_stress:
        named.uniaxial.max_tensile_stress = number();
        break;
    case committed_strain:
        named.uniaxial.committed_strain = number();
        break;
    case committed_stress:
        named.uniaxial.committed_stress = number();
        break;
    case cracked:
        named.uniaxial.cracked = number() != 0.0;
        break;
    }
}

/// A point that writes the fields of its law into a sink, fields(sink).
template <class Point>
concept WritesFields = requires(const Point& point, FieldSink& sink) { point.fields(sink); };

} // namespace detail

/// Whether the named record has a member that a sink writes under this name.
///
/// The names of the named record are the names of the arrays that the output files of the
/// library have always held, without the prefix of the file. A law that writes one of them
/// writes that field, with its meaning and its components. Any other name is free.
///
/// \param name  name of a field, without the prefix that an output file adds
[[nodiscard]] constexpr bool is_named_field(std::string_view name) noexcept
{
    return detail::named_slot(name).has_value();
}

/// The named record of the fields that a sink holds: each field whose name the record has, in
/// its member. The fields of other names are left out. It is the inverse of
/// fields(named, sink).
///
/// \param sink  fields of one point
/// \throws fall_n::Error of kind usage when a field of a name of the record does not have the
///         components of its member, when a count or an enumerator is not one of its values,
///         or when the sink holds the fracture peaks of two measures
[[nodiscard]] inline FieldSnapshot named_record(const FieldSink& sink)
{
    FieldSnapshot named;
    for (std::size_t i = 0; i < sink.num_fields(); ++i) {
        const FieldEntry entry = sink.field(i);
        if (const auto slot = detail::named_slot(entry.name)) {
            detail::store_named(*slot, entry, named);
        }
    }
    return named;
}

/// Copies the fields of a sink that the named record does not have, in their order.
///
/// \param all  fields of one point
/// \param out  sink that receives those of a name outside the record; it is not cleared
inline void extra_fields(const FieldSink& all, FieldSink& out)
{
    for (std::size_t i = 0; i < all.num_fields(); ++i) {
        const FieldEntry entry = all.field(i);
        if (!is_named_field(entry.name)) {
            out.vector(entry.name, entry.values);
        }
    }
}

/// Writes the fields of the internal variables of a law, when they export any.
///
/// Variables that fill the named record, fields(variables, FieldSnapshot&), write the fields of
/// that record. Variables with fields(variables, sink) write through it as well, after the
/// record. Others write nothing.
///
/// \param variables  internal variables of a point
/// \param out        sink that receives their fields
/// \throws fall_n::Error of kind usage when the two ways write a field of the same name
template <class Variables>
void write_fields([[maybe_unused]] const Variables& variables, [[maybe_unused]] FieldSink& out)
{
    if constexpr (FieldSource<Variables>) {
        FieldSnapshot named;
        fields(variables, named);
        fields(named, out);
    }
    if constexpr (FieldWriter<Variables>) {
        fields(variables, out);
    }
}

/// The named record of the internal variables of a law, by value: the fields that they fill
/// through fields(variables, FieldSnapshot&) and those that they write into a sink under a name
/// of the record. Empty when they export none.
///
/// Variables that only fill the record give it without a sink. The others write into a sink of
/// this call, which allocates: variables read at every step fill the record as well.
///
/// \param variables  internal variables of a point
/// \throws fall_n::Error of kind usage as named_record(sink) does
template <class Variables>
[[nodiscard]] FieldSnapshot named_record([[maybe_unused]] const Variables& variables)
{
    if constexpr (FieldWriter<Variables>) {
        FieldSink sink;
        write_fields(variables, sink);
        return named_record(sink);
    } else if constexpr (FieldSource<Variables>) {
        FieldSnapshot named;
        fields(variables, named);
        return named;
    } else {
        return {};
    }
}

} // namespace fall_n::mat
