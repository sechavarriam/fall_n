// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// fall_n::transfer_state, which passes the accepted state of one model to another: the
/// displacement field by field, the load factors, the time and the history of the elements that
/// the two models share.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <petscvec.h>

#include <fall_n/DofMap.hh>
#include <fall_n/Error.hh>
#include <fall_n/elem/ElementRef.hh>
#include <fall_n/elem/capabilities.hh>
#include <fall_n/petsc/check.hh>
#include <fall_n/petsc/vec.hh>
#include <fall_n/util/log.hh>

namespace fall_n {

/// What transfer_state passed from one model to another.
struct TransferReport {
    /// Nodes of the receiving model that got the values of one field at least [-].
    std::size_t num_nodes{0};
    /// Elements of the receiving model that got the history of an element of the other [-].
    std::size_t num_elements{0};
    /// Elements that the two models share and whose history did not pass; they stay virgin [-].
    std::size_t num_virgin{0};

    /// Memberwise equality.
    [[nodiscard]] bool operator==(const TransferReport&) const = default;
};

namespace detail {

/// The elements of a model as pairs (id of the cell, position of the element), sorted by id and,
/// for elements of one cell, by position.
template <class ModelType>
[[nodiscard]] std::vector<std::pair<std::size_t, std::size_t>> cells_of(const ModelType& model)
{
    std::vector<std::pair<std::size_t, std::size_t>> cells;
    cells.reserve(model.elements().size());
    for (std::size_t e = 0; e < model.elements().size(); ++e) {
        const auto cell = static_cast<std::size_t>(model.elements()[e].plex_id());
        cells.emplace_back(static_cast<std::size_t>(model.domain().cell(cell).id()), e);
    }
    std::ranges::sort(cells);
    return cells;
}

/// Whether two cells are the same one: they have the same nodes, by id, at the same places within
/// a billionth of the size of the cell. The host context of a point, such as the length of its
/// band, comes from the cell, so a history passes between equal cells only.
template <class Cell>
[[nodiscard]] bool same_cell(const Cell& a, const Cell& b)
{
    if (a.num_nodes() != b.num_nodes()) {
        return false;
    }
    const auto& origin = a.node_point(0).coord();
    double size = 0.0;
    double gap = 0.0;
    for (std::size_t n = 0; n < a.num_nodes(); ++n) {
        if (a.node_id(n) != b.node_id(n)) {
            return false;
        }
        const auto& x = a.node_point(n).coord();
        const auto& y = b.node_point(n).coord();
        for (std::size_t c = 0; c < x.size(); ++c) {
            size = std::max(size, std::abs(x[c] - origin[c]));
            gap = std::max(gap, std::abs(x[c] - y[c]));
        }
    }
    return gap <= 1.0e-9 * size;
}

/// Gives an element the history of another one; false when the two are of different types, when
/// the type takes no history (elem::HistoryTaking) or when the element refuses this one.
///
/// Either element may come in a handle fall_n::Element or in an elem::ElementRef, so the history
/// passes between two models that keep the same element in different ways.
template <typename Target, typename Source>
[[nodiscard]] bool take_history([[maybe_unused]] Target& element,
                                [[maybe_unused]] const Source& source)
{
    if constexpr (elem::detail::is_element_ref<Target>) {
        return element.visit([&source](auto& held) { return take_history(held, source); });
    } else if constexpr (elem::detail::is_element_ref<Source>) {
        return source.visit([&element](const auto& held) { return take_history(element, held); });
    } else if constexpr (std::same_as<Target, Source> && elem::HistoryTaking<Target>) {
        return element.take_history(source);
    } else if constexpr (elem::detail::Unwrapping<Source, Target>) {
        const Target* const held = source.template as<Target>();
        return held != nullptr && take_history(element, *held);
    } else if constexpr (elem::detail::Unwrapping<Target, Source>) {
        Source* const held = element.template as<Source>();
        return held != nullptr && take_history(*held, source);
    } else {
        return false;
    }
}

/// Copies the field values of the common nodes from one local vector to another, and returns the
/// number of nodes that got one field at least.
template <class From, class To>
std::size_t copy_fields(const From& from, const To& to, petsc::DofField values)
{
    const DofMap& source = from.dof_map();
    const DofMap& target = to.dof_map();
    const PetscScalar* u = nullptr;
    PetscScalar* v = nullptr;
    FALL_N_PETSC_CHECK(VecGetArrayRead(from.displacement(), &u));
    FALL_N_PETSC_CHECK(VecGetArray(values, &v));

    std::size_t num_nodes = 0;
    const auto fields = target.fields();
    for (const auto& vertex : to.domain().vertices()) {
        const auto id = static_cast<std::size_t>(vertex.id());
        if (!from.domain().has_vertex(id)) {
            continue;
        }
        bool is_common = false;
        for (const auto& field : fields) {
            const mesh::DofRange read = source.dofs(id, field.name, field.tag);
            const mesh::DofRange write = target.dofs(id, field.name, field.tag);
            const std::size_t count = std::min(read.size(), write.size());
            for (std::size_t c = 0; c < count; ++c) {
                const auto n = static_cast<PetscInt>(c);
                v[write[n]] = u[read[n]];
            }
            is_common = is_common || count > 0;
        }
        num_nodes += is_common ? 1 : 0;
    }

    FALL_N_PETSC_CHECK(VecRestoreArray(values, &v));
    FALL_N_PETSC_CHECK(VecRestoreArrayRead(from.displacement(), &u));
    return num_nodes;
}

} // namespace detail

/// Passes the accepted state of one model to another.
///
/// Two models of one problem differ when the discretization changes along the analysis: a crack
/// plane adds unknowns to the nodes that it cuts, a construction stage adds elements, a mesh
/// is refined. The second model starts where the first one stands:
///
/// - each node with the same id takes the value of each field with the same name and tag. A
///   field or a node that only the second model has starts at zero;
/// - the load factor of the default case and those of the load cases with the same name pass. A
///   case that only the second model has starts at factor 0;
/// - the accepted time passes, and the actions of the second model are evaluated at it;
/// - each element on a cell with the same id takes the history of its counterpart, when it has
///   the same type and can take it (elem::HistoryTaking) and the two cells have the same nodes at
///   the same places. Two elements of one cell are paired in their order. An element without a
///   counterpart starts virgin. A failure criterion passes with its point when it has a demand;
///   what it keeps while its demand is zero does not.
///
/// The loads, the prescribed values, the pattern and the terms are data of each model and do not
/// pass, nor does the history of a term. The velocity belongs to the dynamic analysis. The first
/// model does not change. A warning is logged when the history of a common element does not pass.
///
/// The nodes are paired by id, so the two meshes number the common nodes alike. A projection
/// between meshes without common nodes is another rule, which a program adds as an overload for
/// its own types.
///
/// \code
/// fall_n::Model after{cracked, concrete};
/// after.setup();
/// fall_n::transfer_state(before, after);
/// \endcode
///
/// \tparam From  type of the first model, an instance of Model
/// \tparam To    type of the second model, an instance of Model of the same dimension
/// \param from   model that gives its state, after setup()
/// \param to     model that receives it, after setup(). Its accepted state is replaced and its
///               trial state discarded
/// \return what passed
/// \throws fall_n::Error of kind usage before the setup() of one of them
/// \throws fall_n::Error of kind usage when the points of two paired elements keep internal
///         variables of different types; the displacement, the factors and the time of the second
///         model have then not changed
template <class From, class To>
    requires(From::dim == To::dim)
TransferReport transfer_state(const From& from, To& to)
{
    if (!from.dof_map().is_set_up() || !std::as_const(to).dof_map().is_set_up()) {
        throw Error{ErrorKind::usage, "fall_n::transfer_state: call setup() on both models before"};
    }

    typename To::checkpoint_type state;
    state.displacement = petsc::duplicate(to.displacement());
    FALL_N_PETSC_CHECK(VecSet(state.displacement, 0.0));
    TransferReport report;
    report.num_nodes = detail::copy_fields(from, std::as_const(to), state.displacement);

    const auto given = detail::cells_of(from);
    const auto taken = detail::cells_of(std::as_const(to));
    for (std::size_t i = 0, j = 0; i < given.size() && j < taken.size();) {
        if (given[i].first != taken[j].first) {
            ++(given[i].first < taken[j].first ? i : j);
            continue;
        }
        auto&& element = to.elements()[taken[j].second];
        const auto& source = from.elements()[given[i].second];
        const auto& cell = to.domain().cell(static_cast<std::size_t>(element.plex_id()));
        const auto& other = from.domain().cell(static_cast<std::size_t>(source.plex_id()));
        const bool passed = detail::same_cell(cell, other) && detail::take_history(element, source);
        ++(passed ? report.num_elements : report.num_virgin);
        ++i;
        ++j;
    }

    state.load_factor = from.load_factor();
    for (const auto name : to.load_cases()) {
        const double factor = from.has_load_case(name) ? from.load_factor(name) : 0.0;
        state.load_cases.emplace_back(petsc::OwnedDofField{}, factor);
    }
    state.time = from.time();
    to.set_time(state.time);
    to.restore(state);

    if (report.num_virgin > 0) {
        util::warning("fall_n::transfer_state",
                      "{} of {} common elements start without the history of the first model",
                      report.num_virgin, report.num_virgin + report.num_elements);
    }
    return report;
}

} // namespace fall_n
