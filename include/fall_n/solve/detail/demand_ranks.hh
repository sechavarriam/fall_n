// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// The demands of the elements of a model on several ranks, told to every rank:
/// solve::detail::share_demands and worst_of_ranks.

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <fall_n/petsc/detail/gather.hh>
#include <fall_n/solve/FailureCriterion.hh>
#include <fall_n/solve/capabilities.hh>

namespace fall_n::solve::detail {

/// Model that gives the place of an element of this rank in the whole model.
template <typename ModelType>
concept ElementNumbering = requires(const ModelType& model, std::size_t i) {
    { model.global_element_index(i) } -> std::convertible_to<std::size_t>;
};

/// Place in the whole model of element i of this rank; i for a model that does not number them.
template <typename ModelType>
[[nodiscard]] std::size_t element_place(const ModelType& model, std::size_t i)
{
    if constexpr (ElementNumbering<ModelType>) {
        return model.global_element_index(i);
    } else {
        return i;
    }
}

/// The numbers of an ElementDemand, which travel among the ranks as bytes.
struct DemandNumbers {
    double ratio;               ///< demand ratio [-]
    std::uint64_t element;      ///< place of the element in the whole model
    std::uint64_t point_id;     ///< station or material point
    std::uint64_t fiber;        ///< fiber of the station
    std::uint64_t label_length; ///< characters of the label of the limit
};

/// Order of a ranking: by decreasing ratio, and by element among equal ratios.
struct DemandOrder {
    /// Whether a comes before b.
    [[nodiscard]] bool operator()(const ElementDemand& a, const ElementDemand& b) const noexcept
    {
        return a.ratio != b.ratio ? a.ratio > b.ratio : a.element < b.element;
    }
};

/// The demands of every rank, by DemandOrder, on every rank.
///
/// \param model    the model, whose communicator the ranks share
/// \param demands  demands of the elements of this rank, whose element is an index into
///                 model.elements(). On several ranks that of the result is the place in the
///                 whole model, model.global_element_index
/// \return the demands themselves on one rank, in the order given
template <typename ModelType>
[[nodiscard]] std::vector<ElementDemand> share_demands(const ModelType& model,
                                                       std::vector<ElementDemand> demands)
{
    const MPI_Comm comm = comm_of(model);
    if (petsc::detail::num_ranks(comm) == 1) {
        return demands;
    }
    std::vector<DemandNumbers> numbers;
    std::vector<char> letters;
    numbers.reserve(demands.size());
    for (const auto& demand : demands) {
        numbers.push_back({.ratio = demand.ratio,
                           .element = element_place(model, demand.element),
                           .point_id = demand.point_id,
                           .fiber = demand.fiber,
                           .label_length = demand.trigger.size()});
        letters.insert(letters.end(), demand.trigger.begin(), demand.trigger.end());
    }
    const auto all = petsc::detail::gather_ranks(comm, std::span<const DemandNumbers>{numbers});
    const auto text = petsc::detail::gather_ranks(comm, std::span<const char>{letters});

    demands.clear();
    demands.reserve(all.values.size());
    auto label = text.values.begin();
    for (const auto& entry : all.values) {
        const auto end = label + static_cast<std::ptrdiff_t>(entry.label_length);
        demands.push_back({.element = static_cast<std::size_t>(entry.element),
                           .ratio = entry.ratio,
                           .point_id = static_cast<std::size_t>(entry.point_id),
                           .fiber = static_cast<std::size_t>(entry.fiber),
                           .trigger = {label, end}});
        label = end;
    }
    std::ranges::sort(demands, DemandOrder{});
    return demands;
}

/// The largest of the demands that the ranks give, one each, the same on every rank.
///
/// \param model  the model
/// \param worst  largest demand of the elements of this rank; ratio 0 for none, as on a rank
///               without elements
/// \return the largest one; ratio 0 when no rank has any
template <typename ModelType>
[[nodiscard]] ElementDemand worst_of_ranks(const ModelType& model, ElementDemand worst)
{
    std::vector<ElementDemand> own;
    if (worst.ratio > 0.0) {
        own.push_back(std::move(worst));
    }
    auto all = share_demands(model, std::move(own));
    return all.empty() ? ElementDemand{} : std::move(all.front());
}

} // namespace fall_n::solve::detail
