// SPDX-FileCopyrightText: 2022-2026 Sebastián Echavarría Montaña
// SPDX-License-Identifier: MPL-2.0

#pragma once

/// \file
/// What a model on several ranks says of its nodes: which ones this rank has and which ones it
/// owns. The code that writes loads and reads displacements asks it through these functions, so
/// it also takes a model that says nothing, which has every node.

#include <concepts>
#include <cstddef>

namespace fall_n::mesh::detail {

/// Model that says which nodes of the mesh this rank has and which ones it owns.
template <typename ModelType>
concept NodeHosting = requires(const ModelType& model, std::size_t id) {
    { model.has_node(id) } -> std::convertible_to<bool>;
    { model.owns_node(id) } -> std::convertible_to<bool>;
};

/// True when this rank has the node; a model that does not say has them all.
template <typename ModelType>
[[nodiscard]] bool has_node(const ModelType& model, std::size_t id)
{
    if constexpr (NodeHosting<ModelType>) {
        return model.has_node(id);
    } else {
        return true;
    }
}

/// True when this rank owns the node, so it counts the node in a sum over the model; a model that
/// does not say owns them all.
template <typename ModelType>
[[nodiscard]] bool owns_node(const ModelType& model, std::size_t id)
{
    if constexpr (NodeHosting<ModelType>) {
        return model.owns_node(id);
    } else {
        return true;
    }
}

} // namespace fall_n::mesh::detail
