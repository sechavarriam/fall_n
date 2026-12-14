#ifndef FN_TOPOLOGY_H
#define FN_TOPOLOGY_H

#include <concepts>
#include <cstddef>

namespace topology{ // Topology related concepts and definitions

template<std::size_t Dim> static constexpr bool EmbeddableInSpace{Dim > 0 && Dim<4};

}

#endif
