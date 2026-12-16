#ifndef FALL_N_SRC_MODEL_MODEL_CHECKPOINT_HH
#define FALL_N_SRC_MODEL_MODEL_CHECKPOINT_HH

#include <cstddef>
#include <optional>

#include "../petsc/PetscRaii.hh"

namespace fall_n {

template <std::size_t dim, typename ElementContainerT>
struct ModelCheckpoint {
    fall_n::petsc::OwnedVec displacement{};
    fall_n::petsc::OwnedVec prescribed{};
    fall_n::petsc::OwnedVec loads{};
    std::optional<ElementContainerT> elements{};

    [[nodiscard]] bool valid() const noexcept {
        return static_cast<bool>(displacement)
            && static_cast<bool>(prescribed);
    }
};

}  // namespace fall_n

#endif // FALL_N_SRC_MODEL_MODEL_CHECKPOINT_HH
