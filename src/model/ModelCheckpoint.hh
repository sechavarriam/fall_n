#ifndef FALL_N_SRC_MODEL_MODEL_CHECKPOINT_HH
#define FALL_N_SRC_MODEL_MODEL_CHECKPOINT_HH

#include <cstddef>
#include <optional>

#include "../petsc/PetscRaii.hh"

namespace fall_n {

template <std::size_t dim, typename ElementContainerT>
struct ModelCheckpoint {
    fall_n::petsc::OwnedVec state_vector{};
    fall_n::petsc::OwnedVec imposed_solution{};
    fall_n::petsc::OwnedVec force_vector{};
    std::optional<ElementContainerT> elements{};

    [[nodiscard]] bool valid() const noexcept {
        return static_cast<bool>(state_vector)
            && static_cast<bool>(imposed_solution);
    }
};

}  // namespace fall_n

#endif // FALL_N_SRC_MODEL_MODEL_CHECKPOINT_HH
