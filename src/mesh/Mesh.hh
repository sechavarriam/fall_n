#ifndef FALL_N_MESH_INTERFACE
#define FALL_N_MESH_INTERFACE

#include <cstddef>
#include <string_view>
#include <petsc.h>

namespace fall_n::mesh {

//template <std::size_t dim>
class Plex { // Thin DMPlex wrapper. The DM is created lazily so a geometry-only
             // Domain can exist without immediately requiring PetscInitialize().

public:

    DM dm{nullptr}; // DMPLEX (created lazily)

    void ensure_created() {
        if (dm != nullptr) return;
        DMCreate(PETSC_COMM_WORLD, &dm);
        DMSetType(dm, DMPLEX);
        DMSetBasicAdjacency(dm, PETSC_FALSE, PETSC_TRUE);
    }

    void set_chart(PetscInt N){ // Number of DAG points = nodes + edges + faces + cells
        ensure_created();
        DMPlexSetChart(dm, 0, N); // Set the interval for all mesh points [pStart, pEnd) {0, 1, 2, ..., N-1}
    }

    void set_dim(PetscInt dim) {
        ensure_created();
        DMSetDimension(dm, dim);
    }

    void set_up(){
        ensure_created();
        DMSetUp(dm);
        } // Setup the mesh

    void set_cone_size(PetscInt point_idx, PetscInt N){
        ensure_created();
        DMPlexSetConeSize(dm, point_idx, N); // Set the number of points in the cone of a point
    }

    void set_sieve_cone(PetscInt point_idx, PetscInt *cone_idx){ 
        ensure_created();
        DMPlexSetCone(dm, point_idx, cone_idx); // Set the cone of a point
    }

    void symmetrize(){
        ensure_created();
        DMPlexSymmetrize(dm); // Symmetrize the sieve
        DMPlexStratify(dm); // Stratify the mesh
    }

    DMLabel label(std::string_view name) {
        ensure_created();

        DMLabel dm_label{nullptr};
        DMGetLabel(dm, name.data(), &dm_label);
        if (dm_label == nullptr) {
            DMCreateLabel(dm, name.data());
            DMGetLabel(dm, name.data(), &dm_label);
        }
        return dm_label;
    }

    void set_label(std::string_view label_name, PetscInt point, PetscInt value) {
        auto dm_label = label(label_name);
        DMLabelSetValue(dm_label, point, value);
    }

    Plex() = default;

    // Move constructor: transfer DM ownership, nullify source.
    Plex(Plex&& other) noexcept
        : dm(other.dm) {
        other.dm = nullptr;
    }

    // Move assignment: destroy own DM, then take over source's.
    Plex& operator=(Plex&& other) noexcept {
        if (this != &other) {
            if (dm != nullptr) DMDestroy(&dm);
            dm = other.dm;
            other.dm = nullptr;
        }
        return *this;
    }

    // Copying a DM handle is unsafe (double-destroy).
    Plex(const Plex&) = delete;
    Plex& operator=(const Plex&) = delete;

    ~Plex(){ if (dm != nullptr) DMDestroy(&dm); }


};

}  // namespace fall_n::mesh


#endif // FALL_N_MESH_INTERFACE
