#ifndef FALL_N_RECONSTRUCTION_LOCAL_MODEL_VTK_SNAPSHOT_HH
#define FALL_N_RECONSTRUCTION_LOCAL_MODEL_VTK_SNAPSHOT_HH

// =============================================================================
//  LocalModelVTKSnapshot — value-type result of a local-model VTK dump
// =============================================================================
//
//  Shared return type of the duck-typed write_vtk_snapshot(...) contract
//  implemented by every subscale local model (the persistent continuum
//  evolver in reconstruction/ and the managed XFEM adapters in validation/).
//  Lives in reconstruction/ so the core evolver does not depend on the
//  validation layer just to name its own return type.
//
// =============================================================================

#include <cstddef>
#include <string>

namespace fall_n::fe2 {

struct VtkReport {
    bool written{false};
    std::string mesh_path{};
    std::string gauss_path{};
    std::string cracks_path{};
    std::string cracks_visible_path{};
    std::string rebar_path{};
    std::string current_rebar_path{};
    std::string rebar_tubes_path{};
    std::string current_rebar_tubes_path{};
    std::size_t num_cracks{0};
    std::size_t num_visible{0};
    std::size_t num_planes{0};
    int last_plane_id{0};
    std::string status{"not_written"};
};

}  // namespace fall_n::fe2

#endif // FALL_N_RECONSTRUCTION_LOCAL_MODEL_VTK_SNAPSHOT_HH
