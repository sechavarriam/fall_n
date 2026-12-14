# Performance probes: where the time and the allocations of the element assembly go.
# They print timings and are not part of the test suite. Their sources stay at the
# project root until they move into this directory.

# Hot-path benchmark: where the time of a local sub-model assembly goes.
# Isolates shape-function derivatives, the geometric block (Jacobian, detJ, B)
# and the algebraic kernel B^T C B on one Hex27 cell, to size the gain of
# caching the geometry that is constant on a fixed small-strain mesh.
add_executable(fall_n_bench_hotpath ${PROJECT_SOURCE_DIR}/bench_hotpath.cpp)
target_include_directories(fall_n_bench_hotpath PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_bench_hotpath PRIVATE
    MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(
    TARGETS fall_n_bench_hotpath
    MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_bench_hotpath PRIVATE OpenMP::OpenMP_CXX)
endif()

# Allocation benchmark: heap traffic of the element assembly path.
add_executable(fall_n_bench_alloc ${PROJECT_SOURCE_DIR}/bench_alloc.cpp)
target_include_directories(fall_n_bench_alloc PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(
    fall_n_bench_alloc PRIVATE
    MPI::MPI_CXX PkgConfig::PETSC Eigen3::Eigen ${VTK_LIBRARIES})
vtk_module_autoinit(
    TARGETS fall_n_bench_alloc
    MODULES ${VTK_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(fall_n_bench_alloc PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_options(fall_n_bench_alloc PRIVATE
    -Wl,--wrap=malloc -Wl,--wrap=free -Wl,--wrap=calloc -Wl,--wrap=realloc)

# Kernel benchmark: variants of the element tangent product B^T C B.
add_executable(fall_n_bench_kernel ${PROJECT_SOURCE_DIR}/bench_kernel.cpp)
target_include_directories(fall_n_bench_kernel PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(fall_n_bench_kernel PRIVATE Eigen3::Eigen)
