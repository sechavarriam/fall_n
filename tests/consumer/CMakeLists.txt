# A project outside the fall_n tree that uses an installed fall_n. The test consumer.build
# of tests/CMakeLists.txt configures, builds and runs it against the installation that
# consumer.install makes.
cmake_minimum_required(VERSION 3.25)
project(fall_n_consumer LANGUAGES C CXX)

find_package(fall_n 0.1 REQUIRED)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE fall_n::fall_n)
vtk_module_autoinit(TARGETS consumer MODULES ${VTK_LIBRARIES})
