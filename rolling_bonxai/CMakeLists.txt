cmake_minimum_required(VERSION 3.8)
project(rolling_bonxai)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================================
# Find dependencies
# ============================================================================

find_package(ament_cmake REQUIRED)
find_package(bonxai_core REQUIRED)
find_package(bonxai_map REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

# ============================================================================
# Create the library
# ============================================================================

find_package(Threads REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/common.cpp
  src/chunk_file.cpp
  src/chunk_store.cpp
  src/rolling_occupancy_map.cpp
)

# Set C++17 standard
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

# Include directories
target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${EIGEN3_INCLUDE_DIRS}
)

# Link against bonxai_core and bonxai_map (header-only)
target_link_libraries(${PROJECT_NAME}
  PUBLIC
    bonxai_core::bonxai_core
    bonxai_map::bonxai_map
    yaml-cpp
    Threads::Threads
)

# Export dependencies for downstream packages
ament_target_dependencies(${PROJECT_NAME}
  PUBLIC
    Eigen3
)

# ============================================================================
# Install library
# ============================================================================

install(
  TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include
)

# Install header files
install(
  DIRECTORY include/
  DESTINATION include
)

# Export targets
ament_export_targets(${PROJECT_NAME}Targets HAS_LIBRARY_TARGET)

# Export dependencies
ament_export_dependencies(
  bonxai_core
  bonxai_map
  Eigen3
)

# Export include directories
ament_export_include_directories(include)

# ============================================================================
# Testing
# ============================================================================

if(BUILD_TESTING)
  # turn off linting because our codestyle is fucked
  # find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  # ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gtest REQUIRED)
  find_package(bonxai_core REQUIRED)
  find_package(bonxai_map REQUIRED)

  # every test binary links the library itself
  foreach(test_name test_common test_core test_persistence test_rolling test_invariants)
    ament_add_gtest(${test_name} test/${test_name}.cpp TIMEOUT 600)
    target_link_libraries(${test_name} ${PROJECT_NAME})
  endforeach()
  target_compile_definitions(test_core PRIVATE
    SHIPPED_PARAMS="${CMAKE_CURRENT_SOURCE_DIR}/../rolling_bonxai_ros/params/rolling_bonxai_params.yaml")

endif()

# ============================================================================
# Optional: synthetic benchmark (no data needed)
# ============================================================================

option(BUILD_BENCHMARKS "Build benchmark executables" OFF)

if(BUILD_BENCHMARKS)
  add_executable(bench_synthetic benchmark/bench_synthetic.cpp)
  target_link_libraries(bench_synthetic ${PROJECT_NAME})
endif()

# ============================================================================
# Package
# ============================================================================

ament_package()