cmake_minimum_required(VERSION 3.15)
project(smooth_feedback VERSION 0.0.1)

include(GNUInstallDirs)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND DEFINED BUILD_BENCHMARKS AND NOT DEFINED SMOOTH_FEEDBACK_BUILD_BENCHMARKS)
  set(SMOOTH_FEEDBACK_BUILD_BENCHMARKS "${BUILD_BENCHMARKS}")
endif()
option(SMOOTH_FEEDBACK_BUILD_BENCHMARKS "Build the benchmarks." OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND DEFINED BUILD_EXAMPLES AND NOT DEFINED SMOOTH_FEEDBACK_BUILD_EXAMPLES)
  set(SMOOTH_FEEDBACK_BUILD_EXAMPLES "${BUILD_EXAMPLES}")
endif()
option(SMOOTH_FEEDBACK_BUILD_EXAMPLES "Build the examples." OFF)
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND DEFINED BUILD_TESTS AND NOT DEFINED SMOOTH_FEEDBACK_BUILD_TESTS)
  set(SMOOTH_FEEDBACK_BUILD_TESTS "${BUILD_TESTS}")
endif()
option(SMOOTH_FEEDBACK_BUILD_TESTS "Build tests." OFF)

find_package(Boost REQUIRED)
find_package(smooth REQUIRED)

# ---------------------------------------------------------------------------------------
# TARGETS
# ---------------------------------------------------------------------------------------

add_library(feedback INTERFACE)
add_library(smooth::feedback ALIAS feedback)
target_compile_features(feedback INTERFACE cxx_std_20)
target_include_directories(
  feedback INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                     $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(feedback INTERFACE Boost::headers smooth::smooth)

# ---------------------------------------------------------------------------------------
# INSTALLATION
# ---------------------------------------------------------------------------------------

# Header files
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/smooth
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# Targets
install(
  TARGETS feedback
  EXPORT ${PROJECT_NAME}_targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

# ---------------------------------------------------------------------------------------
# CMAKE CONFIGURATION
# ---------------------------------------------------------------------------------------

set(export_dest_dir ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME})

# Generate TARGETS files
install(
  EXPORT ${PROJECT_NAME}_targets
  FILE ${PROJECT_NAME}Targets.cmake
  NAMESPACE smooth::
  DESTINATION ${export_dest_dir}
)

# Generate CONFIG file
include(CMakePackageConfigHelpers)
configure_package_config_file(
  cmake/ConfigTemplate.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  INSTALL_DESTINATION ${export_dest_dir}
  NO_SET_AND_CHECK_MACRO
)

# Generate VERSION file
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

# Install CONFIG and VERSION files
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
        DESTINATION ${export_dest_dir}
)

# ---------------------------------------------------------------------------------------
# EXECUTABLES
# ---------------------------------------------------------------------------------------

if(SMOOTH_FEEDBACK_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(SMOOTH_FEEDBACK_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(SMOOTH_FEEDBACK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
