cmake_minimum_required(VERSION 3.25)

project(bflow-mlx VERSION 0.1.0 LANGUAGES C CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$" OR
   (CMAKE_OSX_ARCHITECTURES AND NOT CMAKE_OSX_ARCHITECTURES STREQUAL "arm64"))
  message(FATAL_ERROR "bflow-mlx requires native arm64 build tools on Apple silicon macOS.")
endif()

option(BFLOW_FETCH_MLX "Build the pinned native MLX if it is not installed" ON)
option(BFLOW_WITH_HDF5 "Read TUM-VIE event HDF5 files directly" ON)
option(BFLOW_BUILD_STEREO_RENDERER "Build the native stereo flow renderer" OFF)

set(BFLOW_STEREO_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/stereo_flow.cpp")

if(BFLOW_BUILD_STEREO_RENDERER AND NOT BFLOW_WITH_HDF5)
  message(FATAL_ERROR "BFLOW_BUILD_STEREO_RENDERER requires BFLOW_WITH_HDF5=ON.")
endif()

if(BFLOW_WITH_HDF5)
  find_package(HDF5 REQUIRED COMPONENTS C)
endif()

if(BFLOW_BUILD_STEREO_RENDERER)
  if(NOT EXISTS "${BFLOW_STEREO_SOURCE}")
    message(FATAL_ERROR "Stereo renderer source not found: ${BFLOW_STEREO_SOURCE}")
  endif()
  find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)
endif()

find_package(MLX 0.32.4 CONFIG QUIET)

if(TARGET mlx)
  if(NOT MLX_BUILD_METAL)
    message(FATAL_ERROR "The installed MLX package needs the Metal backend.")
  endif()

  set(BFLOW_METALLIB "${MLX_LIBRARY_DIRS}/mlx.metallib")
  if(NOT EXISTS "${BFLOW_METALLIB}")
    message(FATAL_ERROR "The installed MLX package is missing ${BFLOW_METALLIB}.")
  endif()
elseif(BFLOW_FETCH_MLX)
  include(FetchContent)

  set(MLX_BUILD_METAL ON)
  set(MLX_BUILD_PYTHON_BINDINGS OFF)
  set(MLX_BUILD_TESTS OFF)
  set(MLX_BUILD_EXAMPLES OFF)
  set(MLX_BUILD_GGUF OFF)
  set(MLX_BUILD_SAFETENSORS ON)
  set(MLX_METAL_PATH "${CMAKE_CURRENT_BINARY_DIR}/native-mlx-metal")
  file(MAKE_DIRECTORY "${MLX_METAL_PATH}")

  FetchContent_Declare(mlx
    GIT_REPOSITORY https://github.com/ml-explore/mlx.git
    GIT_TAG v0.32.4
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(mlx)
  set(BFLOW_METALLIB "${MLX_METAL_PATH}/mlx.metallib")
else()
  message(FATAL_ERROR "Install MLX 0.32.4+ with Metal or enable BFLOW_FETCH_MLX.")
endif()

find_library(BFLOW_METAL_FRAMEWORK Metal REQUIRED)

# Compile the shared inference and voxelization code once.
add_library(bflow-core STATIC
  src/voxelizer.cpp
  src/layers.cpp
  src/bflow_net.cpp
)
target_compile_features(bflow-core PUBLIC cxx_std_20)
set_target_properties(bflow-core PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(bflow-core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(bflow-core PUBLIC mlx "${BFLOW_METAL_FRAMEWORK}")

if(BFLOW_WITH_HDF5)
  target_compile_definitions(bflow-core PRIVATE BFLOW_WITH_HDF5=1)
  target_link_libraries(bflow-core PUBLIC HDF5::HDF5)
endif()

function(bflow_add_executable target source)
  add_executable(${target} "${source}")
  target_link_libraries(${target} PRIVATE bflow-core)
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)

  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${BFLOW_METALLIB}" "$<TARGET_FILE_DIR:${target}>/mlx.metallib"
    VERBATIM
  )
endfunction()

bflow_add_executable(bflow-mlx src/main.cpp)

if(BFLOW_WITH_HDF5)
  bflow_add_executable(bflow-batch src/benchmark.cpp)
endif()

if(BFLOW_BUILD_STEREO_RENDERER)
  bflow_add_executable(bflow-stereo-flow "${BFLOW_STEREO_SOURCE}")
  target_include_directories(bflow-stereo-flow PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(bflow-stereo-flow PRIVATE ${OpenCV_LIBS})
endif()
