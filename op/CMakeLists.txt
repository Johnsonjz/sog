# op/CMakeLists.txt — Standalone PyTorch CUDA custom-op library (`sogkspace::latent_charge_sum`).
#
# Synced from `deepmd-kit-sog/source/op/pt/long_range` and registered under the
# `sogkspace` Torch library namespace so it never collides with DeePMD-kit.
#
# Provides:
#   sogkspace::latent_charge_sum — unified periodic & non-periodic long-range op:
#     * non-periodic: tiled O(N)-memory CUDA direct pair sum (SOG & LES)
#     * periodic: B-spline SPME (`mesh_backend=0`), CubeS2 midtown (`mesh_backend=1`),
#       and QuadS separable (`mesh_backend=2`)
#     * AD (`force_mode=0`) and Fourier ik (`force_mode=1`) forces
#     * orthorhombic + triclinic cells, Form A, 100% CUDA Graph Replay under NPT
#     * multi-rank MPI / NCCL z-slab distributed FFT when built with SOG_WITH_MPI=ON
#
# Usage:
#   cmake -S op -B op/build \
#     -DTORCH_DIR=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")/Torch \
#     -DSOG_WITH_MPI=ON \
#     -DCMAKE_CXX_COMPILER=$(command -v g++) \
#     -DCMAKE_CUDA_HOST_COMPILER=$(command -v g++) \
#     -DCMAKE_BUILD_TYPE=Release
#   cmake --build op/build -j
#   # -> op/build/libsog_kspace_op.so

cmake_minimum_required(VERSION 3.20)
project(sog_kspace_op VERSION 2.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(SOG_WITH_MPI "Enable multi-rank MPI + NCCL z-slab domain exchange" ON)
option(SOG_CUDA_AWARE_MPI "Allow MPIX_Query_cuda_support() device-direct MPI" ON)
set(SOG_CUDA_ARCHITECTURES "" CACHE STRING
    "CUDA architectures (e.g. 80;90; empty = native/auto)")

if(CMAKE_CXX_COMPILER MATCHES "mpiCC|mpicxx|mpic\\+\\+")
  message(FATAL_ERROR
    "CXX must be a plain C++ compiler (g++), not an MPI compiler wrapper. "
    "Current: ${CMAKE_CXX_COMPILER}")
endif()

if(DEFINED TORCH_DIR)
  find_package(Torch REQUIRED PATHS ${TORCH_DIR} NO_DEFAULT_PATH)
else()
  find_package(Torch REQUIRED)
endif()
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

set(SOG_OP_SOURCES
  long_range/ops.cc
  long_range/domain_exchange.cc
  long_range/direct_sum.cu
  long_range/mesh_sum.cu
  long_range/midtown_sum.cu
  long_range/latent_charge_sum.cu
  long_range/midtown/sog_gpu.cu
)

# Match deepmd-kit-sog: fast math compiles exp2f/rsqrtf in direct_sum to single SFU instructions.
set_source_files_properties(long_range/direct_sum.cu
  PROPERTIES COMPILE_OPTIONS "--use_fast_math")

add_library(sog_kspace_op MODULE ${SOG_OP_SOURCES})

target_include_directories(sog_kspace_op PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/long_range
)

target_link_libraries(sog_kspace_op PRIVATE
  ${TORCH_LIBRARIES}
  CUDA::cufft
  CUDA::cudart
  ${CMAKE_DL_LIBS}
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(sog_kspace_op PRIVATE OpenMP::OpenMP_CXX)
endif()

# Match libtorch's C++ ABI flags.
target_compile_options(sog_kspace_op PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${TORCH_CXX_FLAGS}>
)

set_target_properties(sog_kspace_op PROPERTIES
  PREFIX "lib"
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
)

if(SOG_CUDA_ARCHITECTURES)
  set_target_properties(sog_kspace_op PROPERTIES
    CUDA_ARCHITECTURES "${SOG_CUDA_ARCHITECTURES}")
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set_target_properties(sog_kspace_op PROPERTIES
    CUDA_ARCHITECTURES "native")
endif()

if(APPLE)
  set_target_properties(sog_kspace_op PROPERTIES INSTALL_RPATH "@loader_path")
else()
  set_target_properties(sog_kspace_op PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

if(SOG_WITH_MPI)
  find_package(MPI REQUIRED)
  target_link_libraries(sog_kspace_op PRIVATE MPI::MPI_CXX)
  target_compile_definitions(sog_kspace_op PRIVATE USE_MPI)
  if(NOT SOG_CUDA_AWARE_MPI)
    target_compile_definitions(sog_kspace_op PRIVATE NO_CUDA_AWARE)
  endif()
endif()

install(TARGETS sog_kspace_op LIBRARY DESTINATION lib)
