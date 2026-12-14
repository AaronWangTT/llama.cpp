if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -Xarch_device -O2 -Xarch_host -O0")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
endif()

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (GGML_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.3)
    message(FATAL_ERROR "At least ROCM/HIP V6.3 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   GGML_HEADERS_ROCM "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_ROCM "../../include/ggml-cuda.h")

file(GLOB   GGML_SOURCES_ROCM "../ggml-cuda/*.cu")
file(GLOB   SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda SRCS)
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_add_backend_library(ggml-hip
                         ${GGML_HEADERS_ROCM}
                         ${GGML_SOURCES_ROCM}
                        )

# TODO: do not use CUDA definitions for HIP
if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

add_compile_definitions(GGML_USE_HIP)

# Compile the kperf paths (ggml-kperf.h) into native gfx1103 HIP builds only.
# GGML_HIP_GFX1103_FAST stays local to these sources so the stock template instances remain unchanged.
if (NOT CXX_IS_HIPCC AND CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1103")
    get_filename_component(GFX1103_FAST_MMQ_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/mmq.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_MMQ_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_DISPATCH_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/ggml-cuda.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_DISPATCH_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_GDN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/gated_delta_net.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_GDN_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_MMVQ_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/mmvq.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_MMVQ_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_KQXS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/mmq-kquant-xs.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_KQXS_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_PFATTN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-pfattn.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_PFATTN_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_INDEXER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-indexer.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_INDEXER_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_DEC_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-dec.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_DEC_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_TOK_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-tok.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_TOK_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_TOK_D0_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-tok-d0.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_TOK_D0_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_TOK_FS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-tok-fs.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_TOK_FS_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_WMMA_FACTS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/wmma-facts.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_WMMA_FACTS_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_TOK_FY_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-tok-fy.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_TOK_FY_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_TOK_BODY_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-tok-body.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_TOK_BODY_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_QSA_TOK_OP_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/qwen4-qsa-tok-op.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_QSA_TOK_OP_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_TOP_K_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/top-k.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_TOP_K_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_TOP_K_ROWS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/top-k-rows.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_TOP_K_ROWS_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    get_filename_component(GFX1103_FAST_SUM_ROWS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/sumrows.cu" ABSOLUTE)
    set_property(SOURCE "${GFX1103_FAST_SUM_ROWS_SOURCE}" APPEND PROPERTY COMPILE_DEFINITIONS GGML_HIP_GFX1103_FAST)
    set_property(TARGET ggml-hip PROPERTY GGML_HIP_GFX1103_FAST ON)
    # the registry refuses GGML_KPERF_OFF with every hip.* entry off before it registers the backend (ggml-kperf.h)
    if (NOT GGML_BACKEND_DL)
        target_compile_definitions(ggml PRIVATE GGML_KPERF_REFUSE_HIP_OFF)
    endif()
endif()

if (GGML_CUDA_FORCE_MMQ)
    add_compile_definitions(GGML_CUDA_FORCE_MMQ)
endif()

if (GGML_CUDA_FORCE_CUBLAS)
    add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
endif()

if (GGML_CUDA_NO_PEER_COPY)
    add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
endif()

if (GGML_HIP_GRAPHS)
    add_compile_definitions(GGML_HIP_GRAPHS)
endif()

if (GGML_HIP_NO_VMM)
    add_compile_definitions(GGML_HIP_NO_VMM)
endif()

if (NOT GGML_HIP_MMQ_MFMA)
    add_compile_definitions(GGML_HIP_NO_MMQ_MFMA)
endif()

if (GGML_HIP_RCCL)
    add_compile_definitions(GGML_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (GGML_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

# GFX11.0/11.5: compilers without the fix for LLVM #220348 can form VOPD pairs that read a stale operand.
# Applies to all device targets of the build when one of them is GFX11.0/11.5.
# The targets are the ones the compiler gets: CMAKE_HIP_ARCHITECTURES, or GPU_TARGETS with hipcc.
if (GGML_HIP_NO_VOPD)
    if (CXX_IS_HIPCC)
        set(GGML_HIP_VOPD_TARGETS ${GPU_TARGETS})
        set(GGML_HIP_VOPD_LANG CXX)
    else()
        set(GGML_HIP_VOPD_TARGETS ${CMAKE_HIP_ARCHITECTURES})
        set(GGML_HIP_VOPD_LANG HIP)
    endif()
    list(FILTER GGML_HIP_VOPD_TARGETS INCLUDE REGEX "^gfx11[05][0-9a-f]|^gfx11-generic")
    if (GGML_HIP_VOPD_TARGETS)
        target_compile_options(ggml-hip PRIVATE "$<$<COMPILE_LANGUAGE:${GGML_HIP_VOPD_LANG}>:SHELL:-mllvm -amdgpu-enable-vopd=0>")
        message(STATUS "HIP: VOPD off (GGML_HIP_NO_VOPD) for GFX11 targets")
    endif()
endif()

if (NOT GGML_CUDA_FA)
    add_compile_definitions(GGML_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(ggml-hip PRIVATE hip::device)
else()
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (GGML_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (GGML_HIP_RCCL)
    target_link_libraries(ggml-hip PRIVATE ggml-base roc::rccl)
endif()

target_link_libraries(ggml-hip PRIVATE ggml-base hip::host roc::rocblas roc::hipblas)
