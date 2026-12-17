cmake_minimum_required(VERSION 3.24)

set(EMBER_VERSION_STRING "0.2.0-beta.1"
    CACHE STRING "Ember release/beta version string")

set(EMBER_GIT_SHA "" CACHE STRING "Override embedded git commit SHA (auto-detected if empty)")
if(NOT EMBER_GIT_SHA)
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            OUTPUT_VARIABLE _ember_git_sha
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _ember_git_rc)
        if(_ember_git_rc EQUAL 0 AND _ember_git_sha)
            set(EMBER_GIT_SHA "${_ember_git_sha}")
        else()
            set(EMBER_GIT_SHA "unknown")
        endif()
    else()
        set(EMBER_GIT_SHA "unknown")
    endif()
endif()

project(ember
    VERSION 0.2.0
    DESCRIPTION "Ember: GGUF & FITQ inference engine for AMD RDNA 3/3.5/4"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(EMBER_GPU_TARGETS "gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"
    CACHE STRING "HIP fat-binary target arches")
set(EMBER_HIP_ROOT "/opt/rocm"
    CACHE PATH "ROCm install root (hip-config.cmake lives under <root>/lib/cmake/hip)")
set(EMBER_HIP_INCLUDE_DIR "${EMBER_HIP_ROOT}/include"
    CACHE PATH "ROCm include dir forced as -isystem for CXX and HIP")
set(EMBER_VENV_PYTHON ""
    CACHE FILEPATH "Optional python -I with gguf/torch/transformers for test vector generation")

option(EMBER_ENABLE_HIP "Build HIP GPU kernels, runtime, engine, and server" ON)
option(EMBER_BUILD_TESTS "Build the test suite" ON)

# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------
set(EMBER_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(EMBER_WARN_FLAGS -Wall -Wextra -Wshadow -Wconversion -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# HIP detection
#
# Passing -isystem <rocm>/include to both CXX and HIP prevents picking stale
# /usr/include/hip headers when multiple ROCm installs exist.
# ---------------------------------------------------------------------------
if(EMBER_ENABLE_HIP)
    # no version constraint: ROCm's hip-config-version.cmake does not accept
    # plain "1.0"-style requests; the 7.x line is what we target anyway
    find_package(hip CONFIG QUIET HINTS "${EMBER_HIP_ROOT}")
    if(NOT hip_FOUND)
        message(STATUS "ember: HIP not found (find_package(hip) under ${EMBER_HIP_ROOT}); building CPU-only")
        set(EMBER_ENABLE_HIP OFF CACHE BOOL "Build the HIP fat-binary smoke target" FORCE)
    endif()
endif()

if(EMBER_ENABLE_HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_HIP_ARCHITECTURES "${EMBER_GPU_TARGETS}" CACHE STRING
        "HIP device architectures (fat binary)" FORCE)
    enable_language(HIP)
    if(NOT CMAKE_HIP_COMPILER)
        message(WARNING "ember: enable_language(HIP) failed; building CPU-only")
        set(EMBER_ENABLE_HIP OFF CACHE BOOL "Build HIP GPU kernels, runtime, engine, and server" FORCE)
    endif()
endif()

# -isystem for both compilers, only when the ROCm include dir exists
if(EXISTS "${EMBER_HIP_INCLUDE_DIR}/hip/hip_runtime.h")
    add_compile_options("SHELL:-isystem ${EMBER_HIP_INCLUDE_DIR}")
    if(EMBER_ENABLE_HIP)
        add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:SHELL:-isystem ${EMBER_HIP_INCLUDE_DIR}>")
    endif()
endif()

# ---------------------------------------------------------------------------
# WebP vision inputs (stb_image has no WebP decoder). Prefer the system libwebp
# (libwebp-dev); otherwise fetch the pinned upstream release tarball and build
# only its decoder library. -DEMBER_WEBP=OFF drops WebP support entirely
# (image/webp inputs then fail with a clear "not supported by this build" error).
# ---------------------------------------------------------------------------
option(EMBER_WEBP "Decode WebP vision inputs via libwebp (system lib or fetched source)" ON)
set(EMBER_WEBP_URL
    "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz"
    CACHE STRING "libwebp source tarball used when no system libwebp is found")
set(EMBER_WEBP_SHA256
    "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564"
    CACHE STRING "SHA-256 of EMBER_WEBP_URL")
set(EMBER_HAVE_WEBP OFF)
if(EMBER_WEBP AND EMBER_ENABLE_HIP)
    find_path(EMBER_WEBP_INCLUDE_DIR NAMES webp/decode.h)
    find_library(EMBER_WEBP_LIBRARY NAMES webp)
    if(EMBER_WEBP_INCLUDE_DIR AND EMBER_WEBP_LIBRARY)
        add_library(ember_webp INTERFACE)
        target_include_directories(ember_webp INTERFACE "${EMBER_WEBP_INCLUDE_DIR}")
        target_link_libraries(ember_webp INTERFACE "${EMBER_WEBP_LIBRARY}")
        set(EMBER_HAVE_WEBP ON)
        message(STATUS "ember: WebP via system libwebp (${EMBER_WEBP_LIBRARY})")
    else()
        include(FetchContent)
        set(WEBP_BUILD_ANIM_UTILS OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_CWEBP OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_DWEBP OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_GIF2WEBP OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_IMG2WEBP OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_VWEBP OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_WEBPINFO OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_LIBWEBPMUX OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_WEBPMUX OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_EXTRAS OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_WEBP_JS OFF CACHE BOOL "" FORCE)
        set(WEBP_BUILD_FUZZTEST OFF CACHE BOOL "" FORCE)
        set(WEBP_LINK_STATIC ON CACHE BOOL "" FORCE)
        FetchContent_Declare(libwebp
            URL "${EMBER_WEBP_URL}"
            URL_HASH "SHA256=${EMBER_WEBP_SHA256}")
        FetchContent_MakeAvailable(libwebp)
        if(TARGET webpdecoder)
            add_library(ember_webp INTERFACE)
            target_include_directories(ember_webp INTERFACE "${libwebp_SOURCE_DIR}/src")
            target_link_libraries(ember_webp INTERFACE webpdecoder)
            set(EMBER_HAVE_WEBP ON)
            message(STATUS "ember: WebP via fetched libwebp 1.6.0 (decoder only, static)")
        else()
            message(WARNING "ember: fetched libwebp did not provide target webpdecoder; WebP inputs disabled")
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# ember_core: host-only static library
# ---------------------------------------------------------------------------
add_library(ember_core STATIC
    src/core/gguf.cpp
    src/core/quant_ref.cpp
    src/core/model_spec.cpp
    src/core/tensor_catalog.cpp
)
target_include_directories(ember_core PUBLIC include)
target_compile_options(ember_core PRIVATE ${EMBER_WARN_FLAGS})
# mmap-based reader needs _FILE_OFFSET_BITS=64 on 32-bit; harmless on 64-bit
target_compile_definitions(ember_core
    PUBLIC
        EMBER_VERSION="${EMBER_VERSION_STRING}"
        EMBER_GIT_SHA="${EMBER_GIT_SHA}"
    PRIVATE _FILE_OFFSET_BITS=64)

# ---------------------------------------------------------------------------
# ember_runtime: HIP device/stream/event wrappers, allocation tracking,
# pinned pools, capability probe, elastic VRAM arena (P1a items 1-2).
#
# Built ALWAYS (the null-device fallback keeps the bookkeeping testable on
# machines without a GPU); real HIP calls appear only when EMBER_HAVE_HIP
# is defined, which is PUBLIC so the loader / pool / tests inherit it.
# ---------------------------------------------------------------------------
add_library(ember_runtime STATIC
    src/runtime/runtime.cpp
    src/runtime/arena.cpp
)
target_link_libraries(ember_runtime PUBLIC ember_core)
target_compile_options(ember_runtime PRIVATE ${EMBER_WARN_FLAGS})
if(EMBER_ENABLE_HIP)
    target_compile_definitions(ember_runtime PUBLIC EMBER_HAVE_HIP=1)
    target_link_libraries(ember_runtime PUBLIC hip::host)
    # runtime.cpp includes <hip/hip_runtime.h> under EMBER_HAVE_HIP: it must
    # go through hipcc (the HIP host pass defines __HIP_PLATFORM_AMD__ and
    # brings the right math-header context), never plain g++/clang++.
    set_source_files_properties(src/runtime/runtime.cpp PROPERTIES LANGUAGE HIP)
endif()

# ---------------------------------------------------------------------------
# ember_weights: FITQ v1.0 + GGUF WeightSource abstraction
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)
add_library(ember_weights STATIC
    src/core/fitq.cpp
    src/core/gguf_weight_source.cpp
    src/core/safetensors.cpp
)
target_include_directories(ember_weights PUBLIC include)
target_link_libraries(ember_weights PUBLIC ember_core ember_tokenizer Threads::Threads)
target_compile_options(ember_weights PRIVATE ${EMBER_WARN_FLAGS})
target_compile_definitions(ember_weights PRIVATE _FILE_OFFSET_BITS=64)

# ---------------------------------------------------------------------------
# ember_state: paged token pool + per-slot state, Tier-G loader, PLE hashing
# (P1a items 3-5).
# ---------------------------------------------------------------------------
add_library(ember_state STATIC
    src/kv/kv_pool.cpp
    src/model/loader.cpp
    src/model/ngram_table.cpp
    src/model/ple_hash.cpp
)
target_link_libraries(ember_state PUBLIC ember_runtime ember_weights)
target_compile_options(ember_state PRIVATE ${EMBER_WARN_FLAGS})

# ---------------------------------------------------------------------------
# ember_dflash2: DFlash2 spec, unified Safetensors/FITQ loader & CPU selector
# ---------------------------------------------------------------------------
add_library(ember_dflash2 STATIC
    src/model/dflash2_weights.cpp
    src/model/dflash2_selector_cpu.cpp
)
target_include_directories(ember_dflash2 PUBLIC include)
target_link_libraries(ember_dflash2 PUBLIC ember_state ember_weights)
target_compile_options(ember_dflash2 PRIVATE ${EMBER_WARN_FLAGS})

# ---------------------------------------------------------------------------
# ember-inspect
# ---------------------------------------------------------------------------
add_executable(ember-inspect
    tools/ember-inspect/main.cpp
    tools/ember-inspect/placement.cpp
)
target_link_libraries(ember-inspect PRIVATE ember_core ember_weights)
target_compile_options(ember-inspect PRIVATE ${EMBER_WARN_FLAGS})
install(TARGETS ember-inspect RUNTIME DESTINATION bin)

# ---------------------------------------------------------------------------
# ember_hip_smoke: compiled for ALL 7 arches, built but NEVER run.
# ---------------------------------------------------------------------------
if(EMBER_ENABLE_HIP)
    add_executable(ember_hip_smoke src/hip/ember_hip_smoke.hip)
    set_source_files_properties(src/hip/ember_hip_smoke.hip PROPERTIES LANGUAGE HIP)
    target_compile_options(ember_hip_smoke PRIVATE -Wall -Wextra)
    # never added to CTest; it must not touch the GPU
endif()

# ---------------------------------------------------------------------------
# ember_hip: the P1a kernel library (item 5). Compiled for ALL 7 arches
# (the fat binary default); each kernel is self-contained (device helpers
# are header-only in src/hip/hip_common.h), so a plain static library
# needs no device link step. Host launchers throw on every HIP error.
# ---------------------------------------------------------------------------
if(EMBER_ENABLE_HIP)
    # Every src/hip/kernels_*.hip joins the library automatically.
    file(GLOB EMBER_HIP_KERNEL_SOURCES CONFIGURE_DEPENDS
        ${CMAKE_SOURCE_DIR}/src/hip/kernels_*.hip)
    list(SORT EMBER_HIP_KERNEL_SOURCES)
    add_library(ember_hip STATIC ${EMBER_HIP_KERNEL_SOURCES})
    set_source_files_properties(${EMBER_HIP_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
    target_include_directories(ember_hip PUBLIC include)
    target_compile_options(ember_hip PRIVATE -Wall -Wextra)
    target_link_libraries(ember_hip PUBLIC hip::host ember_runtime)
endif()

# EMBER_ENABLE_HIP_TESTS: OFF by default so plain `ctest` never touches the GPU.
# Enable it to register GPU kernel and parity tests in CTest.
option(EMBER_ENABLE_HIP_TESTS "Register the GPU kernel tests in CTest" OFF)

# ---------------------------------------------------------------------------
# Tests (CPU-only)
# ---------------------------------------------------------------------------
if(EMBER_BUILD_TESTS)
    enable_testing()

    set(EMBER_TEST_GGUF "" CACHE STRING
        "optional path to a real qwen4exp GGUF first shard for the header tests")

    # ---------------------------------------------------------------------------
    # Optional Python detection for oracle test vector generation
    # ---------------------------------------------------------------------------
    set(EMBER_RESOLVED_PYTHON "")
    if(EMBER_VENV_PYTHON AND EXISTS "${EMBER_VENV_PYTHON}")
        set(EMBER_RESOLVED_PYTHON "${EMBER_VENV_PYTHON}")
    else()
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_FOUND)
            set(EMBER_RESOLVED_PYTHON "${Python3_EXECUTABLE}")
        endif()
    endif()

    set(EMBER_HAVE_PY_GGUF FALSE)
    set(EMBER_HAVE_PY_TORCH FALSE)
    if(EMBER_RESOLVED_PYTHON)
        execute_process(
            COMMAND "${EMBER_RESOLVED_PYTHON}" -I -c "import gguf, numpy"
            RESULT_VARIABLE _rc_gguf
            OUTPUT_QUIET ERROR_QUIET)
        if(_rc_gguf EQUAL 0)
            set(EMBER_HAVE_PY_GGUF TRUE)
        endif()
        execute_process(
            COMMAND "${EMBER_RESOLVED_PYTHON}" -I -c "import torch, transformers"
            RESULT_VARIABLE _rc_torch
            OUTPUT_QUIET ERROR_QUIET)
        if(_rc_torch EQUAL 0)
            set(EMBER_HAVE_PY_TORCH TRUE)
        endif()
    endif()

    set(EMBER_TEST_CASES
        test_model_spec
        test_tensor_catalog
        test_gguf_synthetic
        test_runtime
        test_arena
        test_kv_pool
        test_loader
        test_ngram_table
        test_reset_control
    )
    if(EMBER_HAVE_PY_GGUF OR EXISTS "${CMAKE_BINARY_DIR}/vectors/manifest.json")
        list(APPEND EMBER_TEST_CASES test_quant)
    endif()
    if(EMBER_HAVE_PY_TORCH OR EXISTS "${CMAKE_BINARY_DIR}/vectors/ple_hash_golden.txt")
        list(APPEND EMBER_TEST_CASES test_ple_hash)
    endif()

    foreach(case IN LISTS EMBER_TEST_CASES)
        add_executable(${case} tests/cpu/${case}.cpp)
        target_link_libraries(${case} PRIVATE ember_state)
        target_compile_options(${case} PRIVATE ${EMBER_WARN_FLAGS})
        target_compile_definitions(${case} PRIVATE
            EMBER_TEST_VECTOR_DIR="${CMAKE_BINARY_DIR}/vectors")
        add_test(NAME ${case} COMMAND ${case})
    endforeach()

    # Phase 0/1 KV span-lease allocator (shared pool, claim/grow/release).
    add_executable(test_kv_lease tests/phase01/test_kv_lease.cpp)
    target_link_libraries(test_kv_lease PRIVATE ember_state)
    target_compile_options(test_kv_lease PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_kv_lease COMMAND test_kv_lease)

    # Phase 2 one-pool host allocator (segments, span_start, cold/bkey).
    add_executable(test_host_pool tests/phase02/test_host_pool.cpp)
    target_link_libraries(test_host_pool PRIVATE ember_state)
    target_compile_options(test_host_pool PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_host_pool COMMAND test_host_pool)

    # Phase 2b MTP mirror (two shared host pools in lockstep).
    add_executable(test_mtp_mirror tests/phase02b/test_mtp_mirror.cpp)
    target_link_libraries(test_mtp_mirror PRIVATE ember_state)
    target_compile_options(test_mtp_mirror PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_mtp_mirror COMMAND test_mtp_mirror)

    # CPU MoE dispatch kernels (pure host, no GPU required).
    add_executable(test_cpu_moe
        src/cpu/cpu_moe.cpp
        src/cpu/cpu_moe_fitq.cpp
        tests/cpu/test_cpu_moe.cpp
    )
    target_link_libraries(test_cpu_moe PRIVATE ember_weights ember_core)
    target_compile_options(test_cpu_moe PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_cpu_moe COMMAND test_cpu_moe)

    # dispatch-table parity: gemv/gemm/MoE tables + host mirror must agree
    add_test(NAME check_dispatch_tables
        COMMAND ${CMAKE_SOURCE_DIR}/scripts/check_dispatch_tables.sh ${CMAKE_SOURCE_DIR})

    add_executable(test_fitq
        tests/cpu/test_fitq.cpp
        src/cpu/cpu_moe_fitq.cpp
    )
    target_link_libraries(test_fitq PRIVATE ember_weights)
    target_compile_options(test_fitq PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_fitq COMMAND test_fitq)

    add_executable(test_dflash2_loader
        tests/cpu/test_dflash2_loader.cpp
    )
    target_link_libraries(test_dflash2_loader PRIVATE ember_dflash2)
    target_compile_options(test_dflash2_loader PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_dflash2_loader COMMAND test_dflash2_loader)

    # Pure HTTP trust-boundary helpers (ember-server); no socket, no GPU.
    add_executable(test_http_security
        tests/cpu/test_http_security.cpp
        src/server/http_security.cpp
    )
    target_link_libraries(test_http_security PRIVATE ember_core)
    target_compile_options(test_http_security PRIVATE ${EMBER_WARN_FLAGS})
    add_test(NAME test_http_security COMMAND test_http_security)

    # real-header test: skipped with a clear message when the file is absent
    if(EMBER_TEST_GGUF)
        add_executable(test_gguf_real tests/cpu/test_gguf_real.cpp)
        target_link_libraries(test_gguf_real PRIVATE ember_core)
        target_compile_options(test_gguf_real PRIVATE ${EMBER_WARN_FLAGS})
        target_compile_definitions(test_gguf_real PRIVATE EMBER_TEST_GGUF="${EMBER_TEST_GGUF}")
        add_test(NAME test_gguf_real COMMAND test_gguf_real)
    endif()

    if(EMBER_HAVE_PY_GGUF)
        add_test(NAME gen_dequant_vectors
            COMMAND ${CMAKE_COMMAND}
                -DPYTHON_EXE=${EMBER_RESOLVED_PYTHON}
                -DSCRIPT=${CMAKE_SOURCE_DIR}/tests/vectors/gen_dequant_vectors.py
                -DOUTPUT_DIR=${CMAKE_BINARY_DIR}/vectors
                -P ${CMAKE_SOURCE_DIR}/cmake/RunGenVectors.cmake)
        set_tests_properties(gen_dequant_vectors PROPERTIES FIXTURES_SETUP VECTORS)
        set_tests_properties(test_quant PROPERTIES FIXTURES_REQUIRED VECTORS)
    elseif(TARGET test_quant)
        message(STATUS "ember: using pre-generated dequant vectors in ${CMAKE_BINARY_DIR}/vectors")
    else()
        message(STATUS "ember: Python gguf package not found; skipping gen_dequant_vectors/test_quant")
    endif()

    if(EMBER_HAVE_PY_TORCH)
        add_test(NAME gen_ple_hash_golden
            COMMAND ${EMBER_RESOLVED_PYTHON} -I
                ${CMAKE_SOURCE_DIR}/tests/cpu/gen_ple_hash_golden.py
                --out ${CMAKE_BINARY_DIR}/vectors)
        set_tests_properties(gen_ple_hash_golden PROPERTIES FIXTURES_SETUP PLEHASH)
        set_tests_properties(test_ple_hash PROPERTIES FIXTURES_REQUIRED PLEHASH)
    elseif(TARGET test_ple_hash)
        message(STATUS "ember: using pre-generated PLE hash golden in ${CMAKE_BINARY_DIR}/vectors")
    else()
        message(STATUS "ember: Python torch/transformers not found; skipping gen_ple_hash_golden/test_ple_hash")
    endif()

    # GPU kernel tests: every kernel vs its CPU reference + a determinism
    # repeat + the runtime on the real device. The binary is built whenever
    # HIP is on; CTest registration stays behind EMBER_ENABLE_HIP_TESTS so a
    # plain `ctest` never touches the GPU.
    if(EMBER_ENABLE_HIP)
        add_executable(test_hip_kernels tests/hip/test_kernels.cpp)
        target_link_libraries(test_hip_kernels PRIVATE ember_hip ember_state)
        target_compile_options(test_hip_kernels PRIVATE ${EMBER_WARN_FLAGS})
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_hip_kernels COMMAND test_hip_kernels)
            set_tests_properties(test_hip_kernels PROPERTIES TIMEOUT 600)
        endif()
        # Every other tests/hip/test_*.cpp becomes its own GPU test binary automatically.
        file(GLOB EMBER_HIP_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/hip/test_*.cpp)
        list(SORT EMBER_HIP_TEST_SOURCES)
        foreach(src IN LISTS EMBER_HIP_TEST_SOURCES)
            get_filename_component(tname ${src} NAME_WE)
            if(NOT tname STREQUAL "test_kernels")
                set(tname "hip_${tname}")
                add_executable(${tname} ${src})
                target_link_libraries(${tname} PRIVATE ember_hip ember_state ember_dflash2)
                target_compile_options(${tname} PRIVATE ${EMBER_WARN_FLAGS})
                target_compile_definitions(${tname} PRIVATE
                    EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                    EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
                    EMBER_VENV_PYTHON="${EMBER_RESOLVED_PYTHON}"
                )
                if(EMBER_ENABLE_HIP_TESTS)
                    add_test(NAME ${tname} COMMAND ${tname})
                    set_tests_properties(${tname} PROPERTIES TIMEOUT 600)
                endif()
            endif()
        endforeach()
    endif()
endif()

# Per-module CMake fragments.
include(${CMAKE_SOURCE_DIR}/cmake/tokenizer.cmake OPTIONAL)
include(${CMAKE_SOURCE_DIR}/cmake/engine.cmake OPTIONAL)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
message(STATUS "ember: C++20, CPU core + ember-inspect always built")
message(STATUS "ember: HIP ${EMBER_ENABLE_HIP}" " (targets: ${EMBER_GPU_TARGETS})")
if(EMBER_ENABLE_HIP)
    message(STATUS "ember: WebP vision inputs ${EMBER_HAVE_WEBP}")
endif()
if(EMBER_ENABLE_HIP)
    message(STATUS "ember: ember_hip kernel library ON; GPU tests ${EMBER_ENABLE_HIP_TESTS} (OFF keeps ctest off the GPU)")
endif()
if(EMBER_BUILD_TESTS)
    message(STATUS "ember: tests on (version ${EMBER_VERSION_STRING}+${EMBER_GIT_SHA}, python: ${EMBER_RESOLVED_PYTHON})")
endif()
