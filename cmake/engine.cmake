# End-to-end decode engine, CLI, server, and parity tests.
# Included from top-level CMakeLists.txt via include(... OPTIONAL).

if(EMBER_ENABLE_HIP)
    add_library(ember_engine STATIC
        ${CMAKE_CURRENT_LIST_DIR}/../src/cpu/cpu_moe.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/cpu/cpu_moe_fitq.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/expert_cache.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/prefix_cache.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/server/scheduler.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/sync_backend.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine_weights.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine_hip.hip
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/vision/vision_encoder.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/vision/vision_cpu.cpp
    )
    set_source_files_properties(
        ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine_hip.hip
        PROPERTIES LANGUAGE HIP
    )
    target_include_directories(ember_engine
        PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include
    )
    target_link_libraries(ember_engine PUBLIC ember_hip ember_state ember_weights ember_dflash2)
    if(EMBER_HAVE_WEBP)
        target_link_libraries(ember_engine PRIVATE ember_webp)
        set_source_files_properties(
            ${CMAKE_CURRENT_LIST_DIR}/../src/vision/vision_encoder.cpp
            PROPERTIES COMPILE_DEFINITIONS "EMBER_HAVE_WEBP=1"
        )
    endif()
    if(DEFINED EMBER_WARN_FLAGS)
        set_source_files_properties(
            ${CMAKE_CURRENT_LIST_DIR}/../src/cpu/cpu_moe.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/cpu/cpu_moe_fitq.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/model/expert_cache.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/model/prefix_cache.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/server/scheduler.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/model/sync_backend.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine_weights.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/vision/vision_encoder.cpp
            ${CMAKE_CURRENT_LIST_DIR}/../src/vision/vision_cpu.cpp
            PROPERTIES COMPILE_OPTIONS "${EMBER_WARN_FLAGS}"
        )
        set_source_files_properties(
            ${CMAKE_CURRENT_LIST_DIR}/../src/model/engine_hip.hip
            PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra"
        )
    endif()

    add_executable(ember-cli
        ${CMAKE_CURRENT_LIST_DIR}/../tools/ember-cli/main.cpp
    )
    target_link_libraries(ember-cli PRIVATE ember_engine ember_tokenizer)
    if(DEFINED EMBER_WARN_FLAGS)
        target_compile_options(ember-cli PRIVATE ${EMBER_WARN_FLAGS})
    endif()
    install(TARGETS ember-cli RUNTIME DESTINATION bin)

    add_executable(ember-server
        ${CMAKE_CURRENT_LIST_DIR}/../tools/ember-server/main.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/server/http_security.cpp
    )
    target_link_libraries(ember-server PRIVATE ember_engine ember_tokenizer)
    if(DEFINED EMBER_WARN_FLAGS)
        target_compile_options(ember-server PRIVATE ${EMBER_WARN_FLAGS})
    endif()
    install(TARGETS ember-server RUNTIME DESTINATION bin)

    if(EMBER_BUILD_TESTS)
        # Host cold-expert anonymous store + budget tests (links ember_engine; touches no GPU).
        add_executable(test_host_cold_store
            ${CMAKE_CURRENT_LIST_DIR}/../tests/phase03/test_host_cold_store.cpp
        )
        target_link_libraries(test_host_cold_store PRIVATE ember_engine)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_host_cold_store PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        add_test(NAME test_host_cold_store COMMAND test_host_cold_store)

        add_executable(test_engine
            ${CMAKE_CURRENT_LIST_DIR}/../tests/parity/test_engine.cpp
        )
        target_link_libraries(test_engine PRIVATE ember_engine ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_engine PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(test_engine PRIVATE
            EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
            EMBER_VENV_PYTHON="${EMBER_RESOLVED_PYTHON}"
        )
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_engine COMMAND test_engine)
            set_tests_properties(test_engine PROPERTIES TIMEOUT 600)
        endif()

        add_executable(test_mtp
            ${CMAKE_CURRENT_LIST_DIR}/../tests/parity/test_mtp.cpp
        )
        target_link_libraries(test_mtp PRIVATE ember_engine ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_mtp PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(test_mtp PRIVATE
            EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
        )
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_mtp COMMAND test_mtp)
            set_tests_properties(test_mtp PROPERTIES TIMEOUT 600)
        endif()

        add_executable(test_prefix_cache
            ${CMAKE_CURRENT_LIST_DIR}/../tests/parity/test_prefix_cache.cpp
        )
        target_link_libraries(test_prefix_cache PRIVATE ember_engine ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_prefix_cache PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(test_prefix_cache PRIVATE
            EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
            EMBER_VENV_PYTHON="${EMBER_RESOLVED_PYTHON}"
        )
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_prefix_cache COMMAND test_prefix_cache)
            set_tests_properties(test_prefix_cache PROPERTIES TIMEOUT 600)
        endif()

        add_executable(test_scheduler
            ${CMAKE_CURRENT_LIST_DIR}/../tests/parity/test_scheduler.cpp
        )
        target_link_libraries(test_scheduler PRIVATE ember_engine ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_scheduler PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(test_scheduler PRIVATE
            EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
            EMBER_VENV_PYTHON="${EMBER_RESOLVED_PYTHON}"
        )
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_scheduler COMMAND test_scheduler)
            set_tests_properties(test_scheduler PROPERTIES TIMEOUT 600)
        endif()

        add_executable(test_vision
            ${CMAKE_CURRENT_LIST_DIR}/../tests/parity/test_vision.cpp
        )
        target_link_libraries(test_vision PRIVATE ember_engine ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_vision PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(test_vision PRIVATE
            EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
            EMBER_VENV_PYTHON="${EMBER_RESOLVED_PYTHON}"
        )
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_vision COMMAND test_vision)
            set_tests_properties(test_vision PROPERTIES TIMEOUT 600)
        endif()

        add_executable(test_dflash2_engine
            ${CMAKE_CURRENT_LIST_DIR}/../tests/parity/test_dflash2_engine.cpp
        )
        target_link_libraries(test_dflash2_engine PRIVATE ember_engine ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(test_dflash2_engine PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(test_dflash2_engine PRIVATE
            EMBER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
            EMBER_BINARY_DIR="${CMAKE_BINARY_DIR}"
            EMBER_VENV_PYTHON="${EMBER_RESOLVED_PYTHON}"
        )
        if(EMBER_ENABLE_HIP_TESTS)
            add_test(NAME test_dflash2_engine COMMAND test_dflash2_engine)
            set_tests_properties(test_dflash2_engine PROPERTIES TIMEOUT 600)
        endif()
    endif()
endif()
