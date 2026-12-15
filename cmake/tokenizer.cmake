# Tokenizer and chat formatting targets (P1t).
# Included from top-level CMakeLists.txt via include(... OPTIONAL).

add_library(ember_tokenizer STATIC
    ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/tokenizer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/chat.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/unicode_nfc.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/unicode_nfc_data.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/third_party/llama_unicode/unicode.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/third_party/llama_unicode/unicode-data.cpp
)
target_include_directories(ember_tokenizer
    PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer
)
target_link_libraries(ember_tokenizer PUBLIC ember_core)
if(DEFINED EMBER_WARN_FLAGS)
    set_source_files_properties(
        ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/tokenizer.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/chat.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/unicode_nfc.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../src/tokenizer/unicode_nfc_data.cpp
        PROPERTIES COMPILE_OPTIONS "${EMBER_WARN_FLAGS}"
    )
endif()

if(EMBER_BUILD_TESTS)
    foreach(tcase IN ITEMS test_tokenizer test_chat)
        add_executable(${tcase}
            ${CMAKE_CURRENT_LIST_DIR}/../tests/cpu/${tcase}.cpp
        )
        target_link_libraries(${tcase} PRIVATE ember_tokenizer)
        if(DEFINED EMBER_WARN_FLAGS)
            target_compile_options(${tcase} PRIVATE ${EMBER_WARN_FLAGS})
        endif()
        target_compile_definitions(${tcase} PRIVATE
            EMBER_TEST_VECTOR_DIR="${CMAKE_BINARY_DIR}/vectors"
        )
        if(EMBER_TEST_GGUF)
            target_compile_definitions(${tcase} PRIVATE
                EMBER_TEST_GGUF="${EMBER_TEST_GGUF}"
            )
        endif()
        add_test(NAME ${tcase} COMMAND ${tcase})
    endforeach()

    set(EMBER_HF_DIR "$ENV{EMBER_HF_DIR}"
        CACHE PATH "Optional HuggingFace tokenizer dir containing tokenizer.json for oracle vector generation")

    set(_tok_py_ok FALSE)
    if(DEFINED EMBER_RESOLVED_PYTHON AND EXISTS "${EMBER_RESOLVED_PYTHON}")
        execute_process(
            COMMAND "${EMBER_RESOLVED_PYTHON}" -I -c "import tiktoken, tokenizers, transformers"
            RESULT_VARIABLE _rc_tokpy
            OUTPUT_QUIET ERROR_QUIET)
        if(_rc_tokpy EQUAL 0)
            set(_tok_py_ok TRUE)
        endif()
    endif()

    if(_tok_py_ok AND EMBER_HF_DIR AND EXISTS "${EMBER_HF_DIR}/tokenizer.json")
        add_test(NAME gen_tokenizer_vectors
            COMMAND ${EMBER_RESOLVED_PYTHON} -I
                ${CMAKE_CURRENT_LIST_DIR}/../tests/tokenizer/gen_tokenizer_vectors.py
                --hf-dir "${EMBER_HF_DIR}"
                --out ${CMAKE_BINARY_DIR}/vectors)
        set_tests_properties(gen_tokenizer_vectors PROPERTIES FIXTURES_SETUP TOKVEC)
        set_tests_properties(test_tokenizer PROPERTIES FIXTURES_REQUIRED TOKVEC)

        add_test(NAME gen_chat_vectors
            COMMAND ${EMBER_RESOLVED_PYTHON} -I
                ${CMAKE_CURRENT_LIST_DIR}/../tests/tokenizer/gen_chat_vectors.py
                --hf-dir "${EMBER_HF_DIR}"
                --out ${CMAKE_BINARY_DIR}/vectors)
        set_tests_properties(gen_chat_vectors PROPERTIES FIXTURES_SETUP CHATVEC)
        set_tests_properties(test_chat PROPERTIES FIXTURES_REQUIRED CHATVEC)
    endif()
endif()
