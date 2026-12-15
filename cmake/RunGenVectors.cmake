# CMake script test: run the dequant vector generator with the pinned venv.
# Invoked from CMakeLists.txt as an add_test() so ctest manages it as a
# FIXTURES_SETUP dependency of test_quant.
if(NOT DEFINED PYTHON_EXE OR NOT DEFINED SCRIPT OR NOT DEFINED OUTPUT_DIR)
    message(FATAL_ERROR "RunGenVectors.cmake requires -DPYTHON_EXE= -DSCRIPT= -DOUTPUT_DIR=")
endif()

if(NOT EXISTS "${PYTHON_EXE}")
    message(FATAL_ERROR "python '${PYTHON_EXE}' not found (EMBER_VENV_PYTHON)")
endif()

execute_process(
    COMMAND "${PYTHON_EXE}" -I "${SCRIPT}" --out "${OUTPUT_DIR}"
    RESULT_VARIABLE rc
)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "vector generation failed with exit code ${rc}")
endif()
if(NOT EXISTS "${OUTPUT_DIR}/manifest.json")
    message(FATAL_ERROR "vector generation did not write ${OUTPUT_DIR}/manifest.json")
endif()
message(STATUS "dequant vectors generated in ${OUTPUT_DIR}")
