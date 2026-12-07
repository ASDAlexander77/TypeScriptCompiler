# A module the JIT cache declares from its object's declarations is declared once, before the discovery pass, for both
# passes (cheap dry runs phase 2 B, predeclareCachedImports):
# 1. The first run compiles predeclare_main.ts and predeclare_module.ts.
# 2. predeclare_main.ts changes: the module is declared from its declarations - a class with a field of a generic
#    class's specialization, an interface, an exported global, an enum, a generic function - and the program prints the
#    same. TSLANG_MLIRGEN_STATS=1 counts the modules declared by pass (discovery/real): 0/1, where each pass
#    declaring its own was 1/1.
#
# The sources are copied into the working directory. -mm=none and --no-default-lib keep the run to the compiler alone.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(COPY "${SOURCE_DIR}/predeclare_main.ts" "${SOURCE_DIR}/predeclare_module.ts" DESTINATION "${WORK_DIR}")

set(expected "counts 5 2\ncreated 1\nname x\ncolor 1 first 3")

# run(<output variable>) - fails the test unless the program runs and prints what is expected
function(run result)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1
                            "${TSLANG}" --emit=jit -mm=none --no-default-lib predeclare_main.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(REGEX REPLACE "\r" "" out "${out}")
    string(REGEX REPLACE "mlirgen-stats:[^\n]*\n?" "" printed "${out}")
    string(STRIP "${printed}" printed)
    if(NOT status EQUAL 0 OR NOT printed STREQUAL expected OR "${out}${err}" MATCHES "error:")
        message(FATAL_ERROR "expected '${expected}': exit ${status}\n${out}\n${err}")
    endif()
    set(${result} "${out}${err}" PARENT_SCOPE)
endfunction()

run(first)

file(APPEND "${WORK_DIR}/predeclare_main.ts" "// edited\n")

run(second)
if(NOT second MATCHES "declaredModules=([0-9]+)/([0-9]+)")
    message(FATAL_ERROR "the module was not declared from the cache's declarations:\n${second}")
endif()
if(NOT CMAKE_MATCH_1 EQUAL 0 OR NOT CMAKE_MATCH_2 EQUAL 1)
    message(FATAL_ERROR "expected the module declared once, for both passes (declaredModules=0/1):\n${second}")
endif()

message(STATUS "a module the cache declares is declared once for both passes")
