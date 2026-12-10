# The JIT cache declares a cached module from its declarations; the files the module references
# (`/// <reference path>`) come from the top of its text only, not from parsing all of it.
#
# 1. The first run compiles refs_main.ts and refs_module.ts, which references refs_shape.d.ts.
# 2. refs_main.ts changes: it alone is compiled again, refs_module.ts declared from the cache.
#    TSLANG_MLIRGEN_STATS=1 counts the files parsed (or reused): refs_main.ts and refs_shape.d.ts, once each -
#    refs_module.ts's own text (which was parsed whole, twice) is not.
#
# The sources are copied into the working directory. -mm=none and --no-default-lib keep the run to
# the compiler alone.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(COPY "${SOURCE_DIR}/refs_main.ts" "${SOURCE_DIR}/refs_module.ts" "${SOURCE_DIR}/refs_shape.d.ts"
     DESTINATION "${WORK_DIR}")

function(run result)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1
                            "${TSLANG}" --emit=jit -mm=none --no-default-lib refs_main.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(STRIP "${out}" out)
    if(NOT status EQUAL 0 OR NOT out STREQUAL "7")
        message(FATAL_ERROR "expected '7': exit ${status}\n${out}\n${err}")
    endif()
    set(${result} "${err}" PARENT_SCOPE)
endfunction()

run(first)

file(APPEND "${WORK_DIR}/refs_main.ts" "// edited\n")
run(second)

string(REGEX MATCHALL "mlirgen-stats:[^\n]*" lines "${second}")
list(LENGTH lines count)
if(NOT count EQUAL 1)
    message(FATAL_ERROR "expected refs_main.ts alone compiled again (one mlirgen-stats line):\n${second}")
endif()
# (a file parsed, or taken parsed from another compile of the run: parsesReused)
if(NOT lines MATCHES "filesParsed=([0-9]+)")
    message(FATAL_ERROR "no filesParsed in:\n${second}")
endif()
set(parsed ${CMAKE_MATCH_1})
set(reused 0)
if(lines MATCHES "parsesReused=([0-9]+)")
    set(reused ${CMAKE_MATCH_1})
endif()
math(EXPR files "${parsed} + ${reused}")
if(NOT files EQUAL 2)
    message(FATAL_ERROR "files parsed ${parsed} + reused ${reused}, expected 2 (refs_main.ts, refs_shape.d.ts):\n${second}")
endif()

message(STATUS "a cached module's references are read from the top of its text")
