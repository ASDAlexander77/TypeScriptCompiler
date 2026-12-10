# The compiles of a JIT cache run share their parses (MLIRGenImpl::parseSourceText): a cold run compiles each file on
# its own, each with its imports from source, and parsed them all again in every compile. pool_main.ts imports pool_a.ts
# and pool_b.ts, which both import pool_c.ts: four compiles, four files. With the parses shared, the compiles take the
# files parsed (parsesReused) - the run's first read of the program parsed them, which prints no mlirgen-stats line -
# and parse none themselves (filesParsed summed over their lines: 0); with TSLANG_NO_PARSE_POOL=1, as before, they
# parse every file again, 9 in all. The program's output is the same either way.
# One job, so the compiles do not overlap: two at once each parse a file neither has given back.
#
# The sources are copied into the working directory. -mm=none and --no-default-lib keep the run to the compiler.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

function(run result parsed reused)
    file(REMOVE_RECURSE "${WORK_DIR}")
    file(MAKE_DIRECTORY "${WORK_DIR}")
    file(COPY "${SOURCE_DIR}/" DESTINATION "${WORK_DIR}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1 ${ARGN}
                            "${TSLANG}" --emit=jit -mm=none --no-default-lib --jit-jobs=1
                            "--jit-cache-dir=${WORK_DIR}/cache" pool_main.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(output "${out}${err}")
    if(NOT status EQUAL 0 OR NOT output MATCHES "pool 53" OR output MATCHES "error:")
        message(FATAL_ERROR "pool_main.ts (${ARGN}): exit ${status}\n${output}")
    endif()

    string(REGEX MATCHALL "mlirgen-stats:[^\n]*" lines "${output}")
    set(parsedSum 0)
    set(reusedSum 0)
    foreach(line IN LISTS lines)
        if(line MATCHES "filesParsed=([0-9]+)")
            math(EXPR parsedSum "${parsedSum} + ${CMAKE_MATCH_1}")
        endif()
        if(line MATCHES "parsesReused=([0-9]+)")
            math(EXPR reusedSum "${reusedSum} + ${CMAKE_MATCH_1}")
        endif()
    endforeach()
    list(LENGTH lines compiles)
    if(NOT compiles EQUAL 4)
        message(FATAL_ERROR "expected four compiles (four mlirgen-stats lines), got ${compiles}:\n${output}")
    endif()

    set(${result} "${output}" PARENT_SCOPE)
    set(${parsed} ${parsedSum} PARENT_SCOPE)
    set(${reused} ${reusedSum} PARENT_SCOPE)
endfunction()

run(pooled parsed reused)
if(NOT parsed EQUAL 0 OR NOT reused EQUAL 9)
    message(FATAL_ERROR "shared parses: filesParsed ${parsed} (expected 0), parsesReused ${reused} (expected 9):\n${pooled}")
endif()

run(unpooled parsedAlone reusedAlone TSLANG_NO_PARSE_POOL=1)
if(NOT parsedAlone EQUAL 9 OR NOT reusedAlone EQUAL 0)
    message(FATAL_ERROR "TSLANG_NO_PARSE_POOL=1: filesParsed ${parsedAlone} (expected 9), parsesReused ${reusedAlone} (expected 0):\n${unpooled}")
endif()

message(STATUS "parse-pool: ${parsed} files parsed, ${reused} parses reused (${parsedAlone} parsed without the pool)")
