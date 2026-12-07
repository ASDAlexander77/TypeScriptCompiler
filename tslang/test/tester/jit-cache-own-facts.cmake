# TSLANG 259: a program run under -mm=own from an empty JIT cache, whose module is compiled beside it - generated from
# its source while the program compiles, with no facts of what its functions destroy. The program's file is compiled
# again once the module's object and its declarations are there, and runs. Then again from the cache it filled.
#
# TSLANG, SOURCE (the program), WORK_DIR (the cache, emptied first), EXPECTED (its output).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE WORK_DIR EXPECTED)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

foreach(run cold warm)
    execute_process(COMMAND "${TSLANG}" --emit=jit -mm=own --own-fallback=error --no-default-lib
                            "--jit-cache-dir=${WORK_DIR}" "${SOURCE}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(STRIP "${out}" out)
    if(NOT status EQUAL 0 OR NOT out STREQUAL EXPECTED)
        message(FATAL_ERROR "${run} run: expected '${EXPECTED}': exit ${status}\n${out}\n${err}")
    endif()

    # nothing printed: the first compile's errors were held, not said
    if(NOT err STREQUAL "")
        message(FATAL_ERROR "${run} run: expected nothing on stderr, got:\n${err}")
    endif()
endforeach()
