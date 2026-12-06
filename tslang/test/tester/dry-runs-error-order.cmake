# dry-runs/dry_runs_error_order.ts: with the bodies of functions whose return types are declared no longer generated
# by the discovery pass (cheap dry runs 1a-ii), each error in them is reported by the real pass, in source order:
# the one the discovery pass used to stop at (and the only one it reported) keeps its text and place.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

execute_process(COMMAND "${TSLANG}" --emit=jit --jit-cache=false --no-default-lib "${SOURCE_DIR}/dry_runs_error_order.ts"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)

set(output "${out}${err}")
set(expected
    "dry_runs_error_order[.]ts:8:23: error: type '1' is not assignable to type 'string'"
    "dry_runs_error_order[.]ts:17:12: error: Expected 2 arguments, but got 1[.]"
    "dry_runs_error_order[.]ts:20:22: error: type '\"late\"' is not assignable to type 'number'")
set(rest "${output}")
foreach(line IN LISTS expected)
    string(REGEX MATCH "${line}.*" found "${rest}")
    if(NOT found)
        message(FATAL_ERROR "dry_runs_error_order.ts: missing, or out of order: ${line}\n${output}")
    endif()
    string(REGEX REPLACE "^${line}" "" rest "${found}")
endforeach()
if(status EQUAL 0 OR output MATCHES "Stack dump|Assertion failed")
    message(FATAL_ERROR "dry_runs_error_order.ts: exit ${status}\n${output}")
endif()
