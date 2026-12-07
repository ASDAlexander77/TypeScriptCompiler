# dry-runs/dry_runs_helper_locations.ts: with source locations kept by file, text and position (cheap dry runs 1c),
# an error of this file is still reported at its own line and column beside the compiler's own helper code.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

execute_process(COMMAND "${TSLANG}" --emit=jit --jit-cache=false "${SOURCE_DIR}/dry_runs_helper_locations.ts"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)

set(output "${out}${err}")
if(status EQUAL 0 OR output MATCHES "<tslang>"
   OR NOT output MATCHES "dry_runs_helper_locations[.]ts:15:27: error: type '7' is not assignable to type 'string'")
    message(FATAL_ERROR "dry_runs_helper_locations.ts: exit ${status}\n${output}")
endif()
