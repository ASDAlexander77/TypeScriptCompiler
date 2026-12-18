# template-strings/any_call_after_tag.ts, compiled again and again: a compile failed now and then with bad_alloc, as
# where the heap put an array decided it (about one in four on Windows), so one compile proves little. 24 in a row pass
# by chance about once in a thousand runs without the fix.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

foreach(run RANGE 1 24)
    execute_process(COMMAND "${TSLANG}" --emit=mlir -mm=rc --no-default-lib "${SOURCE_DIR}/any_call_after_tag.ts"
        OUTPUT_QUIET
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "any_call_after_tag.ts, compile ${run} of 24: exit ${status}\n${err}")
    endif()
endforeach()
