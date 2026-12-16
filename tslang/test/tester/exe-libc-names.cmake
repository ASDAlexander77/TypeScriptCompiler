# #1561: `tslang --emit=exe` of a program whose functions are named as libc's (`read`, `write`, `open`, `close`), built
# without optimization. They took libc's place in the Linux executable, and the collector, which calls `read` before
# main, crashed it there. Private to the program, they are internal.
#
# This drives `tslang --emit=exe` itself; test-runner compiles every file to an object, whose functions stay external.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB GC_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(failures "")
foreach(model gc rc)
    foreach(opt "--opt_level=0;--di" "--opt")
        string(REGEX REPLACE "[^a-z0-9]" "" opt_name "${opt}")
        set(exe "${WORK_DIR}/libc_names.${model}.${opt_name}.exe")
        execute_process(
            COMMAND "${TSLANG}" --emit=exe --no-default-lib -mm=${model} ${opt} --relocation-model=pic
                    "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "--gc-lib-path=${GC_LIB}"
                    "${TESTS_DIR}/00libc_names.ts" -o=${exe}
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        if(NOT status EQUAL 0)
            string(APPEND failures "\n  -mm=${model} ${opt}: --emit=exe: exit ${status}: ${out}${err}")
            continue()
        endif()

        execute_process(COMMAND "${exe}" WORKING_DIRECTORY "${WORK_DIR}" OUTPUT_VARIABLE out ERROR_VARIABLE err
                        RESULT_VARIABLE status)
        if(NOT status EQUAL 0 OR NOT out MATCHES "done\\.")
            string(APPEND failures "\n  -mm=${model} ${opt}: the program: exit ${status}: ${out}${err}")
        endif()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "exe-libc-names:${failures}")
endif()
