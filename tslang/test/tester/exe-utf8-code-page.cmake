# #2483: a program `tslang --emit=exe` makes has UTF-8 as its code page on Windows (its manifest asks for it), so
# `main`'s argv and the paths the C runtime opens are UTF-8, as the program's strings are.
#
# This drives `tslang --emit=exe` itself; test-runner links its programs on its own, without the manifest.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB GC_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# "ä ж日": a letter of code page 1252, one of 1251 and one of 932
string(ASCII 195 164 32 208 182 230 151 165 argument)

set(failures "")
foreach(model gc rc none own)
    foreach(test 00utf8_code_page 00utf8_argv)
        set(exe "${WORK_DIR}/${test}.${model}.exe")
        execute_process(
            COMMAND "${TSLANG}" --emit=exe --no-default-lib -mm=${model}
                    "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "--gc-lib-path=${GC_LIB}"
                    "${TESTS_DIR}/${test}.ts" -o=${exe}
            WORKING_DIRECTORY "${WORK_DIR}"
            OUTPUT_VARIABLE out
            ERROR_VARIABLE err
            RESULT_VARIABLE status)
        if(NOT status EQUAL 0)
            string(APPEND failures "\n  -mm=${model} ${test}: --emit=exe: exit ${status}: ${out}${err}")
            continue()
        endif()

        set(arguments)
        if(test STREQUAL "00utf8_argv")
            set(arguments "${argument}")
        endif()

        execute_process(COMMAND "${exe}" ${arguments} WORKING_DIRECTORY "${WORK_DIR}" OUTPUT_VARIABLE out
                        ERROR_VARIABLE err RESULT_VARIABLE status)
        if(NOT status EQUAL 0 OR NOT out MATCHES "done\\.")
            string(APPEND failures "\n  -mm=${model} ${test}: the program: exit ${status}: ${out}${err}")
        endif()
    endforeach()
endforeach()

if(failures)
    message(FATAL_ERROR "exe-utf8-code-page:${failures}")
endif()
