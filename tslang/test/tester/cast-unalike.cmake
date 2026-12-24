# #2437: a value given as a type it is not held as at all (a @value class as an int, an array as a class) is an error at its
# place. tests/cast_unalike_error.ts marks each such line `// error`; every one of them, and no other, has to be reported,
# and nothing may be left to the lowering's warning 20005.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(source "${TESTS_DIR}/cast_unalike_error.ts")
file(MAKE_DIRECTORY "${WORK_DIR}")

# (a `;` or a bracket in a line would split or join a CMake list)
file(READ "${source}" text)
string(REGEX REPLACE "[][;]" "_" text "${text}")
string(REPLACE "\n" ";" lines "${text}")
set(expected "")
set(number 0)
foreach(line IN LISTS lines)
    math(EXPR number "${number} + 1")
    if(line MATCHES "} // error")
        list(APPEND expected ${number})
    endif()
endforeach()

list(LENGTH expected count)
if(count LESS 40)
    message(FATAL_ERROR "only ${count} marked lines found in ${source}")
endif()

set(failures "")
foreach(model gc rc own none)
    execute_process(
        COMMAND "${TSLANG}" --emit=llvm --no-default-lib -mm=${model} "${source}" -o "${WORK_DIR}/cast_unalike.${model}.ll"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(all "${out}${err}")
    if(status EQUAL 0)
        string(APPEND failures "\n  -mm=${model}: compiled")
    endif()

    if(all MATCHES "tslang.20005.")
        string(APPEND failures "\n  -mm=${model}: a cast was left to the lowering (20005)")
    endif()

    string(REGEX MATCHALL "cast_unalike_error\\.ts:[0-9]+:[0-9]+: error: " places "${all}")
    set(reported "")
    foreach(place IN LISTS places)
        string(REGEX REPLACE ".*\\.ts:([0-9]+):.*" "\\1" place "${place}")
        list(APPEND reported ${place})
    endforeach()

    foreach(number IN LISTS expected)
        if(NOT number IN_LIST reported)
            string(APPEND failures "\n  -mm=${model}: no error at line ${number}")
        endif()
    endforeach()

    foreach(number IN LISTS reported)
        if(NOT number IN_LIST expected)
            string(APPEND failures "\n  -mm=${model}: an error at line ${number}, which has none")
        endif()
    endforeach()

    if(NOT all MATCHES "invalid cast from Frame to s32 .tslang.20364.")
        string(APPEND failures "\n  -mm=${model}: the @value class is not named")
    endif()
endforeach()

if(failures)
    message(FATAL_ERROR "cast-unalike:${failures}")
endif()
