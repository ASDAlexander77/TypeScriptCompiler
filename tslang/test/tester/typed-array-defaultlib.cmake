# Typed arrays with the real default library:
# - 00float16_array_jit.ts in every memory model, under the JIT without TypeScriptRuntime passed in (--shared-libs)
#   and unoptimized: the f16 conversions LLVM calls (__truncdfhf2, ...) are found though the JIT loads
#   TypeScriptRuntime for gc alone. It must print "done.".
# - TSLANG_ISSUES 267: under -mm=own, obj-only/own_exported_typed_array.ts (a module exporting functions that take
#   typed arrays) compiles to an object and to IR: the library's typed-array methods that return `this` say so.
# A model whose default library has not been built is skipped; with none built at all the test reports SKIPPED.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTER_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(saved_default_lib_path "$ENV{DEFAULT_LIB_PATH}")
set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(ran 0)
foreach(mm gc rc none own)
    execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib -mm=${mm}
        OUTPUT_VARIABLE default_lib_subdir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR default_lib_subdir STREQUAL "")
        message(FATAL_ERROR "tslang --print-default-lib-dir=lib -mm=${mm}: exit ${status}")
    endif()

    set(default_lib "")
    foreach(candidate "${saved_default_lib_path}" ${DEFAULT_LIB_CANDIDATES})
        if(NOT candidate STREQUAL "" AND IS_DIRECTORY "${candidate}/${default_lib_subdir}")
            set(default_lib "${candidate}")
            break()
        endif()
    endforeach()

    if(default_lib STREQUAL "")
        if("$ENV{TSLANG_REQUIRE_DEFAULT_LIB}" STREQUAL "1")
            message(FATAL_ERROR "no ${mm} default library built in ${default_lib_subdir} under DEFAULT_LIB_PATH='${saved_default_lib_path}'")
        endif()
        message(STATUS "-mm=${mm}: no default library built in ${default_lib_subdir}, skipped")
        continue()
    endif()

    set(ENV{DEFAULT_LIB_PATH} "")
    set(paths "--default-lib-path=${default_lib}" "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
        "--gc-lib-path=${GC_LIB}")

    execute_process(COMMAND ${CMAKE_COMMAND} -E env "PATH=${default_lib}/${default_lib_subdir};$ENV{PATH}"
            "${TSLANG}" --emit=jit --jit-cache=false -mm=${mm} ${paths} "${TESTER_DIR}/tests/00float16_array_jit.ts"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "done\\." OR "${out}${err}" MATCHES "error:|Stack dump")
        message(FATAL_ERROR "00float16_array_jit.ts -mm=${mm}: JIT exit ${status}\n${out}${err}")
    endif()
    math(EXPR ran "${ran} + 1")

    if(mm STREQUAL "own")
        foreach(emit obj llvm)
            execute_process(COMMAND "${TSLANG}" --emit=${emit} -mm=own ${paths}
                    "${TESTER_DIR}/obj-only/own_exported_typed_array.ts" -o "${WORK_DIR}/own_exported_typed_array.${emit}"
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                RESULT_VARIABLE status)
            if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:|Stack dump")
                message(FATAL_ERROR "own_exported_typed_array.ts -mm=own --emit=${emit}: exit ${status}\n${out}${err}")
            endif()
            math(EXPR ran "${ran} + 1")
        endforeach()
    endif()
endforeach()

if(ran EQUAL 0)
    message("SKIPPED: no default library built (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
    return()
endif()

message(STATUS "${ran} typed-array builds ran")
