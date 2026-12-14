# A program's class named as one of the default library's (#1417): with the real default library, each of
# library_class_names/{generic_class,exported_class,declared_class}.ts is refused with the dedicated error, and
# namespaced_classes.ts (the same names in a namespace of the program's) runs and prints ALL DONE. With no default
# library built the test reports SKIPPED.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(saved_default_lib_path "$ENV{DEFAULT_LIB_PATH}")
set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")
set(ENV{DEFAULT_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib -mm=gc
    OUTPUT_VARIABLE default_lib_subdir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR default_lib_subdir STREQUAL "")
    message(FATAL_ERROR "tslang --print-default-lib-dir=lib: exit ${status}")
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
        message(FATAL_ERROR "no default library built in ${default_lib_subdir} under DEFAULT_LIB_PATH='${saved_default_lib_path}'")
    endif()
    message("SKIPPED: no default library built (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
    return()
endif()

set(paths "--default-lib-path=${default_lib}" "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
          "--gc-lib-path=${GC_LIB}")

foreach(case "generic_class:TypedArray" "exported_class:Map" "declared_class:ErrorEvent")
    string(REPLACE ":" ";" parts "${case}")
    list(GET parts 0 file)
    list(GET parts 1 name)
    execute_process(COMMAND "${TSLANG}" --emit=mlir -mm=gc ${paths} "${SOURCE_DIR}/${file}.ts" -o -
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(status EQUAL 0 OR NOT "${err}" MATCHES "class '${name}' is a class of the default library"
       OR "${out}${err}" MATCHES "Stack dump|Assertion failed|has more parameters|no constructor of")
        message(FATAL_ERROR "${file}.ts: expected the default-library class name error, got exit ${status}\n${err}")
    endif()
endforeach()

set(exe "${WORK_DIR}/namespaced_classes.exe")
execute_process(COMMAND "${TSLANG}" --emit=exe -mm=gc ${paths} "${SOURCE_DIR}/namespaced_classes.ts" -o "${exe}"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:|Stack dump")
    message(FATAL_ERROR "namespaced_classes.ts: compile exit ${status}\n${out}${err}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} -E env "PATH=${default_lib}/${default_lib_subdir};$ENV{PATH}" "${exe}"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "3 2 7" OR NOT "${out}" MATCHES "ALL DONE")
    message(FATAL_ERROR "namespaced_classes: run exit ${status}\n${out}${err}")
endif()
message(STATUS "library class names: 3 refused, 1 ran")
