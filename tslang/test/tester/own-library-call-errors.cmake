# -mm=own: a library generic the program calls that makes a container the own rules refuse (#2025): the error is
# at the program's call, not at the library's line. And reduce/reduceRight of objects with no initial value (#2022), and
# Object.keys of an `any` (#2048: its own error alone, without "'Object' is a type here" before it), and JSON.stringify
# of an `any` (#2042). And a member read of a Shared<T> without `.value`: its own error alone, without "'Shared' is a
# type here" at its `new` (#2068). With no default library built the test reports SKIPPED.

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

execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib -mm=own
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

foreach(case "map_group_by:4:15: error: -mm=own: 'Map.groupBy' makes a 'Map' that holds 's32\\[\\]'.*use 'Object.groupBy'"
             "map_group_by_nested:3:27: error: -mm=own: 'Map.groupBy' makes a 'Map'"
             "reduce_objects_no_initial:4:15: error: -mm=own: 'reduce' with no initial value starts from an element of 'V\\[\\]'"
             "reduce_right_objects_no_initial:3:11: error: -mm=own: 'reduceRight' with no initial value"
             "reduce_returns_accumulator:4:111: error: -mm=own: this 'reduce' callback returns its accumulator 'acc'"
             "reduce_right_returns_accumulator_comma:3:52: error: -mm=own: this 'reduceRight' callback returns its accumulator 'acc'"
             "map_returns_element:4:34: error: -mm=own: this 'map' callback returns its element 'x'"
             "object_keys_any:3:11: error: 'for...in' or Object.keys of a value of type 'any' is not supported under -mm=own"
             "json_stringify_any:3:11: error: -mm=own: 'JSON.stringify' of a value of type 'any' is not supported"
             "json_stringify_any_array:3:11: error: -mm=own: 'JSON.stringify' of a value of type 'any\\[\\]' is not supported"
             "json_stringify_any_field:3:11: error: -mm=own: 'JSON.stringify' of a value of type"
             "filter_by_predicate:3:37: error: 'filter' would give an element of type 'Shape' a second owner"
             "shared_member_read_without_value:4:11: error: Can't resolve property 's' of type Shared<C>")
    string(FIND "${case}" ":" colon)
    string(SUBSTRING "${case}" 0 ${colon} file)
    math(EXPR colon "${colon} + 1")
    string(SUBSTRING "${case}" ${colon} -1 expected)
    execute_process(COMMAND "${TSLANG}" --emit=mlir -mm=own ${paths} "${SOURCE_DIR}/${file}.ts" -o -
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(status EQUAL 0 OR NOT "${err}" MATCHES "${file}[.]ts:${expected}"
       OR "${err}" MATCHES "lib[.]generics[.]ts|can't instantiate|Stack dump|Assertion failed|is a type here")
        message(FATAL_ERROR "${file}.ts: expected the error at the program's call, got exit ${status}\n${err}")
    endif()
endforeach()

# A Map (Set, any generic class) of values held differently is not given as another (#2382, an assertion): in every model
foreach(model gc rc own)
    execute_process(COMMAND "${TSLANG}" --emit=mlir -mm=${model} ${paths} "${SOURCE_DIR}/map_of_optional_as_map.ts" -o -
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(status EQUAL 0 OR NOT "${err}" MATCHES "map_of_optional_as_map[.]ts:3:11: error: type Map<.*> is not assignable to type Map<.*is not kept as one of"
       OR "${err}" MATCHES "Stack dump|Assertion failed")
        message(FATAL_ERROR "map_of_optional_as_map.ts (${model}): expected one error, got exit ${status}\n${err}")
    endif()
endforeach()

# A method of a literal that says `this` is no field a function can be stored in (#2221: the function was called with the object)
foreach(model gc rc own)
    execute_process(COMMAND "${TSLANG}" --emit=mlir -mm=${model} ${paths} "${SOURCE_DIR}/method_with_this_assigned.ts" -o -
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(status EQUAL 0 OR NOT "${err}" MATCHES "method_with_this_assigned[.]ts:3:1: error: a function value of type .* can't be stored as a method"
       OR "${err}" MATCHES "Stack dump|Assertion failed")
        message(FATAL_ERROR "method_with_this_assigned.ts (${model}): expected one error, got exit ${status}\n${err}")
    endif()
endforeach()

# A Map refused for what it holds (20541) has its error alone: not one more for each get/set of it, which went on as
# one of `any`s ("element access of a value of type 'any'", "Can't resolve variable", #2078)
execute_process(COMMAND "${TSLANG}" --emit=mlir -mm=own ${paths} "${SOURCE_DIR}/map_of_arrays_refused_once.ts" -o -
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(status EQUAL 0 OR NOT "${err}" MATCHES "map_of_arrays_refused_once[.]ts:3:22: error: -mm=own: 'Map' cannot hold"
   OR "${err}" MATCHES "tslang\\(20382\\)|tslang\\(20548\\)|Stack dump|Assertion failed")
    message(FATAL_ERROR "map_of_arrays_refused_once.ts: expected the 20541 error alone, got exit ${status}\n${err}")
endif()

# ...and an error the ownership passes give, after the program is made (compiled to an object): new Array(n).fill(v) of an
# object, which would sit in every slot (#2057; an object literal made a crash, "null operand found"); values() of a class
# array held in a global, alone, without "a value that borrows 'it' is used here after" before it (#2065)
foreach(case "new_array_fill_object:3:15: error: 'fill' would give an element of type '{n:s32}' a second owner"
             "new_array_fill_typed_object:3:15: error: 'fill' would give an element of type '{n:number}' a second owner"
             "new_array_fill_class:3:15: error: 'fill' would give an element of type 'P' a second owner"
             "new_array_fill_array:3:15: error: 'fill' would give an element of type 's32\\[\\]' a second owner"
             "values_of_class_array_in_global:4:12: error: 'values' would give an element of type 'C' a second owner"
             "spread_class_array:4:5: error: a spread would give an element of type 'B' a second owner")
    string(FIND "${case}" ":" colon)
    string(SUBSTRING "${case}" 0 ${colon} file)
    math(EXPR colon "${colon} + 1")
    string(SUBSTRING "${case}" ${colon} -1 expected)
    execute_process(COMMAND "${TSLANG}" --emit=obj -mm=own ${paths} "${SOURCE_DIR}/${file}.ts" -o "${WORK_DIR}/${file}.obj"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(status EQUAL 0 OR NOT "${err}" MATCHES "${file}[.]ts:${expected}"
       OR "${err}" MATCHES "null operand|Stack dump|Assertion failed|is used here after")
        message(FATAL_ERROR "${file}.ts: expected the error at the program's call, got exit ${status}\n${err}")
    endif()
endforeach()
