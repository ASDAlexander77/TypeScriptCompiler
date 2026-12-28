# Classes of the default library across the parts of a program, with the real library:
# - a shared library exporting functions that name them is imported by its declarations alone (#2638)
# - an object of a subclass of an Error has its own keys in an object file given with --obj (#2639)
# With no default library built the test reports SKIPPED.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG MM SOURCE_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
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

execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib -mm=${MM}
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


execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=dll -mm=${MM}
    OUTPUT_VARIABLE default_dll_subdir
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT WIN32)
    list(APPEND paths "-relocation-model=pic")
endif()
if(DEFINED GC_SHARED_LIB)
    list(APPEND paths "--gc-shared-lib-path=${GC_SHARED_LIB}")
endif()

# (importing a library loads it, and what it needs)
if(WIN32)
    set(run_env "PATH=${default_lib}/${default_lib_subdir};${default_lib}/${default_dll_subdir};${GC_SHARED_LIB}/../bin;$ENV{PATH}")
else()
    set(run_env "LD_LIBRARY_PATH=${WORK_DIR}:${default_lib}/${default_dll_subdir}:$ENV{LD_LIBRARY_PATH}")
endif()

# compile(<args>...) - fails unless it exits 0 and says nothing of an error
function(compile)
    execute_process(COMMAND ${CMAKE_COMMAND} -E env "${run_env}" "${TSLANG}" -mm=${MM} ${paths} ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:|Stack dump|Assertion failed")
        message(FATAL_ERROR "-mm=${MM} ${ARGN}: exit ${status}\n${out}${err}")
    endif()
endfunction()

# expect(<exe> <text>) - runs it: the text is all it prints
function(expect exe text)
    execute_process(COMMAND ${CMAKE_COMMAND} -E env "${run_env}" "${WORK_DIR}/${exe}"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(STRIP "${out}" out)
    if(NOT status EQUAL 0 OR NOT out STREQUAL "${text}")
        message(FATAL_ERROR "-mm=${MM} ${exe}: exit ${status}, printed '${out}', expected '${text}'\n${err}")
    endif()
endfunction()

file(COPY "${SOURCE_DIR}/" DESTINATION "${WORK_DIR}")

if(WITH_SHARED)
    if(WIN32)
        set(shared "shared.dll")
    else()
        set(shared "shared.so")
    endif()
    compile(--emit=dll shared.ts -o=${shared})
    # only what a user of the library is given
    file(REMOVE "${WORK_DIR}/shared.ts")
    file(READ "${WORK_DIR}/shared.d.ts" declarations)
    if(declarations MATCHES "class (Error|TypeError|RangeError|Date)" OR NOT declarations MATCHES "class Refused extends TypeError")
        message(FATAL_ERROR "-mm=${MM} shared.d.ts: a class of the default library is declared again\n${declarations}")
    endif()
    compile(--emit=exe shared_main.ts -o=shared_main.exe)
    expect(shared_main.exe "x y RangeError 5 1")
endif()

compile(--emit=obj object_reader.ts -o=object_reader.obj)
compile(--emit=exe object_main.ts --obj=object_reader.obj -o=object_main.exe)
expect(object_main.exe "true 42 true 10 false undefined")

message(STATUS "-mm=${MM}: library classes elsewhere: done")
