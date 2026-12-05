# -mm=own across two modules with the real default library (TSLANG 246): own_facts246_virtual_main.ts calls
# Shape.at, a method of own_facts246_virtual_lib.ts that returns a value its caller owns, through the vtable. With
# every function the program can reach classified (the library's object says what each returns), a call through
# a value hands back a reference; the default library's JsonValue.at, which lends its result, has the same member
# name but is not a method of Shape. Taken as one of the call's candidates, the call's result was a borrow nobody
# gave back: the program leaked a Shape on every turn of its loop.
#
# The executable allocates from mimalloc, which prints its statistics at exit under MIMALLOC_SHOW_STATS: what is
# still committed then is a few KiB, not tens of MiB. Skipped when no own default library has been built.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(opt --opt --opt_level=3)
execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib ${opt} -mm=own
    OUTPUT_VARIABLE default_lib_subdir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR default_lib_subdir STREQUAL "")
    message(FATAL_ERROR "tslang --print-default-lib-dir=lib -mm=own: exit ${status}")
endif()

set(default_lib "")
foreach(candidate "$ENV{DEFAULT_LIB_PATH}" ${DEFAULT_LIB_CANDIDATES})
    if(NOT candidate STREQUAL "" AND IS_DIRECTORY "${candidate}/${default_lib_subdir}")
        set(default_lib "${candidate}")
        break()
    endif()
endforeach()

if(default_lib STREQUAL "")
    if("$ENV{TSLANG_REQUIRE_DEFAULT_LIB}" STREQUAL "1")
        message(FATAL_ERROR "no own default library built in ${default_lib_subdir} under DEFAULT_LIB_PATH='$ENV{DEFAULT_LIB_PATH}'")
    endif()
    message("SKIPPED: no own default library built in ${default_lib_subdir} (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
    return()
endif()

set(ENV{DEFAULT_LIB_PATH} "")
set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
foreach(file own_facts246_virtual_lib.ts own_facts246_virtual_main.ts)
    file(COPY "${SOURCE_DIR}/${file}" DESTINATION "${WORK_DIR}")
endforeach()

set(common ${opt} -mm=own --own-fallback=error "--default-lib-path=${default_lib}" "--llvm-lib-path=${LLVM_LIB}"
    "--tslang-lib-path=${TSLANG_LIB}" "--gc-lib-path=${GC_LIB}")

function(tslang_run what)
    execute_process(COMMAND "${TSLANG}" ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:|Stack dump")
        message(FATAL_ERROR "${what}: exit ${status}\n${out}${err}")
    endif()
endfunction()

tslang_run(lib --emit=obj ${common} own_facts246_virtual_lib.ts -o own_facts246_virtual_lib.obj)
tslang_run(main --emit=exe ${common} --own-facts=own_facts246_virtual_lib.obj --obj=own_facts246_virtual_lib.obj
           own_facts246_virtual_main.ts -o own_facts246_virtual.exe)

execute_process(COMMAND ${CMAKE_COMMAND} -E env "PATH=${default_lib}/${default_lib_subdir};$ENV{PATH}" MIMALLOC_SHOW_STATS=1
                        "${WORK_DIR}/own_facts246_virtual.exe"
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "5 -3 2[\r\n]+done[.]")
    message(FATAL_ERROR "own_facts246_virtual.exe: exit ${status}\n${out}${err}")
endif()

# ` committed:   <peak>   <total>   <current>`: current, at exit
string(REGEX MATCH "committed:[ \t]+[0-9.]+ [KMG]?i?B[ \t]+[0-9.]+ [KMG]?i?B[ \t]+([0-9.]+ [KMG]?i?B)" committed "${out}${err}")
if(committed STREQUAL "")
    message(FATAL_ERROR "own_facts246_virtual.exe printed no mimalloc statistics\n${out}${err}")
endif()
set(current "${CMAKE_MATCH_1}")
if(current MATCHES "MiB|GiB")
    message(FATAL_ERROR "own_facts246_virtual.exe still has ${current} committed at exit: a Shape leaked on each turn\n${out}${err}")
endif()
message(STATUS "committed at exit: ${current}")
