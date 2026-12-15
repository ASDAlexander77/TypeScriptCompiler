# #1339: `tslang --emit=exe` builds a program from its modules as the whole program: a method no call of any module
# names leaves its class's vtable, and so the executable (with what it calls). unread_virtual_slots/ is a program
# whose binding module exports classes it calls only some methods of: the others' MARKER_ strings must not be in the
# executable - but are with --whole-program=false - and the program must run (methods it calls through another
# module's class, a subclass's override, `super.helper()`, a class its module does not export). #1451: a method of
# another class's name (C) and a getter (D) no call reads leave too.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(program "${TESTS_DIR}/unread_virtual_slots/unread_slots_main.ts")
# ...and a program of one module whose vtables lose methods: the calls it makes through them must still run
set(single "${TESTS_DIR}/00class_unread_virtual_slots.ts")
set(OPT --opt --opt_level=3)
if(NOT WIN32)
    list(APPEND OPT "--relocation-model=pic")
endif()

set(failures "")

# builds and runs `source`; `markers`: whether the unused methods' strings are expected in the executable (IGNORE:
# not looked for)
function(build_and_run label source exe markers)
    execute_process(
        COMMAND "${TSLANG}" --emit=exe --no-default-lib ${OPT} ${ARGN}
                "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "${source}" -o=${exe}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        set(failures "${failures};  ${label}: --emit=exe: exit ${status}: ${out}${err}" PARENT_SCOPE)
        return()
    endif()

    execute_process(
        COMMAND "${WORK_DIR}/${exe}"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR NOT out MATCHES "done\\.")
        set(failures "${failures};  ${label}: the program: exit ${status}: ${out}${err}" PARENT_SCOPE)
        return()
    endif()

    if(markers STREQUAL "IGNORE")
        return()
    endif()

    foreach(marker MARKER_UNREAD_SLOT_A MARKER_UNREAD_SLOT_B MARKER_UNREAD_SLOT_C MARKER_UNREAD_SLOT_D)
        file(STRINGS "${WORK_DIR}/${exe}" found REGEX "${marker}")
        if(markers AND found STREQUAL "")
            set(failures "${failures};  ${label}: ${marker} is not in the executable, though nothing is left out"
                PARENT_SCOPE)
        elseif(NOT markers AND NOT found STREQUAL "")
            set(failures "${failures};  ${label}: ${marker} is in the executable: the unused method is linked"
                PARENT_SCOPE)
        endif()
    endforeach()
endfunction()

foreach(model rc none own)
    build_and_run("-mm=${model}" "${program}" unread_slots.${model}.exe OFF -mm=${model})
    build_and_run("-mm=${model} one module" "${single}" unread_slots_single.${model}.exe IGNORE -mm=${model})
endforeach()
build_and_run("-mm=rc --whole-program=false" "${program}" unread_slots_kept.exe ON -mm=rc --whole-program=false)

if(failures)
    string(REPLACE ";" "\n" report "${failures}")
    message(FATAL_ERROR "a program whose modules leave methods unused, built by --emit=exe:\n${report}")
endif()

message(STATUS "--emit=exe leaves out the methods no module calls, under rc, none and own")
