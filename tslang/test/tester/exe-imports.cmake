# GitHub #1144 item 7c: `tslang --emit=exe main.ts` compiles the .ts modules the program imports, directly or
# through another, each into an object of its own, and links them with it. The program's object only declares
# what they define: it failed to link ("undefined reference to 'twice'"). A module given as an object already
# (`--obj=<its name>`) is not compiled again: linked twice, its definitions would collide.
#
# This drives `tslang --emit=exe` itself; test-runner compiles every file to an object and links them itself.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(source "${TESTS_DIR}/exe_imports/exe_imports_main.ts")
if(WIN32)
    set(obj_ext ".obj")
else()
    set(obj_ext ".o")
    list(APPEND OPT "--relocation-model=pic")
endif()

set(failures "")

function(build_and_run label exe)
    execute_process(
        COMMAND "${TSLANG}" --emit=exe --no-default-lib ${OPT} ${ARGN}
                "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}" "${source}" -o=${exe}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0)
        if("${out}${err}" MATCHES "[^\n]*error[^\n]*")
            set(first_line "${CMAKE_MATCH_0}")
        else()
            string(REGEX REPLACE "\n.*" "" first_line "${err}")
        endif()
        set(failures "${failures};  ${label}: --emit=exe: exit ${status}: ${first_line}" PARENT_SCOPE)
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
    endif()
endfunction()

foreach(model rc none own)
    build_and_run("-mm=${model}" exe_imports.${model}.exe -mm=${model})

    # one module given as an object already: compiled once, by the command that made it
    execute_process(
        COMMAND "${TSLANG}" --emit=obj --no-default-lib ${OPT} -mm=${model}
                "${TESTS_DIR}/exe_imports/exe_imports_b.ts" -o=exe_imports_b${obj_ext}
        WORKING_DIRECTORY "${WORK_DIR}"
        RESULT_VARIABLE status
        ERROR_VARIABLE err)
    if(NOT status EQUAL 0)
        list(APPEND failures "  -mm=${model}: --emit=obj exe_imports_b: exit ${status}: ${err}")
        continue()
    endif()

    build_and_run("-mm=${model} --obj=exe_imports_b" exe_imports_obj.${model}.exe -mm=${model}
                  "--obj=${WORK_DIR}/exe_imports_b${obj_ext}")

    # ...and as an object of another name: known by the declarations --emit=obj wrote beside it
    execute_process(
        COMMAND "${TSLANG}" --emit=obj --no-default-lib ${OPT} -mm=${model}
                "${TESTS_DIR}/exe_imports/exe_imports_b.ts" -o=renamed_b${obj_ext}
        WORKING_DIRECTORY "${WORK_DIR}"
        RESULT_VARIABLE status
        ERROR_VARIABLE err)
    if(NOT status EQUAL 0)
        list(APPEND failures "  -mm=${model}: --emit=obj renamed_b: exit ${status}: ${err}")
        continue()
    endif()

    build_and_run("-mm=${model} --obj=renamed_b" exe_imports_renamed.${model}.exe -mm=${model}
                  "--obj=${WORK_DIR}/renamed_b${obj_ext}")
endforeach()

if(failures)
    string(REPLACE ";" "\n" report "${failures}")
    message(FATAL_ERROR "a program importing .ts modules, built by --emit=exe:\n${report}")
endif()

message(STATUS "--emit=exe compiles and links the modules a program imports, under rc, none and own")
