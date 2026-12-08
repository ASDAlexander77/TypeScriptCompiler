# Alias-tag guards that need the real default library (GitHub #1144 part b): 00alias_guard_typed_views.ts,
# 00alias_guard_dataview.ts and 00alias_guard_typed_local.ts in every memory model. Each is built optimized as
# an executable and must print ALL DONE. A model whose default library has not been built is skipped; with none
# built at all the test reports SKIPPED.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB DEFAULT_LIB_CANDIDATES)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(opt --opt --opt_level=3)
# each build is made once per entry; "default" = no extra option
set(variants "default")

set(saved_default_lib_path "$ENV{DEFAULT_LIB_PATH}")
set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(ran 0)
foreach(mm gc rc none own)
    execute_process(COMMAND "${TSLANG}" --print-default-lib-dir=lib ${opt} -mm=${mm}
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
    set(files 00alias_guard_typed_views.ts 00alias_guard_dataview.ts 00alias_guard_typed_local.ts)

    foreach(file ${files})
        foreach(variant ${variants})
            set(extra "")
            if(NOT variant STREQUAL "default")
                set(extra "${variant}")
            endif()

            get_filename_component(stem "${file}" NAME_WE)
            set(exe "${WORK_DIR}/${stem}_${mm}_${variant}.exe")
            string(REPLACE "--" "" exe "${exe}")
            execute_process(COMMAND "${TSLANG}" --emit=exe ${opt} -mm=${mm} ${extra}
                    "--default-lib-path=${default_lib}" "--llvm-lib-path=${LLVM_LIB}"
                    "--tslang-lib-path=${TSLANG_LIB}" "--gc-lib-path=${GC_LIB}"
                    "${SOURCE_DIR}/${file}" -o "${exe}"
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                RESULT_VARIABLE status)
            if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:|Stack dump")
                message(FATAL_ERROR "${file} -mm=${mm} ${extra}: compile exit ${status}\n${out}${err}")
            endif()

            execute_process(COMMAND ${CMAKE_COMMAND} -E env "PATH=${default_lib}/${default_lib_subdir};$ENV{PATH}" "${exe}"
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                RESULT_VARIABLE status)
            if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "ALL DONE")
                message(FATAL_ERROR "${file} -mm=${mm} ${extra}: run exit ${status}\n${out}${err}")
            endif()
            math(EXPR ran "${ran} + 1")
        endforeach()
    endforeach()
endforeach()

if(ran EQUAL 0)
    message("SKIPPED: no default library built (set DEFAULT_LIB_PATH to the folder holding 'defaultlib')")
    return()
endif()

message(STATUS "${ran} guard builds ran")
