# `// @check-reads true` or `false` at a file's top: its array reads are checked as it says, whatever --check-reads is, and
# the option decides for a file that says nothing. A file's, however it gets into the program: a module compiled into an
# object of its own (the JIT cache, --emit=exe), or included with its bodies (--jit-cache=false); a generic's code is that
# of the file it is written in. check-reads/main_*.ts read just past the end of an array, with `?? -1`.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB RUNTIME MM OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
# (a copy: the JIT cache is a folder beside the sources)
file(COPY "${TESTS_DIR}/check-reads" DESTINATION "${WORK_DIR}")
set(sources "${WORK_DIR}/check-reads")

set(exe_opt ${OPT})
if(NOT WIN32)
    list(APPEND exe_opt "--relocation-model=pic")
endif()

set(failures "")

function(check label main option)
    execute_process(COMMAND ${ARGN} WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    string(REPLACE "\r" "" out "${out}")

    set(checked -1)
    set(unchecked 0)
    set(plain ${unchecked})
    if(option)
        set(plain ${checked})
    endif()
    set(own ${plain})
    if(main STREQUAL "main_on")
        set(own ${checked})
    elseif(main STREQUAL "main_off")
        set(own ${unchecked})
    endif()

    set(expected "main ${own}\non -1 -1 -1 -1\noff 0 0 0 0\nplain ${plain} ${plain} ${plain} ${plain}\ndone.\n")
    if(NOT status EQUAL 0 OR NOT out STREQUAL expected)
        set(failures "${failures}\n${label}: exit ${status}: ${out}${err}\nnot ${expected}" PARENT_SCOPE)
    endif()
endfunction()

foreach(main main_on main_off main_plain)
    foreach(option "" --check-reads)
        set(common --no-default-lib -mm=${MM} ${option})
        set(label "${main} ${option}")
        set(jit "${TSLANG}" --emit=jit ${common} "--shared-libs=${RUNTIME}")
        check("${label} jit" ${main} "${option}" ${jit} "${sources}/${main}.ts")
        check("${label} jit, from the cache" ${main} "${option}" ${jit} "${sources}/${main}.ts")
        # the main file alone compiled again: what it imports is declared from the objects, their generics' code with it
        file(APPEND "${sources}/${main}.ts" "// changed\n")
        check("${label} jit, the main file changed" ${main} "${option}" ${jit} "${sources}/${main}.ts")
        check("${label} jit, one module" ${main} "${option}" ${jit} --jit-cache=false "${sources}/${main}.ts")
        check("${label} jit --opt" ${main} "${option}" ${jit} --opt --opt_level=3 "${sources}/${main}.ts")

        # (gc's needs the collector's library: what an exe is linked with is not this test's)
        if(NOT MM STREQUAL "gc")
            foreach(jobs 1 4)
                set(exe "${WORK_DIR}/${main}${option}-${jobs}.exe")
                execute_process(COMMAND "${TSLANG}" --emit=exe --jobs=${jobs} ${common} ${exe_opt} "--llvm-lib-path=${LLVM_LIB}"
                                        "--tslang-lib-path=${TSLANG_LIB}" "${sources}/${main}.ts" "-o=${exe}"
                    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
                if(NOT status EQUAL 0)
                    set(failures "${failures}\n${label}: --emit=exe --jobs=${jobs}: exit ${status}: ${out}${err}")
                else()
                    check("${label} exe, --jobs=${jobs}" ${main} "${option}" "${exe}")
                endif()
            endforeach()
        endif()
    endforeach()
endforeach()

# an imported file's comment changed: the program, whose object holds the generics' code, is compiled again
execute_process(COMMAND "${TSLANG}" --emit=jit --no-default-lib -mm=${MM} "--shared-libs=${RUNTIME}" "${sources}/main_plain.ts"
    OUTPUT_VARIABLE out ERROR_VARIABLE err)
file(READ "${sources}/on.ts" text)
string(REPLACE "@check-reads true" "@check-reads false" text "${text}")
file(WRITE "${sources}/on.ts" "${text}")
execute_process(COMMAND "${TSLANG}" --emit=jit --no-default-lib -mm=${MM} "--shared-libs=${RUNTIME}" "${sources}/main_plain.ts"
    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT out MATCHES "on 0 0 0 0")
    set(failures "${failures}\nthe imported file's comment changed: exit ${status}: ${out}${err}")
endif()

if(NOT failures STREQUAL "")
    message(FATAL_ERROR "-mm=${MM}:${failures}")
endif()
