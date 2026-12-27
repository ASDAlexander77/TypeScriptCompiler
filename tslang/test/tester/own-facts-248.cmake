# -mm=own across modules compiled into objects of their own, each given the facts of the modules it imports, as
# native_ts_graphics builds them:
# - TSLANG 248: a constructor of a class whose base another module defines keeps a parameter (own_facts248_main.ts);
# - TSLANG 249: an inherited readonly field lent to a constructor of another module that may drop things
#   (own_facts249_main.ts, through own_facts249_train.ts and own_facts249_core.ts);
# - #2603: a method of another module that overwrites a field of its class ends no borrow of another class's field
#   (own_facts2603_main.ts), and ends one of that field (own_facts2603_same.ts).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR LLVM_LIB TSLANG_LIB)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")
set(ENV{TSLANG_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
foreach(file own_facts248_base.ts own_facts248_main.ts own_facts249_core.ts own_facts249_train.ts own_facts249_main.ts
             own_facts2603_prof.ts own_facts2603_main.ts own_facts2603_same.ts)
    file(COPY "${SOURCE_DIR}/${file}" DESTINATION "${WORK_DIR}")
endforeach()

function(tslang_run what)
    execute_process(COMMAND "${TSLANG}" -mm=own --own-fallback=error ${ARGN}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:|Stack dump")
        message(FATAL_ERROR "${what}: exit ${status}\n${out}${err}")
    endif()
endfunction()

function(run_exe exe)
    execute_process(COMMAND "${WORK_DIR}/${exe}"
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    if(NOT status EQUAL 0 OR NOT "${out}" MATCHES "^3[\r\n]")
        message(FATAL_ERROR "${exe}: exit ${status}\n${out}${err}")
    endif()
endfunction()

set(LINK "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}")

tslang_run(base --emit=obj own_facts248_base.ts -o own_facts248_base.obj)

tslang_run(248 --emit=exe ${LINK} --own-facts=own_facts248_base.obj --obj=own_facts248_base.obj
           own_facts248_main.ts -o own_facts248.exe)
run_exe(own_facts248.exe)

tslang_run(249core --emit=obj --own-facts=own_facts248_base.obj own_facts249_core.ts -o own_facts249_core.obj)
tslang_run(249train --emit=obj --own-facts=own_facts248_base.obj --own-facts=own_facts249_core.obj
           own_facts249_train.ts -o own_facts249_train.obj)
tslang_run(249 --emit=exe ${LINK} --own-facts=own_facts248_base.obj --own-facts=own_facts249_core.obj
           --own-facts=own_facts249_train.obj --obj=own_facts248_base.obj --obj=own_facts249_core.obj
           --obj=own_facts249_train.obj own_facts249_main.ts -o own_facts249.exe)
run_exe(own_facts249.exe)

tslang_run(2603prof --emit=obj own_facts2603_prof.ts -o own_facts2603_prof.obj)
tslang_run(2603 --emit=exe ${LINK} --own-facts=own_facts2603_prof.obj --obj=own_facts2603_prof.obj
           own_facts2603_main.ts -o own_facts2603.exe)
run_exe(own_facts2603.exe)

execute_process(COMMAND "${TSLANG}" -mm=own --own-fallback=error --emit=obj --own-facts=own_facts2603_prof.obj
                        own_facts2603_same.ts -o own_facts2603_same.obj
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
if(status EQUAL 0 OR NOT "${out}${err}" MATCHES "20803")
    message(FATAL_ERROR "own_facts2603_same.ts: exit ${status} (expected the error 20803)\n${out}${err}")
endif()
