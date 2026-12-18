# A module compiled into an object of its own (--emit=obj) runs its top-level code after that of the modules it imports,
# whichever order the objects are linked in: linked before them, `const n = w.length` read an import's `w` not made yet
# (0). Optimized or not: one whose values fold into constants hid it.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG TESTS_DIR WORK_DIR LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{GC_LIB_PATH} "")

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

set(dir "${TESTS_DIR}/object_start_order")
if(WIN32)
    set(obj_ext ".obj")
else()
    set(obj_ext ".o")
    list(APPEND OPT "--relocation-model=pic")
endif()

set(failures "")
foreach(model rc none own)
    foreach(level opt plain)
        if(level STREQUAL "opt")
            set(options ${OPT})
        else()
            set(options "--opt_level=0")
        endif()

        set(compiled TRUE)
        foreach(module core use)
            execute_process(
                COMMAND "${TSLANG}" --emit=obj --no-default-lib ${options} -mm=${model}
                        "${dir}/object_start_order_${module}.ts" -o=${module}.${model}.${level}${obj_ext}
                WORKING_DIRECTORY "${WORK_DIR}"
                RESULT_VARIABLE status
                ERROR_VARIABLE err)
            if(NOT status EQUAL 0)
                list(APPEND failures "  -mm=${model} ${level}: --emit=obj ${module}: exit ${status}: ${err}")
                set(compiled FALSE)
            endif()
        endforeach()

        if(NOT compiled)
            continue()
        endif()

        # the importer linked first, then last
        foreach(order "use;core" "core;use")
            set(objects "")
            foreach(module IN LISTS order)
                list(APPEND objects "--obj=${WORK_DIR}/${module}.${model}.${level}${obj_ext}")
            endforeach()

            string(REPLACE ";" "-" label "${order}")
            set(exe "start_order.${model}.${level}.${label}.exe")
            execute_process(
                COMMAND "${TSLANG}" --emit=exe --no-default-lib ${options} -mm=${model} ${objects}
                        "--llvm-lib-path=${LLVM_LIB}" "--tslang-lib-path=${TSLANG_LIB}"
                        "${dir}/object_start_order_main.ts" -o=${exe}
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                RESULT_VARIABLE status)
            if(NOT status EQUAL 0)
                list(APPEND failures "  -mm=${model} ${level} ${label}: --emit=exe: exit ${status}: ${out}${err}")
                continue()
            endif()

            execute_process(
                COMMAND "${WORK_DIR}/${exe}"
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                RESULT_VARIABLE status)
            if(NOT status EQUAL 0 OR NOT out MATCHES "done\\.")
                list(APPEND failures "  -mm=${model} ${level} ${label}: the program: exit ${status}: ${out}${err}")
            endif()
        endforeach()
    endforeach()
endforeach()

if(failures)
    string(REPLACE ";" "\n" failures "${failures}")
    message(FATAL_ERROR "object start order:\n${failures}")
endif()
