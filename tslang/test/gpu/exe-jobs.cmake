# Kernels in two modules, compiled at the same time (--jobs): each module's object is that of --jobs=1, which compiles
# them one after another (exe-jobs/). The program is linked, not run: that needs a GPU.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG ARCH SOURCE_DIR WORK_DIR GC_LIB LLVM_LIB TSLANG_LIB OPT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

if(WIN32)
    set(obj_ext ".obj")
    set(exe_ext ".exe")
else()
    set(obj_ext ".o")
    set(exe_ext "")
    set(pic "--relocation-model=pic")
endif()

# (says how many files the scan of the imports gave a build to compile: none one after another)
set(ENV{TSLANG_MLIRGEN_STATS} 1)
set(ENV{TSLANG_GPU_DUMP} "")

# the same places every time: with --di an object holds the path it was written to
# (4 jobs three times: what two threads do to each other need not show at once)
foreach(jobs 1 4 4 4)
    set(label "--gpu-arch=${ARCH} --jobs=${jobs}")
    file(REMOVE_RECURSE "${WORK_DIR}/objects")
    file(REMOVE "${WORK_DIR}/program${exe_ext}")
    execute_process(
        COMMAND "${TSLANG}" --emit=exe --no-default-lib ${pic} ${OPT} "--gpu-arch=${ARCH}" "--jobs=${jobs}"
                "--keep-objects=${WORK_DIR}/objects" "--gc-lib-path=${GC_LIB}" "--llvm-lib-path=${LLVM_LIB}"
                "--tslang-lib-path=${TSLANG_LIB}" "${SOURCE_DIR}/main.ts" -o=program${exe_ext}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(printed "${out}${err}")
    if(NOT status EQUAL 0 OR NOT EXISTS "${WORK_DIR}/program${exe_ext}" OR
       printed MATCHES "error:|Stack dump|Assertion failed|are not compiled for")
        message(FATAL_ERROR "${label}: exit ${status}: ${printed}")
    endif()

    if((jobs EQUAL 1 AND printed MATCHES "importsScanned") OR (jobs EQUAL 4 AND NOT printed MATCHES "importsScanned=2"))
        message(FATAL_ERROR "${label}: not built that way: ${printed}")
    endif()

    set(objects "")
    foreach(module "0_first;scale" "1_second;blockSums" "2_main")
        list(GET module 0 name)
        set(object "${WORK_DIR}/objects/${name}${obj_ext}")
        if(NOT EXISTS "${object}")
            message(FATAL_ERROR "${label}: no object ${name}${obj_ext}")
        endif()

        file(SHA256 "${object}" hash)
        list(APPEND objects "${name} ${hash}")

        # its kernel is in it: NVIDIA's as PTX text, the others' by name
        list(LENGTH module parts)
        if(parts GREATER 1)
            list(GET module 1 kernel)
            # (named by its module too: __gpu_<module>_<hash>_<kernel>)
            string(REGEX REPLACE "^[0-9]+_" "" file "${name}")
            set(wanted "__gpu_${file}_[0-9]+_${kernel}")
            if(ARCH MATCHES "^sm_")
                set(wanted "\\.entry ${wanted}")
            endif()

            file(STRINGS "${object}" found REGEX "${wanted}")
            if(NOT found)
                message(FATAL_ERROR "${label}: no kernel ${kernel} in ${name}${obj_ext}")
            endif()
        endif()
    endforeach()

    if(jobs EQUAL 1)
        set(one_objects "${objects}")
    elseif(NOT objects STREQUAL one_objects)
        message(FATAL_ERROR "${label}: other objects:\n  ${objects}\nand not\n  ${one_objects}")
    endif()
endforeach()
