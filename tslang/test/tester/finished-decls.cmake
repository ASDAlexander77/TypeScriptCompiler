# A cold JIT cache run: a file whose imports were all compiled earlier in the run declares them from what their objects
# export (their .d.ts) instead of generating them from their sources (jitcache.cpp finishedDeclarations), and its
# object is the one generating them would make. -mm=none and --no-default-lib keep the run to the compiler.
#
# --jit-jobs=1: fd_main.ts, then fd_shapes.ts (the biggest), then fd_user.ts, which finds fd_shapes.ts done.
# fd_shapes.ts has a class nothing reaches, with a Slot<number> field (a generic's instance and its size,
# `Slot<number>..size`), and a base class (its size declared, defined by fd_shapes.ts's own object).
#
# 1. TSLANG_JIT_NO_FINISHED_DECLS=1: every file generates its imports from their sources; no module declared.
# 2. As is: a compile declares a module (mlirgen-stats declaredModules), and every object is the same as in 1.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

function(run result objects)
    file(REMOVE_RECURSE "${WORK_DIR}")
    file(MAKE_DIRECTORY "${WORK_DIR}")
    file(COPY "${SOURCE_DIR}/" DESTINATION "${WORK_DIR}")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1 ${ARGN}
                            "${TSLANG}" --emit=jit -mm=none --no-default-lib --jit-jobs=1 "--jit-cache-dir=${WORK_DIR}/cache" fd_main.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(output "${out}${err}")
    if(NOT status EQUAL 0 OR NOT output MATCHES "area 27" OR output MATCHES "error:")
        message(FATAL_ERROR "fd_main.ts (${ARGN}): exit ${status}\n${output}")
    endif()

    file(GLOB manifests "${WORK_DIR}/cache/*.deps")
    list(SORT manifests)
    set(hashes "")
    foreach(manifest IN LISTS manifests)
        file(STRINGS "${manifest}" objectLine REGEX "^object ")
        get_filename_component(name "${manifest}" NAME)
        string(REGEX REPLACE "\\.[0-9a-f]+\\..*$" "" name "${name}")
        list(APPEND hashes "${name} ${objectLine}")
    endforeach()
    list(LENGTH hashes count)
    if(NOT count EQUAL 3)
        message(FATAL_ERROR "expected three objects in the cache, got: ${hashes}")
    endif()

    set(${result} "${output}" PARENT_SCOPE)
    set(${objects} "${hashes}" PARENT_SCOPE)
endfunction()

run(sources sourceObjects TSLANG_JIT_NO_FINISHED_DECLS=1)
if(sources MATCHES "declaredModules=[0-9]+/[1-9]")
    message(FATAL_ERROR "TSLANG_JIT_NO_FINISHED_DECLS=1 declared a module:\n${sources}")
endif()

run(finished finishedObjects)
if(NOT finished MATCHES "declaredModules=[0-9]+/[1-9]")
    message(FATAL_ERROR "no compile declared fd_shapes.ts from its declarations:\n${finished}")
endif()

if(NOT sourceObjects STREQUAL finishedObjects)
    message(FATAL_ERROR "objects differ:\n  generated from sources: ${sourceObjects}\n  declared:               ${finishedObjects}")
endif()

message(STATUS "finished-decls: ${finishedObjects}")
