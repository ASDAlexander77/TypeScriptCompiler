# A cold JIT cache run in which a module is declared from the finished declarations of what it imports, before the
# discovery pass (MLIRGenModule.cpp predeclareCachedImports), and the files it references are generated for real
# there too. pg_box.ts, referenced by pg_user.ts, names Box<string> as the result of two getters of a declared class
# before it declares twice(), which a method of Box calls. Made in full there, Box<string>'s members failed (twice()
# not declared yet), and the second getter made it again: "redefinition of symbol named
# 'Box<!ts.string>.constructor'" (#2006). Now an instance asked for there is its type alone, made in full when first
# looked up.
#
# --jit-jobs=1: pg_main.ts, then pg_shapes.ts (the biggest), then pg_user.ts, which finds pg_shapes.ts done.
# Run twice: from an empty cache, then from the cache the first run filled.
# -mm=none and --no-default-lib keep the run to the compiler.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(COPY "${SOURCE_DIR}/" DESTINATION "${WORK_DIR}")

foreach(round cold warm)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1
                            "${TSLANG}" --emit=jit -mm=none --no-default-lib --jit-jobs=1 "--jit-cache-dir=${WORK_DIR}/cache"
                            pg_main.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    set(output "${out}${err}")
    if(NOT status EQUAL 0 OR NOT output MATCHES "sides 5" OR output MATCHES "error:")
        message(FATAL_ERROR "pg_main.ts (${round} cache): exit ${status}\n${output}")
    endif()

    # the cold run is the one that declares pg_shapes.ts from its finished declarations
    if(round STREQUAL "cold" AND NOT output MATCHES "declaredModules=[0-9]+/[1-9]")
        message(FATAL_ERROR "no compile declared pg_shapes.ts from its declarations:\n${output}")
    endif()
endforeach()

message(STATUS "predeclare-generic: passed")
