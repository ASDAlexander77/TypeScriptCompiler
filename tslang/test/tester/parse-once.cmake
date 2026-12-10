# Each file a compile reads is parsed once. libraryHoldingModule (does a shared library hold the import?) parsed
# every module reached through the imports to read their own imports, and the import then parsed each again, with
# the files it references: golden_line_sound.ts's compile parsed 108 files, 51 of them twice. It reads the import's
# own parse now (parsedImports), and names a module's imports from that module's directory, as generating it does.
#
# parse_once_main.ts imports sub/parse_once_a.ts, which imports sub/parse_once_b.ts, which references
# sub/parse_once_shape.d.ts: four files, each parsed once (TSLANG_MLIRGEN_STATS=1 counts them).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(COPY "${SOURCE_DIR}/" DESTINATION "${WORK_DIR}")

execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1
                        "${TSLANG}" --emit=jit --jit-cache=false -mm=none --no-default-lib parse_once_main.ts
    WORKING_DIRECTORY "${WORK_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)

set(output "${out}${err}")
if(NOT status EQUAL 0 OR NOT output MATCHES "twice 42" OR output MATCHES "error:")
    message(FATAL_ERROR "parse_once_main.ts: exit ${status}\n${output}")
endif()

if(NOT output MATCHES "filesParsed=([0-9]+)")
    message(FATAL_ERROR "no filesParsed in:\n${output}")
endif()

if(NOT CMAKE_MATCH_1 EQUAL 4)
    message(FATAL_ERROR "filesParsed ${CMAKE_MATCH_1}, expected 4 (the main file, two modules, one .d.ts):\n${output}")
endif()

message(STATUS "parse-once: 4 files, each parsed once")
