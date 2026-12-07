# MLIR generation counters (TSLANG_MLIRGEN_STATS=1) on dry_runs_stats.ts, compiled with --no-default-lib so
# the counts are the file's alone: the work a dry run repeats stays within the bounds given
# (docs/superpowers/specs/2026-12-06-cheap-dry-runs-design.md). Each bound is passed in: a change that cuts
# the work tightens it in CMakeLists.txt, and one that brings the work back fails here.
#   EXPECT_RETURN_DRY_RUNS_MAX, EXPECT_DISCOVERY_BODIES_MAX, EXPECT_LOOP_WRITE_WALKS_MAX,
#   EXPECT_LOC_COMPUTED_MAX, EXPECT_LOC_CACHE_HITS_MIN

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR EXPECT_RETURN_DRY_RUNS_MAX EXPECT_DISCOVERY_BODIES_MAX EXPECT_LOOP_WRITE_WALKS_MAX
            EXPECT_LOC_COMPUTED_MAX EXPECT_LOC_CACHE_HITS_MIN)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

set(ENV{TSLANG_MLIRGEN_STATS} "1")
execute_process(COMMAND "${TSLANG}" --emit=jit --jit-cache=false --no-default-lib "${SOURCE_DIR}/dry_runs_stats.ts"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)

set(output "${out}${err}")
if(NOT status EQUAL 0 OR NOT output MATCHES "captured 5" OR NOT output MATCHES "done[.]" OR output MATCHES "error:")
    message(FATAL_ERROR "dry_runs_stats.ts: exit ${status}\n${output}")
endif()

if(NOT output MATCHES "mlirgen-stats: returnTypeDryRuns=([0-9]+) discoveryBodies=([0-9]+) loopWriteWalks=([0-9]+) locComputed=([0-9]+) locCacheHits=([0-9]+)")
    message(FATAL_ERROR "no mlirgen-stats line:\n${output}")
endif()
set(returnTypeDryRuns ${CMAKE_MATCH_1})
set(discoveryBodies ${CMAKE_MATCH_2})
set(loopWriteWalks ${CMAKE_MATCH_3})
set(locComputed ${CMAKE_MATCH_4})
set(locCacheHits ${CMAKE_MATCH_5})

set(failed "")
if(returnTypeDryRuns GREATER EXPECT_RETURN_DRY_RUNS_MAX)
    string(APPEND failed "returnTypeDryRuns ${returnTypeDryRuns} > ${EXPECT_RETURN_DRY_RUNS_MAX}\n")
endif()
if(discoveryBodies GREATER EXPECT_DISCOVERY_BODIES_MAX)
    string(APPEND failed "discoveryBodies ${discoveryBodies} > ${EXPECT_DISCOVERY_BODIES_MAX}\n")
endif()
if(loopWriteWalks GREATER EXPECT_LOOP_WRITE_WALKS_MAX)
    string(APPEND failed "loopWriteWalks ${loopWriteWalks} > ${EXPECT_LOOP_WRITE_WALKS_MAX}\n")
endif()
if(locComputed GREATER EXPECT_LOC_COMPUTED_MAX)
    string(APPEND failed "locComputed ${locComputed} > ${EXPECT_LOC_COMPUTED_MAX}\n")
endif()
if(locCacheHits LESS EXPECT_LOC_CACHE_HITS_MIN)
    string(APPEND failed "locCacheHits ${locCacheHits} < ${EXPECT_LOC_CACHE_HITS_MIN}\n")
endif()
# the dry-run timer (the phase-2 gate): this file's inferred and generic functions have dry runs, so some time is in them
if(NOT output MATCHES "dryRunSeconds=([0-9.]+) realSeconds=[0-9.]+ parseSeconds=[0-9.]+")
    string(APPEND failed "no dryRunSeconds/realSeconds/parseSeconds\n")
elseif(CMAKE_MATCH_1 STREQUAL "0.000")
    string(APPEND failed "dryRunSeconds 0.000 with dry runs counted\n")
endif()
# the arrow whose return type is declared: its captures scanned, not found by a dry run (phase 3)
if(NOT output MATCHES "capturesScanned=[1-9]" OR NOT output MATCHES "scanned 12")
    string(APPEND failed "withDeclaredArrow's arrow not scanned, or its result not 12\n")
endif()
if(failed)
    message(FATAL_ERROR "mlirgen-stats out of bounds:\n${failed}")
endif()

# The check mode of the dry runs skipped (TSLANG_CHECK_DRY_RUN_SKIP=1) has each such dry run after all and compares:
# a function taken as void with no dry run must be one the dry run finds void too, capturing nothing
set(ENV{TSLANG_CHECK_DRY_RUN_SKIP} "1")
execute_process(COMMAND "${TSLANG}" --emit=jit --jit-cache=false --no-default-lib "${SOURCE_DIR}/dry_runs_stats.ts"
    WORKING_DIRECTORY "${SOURCE_DIR}"
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err
    RESULT_VARIABLE status)
unset(ENV{TSLANG_CHECK_DRY_RUN_SKIP})
set(checked "${out}${err}")
if(NOT status EQUAL 0 OR NOT checked MATCHES "done[.]" OR checked MATCHES "error:"
   OR NOT checked MATCHES "dryRunSkipsChecked=([0-9]+)" OR CMAKE_MATCH_1 EQUAL 0)
    message(FATAL_ERROR "dry_runs_stats.ts with TSLANG_CHECK_DRY_RUN_SKIP=1: exit ${status}\n${checked}")
endif()

message(STATUS "mlirgen-stats: ${returnTypeDryRuns} ${discoveryBodies} ${loopWriteWalks} ${locComputed} ${locCacheHits}")
