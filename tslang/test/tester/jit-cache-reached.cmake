# A program the JIT cache recompiles declares only what it can reach of the modules it reads from their declarations
# (predeclareCachedImports, reachedDeclarations):
# 1. The first run compiles reached_main.ts and reached_module.ts.
# 2. reached_main.ts changes: the module is declared from its declarations, the functions and globals the program
#    names (through a named, a default and a namespace import, and what their declarations name) and not the others.
#    TSLANG_MLIRGEN_STATS=1 counts the declarations generated of those read: fewer than all.
# 3. reached_reexport.ts re-exports a function it does not name otherwise: every declaration is generated.
# 4. reached_reference.ts references a file that names a function the program does not: generated as source with
#    the program, its names are reached as the program's are.
# 5. reached_classes_main.ts names neither Dog nor Derived of reached_classes.ts, and gets one as its interface (also
#    cast from `any`, which needs Dog's vtable for it: "the class object has no vtable for interface" when Dog is not
#    declared) and one as its base: both are declared, as what they implement and extend is reached; so are Puppy,
#    which extends Dog, and Horn, which implements an interface extending Speaker, both cast from `any`. Unused, and
#    Mute, which implements an interface nothing reached names, are not: two fewer (docs/compile-time-work.md
#    section 9).
#
# The sources are copied into the working directory. -mm=none and --no-default-lib keep the run to the compiler alone.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(COPY "${SOURCE_DIR}/reached_main.ts" "${SOURCE_DIR}/reached_module.ts" "${SOURCE_DIR}/reached_reexport.ts"
          "${SOURCE_DIR}/reached_reference.ts" "${SOURCE_DIR}/reached_reference_helper.ts"
          "${SOURCE_DIR}/reached_classes.ts" "${SOURCE_DIR}/reached_classes_main.ts"
     DESTINATION "${WORK_DIR}")

# run(<program> <expected output> <output variable>) - fails the test unless the program runs and prints what is
# expected
function(run program expected result)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env TSLANG_MLIRGEN_STATS=1
                            "${TSLANG}" --emit=jit -mm=none --no-default-lib ${program}
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(REGEX REPLACE "\r" "" out "${out}")
    string(REGEX REPLACE "mlirgen-stats:[^\n]*\n?" "" printed "${out}")
    string(STRIP "${printed}" printed)
    if(NOT status EQUAL 0 OR NOT printed STREQUAL expected OR "${out}${err}" MATCHES "error:")
        message(FATAL_ERROR "${program}: expected '${expected}': exit ${status}\n${out}\n${err}")
    endif()
    set(${result} "${out}${err}" PARENT_SCOPE)
endfunction()

# declarations(<run output> <kept variable> <total variable>)
function(declarations output kept total)
    if(NOT output MATCHES "declarationsKept=([0-9]+)/([0-9]+)")
        message(FATAL_ERROR "the module was not declared from the cache's declarations:\n${output}")
    endif()
    if(CMAKE_MATCH_2 EQUAL 0)
        message(FATAL_ERROR "no declarations read from the cache:\n${output}")
    endif()
    set(${kept} ${CMAKE_MATCH_1} PARENT_SCOPE)
    set(${total} ${CMAKE_MATCH_2} PARENT_SCOPE)
endfunction()

set(expected "used 2 count 3 default 11 ns 7\narea 9 dunder 5 names 2")
run(reached_main.ts "${expected}" first)
file(APPEND "${WORK_DIR}/reached_main.ts" "// edited\n")
run(reached_main.ts "${expected}" second)
declarations("${second}" kept total)
if(NOT kept LESS total)
    message(FATAL_ERROR "expected declarations the program does not reach left out (${kept} of ${total}):\n${second}")
endif()

run(reached_reexport.ts "used 2" third)
file(APPEND "${WORK_DIR}/reached_reexport.ts" "// edited\n")
run(reached_reexport.ts "used 2" fourth)
declarations("${fourth}" kept total)
if(NOT kept EQUAL total)
    message(FATAL_ERROR "a program re-exporting from the module declares all of it (${kept} of ${total}):\n${fourth}")
endif()

run(reached_reference.ts "used 2 helper no" fifth)
file(APPEND "${WORK_DIR}/reached_reference.ts" "// edited\n")
run(reached_reference.ts "used 2 helper no" sixth)
declarations("${sixth}" kept total)

set(expected "speak woof any woof base derived\npuppy yip horn honk")
run(reached_classes_main.ts "${expected}" seventh)
file(APPEND "${WORK_DIR}/reached_classes_main.ts" "// edited\n")
run(reached_classes_main.ts "${expected}" eighth)
declarations("${eighth}" kept total)
math(EXPR reachedClasses "${total} - 2")
if(NOT kept EQUAL reachedClasses)
    message(FATAL_ERROR "expected every declaration but Unused and Mute (${kept} of ${total}):\n${eighth}")
endif()

message(STATUS "a recompiled program declares what it reaches of the modules the cache declares")
