# The JIT cache: `tslang --emit=jit` compiles the program and each .ts module it imports into an
# object of its own, kept in `__jit` beside the source, and loads the objects from there while
# nothing they were compiled from changes.
#
# 1. The first run compiles both files and leaves an object and a manifest for each in __jit.
# 2. The second run finds them: the program runs, and neither object is written again.
# 3. A body of the imported module changes: the program runs the new code, and only the module is
#    compiled again - the program was compiled against what the module declares, which is the same.
# 4. What the module declares changes (a parameter): both are compiled again.
# 5. The program changes: only it is compiled again, the module declared from what its object
#    exports (<file>.<hash>.d.ts beside its object) instead of generated from its source.
#
# The sources are copied into the working directory, so the cache and the edit stay out of the
# source tree. -mm=none and --no-default-lib keep the run to the compiler alone.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG SOURCE_DIR WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(COPY "${SOURCE_DIR}/greeting.ts" "${SOURCE_DIR}/greeting_module.ts" DESTINATION "${WORK_DIR}")

# run(<expected output>) - fails the test unless the program runs and prints what is expected
function(run expected)
    execute_process(COMMAND "${TSLANG}" --emit=jit -mm=none --no-default-lib greeting.ts
        WORKING_DIRECTORY "${WORK_DIR}"
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err
        RESULT_VARIABLE status)
    string(STRIP "${out}" out)
    if(NOT status EQUAL 0 OR NOT out STREQUAL expected)
        message(FATAL_ERROR "expected '${expected}': exit ${status}\n${out}\n${err}")
    endif()
endfunction()

# the objects in the cache, and when each was written
function(cached_objects result)
    file(GLOB objects "${WORK_DIR}/__jit/*.o" "${WORK_DIR}/__jit/*.obj")
    list(SORT objects)
    set(stamps "")
    foreach(object ${objects})
        file(TIMESTAMP "${object}" stamp "%Y%m%d%H%M%S")
        list(APPEND stamps "${object}@${stamp}")
    endforeach()
    set(${result} "${stamps}" PARENT_SCOPE)
endfunction()

# the "<object>@<time>" of a file (greeting.ts, greeting_module.ts), of those cached_objects gave
function(object_of result objects file)
    set(found "")
    foreach(object ${objects})
        get_filename_component(name "${object}" NAME)
        string(FIND "${name}" "${file}." at)
        if(at EQUAL 0)
            set(found "${object}")
        endif()
    endforeach()
    set(${result} "${found}" PARENT_SCOPE)
endfunction()

run("one")
cached_objects(first)
list(LENGTH first count)
if(NOT count EQUAL 2)
    message(FATAL_ERROR "expected an object for greeting.ts and one for greeting_module.ts in __jit, found: ${first}")
endif()

# a second apart, so an object written again has another time
execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1.1)

run("one")
cached_objects(second)
if(NOT first STREQUAL second)
    message(FATAL_ERROR "the second run compiled again instead of using the cache:\n${first}\n${second}")
endif()

file(WRITE "${WORK_DIR}/greeting_module.ts" "export function greeting() {\n    return \"two\";\n}\n")

run("two")
cached_objects(third)
object_of(program_second "${second}" "greeting.ts")
object_of(program_third "${third}" "greeting.ts")
object_of(module_second "${second}" "greeting_module.ts")
object_of(module_third "${third}" "greeting_module.ts")
if(NOT program_third STREQUAL program_second)
    message(FATAL_ERROR "greeting.ts was compiled again though what greeting_module.ts declares is the same:\n${second}\n${third}")
endif()
if(module_third STREQUAL module_second)
    message(FATAL_ERROR "greeting_module.ts was not compiled again after it changed:\n${second}\n${third}")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1.1)

file(WRITE "${WORK_DIR}/greeting_module.ts" "export function greeting(times = 1) {\n    return \"three\";\n}\n")

run("three")
cached_objects(fourth)
foreach(object ${fourth})
    if(object IN_LIST third)
        message(FATAL_ERROR "${object} was not compiled again after what greeting_module.ts declares changed")
    endif()
endforeach()

execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1.1)

file(WRITE "${WORK_DIR}/greeting.ts" "import './greeting_module'\n\nprint(greeting(2) + \"!\");\n")

run("three!")
cached_objects(fifth)
object_of(program_fourth "${fourth}" "greeting.ts")
object_of(program_fifth "${fifth}" "greeting.ts")
object_of(module_fourth "${fourth}" "greeting_module.ts")
object_of(module_fifth "${fifth}" "greeting_module.ts")
if(program_fifth STREQUAL program_fourth)
    message(FATAL_ERROR "greeting.ts was not compiled again after it changed:\n${fourth}\n${fifth}")
endif()
if(NOT module_fifth STREQUAL module_fourth)
    message(FATAL_ERROR "greeting_module.ts was compiled again though only greeting.ts changed:\n${fourth}\n${fifth}")
endif()
file(GLOB declarations "${WORK_DIR}/__jit/greeting_module.ts.*.d.ts")
if(NOT declarations)
    message(FATAL_ERROR "no declarations of greeting_module.ts in __jit")
endif()

message(STATUS "the JIT cache is used while the sources are the same, compiles a changed module again, and the files importing it when what it declares changes")
