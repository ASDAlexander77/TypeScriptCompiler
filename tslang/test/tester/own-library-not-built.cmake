# -mm=own reads what the default library's functions free from the built library. One that is not built for the model
# is said before the compile, not after ownership errors that its absence makes (#2845).

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

# a default library of declarations only, none of its models built
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}/defaultlib")
file(WRITE "${WORK_DIR}/defaultlib/lib.d.ts" "declare type NothingDeclared = number;\n")
set(ENV{DEFAULT_LIB_PATH} "${WORK_DIR}")

# the type error stands for any the compile would give first
file(WRITE "${WORK_DIR}/program.ts" "function main() { const n: number = \"text\"; print(n); }\n")

foreach(options "--emit=jit;--jit-cache=false" "--emit=jit;--jit-cache=false;--di" "--emit=exe;-o=${WORK_DIR}/program.exe")
    execute_process(COMMAND "${TSLANG}" ${options} -mm=own "${WORK_DIR}/program.ts"
                    WORKING_DIRECTORY "${WORK_DIR}"
                    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output TIMEOUT 120)
    if(result EQUAL 0 OR NOT output MATCHES "no default library built for -mm=own" OR output MATCHES "program.ts")
        message(FATAL_ERROR "${options}: expected only 'no default library built for -mm=own', got ${result}:\n${output}")
    endif()
endforeach()

# not needed, not asked for
execute_process(COMMAND "${TSLANG}" --emit=jit --jit-cache=false --no-default-lib -mm=own "${WORK_DIR}/program.ts"
                WORKING_DIRECTORY "${WORK_DIR}"
                RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output TIMEOUT 120)
if(output MATCHES "no default library built" OR NOT output MATCHES "program.ts")
    message(FATAL_ERROR "--no-default-lib: expected the program's own error, got ${result}:\n${output}")
endif()

message("done.")
