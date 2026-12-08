# Array loops LLVM can vectorize (GitHub #1144 part b): the optimized IR of 00array_loop_vectorize.ts, under each
# memory model in MODELS. Each function in VECTOR_FUNCS must hold a vector of double or float; each in
# SCALAR_FUNCS (floating-point sums, which keep JavaScript's order) must hold none. With --no-alias-tags the IR
# carries no TBAA at all.
cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG FILE WORK_DIR MODELS)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

# comma-separated on the command line, as add_test splits a CMake list into arguments
foreach(var MODELS VECTOR_FUNCS SCALAR_FUNCS VECTOR_LOOPS)
    string(REPLACE "," ";" ${var} "${${var}}")
endforeach()

# the body of `name` in `ir`, from its `define` line to the closing brace; fails when there is none
function(function_body ir name out)
    string(REGEX MATCH "\ndefine [^\n]*@${name}\\([^\n]*\n" header "${ir}")
    if(header STREQUAL "")
        message(FATAL_ERROR "no `define ... @${name}(` in the IR")
    endif()
    string(FIND "${ir}" "${header}" begin)
    string(SUBSTRING "${ir}" ${begin} -1 body)
    string(FIND "${body}" "\n}" end)
    string(SUBSTRING "${body}" 0 ${end} body)
    set(${out} "${body}" PARENT_SCOPE)
endfunction()

# DEFAULT_LIB=ON compiles with the default library: its negative-index check throws a RangeError, a call the
# store's path keeps, where --no-default-lib's stops the program inline
set(library_flag --no-default-lib)
if(DEFAULT_LIB)
    set(library_flag "")
endif()
get_filename_component(file_name "${FILE}" NAME_WE)

function(compile mm extra out)
    set(ll "${WORK_DIR}/${file_name}_${mm}${extra}.ll")
    string(REPLACE "--" "_" ll "${ll}")
    execute_process(COMMAND "${TSLANG}" --emit=llvm --opt --opt_level=3 ${library_flag} -mm=${mm} ${extra} "${FILE}" -o "${ll}"
                    OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "-mm=${mm} ${extra}: tslang failed (${result}):\n${stdout}${stderr}")
    endif()
    file(READ "${ll}" ir)
    string(REPLACE "\r" "" ir "${ir}")
    set(${out} "${ir}" PARENT_SCOPE)
endfunction()

set(failures "")
foreach(mm ${MODELS})
    compile(${mm} "" ir)
    foreach(name ${VECTOR_FUNCS})
        function_body("${ir}" ${name} body)
        if(NOT body MATCHES "<[0-9]+ x (double|float)>")
            string(APPEND failures "-mm=${mm}: `${name}` is not vectorized:\n${body}\n\n")
        endif()
        # the RangeError's slot: a split loop drops every lifetime marker of it, the unsplit copy's too, so the
        # slot is not dead where the split copy's stopping path uses it
        if(DEFAULT_LIB AND body MATCHES "llvm\\.lifetime")
            string(APPEND failures "-mm=${mm}: `${name}` keeps a lifetime marker of a split loop's slot\n")
        endif()
    endforeach()
    # name:count - a function with count loops, every one of them vectorized
    foreach(entry ${VECTOR_LOOPS})
        string(REPLACE ":" ";" entry "${entry}")
        list(GET entry 0 name)
        list(GET entry 1 count)
        function_body("${ir}" ${name} body)
        string(REGEX MATCHALL "\nvector\\.body[0-9]*:" loops "${body}")
        list(LENGTH loops found)
        if(found LESS count)
            string(APPEND failures "-mm=${mm}: `${name}` has ${found} vectorized loops of ${count}\n")
        endif()
    endforeach()
    foreach(name ${SCALAR_FUNCS})
        function_body("${ir}" ${name} body)
        if(body MATCHES "<[0-9]+ x (double|float)>")
            string(APPEND failures "-mm=${mm}: `${name}` is vectorized, but a floating-point sum keeps its order:\n${body}\n\n")
        endif()
    endforeach()
endforeach()

list(GET MODELS 0 first_model)
compile(${first_model} "--no-alias-tags" untagged)
if(untagged MATCHES "!tbaa")
    string(APPEND failures "-mm=${first_model} --no-alias-tags: the IR still has TBAA\n")
endif()

# --no-loop-splitting: no loop is copied (the passes name what they make array.* and number.*)
compile(${first_model} "--no-loop-splitting" unsplit)
if(unsplit MATCHES "%(array\\.long\\.enough|array\\.first\\.in\\.range|number\\.bound)")
    string(APPEND failures "-mm=${first_model} --no-loop-splitting: the IR still has split loops\n")
endif()
foreach(name ${VECTOR_FUNCS})
    if(name STREQUAL "scaleInside")
        continue()
    endif()
    function_body("${unsplit}" ${name} body)
    if(body MATCHES "<[0-9]+ x (double|float)>")
        string(APPEND failures "-mm=${first_model} --no-loop-splitting: `${name}` is still vectorized\n")
    endif()
endforeach()

if(NOT failures STREQUAL "")
    message(FATAL_ERROR "${failures}")
endif()
