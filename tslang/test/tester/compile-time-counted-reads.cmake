# --own-fallback=count compile time (#1384): one function with many counted reads, each a local given to a call that
# keeps it, then walked by a for-of whose body calls a function that may free its elements. Checking each read against
# each call searched the blocks between them again for every pair. Judged by how the time grows, not by a limit in
# seconds: 600 loops took 3 s on one machine and over 90 s on a busy hosted runner, and with the old search 65 s on the
# first. 100 loops to 300 takes 4-5 times as long; it was over 20 times with the search for every pair.
cmake_minimum_required(VERSION 3.17.3)

function(write_program loops file)
    string(CONCAT text
        "class W { x: number; constructor(x: number) { this.x = x; } }\n"
        "class N { w: W; constructor(x: number) { this.w = new W(x); } }\n"
        "class K { arr: N[] = [new N(2), new N(3)]; drain(): number { this.arr.length = 0; this.arr.push(new N(5)); return 1; } }\n"
        "const keepK: K[] = [];\n"
        "function keepIt(k: K) { keepK.push(k); }\n"
        "function drainF(): number { let n = 0; for (const k of keepK) n += k.drain(); return n; }\n"
        "function f(): number {\n"
        "    let s = 0;\n")
    foreach(i RANGE 1 ${loops})
        string(APPEND text
            "    const k${i} = new K(); keepIt(k${i}); for (const x of k${i}.arr) { drainF(); s += x.w.x; }\n")
    endforeach()
    string(APPEND text "    keepK.length = 0;\n    return s;\n}\nfunction main() {\n    print(f());\n}\n")
    file(WRITE "${file}" "${text}")
endfunction()

# the microseconds one compile takes, in `out`
function(time_compile file out)
    string(TIMESTAMP before "%s%f" UTC)
    execute_process(COMMAND "${TSLANG}" --emit=llvm --nowarn --no-default-lib -mm=own --own-fallback=count "${file}" -o -
                    TIMEOUT 300 OUTPUT_VARIABLE ir ERROR_VARIABLE err RESULT_VARIABLE result)
    string(TIMESTAMP after "%s%f" UTC)
    if(NOT result EQUAL 0 OR NOT ir MATCHES "define [^\n]*@main[(]")
        string(SUBSTRING "${err}" 0 2000 err)
        message(FATAL_ERROR "tslang did not compile ${file} (${result}):\n${err}")
    endif()
    # (%f, the microseconds, came with CMake 3.23: an older one only checks that the files compile)
    if(CMAKE_VERSION VERSION_LESS 3.23)
        set(${out} 0 PARENT_SCOPE)
    else()
        math(EXPR took "${after} - ${before}")
        set(${out} ${took} PARENT_SCOPE)
    endif()
endfunction()

set(small "${WORK}/compile-time-counted-reads-100.ts")
set(large "${WORK}/compile-time-counted-reads-300.ts")
write_program(100 "${small}")
write_program(300 "${large}")

# (the best of three each, in turns; up to nine while the growth looks too large: a busy hosted runner gave the small one
# a quiet moment and the large one none, 0.25 s and 2.7 s where both compile in 0.12 and 0.7)
set(small_best "")
set(large_best "")
foreach(round RANGE 1 9)
    if(round GREATER 3)
        math(EXPR limit "${small_best} * 10")
        if(NOT large_best GREATER limit)
            break()
        endif()
    endif()

    foreach(size small large)
        time_compile("${${size}}" took)
        if(${size}_best STREQUAL "" OR took LESS ${size}_best)
            set(${size}_best ${took})
        endif()
    endforeach()
endforeach()

message(STATUS "100 loops: ${small_best} us, 300 loops: ${large_best} us")
math(EXPR limit "${small_best} * 10")
if(large_best GREATER limit)
    message(FATAL_ERROR "3 times the loops took more than 10 times as long")
endif()
