# A file of thousands of literals and calls compiles in seconds (#2406): the file was walked once for each of them, and
# 1,400 constants took 45 seconds, 4 times as long for twice as many. The limit is far above what the compiler needs (about
# a second, a Debug one's several) and far below what a walk for each takes (over 10 minutes).
cmake_minimum_required(VERSION 3.17.3)
set(text "")
foreach(i RANGE 1 1500)
    string(APPEND text
        "const o${i} = { a: 1, c: { d: 2 } };\n"
        "o${i}.a = 3;\n"
        "const l${i} = [{ a: 1 }, { a: 2 }];\n"
        "const f${i} = (n: number) => ({ a: 1, b: n });\n"
        "class C${i} { a = { x: 1, y: { z: 2 } }; m(): number { return this.a.x; } }\n"
        "function g${i}(n: number = 1, q = { a: 1 }) { return { a: [1, 2], b: n + q.a }; }\n"
        "const r${i} = g${i}();\n")
endforeach()
file(WRITE "${WORK}/compile-time-linear.ts" "${text}")
execute_process(COMMAND "${TSLANG}" --emit=check --nowarn --no-default-lib -mm=gc "${WORK}/compile-time-linear.ts"
                TIMEOUT 100 OUTPUT_QUIET ERROR_VARIABLE err RESULT_VARIABLE result)
if(NOT result EQUAL 0)
    string(SUBSTRING "${err}" 0 2000 err)
    message(FATAL_ERROR "tslang did not compile the file in time (${result}):\n${err}")
endif()
