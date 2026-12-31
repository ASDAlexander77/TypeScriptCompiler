# The JIT cache and what a file imports, each case (CASE) in a cache of its own, its sources written here:
#
# - direct (#2629): m imports b, b imports c. b no longer importing c, m (compiled before, itself as it was) no longer
#   brings c in: its top level does not run.
# - undeclared (#2630): with --export=none or --embed-declarations=false what a module exports is in its source alone:
#   changed, what imports it is compiled again.
# - appeared (#2631): a file that would be what an import names, had it been there: once it is, it is.
# - deferred (#2627): under own, from an empty cache, a file whose import waits for one of its own to be compiled waits
#   for it, and knows which fields a function of it overwrites.
# - export-equals (#2822): what a module says `export =` of, an importer compiled again beside the cached module knows; and
#   a program importing a JSON file is not compiled again by every run.
# - key-order (#2824): the fields of a mapped type over a module's union are in the order the module wrote it in, in an
#   importer compiled again beside the cached module too: the two lay the object out alike.

cmake_minimum_required(VERSION 3.17.3)

foreach(var TSLANG CASE WORK_DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "${var} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

function(run label expected)
    execute_process(COMMAND "${TSLANG}" --emit=jit --no-default-lib "--jit-cache-dir=${WORK_DIR}/cache" ${ARGN}
                    WORKING_DIRECTORY "${WORK_DIR}"
                    OUTPUT_VARIABLE out ERROR_VARIABLE err RESULT_VARIABLE status)
    string(REGEX REPLACE "\r?\n" "|" out "${out}")
    if(NOT status EQUAL 0 OR NOT "${out}" STREQUAL "${expected}" OR NOT "${err}" STREQUAL "")
        message(FATAL_ERROR "${CASE}, ${label}: expected '${expected}': exit ${status}\n${out}\n${err}")
    endif()
endfunction()

if(CASE STREQUAL "export-equals")
    file(WRITE "${WORK_DIR}/object.ts" "export = { name: \"x\", n: 3 };\n")
    file(WRITE "${WORK_DIR}/named.ts" "const v = { name: \"y\" };\nexport = v;\n")
    file(WRITE "${WORK_DIR}/function.ts" "function f(x: number) { return x + 1; }\nexport = f;\n")
    file(WRITE "${WORK_DIR}/class.ts" "class C { n = 4; }\nexport = C;\n")
    file(WRITE "${WORK_DIR}/data.json" "{ \"name\": \"j\", \"list\": [1, 2] }\n")
    string(CONCAT program
        "import o = require(\"./object\");\nimport * as p from \"./object\";\nimport v = require(\"./named\");\n"
        "import f = require(\"./function\");\nimport C = require(\"./class\");\n"
        "import j = require(\"./data.json\");\nimport * as k from \"./data.json\";\nimport l from \"./data.json\";\n"
        "function main() { print(o.name, p.n, v.name, f(2), new C().n, j.name, k.list[1], l.name); }\n")
    foreach(model none rc own)
        file(REMOVE_RECURSE "${WORK_DIR}/cache")
        file(WRITE "${WORK_DIR}/m.ts" "${program}")
        run("${model}, first" "x 3 y 3 4 j 2 j|" -mm=${model} m.ts)
        file(GLOB object "${WORK_DIR}/cache/m.ts.*.obj" "${WORK_DIR}/cache/m.ts.*.o")
        if(NOT object)
            message(FATAL_ERROR "${CASE}, ${model}: no object of m.ts in the cache")
        endif()
        file(TIMESTAMP "${object}" compiled "%s")
        execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1.1)
        run("${model}, cached" "x 3 y 3 4 j 2 j|" -mm=${model} m.ts)
        file(TIMESTAMP "${object}" now "%s")
        if(NOT compiled STREQUAL now)
            message(FATAL_ERROR "${CASE}, ${model}: compiled again with nothing changed")
        endif()
        file(APPEND "${WORK_DIR}/m.ts" "// changed\n")
        run("${model}, changed" "x 3 y 3 4 j 2 j|" -mm=${model} m.ts)
    endforeach()
elseif(CASE STREQUAL "key-order")
    file(WRITE "${WORK_DIR}/b.ts"
        "export type S = \"on\" | \"off\";\nexport type R = Record<S, number>;\n"
        "export function make(): R { return { on: 1, off: 2 }; }\nexport function up(r: R) { r.on += 10; }\n"
        "export let g: Record<\"z\" | \"b\", string> = { z: \"1\", b: \"2\" };\n")
    file(WRITE "${WORK_DIR}/m.ts"
        "import { make, up, g, R, S } from \"./b\";\n"
        "function main() { const r = make(); up(r); const t: Record<S, number> = { on: 5, off: 6 }; up(t); const q: R = t;\n"
        "print(r.on, r.off, t.on, q.off, g.z, g.b); let k = \"\"; for (const n in t) { k += n; } print(k); }\n")
    foreach(model none rc own)
        file(REMOVE_RECURSE "${WORK_DIR}/cache")
        run("${model}, first" "11 2 15 6 1 2|onoff|" -mm=${model} m.ts)
        file(APPEND "${WORK_DIR}/m.ts" "// changed\n")
        run("${model}, the importer changed" "11 2 15 6 1 2|onoff|" -mm=${model} m.ts)
        file(APPEND "${WORK_DIR}/b.ts" "// changed\n")
        run("${model}, the module changed" "11 2 15 6 1 2|onoff|" -mm=${model} m.ts)
    endforeach()
elseif(CASE STREQUAL "direct")
    file(WRITE "${WORK_DIR}/c.ts" "print(\"c runs\");\nexport const z = 1;\n")
    file(WRITE "${WORK_DIR}/b.ts" "import \"./c\";\nexport function f(): number { return 1; }\n")
    file(WRITE "${WORK_DIR}/m.ts" "import { f } from \"./b\";\nfunction main() { print(f()); }\n")
    run("with the import" "c runs|1|" -mm=none m.ts)
    run("with it, cached" "c runs|1|" -mm=none m.ts)
    file(WRITE "${WORK_DIR}/b.ts" "export function f(): number { return 1; }\n")
    run("without it" "1|" -mm=none m.ts)
    file(WRITE "${WORK_DIR}/b.ts" "import \"./c\";\nexport function f(): number { return 1; }\n")
    run("with it again" "c runs|1|" -mm=none m.ts)
    # (removed: nothing imports it)
    file(WRITE "${WORK_DIR}/b.ts" "export function f(): number { return 1; }\n")
    file(REMOVE "${WORK_DIR}/c.ts")
    run("the file removed" "1|" -mm=none m.ts)
elseif(CASE STREQUAL "undeclared")
    file(WRITE "${WORK_DIR}/m.ts" "import { f } from \"./b\";\nfunction main() { f(7); }\n")
    foreach(option --export=none --embed-declarations=false)
        file(WRITE "${WORK_DIR}/b.ts" "export function f(a: s32): void { print(\"s32\", a); }\n")
        run("${option}, s32" "s32 7|" -mm=none ${option} m.ts)
        file(WRITE "${WORK_DIR}/b.ts" "export function f(a: number): void { print(\"number\", a); }\n")
        run("${option}, number" "number 7|" -mm=none ${option} m.ts)
        run("${option}, cached" "number 7|" -mm=none ${option} m.ts)
    endforeach()
elseif(CASE STREQUAL "appeared")
    file(WRITE "${WORK_DIR}/foo.tsx" "export function f(): number { return 1; }\n")
    file(WRITE "${WORK_DIR}/m.ts" "import { f } from \"./foo\";\nfunction main() { print(f()); }\n")
    run("foo.tsx" "1|" -mm=none m.ts)
    run("foo.tsx, cached" "1|" -mm=none m.ts)
    file(WRITE "${WORK_DIR}/foo.ts" "export function f(): number { return 2; }\n")
    run("foo.ts beside it" "2|" -mm=none m.ts)
    file(REMOVE "${WORK_DIR}/foo.ts")
    run("foo.ts removed" "1|" -mm=none m.ts)
elseif(CASE STREQUAL "deferred")
    file(WRITE "${WORK_DIR}/front.ts" "@final
export class Front {
    private faces: number[] = [];
    load() { this.faces.push(2.0); }
    count(): number { return this.faces.length; }
}
")
    # (init overwrites its own `device` and nothing else)
    file(WRITE "${WORK_DIR}/app.ts" "import { Front } from \"./front\";
class Device { n = 3.0; }
@final
export class App {
    private device: Device | null = null;
    private front = new Front();
    init(): number {
        this.device = new Device();
        const device = this.device;
        if (!device) { return 0.0; }
        this.front.load();
        return device.n + this.front.count();
    }
}
")
    file(WRITE "${WORK_DIR}/prog.ts" "import { App } from \"./app\";
class Screen { n = 5.0; }
@final
class Shell {
    private screen: Screen | null = null;
    private app = new App();
    run(): number {
        this.screen = new Screen();
        const screen = this.screen;
        if (!screen) { return 0.0; }
        const got = this.app.init();
        return screen.n + got;
    }
}
function main() { print(new Shell().run()); }
")
    foreach(jobs 1 2 8)
        file(REMOVE_RECURSE "${WORK_DIR}/cache")
        run("${jobs} jobs" "9|" -mm=own --own-fallback=error --jit-jobs=${jobs} prog.ts)
        run("${jobs} jobs, cached" "9|" -mm=own --own-fallback=error --jit-jobs=${jobs} prog.ts)
    endforeach()
else()
    message(FATAL_ERROR "unknown CASE ${CASE}")
endif()

message(STATUS "done")
