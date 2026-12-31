# A type of the default library names an instance of a generic class whose body names what the library declares further on
# (`data?: string | Uint8Array` in generics/lib.generics.ts, whose TypedArray names ArrayBuffer, #2812). The instance was made
# there, half, and no program compiled, not even one that uses none of it. The library here is a few lines, with nothing
# built: the program is compiled to LLVM IR. The same of a class of the library (#2834).
#
#   cmake -DTSLANG=<tslang> -DWORK_DIR=<dir> -P library-class-order.cmake

cmake_minimum_required(VERSION 3.17.3)

foreach(required TSLANG WORK_DIR)
    if(NOT DEFINED ${required})
        message(FATAL_ERROR "${required} is required")
    endif()
endforeach()

file(REMOVE_RECURSE "${WORK_DIR}")
file(WRITE "${WORK_DIR}/defaultlib/lib.d.ts" [[/// <reference path="generics/lib.generics.ts" />
declare class Store {
    size: int;
}
]])
set(holder [[class Holder<T> {
    first: int = 0;
    constructor(n: any = 0) { if (n instanceof Store) this.first = 1; }
    static of<T>(...values: T[]): Holder<T> { const h = new Holder<T>(values.length); return h; }
    get(index: int): T { return <T>(this.first + index); }
}
type Bytes = Holder<u8>;
]])

file(WRITE "${WORK_DIR}/nothing.ts" "print(\"hi\");\n")
file(WRITE "${WORK_DIR}/made_at_top.ts" "const h = new Holder<u8>(2); print(h.get(1));\n")
file(WRITE "${WORK_DIR}/made_in_function.ts" "function main() { const h = new Holder<u8>(2); print(h.get(1)); }\n")
file(WRITE "${WORK_DIR}/given.ts" [[class M { init(i: Init): int { return i.data ? 1 : 0; } }
print(new M().init({ data: "x" }), new M().init({}));
]])

set(ENV{DEFAULT_LIB_PATH} "${WORK_DIR}")
foreach(types
        "interface Init { data?: string | Bytes; }"
        "interface Init { data?: string | Holder<u8>; }"
        "interface Of<T> { d: T; h?: Holder<T>; } interface Init { data?: string | Holder<u8>; of?: Of<u8>; }"
        "interface Base { b?: Holder<u8>; } interface Init extends Base { data?: string | Holder<u8>; m?(h: Holder<u8>): Holder<int>; }"
        "interface Init { data?: string | Holder<u8>; list?: Holder<u8>[]; f?: (h: Holder<number>) => void; }"
        # a class of the library lays its fields out where it is (#2834)
        "class Uses { h: Holder<u8> | null = null; b: string | Bytes = \"\"; o?: Holder<int>; l: Holder<u8>[] = []; m(p: Holder<u8>): u8 { return p.get(0); } } interface Init { data?: string | Uses; }")
    file(WRITE "${WORK_DIR}/defaultlib/generics/lib.generics.ts" "${holder}${types}\n")
    foreach(program nothing made_at_top made_in_function given)
        foreach(mm gc own)
            execute_process(COMMAND "${TSLANG}" --emit=llvm -mm=${mm} -o "${WORK_DIR}/out.ll" "${WORK_DIR}/${program}.ts"
                WORKING_DIRECTORY "${WORK_DIR}"
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                RESULT_VARIABLE status)
            if(NOT status EQUAL 0 OR "${out}${err}" MATCHES "error:")
                message(FATAL_ERROR "${program}.ts, -mm=${mm}, with ${types}: exit ${status}\n${out}${err}")
            endif()
        endforeach()
    endforeach()
endforeach()

message(STATUS "an instance named by a type of the library is made when it is used")
