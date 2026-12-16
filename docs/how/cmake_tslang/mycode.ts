// Example source in TypeScript language.
// `tslang` compiler turns this into mycode.obj, which CMake links
// with main.cpp. Replace with real TypeScript syntax; the symbols exported
// must match the extern "C" declarations in main.cpp. `@dllexport` keeps the name as it is
// written: without it an exported name also carries its module (`mycode_<hash>.foo_add`).

import './adder'

@dllexport
export function foo_add(a: int, b: int): int {
    const adder = new Adder(a, b);
    return adder.result;
}

@dllexport
export function foo_hello() {
    console.log("hello from foo");
}
