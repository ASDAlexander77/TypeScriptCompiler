/// <reference path="00github_1144_reference_code_lib.ts" />

// GitHub #1144 item 7: a file named by `/// <reference>` with code at its top level (`setUp(2)`, a loop):
// generated with its declarations it was left outside any function, and the compiler crashed translating
// the module to LLVM IR. It runs when the program starts, after the file's variables are initialized.

function main() {
    assert(calls == 2, "the referenced file's top-level call ran once, before main");
    assert(total == 10, "its top-level loop ran");
    assert(made.length == 1 && made[0] == 2, "its global array was made before its code ran");
    print("done.");
}
