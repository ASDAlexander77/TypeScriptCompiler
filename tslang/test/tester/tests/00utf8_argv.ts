// `main`'s argv is UTF-8 on Windows, as the program's strings are (#2483). Run with one argument,
// "\u00e4 \u0436\u65e5" (exe-utf8-code-page.cmake): it was in the system's ANSI code page, where a letter the
// code page has is one byte and one it has not is lost.

function main(argc: int, argv: Ref<string>) {
    assert(argc == 2, "one argument");
    const last = Deref(argv[1]);
    assert(last == "\u00e4 \u0436\u65e5", "the argument, byte for byte");
    assert(last.length == 8, "2 + 1 + 2 + 3 bytes");

    print("done.");
}
