// A program's code page is UTF-8 on Windows (10 1903 and newer), as its strings are: `main`'s argv and the
// paths the C runtime opens are then UTF-8, not the system's ANSI code page. A program made with --emit=exe
// has it from its manifest, the program the JIT runs from tslang's (#2483).

@stdcall
declare function GetACP(): u32;

declare function fopen(fileName: string, mode: string): Opaque;
declare function fclose(file: Opaque): int;
declare function remove(fileName: string): int;

function main() {
    assert(GetACP() == 65001, "the code page is UTF-8");

    // letters of three code pages in one name: none has them all
    const name = "utf8_code_page_\u00e4\u0436\u65e5.tmp";
    const file = fopen(name, "w");
    assert(file != null, "a file whose name is UTF-8 is made");
    fclose(file);
    assert(remove(name) == 0, "and found again by that name");

    print("done.");
}
