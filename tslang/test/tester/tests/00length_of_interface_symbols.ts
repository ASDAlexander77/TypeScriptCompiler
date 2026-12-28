// A string and an array as an interface with a length: the class the compiler makes for them had symbols that start with
// `.L`, private to the assembler - no entry in the object's table, and link.exe refused it (LNK1143, #2622)
interface HasLen {
    length: number;
}

function lengthOf(x: HasLen): number {
    return x.length;
}

function main() {
    assert(lengthOf("abc") == 3, "string");
    assert(lengthOf([1, 2, 3, 4]) == 4, "array");
    assert(lengthOf(["a"]) == 1, "array of strings");
    print("done.");
}
