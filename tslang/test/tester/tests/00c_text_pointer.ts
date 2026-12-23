// `Ref<char>` is a C string and `string` the program's own text, its length stored in front (#2424). A string goes to
// a `Ref<char>` as it is; a pointer read as a string is measured and copied; a pointer cast to a string right in a C
// function's argument is the pointer itself, so C can write through it.
declare function strcpy(dst: string, src: string): string;
declare function strlen(s: Ref<char>): index;
declare function strtol(s: string | null, end: Reference<Ref<char> | null> | null, base: s32): s32;
declare function getenv(name: Ref<char>): Ref<char>;
declare function strchr(s: Ref<char>, c: int): Ref<char>;

function buffer(size: int): char[] {
    const b: char[] = [];
    b.length = size;
    b[0] = <char>0;
    return b;
}

function textOf(p: Ref<char>): string { return <string>p; }

let kept = "";

function main() {
    const b = buffer(32);
    strcpy(<string><Opaque>Ref(b[0]), "hello");
    const first = <string><Opaque>Ref(b[0]);
    assert(first == "hello" && first.length == 5, "written through the pointer, read as a string");

    // the string is a copy: what is written later is not seen in it
    strcpy(<string>Ref(b[0]), "goodbye");
    assert(first == "hello" && first.length == 5, "the string keeps its text");
    assert(textOf(Ref(b[0])) == "goodbye" && textOf(Ref(b[4])).length == 3, "a new string of what is there now");

    kept = textOf(Ref(b[0]));
    b[0] = 'G';
    b.length = 0;
    assert(kept + "!" == "goodbye!", "it outlives the buffer");

    const s = "key=" + 42;
    const at = strchr(s, 61);
    const tail: string = at;
    assert(tail == "=42" && tail.length == 3 && s == "key=42", "the middle of a string");
    assert(strlen(s) == 6 && strlen(Ref(s[4])) == 2, "a string given as a pointer");

    const missing = getenv("TSLANG_C_TEXT_POINTER_UNSET");
    const nothing = <string>missing;
    assert(missing == null && nothing == null, "null stays null");

    // a pointer that may be null, which C fills in
    let end: Ref<char> | null = null;
    assert(strtol("12ab", Ref(end), 10) == 12, "a number");
    const rest = <string>end;
    assert(rest == "ab" && rest.length == 2, "the text C's pointer is at");

    // many of them, let go each time
    let total = 0;
    for (let i = 0; i < 1000; i++) total += (<string>Ref(s[i % 6])).length;
    assert(total == 3504, "in a loop");
    print("done.");
}
