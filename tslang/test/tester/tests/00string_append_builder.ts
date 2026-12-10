// @strict-null false
// (a string that is null: nullStart)

// String append builder (docs/superpowers/specs/2026-12-10-string-append-builder-design.md): `s += x` on a
// local string appends in place into a buffer the compiler's builder owns. The text every reader sees must
// stay exactly what it was before the builder: these cases pin it, in every memory model.

function loopAppend() {
    let s = "";
    for (let i = 0; i < 1000; i++) s += "[";
    assert(s.length == 1000, "loopAppend length");
    for (let i = 0; i < 1000; i++) assert(s[i] == "[", "loopAppend char");
}

function straightLine() {
    let s = "a";
    s += "b";
    s += "c";
    s += "d";
    assert(s == "abcd", "straightLine");
}

function selfAppend() {
    let s = "ab";
    for (let i = 0; i < 12; i++) s += s;
    assert(s.length == 8192, "selfAppend length");
    for (let i = 0; i < 8192; i += 2) assert(s[i] == "a" && s[i + 1] == "b", "selfAppend text");
}

function nullStart() {
    let s: string = null;
    s += "x";
    assert(s == "nullx", "nullStart");
}

function numberPart() {
    let s = "";
    for (let i = 0; i < 3; i++) s += i;
    assert(s == "012", "numberPart");
}

function built(): string {
    let s = "x";
    s += "y";
    s += "z";
    return s;
}

function returned() {
    assert(built() == "xyz", "returned");
}

// strings the builder made, returned and kept side by side: a buffer the caller holds must not have been let
// go (under rc the builder's buffer is counted as the slot's, as the `+` result was)
function builtFor(i: int): string {
    let s = "n";
    for (let j = 0; j < i % 7; j++) s += "+";
    return s;
}

function returnedMany() {
    const all: string[] = [];
    for (let i = 0; i < 200; i++) all.push(builtFor(i));
    for (let i = 0; i < 200; i++) assert(all[i].length == 1 + i % 7 && all[i][0] == "n", "returnedMany");
}

// a part made for the append and let go right after it (under rc, `ts.Release` of it between the `+` and the
// store): the append reads it where the `+` did
function freshPart() {
    const src = "0123456789abcdef";
    let s = "";
    for (let i = 0; i < 100; i++) s += src[i & 0xf];
    assert(s.length == 100, "freshPart length");
    assert(s[17] == "1" && s[99] == "3", "freshPart text");
}

// the slot written inside the append's own right side: the outer append reads `s` as it was before
function nestedAssign() {
    let s = "x";
    s += (s += "a");
    assert(s == "xxa", "nestedAssign");
}

// a first value that is a run-time concatenation nothing else sees (stack promotion runs after the builder)
function runtimeStart() {
    for (let i = 0; i < 1000; i++) {
        let s = "a" + i;
        s += "b";
        s += "c";
        assert(s.length == ("" + i).length + 3, "runtimeStart");
    }
}

// a literal part with a NUL escape: the same text as without the builder (the literal reads as "ab"); the
// builder measures a literal holding a NUL with strlen, as every other part
function nulLiteral() {
    let s = "";
    s += "a\0b";
    s += "c";
    assert(s == "abc" && s.length == 3, "nulLiteral");
}

function main() {
    loopAppend();
    straightLine();
    selfAppend();
    nullStart();
    numberPart();
    returned();
    freshPart();
    returnedMany();
    nestedAssign();
    runtimeStart();
    nulLiteral();
    print("done.");
}
