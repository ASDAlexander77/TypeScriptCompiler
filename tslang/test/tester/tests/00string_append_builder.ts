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

// a copy taken between appends keeps the text it had
function aliasUnchanged() {
    let s = "a";
    s += "b";
    const t = s;
    s += "c";
    assert(t == "ab" && s == "abc", "aliasUnchanged");
}

// each value given away keeps its text while the variable grows
function passedToKeeper() {
    const keep: string[] = [];
    let s = "";
    for (let i = 0; i < 5; i++) {
        s += "x";
        keep.push(s);
    }
    assert(keep[0] == "x" && keep[4] == "xxxxx", "passedToKeeper");
}

// a captured variable is not the builder's: as without it
function capturedRead() {
    let s = "";
    s += "a";
    const f = () => s.length;
    s += "b";
    assert(f() == 2 && s == "ab", "capturedRead");
}

function reassignBetween() {
    let s = "a";
    s += "b";
    const old = s;
    s = "z";
    s += "y";
    assert(old == "ab" && s == "zy", "reassignBetween");
}

const kept: string[] = [];
// keeps a copy: -mm=own refuses a local given to a callee that keeps it for good
function keepAndThrow(v: string) {
    kept.push(v + "");
    throw "kept";
}

// a value given to a call that throws: the catch appends into a fresh buffer
function throwBetweenAppends() {
    let s = "";
    s += "a";
    try {
        keepAndThrow(s);
    } catch {
        s += "b";
    }
    assert(kept[kept.length - 1] == "a" && s == "ab", "throwBetweenAppends");
}

function compareBetween() {
    let s = "";
    let hit = false;
    for (let i = 0; i < 6; i++) {
        if (s == "xxx") hit = true;
        s += "x";
    }
    assert(hit && s.length == 6, "compareBetween");
}

async function asyncAppend() {
    let s = "";
    s += "a";
    await 1;
    for (let i = 0; i < 3; i++) s += "b";
    return s;
}

function* generatorAppend() {
    let s = "";
    for (let i = 0; i < 3; i++) {
        s += "g";
        yield s;
    }
}

function generatorValues() {
    const seen: string[] = [];
    for (const v of generatorAppend()) seen.push(v);
    assert(seen.length == 3 && seen[0] == "g" && seen[1] == "gg" && seen[2] == "ggg", "generatorAppend");
}

// run-time parts (literals would fold into one): one append of both
function multiPart(a: string, b: string) {
    let s = "";
    for (let i = 0; i < 3; i++) s = s + a + b;
    assert(s == "ababab", "multiPart");
}

function templatePart() {
    let s = "";
    for (let i = 0; i < 3; i++) s = `${s}<${i}>`;
    assert(s == "<0><1><2>", "templatePart");
}

// the variable not first: not an append, still right
function notFirst() {
    let s = "";
    for (let i = 0; i < 3; i++) s = "p" + s;
    assert(s == "ppp", "notFirst");
}

// 100000 appends leave up to twice the room; the returned text is intact after the shrink
function grownAndReturned() {
    let s = "";
    for (let i = 0; i < 100000; i++) s += "x";
    return s;
}

function shrinkOnReturn() {
    const s = grownAndReturned();
    assert(s.length == 100000 && s[0] == "x" && s[50000] == "x" && s[99999] == "x", "shrinkOnReturn");
}

async function main() {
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
    aliasUnchanged();
    passedToKeeper();
    capturedRead();
    reassignBetween();
    throwBetweenAppends();
    compareBetween();
    generatorValues();
    multiPart("a", "b");
    templatePart();
    notFirst();
    shrinkOnReturn();
    const v = await asyncAppend();
    assert(v == "abbb", "asyncAppend");
    print("done.");
}
