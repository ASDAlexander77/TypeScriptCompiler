// A function declared in another reads a `const` declared after it (#2662): the declaration was compiled before the const
// was known, and the program refused.

function log(): number { function add(n: number): void { list.push("f" + n); } const list: string[] = []; add(3); add(4); return list.length; }

function text(): string { function add(n: number): string { return start + n; } const start = "q" + 1; return add(3); }

function eachOther(): number {
    function a(n: number): number { return n <= 0 ? base : b(n - 1); }
    function b(n: number): number { return a(n - 1) + 1; }
    const base = 10;
    return a(4);
}

function deeper(k: number): number {
    function outer(): number { function inner(): number { return later * 2; } return inner() + 1; }
    const later = k + 1;
    return outer();
}

// a name of its own is not the one outside
// ...and in a block of the function (#2683)
function inBlocks(k: number): number {
    let r = 0;
    for (let i = 0; i < k; i++) {
        const a = () => b() + 1;
        const b = () => n * 2;
        function c(): number { return n + m; }
        const n = i + 1;
        const m = 10;
        r = r * 100 + a() + c();
    }

    if (k == 2) { function later() { return late; } const late = 7; r += later(); }
    switch (k) { case 2: { const s = () => t; const t = k * 3; r += s(); } }
    return r;
}

function inCase(k: number): number {
    switch (k) {
        case 1: const f = () => n; const n = k + 1; return f();
        default: function g(): number { return z; } const z = 5; return g();
    }
}

function inTry(k: number): number {
    let r = 0;
    try { const f = () => n; const n = k + 1; r += f(); throw 1; }
    catch (e) { const f = () => n; const n = k + 2; r += f() * 10; }
    finally { const f = () => n; const n = k + 3; r += f() * 100; }
    return r;
}

let atTopLevel = 0;
{ const f = () => n; const n = 7; atTopLevel += f(); }
if (atTopLevel == 7) { function h(): number { return m; } const m = 80; atTopLevel += h(); }
for (let i = 1; i < 3; i++) { const f = () => n; const n = i * 100; atTopLevel += f(); }

function shadowed(): number {
    function f(value: number): number { return value + 1; }
    const value = 40;
    return f(1) + value;
}

function arrow(): number { const f = (n: number): number => n + base; const base = 5; return f(2); }

function main() {
    assert(log() == 2, "an array");
    assert(text() == "q13", "a text");
    assert(eachOther() == 12, "each other");
    assert(deeper(4) == 11, "deeper");
    assert(shadowed() == 42, "shadowed");
    assert(arrow() == 7, "arrow");

    for (let i = 0; i < 20; i++) {
        assert(text() == "q13", "again");
    }

    assert(inBlocks(2) == 1430, "in blocks");
    assert(inCase(1) == 2 && inCase(2) == 5, "in a case");
    assert(inTry(1) == 432, "in a try");
    assert(atTopLevel == 387, "at the top level");
    print("done.");
}
