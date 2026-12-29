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

    print("done.");
}
