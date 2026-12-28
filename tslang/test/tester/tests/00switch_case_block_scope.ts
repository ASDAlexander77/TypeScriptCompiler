// What a `case { ... }` declares - and a block, a loop or a catch in a case - is no name of the later cases, nor of
// the rest of the case (#2615). Neither is a class, a function or a type of a block one of the block beside it.

function braced(part: number): number {
    const v = 7.5;
    let r = 0.5;
    switch (part) {
        case 1: { const v = 100.5; r = v; break; }
        case 2: r = v; break;
        case 3: { r = v; break; }
    }
    return r;
}

function bracedAtRunTime(part: number, a: number[]): number {
    const v = a[0];
    let r = 0.5;
    switch (part) {
        case 1: { const v = a[1] * 2; r = v; break; }
        case 2: r = v; break;
    }
    return r;
}

function sameName(part: number): number {
    switch (part) {
        case 14: { const side = part == 14 ? -1.0 : 1.0; return side * 10; }
        case 15: { const side = part == 15 ? -2.0 : 2.0; return side * 100; }
    }
    return 0;
}

function innerBlock(part: number, a: number[]): number {
    let v = a[0];
    let r = 0.5;
    switch (part) {
        case 1: r = 1; { let v = a[1]; r += v; } r += v * 100; break;
        case 2: if (a[1] > 1) { let v = a[1]; r += v; } r += v * 100; break;
        default: r = v;
    }
    return r;
}

function innerLoops(part: number, a: number[]): number {
    let i = 7.5;
    let r = 0.5;
    switch (part) {
        case 1: for (let i = 0; i < 3; i++) { r += i; } r += i * 100; break;
        case 2: for (const i of a) { r += i; } r += i * 100; break;
        default: r = i;
    }
    return r;
}

function innerCatch(part: number): string {
    let e = "outer";
    let r = "";
    switch (part) {
        case 1: try { throw "in"; } catch (e) { r += e; } r += e; break;
        default: r = e;
    }
    return r;
}

function fallsThrough(part: number, a: string[]): string {
    const v = a[0] + "!";
    let r = "";
    switch (part) {
        case 1: { const v = a[1] + "?"; r = v; break; }
        case 2: { const v = a[2] + "#"; r = v; }
        case 3: r += v; break;
    }
    return r;
}

function innerSwitch(p: number, q: number, a: number[]): number {
    let v = a[0];
    let r = 0.5;
    switch (p) {
        case 1:
            switch (q) {
                case 1: { let v = a[1]; r = v; break; }
                case 2: let k = 4; r = v + k; break;
            }
            r += v * 100;
            break;
        case 2: r = v;
    }
    return r;
}

type Shape = { kind: "a", n: number } | { kind: "b", s: string };
function narrowed(x: Shape): string {
    const t = "o";
    switch (x.kind) {
        case "a": { const t = x.n + 1; return "" + t; }
        case "b": { const u = x.s; return u + t; }
    }
}

function inTry(part: number, a: number[]): number {
    let v = a[0];
    let r = 0.5;
    try {
        switch (part) {
            case 1: { const v = a[1] + 0.5; r = v; break; }
            case 2: { r = v; throw "x"; }
        }
    } catch {
        r += v * 100;
    }
    return r;
}

function* yields(part: number, a: number[]) {
    let v = a[0];
    switch (part) {
        case 1: { let v = a[1]; yield v; v += 1; yield v; break; }
        case 2: yield v;
    }
    yield v * 100;
}

// what is declared in a case without braces is still a name of the later ones
function shared(part: number): number {
    let r = 0.5;
    switch (part) {
        case 1: let v = 3; r = v;
        case 2: v = 5; r += v; break;
        default: { var w = 9.5; }
    }
    return part > 2 ? w : r;
}

// a `break` further in leaves the switch too; one of a loop, the loop
function breaks(part: number, a: number[]): number {
    let r = 0.5;
    for (let n = 0; n < 2; n++) {
        switch (part) {
            case 1: { const v = a[n]; if (v > 5) { break; } r += v; break; }
            case 2: { for (const v of a) { if (v < 5) break; r += v; } continue; }
        }
        r += 100;
    }
    return r;
}

function classes(part: number): number {
    switch (part) {
        case 1: { class C { v = 1.5; } return new C().v; }
        case 2: { class C { v = 2.5; } return new C().v; }
    }
    return 0;
}

function functions(part: number, a: number[]): number {
    switch (part) {
        case 1: { function g() { return a[0]; } return g(); }
        case 2: { function g(n: number): number { return n > 2 ? a[1] : g(n + 1); } return g(0); }
    }
    if (part == 3) { function g() { return 3.5; } return g(); }
    if (part == 4) { function g() { return "four"; } return g().length; }
    return 0;
}

function types(part: number): number {
    switch (part) {
        case 1: { type T = { a: number }; const t: T = { a: 1.5 }; return t.a; }
        case 2: { type T = { b: number }; const t: T = { b: 2.5 }; return t.b; }
    }
    if (part == 3) { interface I { c: number; } const t: I = { c: 3.5 }; return t.c; }
    if (part == 4) { interface I { d: number; } const t: I = { d: 4.5 }; return t.d; }
    if (part == 5) { enum E { A = 5 } return E.A; }
    if (part == 6) { enum E { A = 6 } return E.A; }
    return 0;
}

function check(got: string, expected: string): void {
    if (got != expected) print("got", got, "expected", expected);
    assert(got == expected, expected);
}

function main() {
    const a = [7.5, 2];
    check(`${braced(1)} ${braced(2)} ${braced(3)}`, "100.5 7.5 7.5");
    check(`${bracedAtRunTime(1, [7.5, 50.25])} ${bracedAtRunTime(2, [7.5, 50.25])}`, "100.5 7.5");
    check(`${sameName(14)} ${sameName(15)} ${sameName(1)}`, "-10 -200 0");
    check(`${innerBlock(1, a)} ${innerBlock(2, a)} ${innerBlock(3, a)}`, "753 752.5 7.5");
    check(`${innerLoops(1, a)} ${innerLoops(2, a)} ${innerLoops(3, a)}`, "753.5 760 7.5");
    check(`${innerCatch(1)} ${innerCatch(2)}`, "inouter outer");
    const s = ["x", "y", "z"];
    check(`${fallsThrough(1, s)} ${fallsThrough(2, s)} ${fallsThrough(3, s)}`, "y? z#x! x!");
    check(`${innerSwitch(1, 1, a)} ${innerSwitch(1, 2, a)} ${innerSwitch(2, 0, a)}`, "752 761.5 7.5");
    check(`${narrowed({ kind: "a", n: 1.5 })} ${narrowed({ kind: "b", s: "q" })}`, "2.5 qo");
    check(`${inTry(1, a)} ${inTry(2, a)}`, "2.5 757.5");
    let all = "";
    for (const p of [1, 2, 3]) {
        let t = "";
        for (const x of yields(p, a)) t += x + ";";
        all += t + "|";
    }
    check(all, "2;3;750;|7.5;750;|750;|");
    check(`${shared(2)} ${shared(3)}`, "5.5 9.5");
    check(`${breaks(1, a)} ${breaks(2, a)}`, "202.5 15.5");
    check(`${classes(1)} ${classes(2)} ${classes(3)}`, "1.5 2.5 0");
    check(`${functions(1, a)} ${functions(2, a)} ${functions(3, a)} ${functions(4, a)}`, "7.5 2 3.5 4");
    check(`${types(1)} ${types(2)} ${types(3)} ${types(4)} ${types(5)} ${types(6)}`, "1.5 2.5 3.5 4.5 5 6");
    print("done.");
}
