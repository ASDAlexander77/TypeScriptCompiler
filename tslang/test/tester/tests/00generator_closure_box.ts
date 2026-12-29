// A variable of a generator, or of an async function, that a closure reads and something assigns: every turn of a loop has one
// of its own, the closures over it share it, and it lives as long as one of them does (#2688, #2706)
let failed = 0;

function check(name: string, actual: string, expected: string) {
    if (actual != expected) {
        failed++;
        print(name, "is", actual, "expected", expected);
    }
}

function texts(fs: (() => string)[]) {
    let s = "";
    for (const f of fs) s += f() + " ";
    return s;
}

class Point {
    n: string;
    constructor(n: string) { this.n = n; }
}

function* loops(n: number, fs: (() => string)[]) {
    for (let i = 0; i < n; i++) { fs.push(() => "a" + i); yield i; }
    for (let i = 0, j = n; i < j; i++, j--) { fs.push(() => i + ":" + j); yield i * j; }
    for (let i = 0; i < n; i++) { const inc = () => { i++; return i; }; fs.push(() => "c" + i); if (i == 1) inc(); yield i; }
    for (let i = 0; i < 6; i++) { if (i % 2) continue; fs.push(() => "d" + i); if (i == 4) break; yield i; }
    let k = 0;
    while (k < 3) { let t = k * 2; const f = () => { t++; return "w" + t + k; }; f(); fs.push(f); k++; yield t; }
    for (const s of ["m", "n"]) { let t = s; fs.push(() => t); t += t; yield 5; }
    for (var w = 0; w < 2; w++) { fs.push(() => "v" + w); yield w; }
}

function testLoops() {
    const fs: (() => string)[] = [];
    let values = "";
    for (const v of loops(3, fs)) values += v + ",";
    check("values", values, "0,1,2,0,2,0,2,0,2,1,3,5,5,5,0,1,");
    check("loops", texts(fs), "a0 a1 a2 0:3 1:2 c0 c2 d0 d2 d4 w23 w43 w63 mm nn v2 v2 ");
    check("again", texts(fs), "a0 a1 a2 0:3 1:2 c0 c2 d0 d2 d4 w33 w53 w73 mm nn v2 v2 ");
}

type Pair = { set: (v: string) => void, get: () => string };

function* pairs() {
    let s = "s";
    const p1: Pair = { set: v => { s = v + "!"; }, get: () => s + "." };
    yield p1;
    let c = new Point("one");
    const p2: Pair = { set: v => { c = new Point(v); }, get: () => c.n };
    yield p2;
    let u: string | number = 5;
    const p3: Pair = { set: v => { u = v; }, get: () => typeof u == "number" ? "number" : "text" + u };
    yield p3;
    let a: string[] = ["x"];
    const p4: Pair = { set: v => { a = [...a, v]; }, get: () => a[0] + a.length + a[a.length - 1] };
    yield p4;
    let o: string | undefined;
    const p5: Pair = { set: v => { o = v; }, get: () => o === undefined ? "none" : o };
    yield p5;
    s = s + "end";
    c = new Point(c.n + "end");
    u = 7;
    a = [...a, "end"];
    o = o + "end";
}

// what outlives the generator, and is written after it
function outlive() {
    const ps: Pair[] = [];
    for (const p of pairs()) { ps.push(p); p.set("new" + ps.length); }
    return ps;
}

function pairTexts(ps: Pair[]) {
    let s = "";
    for (const p of ps) s += p.get() + " ";
    return s;
}

function testOutlive() {
    const ps = outlive();
    let junk = "";
    for (let i = 0; i < 100; i++) junk = junk + i;
    check("outlive", pairTexts(ps), "new1!end. new2end number x3end new5end ");
    for (const p of ps) p.set("last");
    check("written after", pairTexts(ps), "last!. last textlast x4last last ");
}

function* declared(p: number, q: string, fs: (() => string)[]) {
    let [a, b] = [1, "b"] as [number, string];
    fs.push(() => a + b);
    a = 5;
    b = "bb";
    yield 1;
    let { x, y } = { x: 1, y: "y" };
    fs.push(() => x + y);
    x++;
    y += "y";
    yield 2;
    fs.push(() => p + q);
    p = 9;
    q = "qq";
    let count = 0;
    function bump() { count++; return "n" + count; }
    bump();
    yield count;
    fs.push(bump);
    count = 10;
    switch (p) {
        case 9:
            let z = "z";
            fs.push(() => z);
            z = "zz";
            yield 4;
    }
    try {
        let t = "t";
        fs.push(() => t);
        t += "t";
        throw "e" + t;
    } catch (e) {
        let m = "" + e;
        fs.push(() => m);
        m += "?";
    }
    // a closure in a closure
    let n = 0;
    const outer = () => () => { n++; return "i" + n; };
    const inner = outer();
    inner();
    n += 10;
    yield n;
    fs.push(inner);
}

function testDeclared() {
    const fs: (() => string)[] = [];
    let sum = 0;
    for (const v of declared(1, "q", fs)) sum += v;
    check("sum", "" + sum, "19");
    check("declared", texts(fs), "5bb 2yy 9qq n11 zz tt ett? i12 ");
}

// the closure's variable is narrowed, and assigned by it
function* narrowed(set: ((f: (v: string | null) => void) => void)) {
    let state: string | null = null;
    set(v => { state = v; });
    yield "first";
    if (state !== null) yield "is " + state;
    else yield "null";
    for (let i = 0; i < 2; i++) {
        let last: number | undefined = undefined;
        const put = (v: number) => { last = v; };
        put(i + 1);
        yield last === undefined ? "none" : "last " + last;
    }
}

function testNarrowed() {
    let write = (v: string | null) => { };
    let s = "";
    for (const v of narrowed(f => { write = f; })) { s += v + ","; write("on"); }
    check("narrowed", s, "first,is on,last 1,last 2,");
}

// closures of one generator that return other types (#2686)
function* yielded(n: number) {
    yield () => "s";
    yield () => n;
    n += 4;
    yield () => { n++; };
    yield () => n;
}

function testYielded() {
    let s = "";
    for (const f of yielded(3)) { const r = f(); s += r === undefined ? "undef " : r + " "; }
    check("yields", s, "s 3 undef 8 ");
}

function* many(n: number) {
    let last = () => 0;
    for (let i = 0; i < n; i++) { last = () => i; if (i % 1000 == 0) yield last(); }
    yield last();
}

function testMany() {
    let sum = 0;
    for (const v of many(10000)) sum += v;
    check("many", "" + sum, "54999");
}

function main() {
    testLoops();
    testOutlive();
    testDeclared();
    testNarrowed();
    testYielded();
    testMany();
    assert(failed == 0);
    print("done.");
}
