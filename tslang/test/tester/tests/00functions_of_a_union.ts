// A union of functions with other results, or fewer parameters, is one that can be called, wherever its type comes from: a
// union written, a conditional, returns, elements, fields (#2686). A function read through a union of shapes is the
// one of the member the value holds (#2707)
let failed = 0;

function check(name: string, actual: string, expected: string) {
    if (actual != expected) {
        failed++;
        print(name, "is", actual, "expected", expected);
    }
}

type Any = (() => string) | (() => number) | (() => void);

let hits = 0;

function make(k: number) {
    if (k == 0) return () => "zero";
    if (k == 1) return () => 1;
    return () => { hits++; };
}

function returned(b: boolean): (() => string) | (() => number) {
    return b ? () => "s" : () => 3;
}

function counted(b: boolean) {
    if (b) return () => "s";
    return (x: number) => x + 1;
}

function run(cb: (() => void) | (() => number)) {
    const r = cb();
    return r === undefined ? -1 : r as number;
}

function each(cb: ((x: number) => void) | ((x: number) => string)) {
    for (let i = 0; i < 2; i++) cb(i);
}

const kept: (() => void) | (() => number) = () => 5;

function testInferred() {
    let s = "";
    for (let i = 0; i < 3; i++) { const r = make(i)(); s += r === undefined ? "undef " : r + " "; }
    check("returns", s, "zero 1 undef ");
    check("conditional", returned(true)() + " " + returned(false)(), "s 3");
    check("parameters", counted(true)(3) + " " + counted(false)(3), "s 4");
    s = "";
    for (const f of [() => 1, () => "two", () => 2.5]) s += f() + " ";
    check("elements", s, "1 two 2.5 ");
    check("void and number", run(() => { hits++; }) + " " + run(() => 42) + " " + run(() => 4.5) + " " + run(kept), "-1 42 4.5 5");
    let sum = 0;
    each(x => { sum += x; });
    each(x => "s" + x);
    each(x => sum = sum + 10);
    check("dropped", "" + sum + hits, "212");
}

function testMixed() {
    const mixed: string | (() => string) | (() => number) = () => 3.5;
    check("beside a text", typeof mixed === "function" ? "" + mixed() : mixed, "3.5");
    let late: Any | null = null;
    late = () => "late";
    let s = "";
    if (late) s += late();
    late = () => 7;
    if (late) s += late();
    check("or null", s, "late7");
}

type Shape = { run: () => string } | { run: () => number };
type Tagged = { kind: "a", run: () => string } | { kind: "b", run: () => number };

function call(o: Shape) {
    return "" + o.run();
}

function tagged(t: Tagged) {
    if (t.kind === "a") return t.run() + "!";
    return "" + (t.run() + 1);
}

function testShapes() {
    check("shapes", call({ run: () => "x" }) + call({ run: () => 7 }) + call({ run() { return 8.5; } }), "x78.5");
    check("tagged", tagged({ kind: "a", run: () => "x" }) + tagged({ kind: "b", run: () => 5 }), "x!6");
    const shapes: Shape[] = [{ run: () => "p" }, { run: () => 2 }];
    let s = "";
    for (const o of shapes) s += o.run() + ",";
    check("elements", s, "p,2,");
}

// A class member that returns less than the interface's may (#2705)
interface Num { run: () => number }
interface Both { run(): number | string; drop(): void; maybe: (x: number) => number | undefined }
class NumField implements Num { run = () => 2 }
class NumMethod implements Num { run() { return 3; } }
class BothMethod implements Both { run() { return "s"; } drop() { return 5; } maybe = (x: number) => x }
class BothField implements Both { n = 6; run() { return this.n; } drop() { } maybe = () => undefined }

function testMembers() {
    const nums: Num[] = [new NumField(), new NumMethod()];
    let s = "";
    for (const n of nums) s += n.run() + 0.5 + " ";
    const both: Both[] = [new BothMethod(), new BothField()];
    for (const b of both) { b.drop(); const m = b.maybe(4); s += b.run() + (m === undefined ? "none" : "" + m) + " "; }
    check("members", s, "2.5 3.5 s4 6none ");
}

function main() {
    testInferred();
    testMixed();
    testShapes();
    testMembers();
    assert(failed == 0);
    print("done.");
}
