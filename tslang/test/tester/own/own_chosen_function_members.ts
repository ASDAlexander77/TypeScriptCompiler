// A member that may be missing, `run?: (a: number) => number`, given a function that may not be there: chosen beside `undefined`,
// or a value `f?: ...`. For an interface it was called one argument off, or refused (#2902); a chosen one's parameters had no types
interface O1 { run?: (a: number) => number; k: number }
function t1(): string { let out = ""; const o: O1 = { k: 1, run: 1 > 0 ? (a) => a + 1 : undefined }; out += `${o.run!(3)};`; return out; }

interface O2 { run?: (a: number) => number; k: number }
function t2(): string { let out = ""; const o: O2 = { k: 1, run: 1 > 0 ? (a) => a + 1 : (a) => a }; out += `${o.run!(3)};`; return out; }

interface O3 { run?: (a: number) => number; k: number }
function t3(): string { let out = ""; const o: O3 = { k: 1, run: (a) => a + 1 }; out += `${o.run!(3)};`; return out; }

interface O4 { run?: (a: number) => number; k: number }
function t4(): string { let out = ""; const y = (): boolean => true; function g() { const o: O4 = { k: 1, run: y() ? (a: number) => a + 1 : undefined }; out += `${o.run!(3)};`; } g(); return out; }

interface O5 { run: ((a: number) => number) | undefined; k: number }
function t5(): string { let out = ""; function g(f?: (a: number) => number) { const o: O5 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

interface O6 { run: ((a: number) => number) | null; k: number }
function t6(): string { let out = ""; function g(f: ((a: number) => number) | null) { const o: O6 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

interface O7 { run?: (a: number) => number; k: number }
interface P7 { cb?: (a: number) => number }
function t7(): string { let out = ""; function g(p: P7) { const q: O7 = { k: 1, run: p.cb }; out += `${q.run!(3)};`; } g({ cb: (a) => a * 2 }); return out; }

interface O8<T> { run?: (a: T) => T; k: number }
function t8(): string { let out = ""; function g<T>(v: T, on: boolean) { const o: O8<T> = { k: 1, run: on ? (a) => a : undefined }; return o.run ? o.run(v) : v; } out += `${g(5, true)} ${g("s", true)} ${g("t", false)};`; return out; }

type O9 = { run?: (a: number) => number; k: number };
function t9(): string { let out = ""; function g(f?: (a: number) => number) { const o: O9 = { k: 1, run: f }; out += `${o.run ? o.run(3) : -1};`; } g((a) => a * 2); return out; }

type O10 = { run?: (a: number) => number; k: number };
function t10(): string { let out = ""; function g(f?: (a: number) => number) { const o: O10 = { k: 1, run: f }; out += `${o.run ? o.run(3) : -1};`; } g(); return out; }

type O11 = { run?: (a: number) => number; k: number };
function t11(): string { let out = ""; function g(n: number, f?: (a: number) => number) { const o: O11 = { k: 1, run: f }; out += `${o.run?.(3) ?? -1};`; } const z = 5; g(1, (a) => a * z); return out; }

type O12 = { run: ((a: number) => number) | undefined; k: number };
function t12(): string { let out = ""; function g(f?: (a: number) => number) { const o: O12 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

type O13 = { run: ((a: number) => number) | null; k: number };
function t13(): string { let out = ""; function g(f: ((a: number) => number) | null) { const o: O13 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

type O14 = { run?: (a: number) => number; k: number };
function t14(): string { let out = ""; function g(f?: (a: number) => number) { const p = { k: 1, run: f }; const o: O14 = p; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

type O15 = { run?: (a: number) => number; k: number };
function t15(): string { let out = ""; function g(o: O15, f?: (a: number) => number) { const q: O15 = { ...o, run: f }; out += `${q.run!(3)};`; } g({ k: 1 }, (a) => a * 2); return out; }

type O16 = { run?: (a: number) => number; k: number };
function t16(): string { let out = ""; function g(run?: (a: number) => number) { const q: O16 = { k: 1, run }; out += `${q.run!(3)};`; } g((a) => a * 2); return out; }

type O17 = { run?: (a: number) => number; k: number };
type P17 = { cb?: (a: number) => number };
function t17(): string { let out = ""; function g(p: P17) { const q: O17 = { k: 1, run: p.cb }; out += `${q.run!(3)};`; } g({ cb: (a) => a * 2 }); return out; }

type O18 = { say?: (a: string) => string };
class C18 { o: O18 = {}; set(f?: (a: string) => string) { this.o = { say: f }; } }
function t18(): string { let out = ""; const c = new C18(); const pre = "a" + 1; c.set((a) => pre + a); out += `${c.o.say!("b")};`; c.set(); out += `${c.o.say === undefined};`; c.set((a) => a + a); out += `${c.o.say!("b")};`; return out; }

type O19 = { say?: (a: string) => string; next?: () => number };
function t19(): string { let out = ""; function g(a?: (a: string) => string, b?: () => number) { const o: O19 = { say: a, next: b }; out += `${o.say ? o.say("s") : "none"} ${o.next ? o.next() : -1};`; } g(); g((a) => a + 1); g(undefined, () => 4); g((a) => a + 2, () => 5); return out; }

function check(name: string, got: string, wanted: string) {
    assert(got == wanted, name);
}

function main() {
    check("t1", t1(), "4;");
    check("t2", t2(), "4;");
    check("t3", t3(), "4;");
    check("t4", t4(), "4;");
    check("t5", t5(), "6;");
    check("t6", t6(), "6;");
    check("t7", t7(), "6;");
    check("t8", t8(), "5 s t;");
    check("t9", t9(), "6;");
    check("t10", t10(), "-1;");
    check("t11", t11(), "15;");
    check("t12", t12(), "6;");
    check("t13", t13(), "6;");
    check("t14", t14(), "6;");
    check("t15", t15(), "6;");
    check("t16", t16(), "6;");
    check("t17", t17(), "6;");
    check("t18", t18(), "a1b;true;bb;");
    check("t19", t19(), "none -1;s1 -1;none 4;s2 5;");
    print("done.");
}
