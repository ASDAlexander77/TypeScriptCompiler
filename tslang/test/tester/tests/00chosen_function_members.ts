// A member that may be missing, `run?: (a: number) => number`, given a function that may not be there: chosen beside `undefined`,
// or a value `f?: ...`. For an interface it was called one argument off, or refused (#2902); a chosen one's parameters had no types
interface O1 { run?: (a: number) => number; k: number }
function t1(): string { let out = ""; const o: O1 = { k: 1, run: 1 > 0 ? (a) => a + 1 : undefined }; out += `${o.run!(3)};`; return out; }

interface O2 { run?: (a: number) => number; k: number }
function t2(): string { let out = ""; const o: O2 = { k: 1, run: 1 > 0 ? (a) => a + 1 : (a) => a }; out += `${o.run!(3)};`; return out; }

type O3 = { run?: (a: number) => number; k: number };
function t3(): string { let out = ""; const o: O3 = { k: 1, run: 1 > 0 ? (a) => a + 1 : undefined }; out += `${o.run!(3)};`; return out; }


function t4(): string { let out = ""; const y = 5 > 3; const f: ((a: number) => number) | undefined = y ? (a) => a + 1 : undefined; out += `${f!(3)};`; return out; }

interface O5 { run?: (a: number) => number; k: number }
function t5(): string { let out = ""; const o: O5 = { k: 1, run: (a) => a + 1 }; out += `${o.run!(3)};`; return out; }

interface O6 { run?: (a: number) => number; k: number }
function t6(): string { let out = ""; const y = (): boolean => true; function g() { const o: O6 = { k: 1, run: y() ? (a: number) => a + 1 : undefined }; out += `${o.run!(3)};`; } g(); return out; }

interface O7 { run?: (a: number, b: number) => number; k: number }
function t7(): string { let out = ""; const y = (): boolean => true; function g(n: number) { const o: O7 = { k: 1, run: y() ? (a, b) => a + b * n : undefined }; out += `${o.run!(3, 4)};`; } g(2); return out; }

interface O8 { run?: (a: number) => number; k: number }
function t8(): string { let out = ""; function g(f?: (a: number) => number) { const o: O8 = { k: 1, run: f }; out += `${o.run ? o.run(3) : -1};`; } g((a) => a * 2); return out; }

interface O9 { run?: (a: number) => number; k: number }
function t9(): string { let out = ""; function g(f?: (a: number) => number) { const o: O9 = { k: 1, run: f }; out += `${o.run ? o.run(3) : -1};`; } g(); return out; }

interface O10 { run?: (a: number) => number; k: number }
function t10(): string { let out = ""; function g(n: number, f?: (a: number) => number) { const o: O10 = { k: 1, run: f }; out += `${o.run?.(3) ?? -1};`; } const z = 5; g(1, (a) => a * z); return out; }

interface O11 { run: ((a: number) => number) | undefined; k: number }
function t11(): string { let out = ""; function g(f?: (a: number) => number) { const o: O11 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

interface O12 { run: ((a: number) => number) | null; k: number }
function t12(): string { let out = ""; function g(f: ((a: number) => number) | null) { const o: O12 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

interface O13 { run?: (a: number) => number; k: number }
function t13(): string { let out = ""; function g(f?: (a: number) => number) { const l: O13[] = []; l.push({ k: 1, run: f }, { k: 2 }); out += `${l[0].run!(3)};`; } g((a) => a * 2); return out; }

interface O14 { run?: (a: number) => number; k: number }
function t14(): string { let out = ""; function g(o: O14, f?: (a: number) => number) { const q: O14 = { ...o, run: f }; out += `${q.run!(3)};`; } g({ k: 1 }, (a) => a * 2); return out; }

interface O15 { run?: (a: number) => number; k: number }
function t15(): string { let out = ""; function g(run?: (a: number) => number) { const q: O15 = { k: 1, run }; out += `${q.run!(3)};`; } g((a) => a * 2); return out; }

interface O16 { run?: (a: number) => number; k: number }
interface P16 { cb?: (a: number) => number }
function t16(): string { let out = ""; function g(p: P16) { const q: O16 = { k: 1, run: p.cb }; out += `${q.run!(3)};`; } g({ cb: (a) => a * 2 }); return out; }

interface O17 { run(a: number): number; k: number }
function t17(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O17 = { k: 1, run: y(n) ? (a) => a + n : (a) => a - n }; out += `${o.run(3)};`; } g(2); g(1); return out; }

interface O18 { run?(a: number): number; k: number }
function t18(): string { let out = ""; function g(n: number): O18 { return { k: n, run: n > 1 ? (a) => a + n : undefined }; } const p = g(2), q = g(1); out += `${p.run ? p.run(3) : -1} ${q.run ? q.run(3) : -1} ${p.k} ${q.k};`; return out; }

interface O19 { say?: (a: string) => string; k: number }
function t19(): string { let out = ""; function g(l: O19[], pre: string, n: number) { const all = pre + "!" + n; l.push({ k: n, say: n > 1 ? (a) => all + a : undefined }); } const l: O19[] = []; g(l, "x", 1); g(l, "y", 2); g(l, "z", 3); let s = ""; for (const o of l) s += o.say?.("q") ?? "-"; out += `${s} ${s.length};`; return out; }

interface O20 { say?: (a: string) => string }
class C20 { o: O20 = {}; set(f?: (a: string) => string) { this.o = { say: f }; } }
function t20(): string { let out = ""; const c = new C20(); const pre = "a" + 1; c.set((a) => pre + a); out += `${c.o.say!("b")};`; c.set(); out += `${c.o.say === undefined};`; c.set((a) => a + a); out += `${c.o.say!("b")};`; return out; }

interface O21 { say?: (a: string) => string; next?: () => number }
function t21(): string { let out = ""; function g(a?: (a: string) => string, b?: () => number) { const o: O21 = { say: a, next: b }; out += `${o.say ? o.say("s") : "none"} ${o.next ? o.next() : -1};`; } g(); g((a) => a + 1); g(undefined, () => 4); g((a) => a + 2, () => 5); return out; }

interface O22 { run?: (a: number) => void; k: number }
function t22(): string { let out = ""; let t = 0; function g(on: boolean) { const o: O22 = { k: 1, run: on ? (a) => { t += a; } : undefined }; o.run?.(5); o.run?.(6); } g(true); g(false); out += `${t};`; return out; }

interface O23<T> { run?: (a: T) => T; k: number }
function t23(): string { let out = ""; function g<T>(v: T, on: boolean) { const o: O23<T> = { k: 1, run: on ? (a) => a : undefined }; return o.run ? o.run(v) : v; } out += `${g(5, true)} ${g("s", true)} ${g("t", false)};`; return out; }

interface O24 { run?: (a: number) => number; k: number }
function t24(): string { let out = ""; function g(o: O24): number { return o.run?.(2) ?? 0; } const f = (a: number) => a * 9; out += `${g({ k: 1, run: f })} ${g({ k: 1 })} ${g({ k: 1, run: undefined })};`; const h: ((a: number) => number) | undefined = g({ k: 1 }) > 0 ? undefined : f; out += `${g({ k: 1, run: h })};`; return out; }

interface O25 { run?: (a: number) => number; k: number }
function t25(): string { let out = ""; const t: O25 = { k: 1, run: ((n: number) => n > 0)(1) ? (a) => a + 1 : undefined }; out += `${t.run!(1)};`; const e: O25[] = [{ k: 1, run: t.k > 1 ? (a) => a : undefined }, { k: 2, run: t.k > 0 ? (a) => a * 3 : undefined }]; out += `${e[0].run === undefined} ${e[1].run!(4)};`; return out; }

type O26 = { run?: (a: number) => number; k: number };
function t26(): string { let out = ""; const o: O26 = { k: 1, run: 1 > 0 ? (a) => a + 1 : undefined }; out += `${o.run!(3)};`; return out; }

type O27 = { run?: (a: number) => number; k: number };
function t27(): string { let out = ""; const o: O27 = { k: 1, run: 1 > 0 ? (a) => a + 1 : (a) => a }; out += `${o.run!(3)};`; return out; }

type O28 = { run?: (a: number) => number; k: number };
function t28(): string { let out = ""; const o: O28 = { k: 1, run: 1 > 0 ? (a) => a + 1 : undefined }; out += `${o.run!(3)};`; return out; }


function t29(): string { let out = ""; const y = 5 > 3; const f: ((a: number) => number) | undefined = y ? (a) => a + 1 : undefined; out += `${f!(3)};`; return out; }

type O30 = { run?: (a: number) => number; k: number };
function t30(): string { let out = ""; const o: O30 = { k: 1, run: (a) => a + 1 }; out += `${o.run!(3)};`; return out; }

type O31 = { run?: (a: number) => number; k: number };
function t31(): string { let out = ""; const y = (): boolean => true; function g() { const o: O31 = { k: 1, run: y() ? (a: number) => a + 1 : undefined }; out += `${o.run!(3)};`; } g(); return out; }

type O32 = { run?: (a: number, b: number) => number; k: number };
function t32(): string { let out = ""; const y = (): boolean => true; function g(n: number) { const o: O32 = { k: 1, run: y() ? (a, b) => a + b * n : undefined }; out += `${o.run!(3, 4)};`; } g(2); return out; }

type O33 = { run?: (a: number) => number; k: number };
function t33(): string { let out = ""; function g(f?: (a: number) => number) { const o: O33 = { k: 1, run: f }; out += `${o.run ? o.run(3) : -1};`; } g((a) => a * 2); return out; }

type O34 = { run?: (a: number) => number; k: number };
function t34(): string { let out = ""; function g(f?: (a: number) => number) { const o: O34 = { k: 1, run: f }; out += `${o.run ? o.run(3) : -1};`; } g(); return out; }

type O35 = { run?: (a: number) => number; k: number };
function t35(): string { let out = ""; function g(n: number, f?: (a: number) => number) { const o: O35 = { k: 1, run: f }; out += `${o.run?.(3) ?? -1};`; } const z = 5; g(1, (a) => a * z); return out; }

type O36 = { run: ((a: number) => number) | undefined; k: number };
function t36(): string { let out = ""; function g(f?: (a: number) => number) { const o: O36 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

type O37 = { run: ((a: number) => number) | null; k: number };
function t37(): string { let out = ""; function g(f: ((a: number) => number) | null) { const o: O37 = { k: 1, run: f }; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

type O38 = { run?: (a: number) => number; k: number };
function t38(): string { let out = ""; function g(f?: (a: number) => number) { const p = { k: 1, run: f }; const o: O38 = p; out += `${o.run!(3)};`; } g((a) => a * 2); return out; }

type O39 = { run?: (a: number) => number; k: number };
function t39(): string { let out = ""; function g(f?: (a: number) => number) { const l: O39[] = []; l.push({ k: 1, run: f }, { k: 2 }); out += `${l[0].run!(3)};`; } g((a) => a * 2); return out; }

type O40 = { run?: (a: number) => number; k: number };
function t40(): string { let out = ""; function g(o: O40, f?: (a: number) => number) { o.run = f; out += `${o.run!(3)};`; } g({ k: 1 }, (a) => a * 2); return out; }

type O41 = { run?: (a: number) => number; k: number };
function t41(): string { let out = ""; function g(o: O41, f?: (a: number) => number) { const q: O41 = { ...o, run: f }; out += `${q.run!(3)};`; } g({ k: 1 }, (a) => a * 2); return out; }

type O42 = { run?: (a: number) => number; k: number };
function t42(): string { let out = ""; function g(run?: (a: number) => number) { const q: O42 = { k: 1, run }; out += `${q.run!(3)};`; } g((a) => a * 2); return out; }

type O43 = { run?: (a: number) => number; k: number };
type P43 = { cb?: (a: number) => number };
function t43(): string { let out = ""; function g(p: P43) { const q: O43 = { k: 1, run: p.cb }; out += `${q.run!(3)};`; } g({ cb: (a) => a * 2 }); return out; }

type O44 = { run(a: number): number; k: number };
function t44(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O44 = { k: 1, run: y(n) ? (a) => a + n : (a) => a - n }; out += `${o.run(3)};`; } g(2); g(1); return out; }

type O45 = { run?(a: number): number; k: number };
function t45(): string { let out = ""; function g(n: number): O45 { return { k: n, run: n > 1 ? (a) => a + n : undefined }; } const p = g(2), q = g(1); out += `${p.run ? p.run(3) : -1} ${q.run ? q.run(3) : -1} ${p.k} ${q.k};`; return out; }

type O46 = { say?: (a: string) => string; k: number };
function t46(): string { let out = ""; function g(l: O46[], pre: string, n: number) { const all = pre + "!" + n; l.push({ k: n, say: n > 1 ? (a) => all + a : undefined }); } const l: O46[] = []; g(l, "x", 1); g(l, "y", 2); g(l, "z", 3); let s = ""; for (const o of l) s += o.say?.("q") ?? "-"; out += `${s} ${s.length};`; return out; }

type O47 = { say?: (a: string) => string };
class C47 { o: O47 = {}; set(f?: (a: string) => string) { this.o = { say: f }; } }
function t47(): string { let out = ""; const c = new C47(); const pre = "a" + 1; c.set((a) => pre + a); out += `${c.o.say!("b")};`; c.set(); out += `${c.o.say === undefined};`; c.set((a) => a + a); out += `${c.o.say!("b")};`; return out; }

type O48 = { say?: (a: string) => string; next?: () => number };
function t48(): string { let out = ""; function g(a?: (a: string) => string, b?: () => number) { const o: O48 = { say: a, next: b }; out += `${o.say ? o.say("s") : "none"} ${o.next ? o.next() : -1};`; } g(); g((a) => a + 1); g(undefined, () => 4); g((a) => a + 2, () => 5); return out; }

type O49 = { run?: (a: number) => void; k: number };
function t49(): string { let out = ""; let t = 0; function g(on: boolean) { const o: O49 = { k: 1, run: on ? (a) => { t += a; } : undefined }; o.run?.(5); o.run?.(6); } g(true); g(false); out += `${t};`; return out; }

type O50<T> = { run?: (a: T) => T; k: number };
function t50(): string { let out = ""; function g<T>(v: T, on: boolean) { const o: O50<T> = { k: 1, run: on ? (a) => a : undefined }; return o.run ? o.run(v) : v; } out += `${g(5, true)} ${g("s", true)} ${g("t", false)};`; return out; }

type O51 = { run?: (a: number) => number; k: number };
function t51(): string { let out = ""; function g(o: O51): number { return o.run?.(2) ?? 0; } const f = (a: number) => a * 9; out += `${g({ k: 1, run: f })} ${g({ k: 1 })} ${g({ k: 1, run: undefined })};`; const h: ((a: number) => number) | undefined = g({ k: 1 }) > 0 ? undefined : f; out += `${g({ k: 1, run: h })};`; return out; }

type O52 = { run?: (a: number) => number; k: number };
function t52(): string { let out = ""; const t: O52 = { k: 1, run: ((n: number) => n > 0)(1) ? (a) => a + 1 : undefined }; out += `${t.run!(1)};`; const e: O52[] = [{ k: 1, run: t.k > 1 ? (a) => a : undefined }, { k: 2, run: t.k > 0 ? (a) => a * 3 : undefined }]; out += `${e[0].run === undefined} ${e[1].run!(4)};`; return out; }

type O53 = { run(a: string): string; k: number };
function t53(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O53 = { k: 1, run: y(n) ? (a) => a + n : (a) => a.length + "" }; out += `${o.run("xy")};`; } g(2); g(1); return out; }

interface O54 { run(a: string): string; k: number }
function t54(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O54 = { k: 1, run: y(n) ? (a) => a + n : (a) => a.length + "" }; out += `${o.run("xy")};`; } g(2); g(1); return out; }

type O55 = { run(a: string): string; k: number };
function t55(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O55 = { k: 1, run: y(n) ? (a) => a : (a) => a + "z" }; out += `${o.run("xy")};`; } g(2); g(1); return out; }

interface O56 { run(a: string): string; k: number }
function t56(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O56 = { k: 1, run: y(n) ? (a) => a : (a) => a + "z" }; out += `${o.run("xy")};`; } g(2); g(1); return out; }

interface P57 { x: number }
interface O57 { run?(a: P57): number }
function t57(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O57 = { run: y(n) ? function (a) { return a.x + n; } : (a) => a.x * 5 }; out += `${o.run!({ x: 3 })};`; } g(2); g(1); return out; }

interface P58 { x: number }
interface O58 { run?(a: P58[]): number }
function t58(): string { let out = ""; const y = (n: number): boolean => n > 1; function g(n: number) { const o: O58 = { run: y(n) ? (l) => l[1].x + n : undefined }; out += `${o.run?.([{ x: 3 }, { x: 4 }]) ?? "no"};`; } g(2); g(1); return out; }

function check(name: string, got: string, wanted: string) {
    assert(got == wanted, name);
}

function main() {
    check("t1", t1(), "4;");
    check("t2", t2(), "4;");
    check("t3", t3(), "4;");
    check("t4", t4(), "4;");
    check("t5", t5(), "4;");
    check("t6", t6(), "4;");
    check("t7", t7(), "11;");
    check("t8", t8(), "6;");
    check("t9", t9(), "-1;");
    check("t10", t10(), "15;");
    check("t11", t11(), "6;");
    check("t12", t12(), "6;");
    check("t13", t13(), "6;");
    check("t14", t14(), "6;");
    check("t15", t15(), "6;");
    check("t16", t16(), "6;");
    check("t17", t17(), "5;2;");
    check("t18", t18(), "5 -1 2 1;");
    check("t19", t19(), "-y!2qz!3q 9;");
    check("t20", t20(), "a1b;true;bb;");
    check("t21", t21(), "none -1;s1 -1;none 4;s2 5;");
    check("t22", t22(), "11;");
    check("t23", t23(), "5 s t;");
    check("t24", t24(), "18 0 0;18;");
    check("t25", t25(), "2;true 12;");
    check("t26", t26(), "4;");
    check("t27", t27(), "4;");
    check("t28", t28(), "4;");
    check("t29", t29(), "4;");
    check("t30", t30(), "4;");
    check("t31", t31(), "4;");
    check("t32", t32(), "11;");
    check("t33", t33(), "6;");
    check("t34", t34(), "-1;");
    check("t35", t35(), "15;");
    check("t36", t36(), "6;");
    check("t37", t37(), "6;");
    check("t38", t38(), "6;");
    check("t39", t39(), "6;");
    check("t40", t40(), "6;");
    check("t41", t41(), "6;");
    check("t42", t42(), "6;");
    check("t43", t43(), "6;");
    check("t44", t44(), "5;2;");
    check("t45", t45(), "5 -1 2 1;");
    check("t46", t46(), "-y!2qz!3q 9;");
    check("t47", t47(), "a1b;true;bb;");
    check("t48", t48(), "none -1;s1 -1;none 4;s2 5;");
    check("t49", t49(), "11;");
    check("t50", t50(), "5 s t;");
    check("t51", t51(), "18 0 0;18;");
    check("t52", t52(), "2;true 12;");
    check("t53", t53(), "xy2;2;");
    check("t54", t54(), "xy2;2;");
    check("t55", t55(), "xy;xyz;");
    check("t56", t56(), "xy;xyz;");
    check("t57", t57(), "5;15;");
    check("t58", t58(), "6;no;");
    print("done.");
}
