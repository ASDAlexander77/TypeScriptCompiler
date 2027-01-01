// programs that were run against Node, each cut to what went wrong (#2989-#3019, #3021, #3022)
type Cell_r07 = 0 | 1; const g_r07: Cell_r07[][] = Array.from({ length: 2 }, () => Array<Cell_r07>(3).fill(0)); g_r07[0][1] = 1; console.log(g_r07[0].join(), g_r07[1].join());
console.log("--");
interface Col_r14<T> { title: string; align?: "left" | "right"; get: (r_r14: T) => string | number; total?: boolean }
function r_r14<T>(rows: T[], cols: Col_r14<T>[]) { return rows.map((x) => cols.map((c) => String(c.get(x))).join("|")); }
console.log(r_r14([{ n: "a", q: 2 }], [{ title: "N", get: (x) => x.n }, { title: "Q", align: "right", get: (x) => x.q, total: true }]).join());
console.log("--");
interface Ct_r19<T> extends Iterable<T> { readonly size: number }
abstract class A_r19<T> implements Ct_r19<T> { protected items: T[] = []; get size() { return this.items.length; } *[Symbol.iterator](): Iterator<T> { yield* this.items; } }
class Q_r19<T> extends A_r19<T> { add(x: T) { this.items.push(x); return this; } next(): T | undefined { return this.items.shift(); } }
const q_r19 = new Q_r19<number>().add(1).add(2); console.log([...q_r19].join(), q_r19.size, q_r19.next());
console.log("--");
type Val_r36 = number | boolean | Val_r36[] | ((...args: Val_r36[]) => Val_r36); const add_r36: Val_r36 = (...a: Val_r36[]) => (a as number[]).reduce((x, y) => x + y); if (typeof add_r36 === "function") console.log(add_r36(1, 2, 3) as number);
console.log("--");
const [a_r54, b_r54] = "x".split("."); console.log(a_r54, b_r54 === undefined, b_r54 ?? "none"); const [p_r54, q_r54 = "d"] = ["1"]; console.log(p_r54, q_r54);
console.log("--");
interface Worker_r65 { name: string; max: number }
const ws_r65: Worker_r65[] = [{ name: "A", max: 4 }, { name: "B", max: 2 }];
console.log(ws_r65.map((w) => w.name + w.max).join());
console.log("--");
type V_rv12 = string | number | V_rv12[] | { [key: string]: V_rv12 }; function f_rv12(c: V_rv12 | undefined) { if (typeof c !== "object") return "n"; if (Array.isArray(c)) return "l"; return Object.keys(c).join(); } console.log(f_rv12({ a: 1 }), f_rv12([1]), f_rv12(undefined), f_rv12(2));
function g_rv12(c: V_rv12 | undefined) { if (typeof c === "object" && !Array.isArray(c)) return Object.keys(c).join(); return "no"; } console.log(g_rv12({ b: 1 }), g_rv12(3));
console.log("--");
function f_rv16(op: string) { switch (op) { case "push": return { op, v: 1 }; default: return { op: "x", v: 2 }; } } console.log(f_rv16("push").op);
type I_rv16 = { op: "push"; v: number } | { op: "halt" }; function g_rv16(op: string): I_rv16 { switch (op) { case "push": return { op, v: 1 }; default: return { op: "halt" }; } } console.log(JSON.stringify(g_rv16("push")));
function h_rv16(op: string): I_rv16 { if (op === "push") return { op, v: 1 }; return { op: "halt" }; } console.log(JSON.stringify(h_rv16("push")));
console.log("--");
function* a_rv24(): Generator<number, number, void> { yield 1; return 2; } for (const x of a_rv24()) console.log(x); function* b_rv24(): Generator<string, void, unknown> { yield "b"; } console.log([...b_rv24()].join());
console.log("--");
const a_rv7: (0 | 1)[] = [0, 0]; a_rv7[1] = 1; a_rv7.push(1); console.log(a_rv7.join(), a_rv7.indexOf(1)); a_rv7.fill(0); console.log(a_rv7.join());
console.log("--");
console.log("done.");
