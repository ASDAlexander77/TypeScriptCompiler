// ...those -mm=own refuses: programs that were run against Node, each cut to what went wrong (#2989-#3019, #3021, #3022)
interface Sale_r03 { q: 1 | 2 | 3; n: number }
function groupBy_r03<T, K>(xs: T[], key: (x: T) => K): Map<K, T[]> { const m = new Map<K, T[]>(); for (const x of xs) { const k = key(x); const l = m.get(k); if (l) l.push(x); else m.set(k, [x]); } return m; }
const s_r03: Sale_r03[] = [{ q: 1, n: 2 }, { q: 2, n: 3 }, { q: 1, n: 4 }];
console.log(groupBy_r03(s_r03, (x) => x.q).get(1)!.length);
console.log("--");
type Tree_r06 = Nd_r06 | null; interface Nd_r06 { key: number; left: Tree_r06; right: Tree_r06 }
function bfs_r06(root: Tree_r06) { const out: number[] = []; const q: Nd_r06[] = root ? [root] : []; while (q.length) { const n = q.shift()!; out.push(n.key); if (n.left) q.push(n.left); if (n.right) q.push(n.right); } return out; }
function kids_r06(n: Nd_r06): Nd_r06[] { return [n.left, n.right].filter((c): c is Nd_r06 => c !== null); }
const t_r06: Nd_r06 = { key: 2, left: { key: 1, left: null, right: null }, right: null }; console.log(bfs_r06(t_r06).join(), kids_r06(t_r06).length);
console.log("--");
type Tok_r08 = { kind: "num"; value: number } | { kind: "op"; value: "+" | "*" }; const ops_r08 = { "+": { p: 1, right: false }, "*": { p: 2, right: false } };
function f_r08(t: Tok_r08) { if (t.kind === "op") return ops_r08[t.value].p; return 0; }
function g_r08(ts: Tok_r08[]) { let top = ts.at(-1); let n = 0; while (top?.kind === "op") { n += ops_r08[top.value].p; ts.pop(); top = ts.at(-1); } return n; }
console.log(f_r08({ kind: "op", value: "*" }), g_r08([{ kind: "num", value: 1 }, { kind: "op", value: "+" }]));
console.log("--");
type H_r09 = { type: "leaf"; w: number; s: string } | { type: "branch"; w: number; l: H_r09; r: H_r09 };
const ns_r09: H_r09[] = [["a", 1] as [string, number], ["b", 2] as [string, number]].map(([s, w]) => ({ type: "leaf", s, w }));
console.log(ns_r09.map((n) => n.w).join());
console.log("--");
type V_r12 = string | number | boolean | V_r12[] | { [key: string]: V_r12 };
function look_r12(c: V_r12, p: string): V_r12 | undefined { let cur: V_r12 | undefined = c; for (const k of p.split(".")) { if (typeof cur !== "object" || Array.isArray(cur)) return undefined; cur = cur[k]; } return cur; }
console.log(look_r12({ a: { b: "x" } }, "a.b"), look_r12({ a: 1 }, "a.b"));
console.log("--");
type I_r16 = { op: "push"; value: number } | { op: "load" | "store"; name: string } | { op: "halt" };
const f_r16 = (line: string): I_r16 => { const [op, arg] = line.split(/\s+/); switch (op) { case "push": return { op, value: Number(arg) }; case "load": case "store": return { op, name: arg }; default: return { op: "halt" }; } };
console.log(JSON.stringify(f_r16("push 3")), JSON.stringify(f_r16("load x")));
console.log("--");
const q_r17: Record<string, string | string[]> = { a: ["1", "2"], b: "3" };
for (const k of Object.keys(q_r17)) console.log(([] as string[]).concat(q_r17[k]).length);
console.log("--");
abstract class O_r21<T> { abstract map<U>(f: (v: T) => U): O_r21<U>; abstract or(d: T): T; }
class S1_r21<T> extends O_r21<T> { constructor(readonly v: T) { super(); } map<U>(f: (v: T) => U): O_r21<U> { return new S1_r21(f(this.v)); } or(d: T) { return this.v; } }
class N_r21<T> extends O_r21<T> { map<U>(f: (v: T) => U): O_r21<U> { return new N_r21<U>(); } or(d: T) { return d; } }
const o_r21: O_r21<number> = new S1_r21(2); console.log(o_r21.map((x) => "v" + x).or("none"), new N_r21<number>().map((x) => x + 1).or(7));
console.log("--");
type A_r23 = { t: "a"; n: number } | { t: "b"; s: string }; function no_r23(x: never): never { throw new Error(`unexpected ${JSON.stringify(x)}`); }
function f_r23(a: A_r23) { switch (a.t) { case "a": return a.n; case "b": return a.s.length; default: return no_r23(a); } } console.log(f_r23({ t: "b", s: "xyz" }));
console.log("--");
class G_r24<K extends string> { *w(a: K): Generator<K, number, void> { yield a; return 1; } } for (const x of new G_r24<string>().w("k")) console.log(x);
console.log("--");
type Od_r25 = { c: string; n: number }; const groupBy_r25 = <T_r25>(k: (x: T_r25) => string) => (xs: T_r25[]): Record<string, T_r25[]> => { const r: Record<string, T_r25[]> = {}; for (const x of xs) (r[k(x)] ??= []).push(x); return r; };
const mapValues_r25 = <A, B_r25>(f: (a: A) => B_r25) => (r: Record<string, A>): Record<string, B_r25> => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, f(v)]));
function pipe_r25<A, B_r25, C>(a: A, f: (a: A) => B_r25, g: (b: B_r25) => C): C { return g(f(a)); }
console.log(JSON.stringify(pipe_r25([{ c: "x", n: 1 }, { c: "x", n: 2 }] as Od_r25[], groupBy_r25((o: Od_r25) => o.c), mapValues_r25((l: Od_r25[]) => l.length))));
console.log("--");
interface T_r30 { id: number; done: boolean } interface St_r30 { tasks: T_r30[]; filter: "all" | "open" }
function mk_r30(i: St_r30) { let s = i; return { get: () => s, up(p: (s: St_r30) => Partial<St_r30>) { s = { ...s, ...p(s) }; } }; }
const st_r30 = mk_r30({ tasks: [], filter: "all" }); st_r30.up((s) => ({ tasks: [...s.tasks, { id: 1, done: false }] })); st_r30.up(() => ({ filter: "open" })); console.log(st_r30.get().tasks.length, st_r30.get().filter);
console.log("--");
function lb_r32<T>(xs: T[], t: T, key: (x: T) => number = Number): number { return key(t) + key(xs[0]); } console.log(lb_r32([3, 5], 4), lb_r32([{ a: 1 }], { a: 2 }, (p) => p.a));
console.log("--");
const r_r33: any = {}; r_r33["a"] ??= []; let n_r33 = r_r33["a"]; n_r33["0"] = "x"; n_r33["1"] = "y"; r_r33["m"] ??= {}; r_r33["m"]["k"] = 1; console.log(JSON.stringify(r_r33));
console.log("--");
class Seq_r38<T> { constructor(private s: () => Iterable<T>) {} [Symbol.iterator]() { return this.s()[Symbol.iterator](); }
 static nat(a = 0) { return new Seq_r38(function* () { for (let n = a; n < 3; n++) yield n; }); }
 map<U>(f: (x: T) => U): Seq_r38<U> { const self = this; return new Seq_r38(function* () { for (const i of self) yield f(i); }); } }
console.log([...Seq_r38.nat(1).map((x) => x * 2)].join());
console.log("--");
interface Sc_r39<T> { parse(i: unknown, out_r39: string[]): T | undefined } const str_r39: Sc_r39<string> = { parse(i, o) { if (typeof i === "string") return i; o.push("bad"); return undefined; } };
const shape_r39: Record<string, Sc_r39<unknown>> = { login: str_r39 }; const out_r39: Record<string, unknown> = {}; for (const k of Object.keys(shape_r39)) out_r39[k] = shape_r39[k].parse("me", []); const r_r39 = out_r39 as { login: string }; console.log(r_r39.login);
function ob_r39<T>(): T { const o: Record<string, unknown> = {}; o["login"] = "x"; return o as T; } console.log(ob_r39<{ login: string }>().login);
console.log("--");
interface Cart_r66 { items: readonly number[]; history: readonly string[] }
const total_r66 = (s: Cart_r66) => s.items.reduce((n, i) => n + i, 0);
const all_r66: Cart_r66[] = [{ items: [1], history: [] }, { items: [5], history: ["a"] }];
const biggest_r66 = all_r66.reduce((best, s) => (total_r66(s) > total_r66(best) ? s : best));
console.log(total_r66(biggest_r66));
console.log("--");
const o_rv39: Record<string, unknown> = {}; o_rv39["login"] = "x"; const r_rv39 = o_rv39 as { login: string }; console.log(r_rv39.login);
console.log("--");
function ob_rv39b<T>(): T { const o: Record<string, unknown> = {}; o["login"] = "x"; return o as T; } console.log(ob_rv39b<{ login: string }>().login);
console.log("--");
type Tok_rv8 = { kind: "num"; value: number } | { kind: "op"; value: "+" | "*" };
function g_rv8(t?: Tok_rv8) { if (t?.kind === "op") { const s: string = t.value; console.log(s); } } g_rv8({ kind: "op", value: "*" });
function h_rv8(ts: Tok_rv8[]) { let top = ts.at(-1); while (top?.kind === "op") { const s: string = top.value; console.log(s); ts.pop(); top = ts.at(-1); } } h_rv8([{ kind: "op", value: "+" }]);
console.log("--");
console.log("done.");
