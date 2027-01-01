// callbacks that give objects, lists of objects with callbacks, interfaces seen as others (#2999, #3003, #3012, #3014, #3016)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

interface S_t8b1 { user: string; hits: number } function mk_t8b1(f: () => S_t8b1): S_t8b1 { return f(); } const b_t8b1 = () => ({ user: "d", hits: 1 }); note(mk_t8b1(b_t8b1).hits); let n_t8b1 = 0; const c_t8b1 = () => ({ user: "d", hits: ++n_t8b1 }); note(mk_t8b1(c_t8b1).hits, n_t8b1);
check("t8b1", "1|1 1|");

interface S_t8b2 { user: string; hits: number } class C_t8b2<T> { go(f: () => T): T { return f(); } } const b_t8b2 = () => ({ user: "d", hits: 1 }); note(new C_t8b2<S_t8b2>().go(b_t8b2).hits);
check("t8b2", "1|");

interface S_t8b5 { kind: "a" | "b"; n: number } const b_t8b5 = () => ({ kind: "a" as const, n: 1 }); const f_t8b5: () => S_t8b5 = b_t8b5; note(f_t8b5().kind); const g_t8b5 = (): S_t8b5 => ({ kind: "b", n: 2 }); const h_t8b5: () => S_t8b5 = g_t8b5; note(h_t8b5().n); const p_t8b5 = (k: number): { n: number } => ({ n: k }); const q_t8b5: (k: number) => { n: number } = p_t8b5; note(q_t8b5(1).n);
check("t8b5", "a|2|1|");

interface S_t8b6 { u: string; h: number } const shared_t8b6 = { u: "a", h: 1.5 }; const b_t8b6 = () => shared_t8b6; const f_t8b6: () => S_t8b6 = b_t8b6; f_t8b6().h = 3; note(shared_t8b6.h, f_t8b6() === f_t8b6());
check("t8b6", "3 true|");

interface S_t8c1 { u: string; h: number } const shared_t8c1 = { u: "a", h: 1 }; const s_t8c1: S_t8c1 = shared_t8c1; s_t8c1.h = 3; note(shared_t8c1.h);
check("t8c1", "3|");

interface S_t8c2 { u: string; h: number } const shared_t8c2 = { u: "a", h: 1 }; const b_t8c2 = (): S_t8c2 => shared_t8c2; b_t8c2().h = 3; note(shared_t8c2.h); const c_t8c2 = () => shared_t8c2; const s_t8c2: S_t8c2 = c_t8c2(); s_t8c2.h = 4; note(shared_t8c2.h);
check("t8c2", "3|4|");

interface S_t8d2 { u: string; h: number } const shared_t8d2 = { u: "a", h: 1 }; function take_t8d2(s: S_t8d2) { s.h = 4.5; } take_t8d2(shared_t8d2); note(shared_t8d2.h);
check("t8d2", "4.5|");

type Rule_t8e1<T> = { ok: (v: T) => boolean; msg: string }; function check_t8e1<T>(v: T, r: Rule_t8e1<T>) { return r.ok(v); } note(check_t8e1({ age: 3 }, { ok: (v) => v.age > 5, msg: "young" }));
check("t8e1", "false|");

type Rule_t8e2<T> = { ok: (v: T) => boolean; msg: string }; function check_t8e2<T>(v: T, r: Rule_t8e2<T>[]) { return r[0].ok(v); } note(check_t8e2({ age: 3 }, [{ ok: (v) => v.age > 5, msg: "young" }]));
check("t8e2", "false|");

type F_t8g1 = number | ((a: F_t8g1) => F_t8g1); const n_t8g1: F_t8g1 = 3; note(typeof n_t8g1 === "number" ? n_t8g1 + 1 : 0);
check("t8g1", "4|");

type V_t8g2 = number | boolean | V_t8g2[]; const a_t8g2: V_t8g2 = [1, [2, true]]; note(Array.isArray(a_t8g2) ? a_t8g2.length : 0);
check("t8g2", "2|");

type Val_t8g3 = number | Val_t8g3[] | ((...args: Val_t8g3[]) => Val_t8g3); const a_t8g3: Val_t8g3 = 3; note(a_t8g3 as number);
check("t8g3", "3|");

type Val_t8g4 = number | Val_t8g4[] | ((args: Val_t8g4[]) => Val_t8g4); const a_t8g4: Val_t8g4 = (x) => x.length; if (typeof a_t8g4 === "function") note(a_t8g4([1, 2]) as number);
check("t8g4", "2|");

print("done.");
