// ...those -mm=own refuses: callbacks that give objects, lists of objects with callbacks, interfaces seen as others (#2999, #3003, #3012, #3014, #3016)
interface C_t8a7<T> { t: string; get: (r: T) => number } function many_t8a7<T>(c: C_t8a7<T>[], rows: T[]) { return rows.map((r) => c[0].get(r)).join(); } console.log(many_t8a7([{ t: "N", get: (x) => x.n * 2 }], [{ n: 1.5 }]));
function groups_t8a7<T, K extends string>(rows: T[], by: { name: K; key: (r: T) => string }[]): Record<string, number> { const o: Record<string, number> = {}; for (const b of by) for (const r of rows) { const k = b.name + b.key(r); o[k] = (o[k] ?? 0) + 1; } return o; } console.log(JSON.stringify(groups_t8a7([{ a: "x", b: 1 }], [{ name: "a", key: (r) => r.a }, { name: "b", key: (r) => String(r.b) }])));
console.log("--");
type Rule_t8a8<T> = { ok(v: T): boolean; msg: string }; function check_t8a8<T>(v: T, rules: Rule_t8a8<T>[]) { return rules.filter((r) => !r.ok(v)).map((r) => r.msg); } console.log(check_t8a8({ age: 3 }, [{ ok: (v) => v.age > 5, msg: "young" }, { ok(v) { return v.age > 1; }, msg: "tiny" }]).join());
class Form_t8a8<T> { constructor(private rs: Rule_t8a8<T>[]) {} run(v: T) { return check_t8a8(v, this.rs).length; } } console.log(new Form_t8a8<{ n: number }>([{ ok: (v) => v.n > 1, msg: "m" }]).run({ n: 0 })); function one_t8a8<T>(v: T, f: { g: (x: T) => number }[] = []) { return f.length; } console.log(one_t8a8(3), one_t8a8("s", [{ g: (x) => x.length }]));
console.log("--");
type Rule_t8e3<T> = { ok: (v: T) => boolean; msg: string }; function check_t8e3<T>(v: T, r: Rule_t8e3<T>[]) { return r.filter((r) => r.ok(v)).length; } console.log(check_t8e3({ age: 3 }, [{ ok: (v) => v.age > 5, msg: "young" }]));
console.log("--");
interface Rule_t8e4<T> { ok(v: T): boolean; msg: string } function check_t8e4<T>(v: T, r: Rule_t8e4<T>[]) { return r.filter((r) => r.ok(v)).length; } console.log(check_t8e4({ age: 3 }, [{ ok: (v) => v.age > 1, msg: "young" }, { ok(v) { return v.age > 2; }, msg: "q" }]));
console.log("--");
type Rule_t8e5<T> = { ok(v: T): boolean; msg: string }; const rs_t8e5: Rule_t8e5<{ age: number }>[] = [{ ok: (v) => v.age > 1, msg: "young" }, { ok(v) { return v.age > 2; }, msg: "q" }]; console.log(rs_t8e5.filter((r) => r.ok({ age: 2 })).length);
console.log("--");
const ps_t8f3 = [1.5, 2.25]; console.log(ps_t8f3.reduce((a, p) => { a[0] += p; return a; }, [0, 0]).join());
console.log("--");
const ws_t8f5 = ["a", "b", "a"]; const c_t8f5 = ws_t8f5.reduce((a, w) => { a[w === "a" ? 0 : 1]++; return a; }, [0, 0]); console.log(c_t8f5.join(), c_t8f5[0] + 1); const ns_t8f5: number[] = ws_t8f5.reduce((a, w) => a.concat(w.length), [1]); console.log(ns_t8f5.join());
const m_t8f5 = [[1, 2], [3, 4]].reduce((a, r) => a.map((x, i) => x + r[i] / 2), [0, 0]); console.log(m_t8f5.join()); let ix_t8f5 = [1, 2, 3].reduce((a, n) => (n % 2 ? [...a, n] : a), [0]); console.log(ix_t8f5.length, ws_t8f5[ix_t8f5[1]]);
console.log("--");
interface P_t8i1<T> { v: T; s(a: number): T } class K_t8i1 implements P_t8i1<string> { v = "c"; s(a: number) { return this.v + a; } }
const k_t8i1 = new K_t8i1(); const p_t8i1: P_t8i1<string> = k_t8i1; const u_t8i1: P_t8i1<unknown> = p_t8i1; k_t8i1.v = "m"; console.log(u_t8i1.v, u_t8i1.s(1)); u_t8i1.v = "z"; console.log(k_t8i1.v); const us_t8i1: P_t8i1<unknown>[] = [p_t8i1, p_t8i1]; console.log(us_t8i1.map((x) => x.s(2)).join()); const n_t8i1: P_t8i1<number> = { v: 1, s: (a) => a * 2.5 }; const un_t8i1: P_t8i1<unknown> = n_t8i1; console.log(un_t8i1.v, un_t8i1.s(3));
console.log("--");
type Lazy_t8j2 = number | (() => Lazy_t8j2); function force_t8j2(v: Lazy_t8j2): number { while (typeof v === "function") v = v(); return v; } console.log(force_t8j2(() => () => 5), force_t8j2(2.5));
type Env_t8j2 = Map<string, Val_t8j2>; type Val_t8j2 = number | string | ((args: Val_t8j2[], env_t8j2: Env_t8j2) => Val_t8j2); const env_t8j2: Env_t8j2 = new Map<string, Val_t8j2>(); env_t8j2.set("+", (a) => (a[0] as number) + (a[1] as number)); env_t8j2.set("x", 2); const f_t8j2 = env_t8j2.get("+"); if (typeof f_t8j2 === "function") console.log(f_t8j2([1, 2.5], env_t8j2)); console.log(env_t8j2.get("x"));
console.log("--");
type U_t8j3 = number | string | (() => number); const a_t8j3: U_t8j3[] = [1, "b", () => 3]; for (const x of a_t8j3) console.log(x); type Val_t8j3 = number | string | boolean | null | Val_t8j3[] | ((...a_t8j3: Val_t8j3[]) => Val_t8j3); const v_t8j3: Val_t8j3 = [1, ["a", true], null]; console.log(v_t8j3); const w_t8j3: Val_t8j3 = (...a_t8j3) => a_t8j3.length;
console.log("--");
console.log("done.");
