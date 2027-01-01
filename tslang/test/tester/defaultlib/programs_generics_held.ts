// ...those -mm=own refuses: generic methods of classes and interfaces, what a generator gives (#3004, #3005, #3013, #3021, #3022)
abstract class O_t3h1<T> { abstract or(d: T): T;
  map<U>(f: (v: T) => U): O_t3h1<U> { if (this instanceof S1_t3h1) return (this as S1_t3h1<T>).map_<U>(f); if (this instanceof N_t3h1) return (this as N_t3h1<T>).map_<U>(f); throw new TypeError("no map"); } }
class S1_t3h1<T> extends O_t3h1<T> { v: T; constructor(v: T) { super(); this.v = v; } map_<U>(f: (v: T) => U): O_t3h1<U> { return new S1_t3h1(f(this.v)); } or(d: T) { return this.v; } }
class N_t3h1<T> extends O_t3h1<T> { map_<U>(f: (v: T) => U): O_t3h1<U> { return new N_t3h1<U>(); } or(d: T) { return d; } }
const o_t3h1: O_t3h1<number> = new S1_t3h1(2); console.log(o_t3h1.map((x) => "v" + x).or("none"), new N_t3h1<number>().map((x) => x + 1).or(7));
const q_t3h1: O_t3h1<number> = new N_t3h1<number>(); console.log(q_t3h1.map((x) => "v" + x).or("none"));
console.log("--");
interface Base_t3i4<T> { to<R>(f: (v: T) => R): R } interface Ext_t3i4<T> extends Base_t3i4<T> { name: string } class A1_t3i4<T> implements Ext_t3i4<T> { name = "a"; v: T; constructor(v: T) { this.v = v; } to<R>(f: (v: T) => R): R { return f(this.v); } }
class B1_t3i4 implements Base_t3i4<number> { to<R>(f: (v: number) => R): R { return f(7); } } const e_t3i4: Ext_t3i4<string> = new A1_t3i4("x"); const b_t3i4: Base_t3i4<number> = new B1_t3i4(); const c_t3i4: Base_t3i4<string> = e_t3i4;
console.log(e_t3i4.to((s) => s + "!"), b_t3i4.to((n) => n * 2), c_t3i4.to((s) => s.length)); const all_t3i4: Base_t3i4<number>[] = [new B1_t3i4(), new A1_t3i4(3)]; console.log(all_t3i4.map((z) => z.to((n) => n + 1)).join());
console.log("--");
interface Base_t3i6<T> { to<R>(f: (v: T) => R): R } class A1_t3i6<T> implements Base_t3i6<T> { v: T; constructor(v: T) { this.v = v; } to<R>(f: (v: T) => R): R { return f(this.v); } }
class B1_t3i6 implements Base_t3i6<number> { to<R>(f: (v: number) => R): R { return f(7); } } const b_t3i6: Base_t3i6<number> = new B1_t3i6(); const c_t3i6: Base_t3i6<string> = new A1_t3i6("x");
console.log(b_t3i6.to((n) => n * 2), c_t3i6.to((s) => s.length));
console.log("--");
function go_t3k6<T>(f: () => Iterable<T>): T[] { return [...f()]; }
console.log(go_t3k6(function* () { yield "a"; }).join());
console.log("--");
function go_t3k7<T>(f: () => Iterable<T>): T[] { return [...f()]; }
console.log(go_t3k7<number>(function* () { yield 1; yield 2.5; }).join()); const g_t3k7: () => Generator<string> = function* () { yield "z"; }; console.log([...g_t3k7()].join());
const o_t3k7: { it: () => Iterable<number> } = { it: function* () { yield 3; } }; console.log([...o_t3k7.it()].join());
console.log("--");
const g_t3k8: () => Generator<string> = function* () { yield "z"; }; console.log([...g_t3k8()].join());
console.log("--");
const o_t3k9: { it: () => Iterable<number> } = { it: function* () { yield 3; } }; console.log([...o_t3k9.it()].join());
console.log("--");
interface Bag_t3l1 { all<U>(f: (n: number) => U): U[]; pick<K>(k: K): K } class B2_t3l1 implements Bag_t3l1 { xs = [1, 2]; all<U>(f: (n: number) => U): U[] { return this.xs.map(f); } pick<K>(k: K): K { return k; } }
class B3_t3l1 implements Bag_t3l1 { all<U>(f: (n: number) => U): U[] { return [f(9)]; } pick<K>(k: K): K { return k; } }
const bs_t3l1: Bag_t3l1[] = [new B2_t3l1(), new B3_t3l1()]; for (const b of bs_t3l1) console.log(b.all((n) => "n" + n).join(), b.all((n) => n * 1.5).join(), b.pick("k"), b.pick(3));
class Holder_t3l1 { constructor(private b: Bag_t3l1) {} go() { return this.b.all((n) => [n, n]).length; } } console.log(new Holder_t3l1(new B2_t3l1()).go());
console.log("--");
function show_t3n1<T>(x: T): string { return JSON.stringify(x); } type A_t3n1 = { t: "a" } | { t: "b" };
function f_t3n1(a: A_t3n1) { switch (a.t) { case "a": return 1; case "b": return 2; default: { const n: never = a; return show_t3n1(n).length; } } } console.log(f_t3n1({ t: "a" }), f_t3n1({ t: "b" }));
console.log("--");
class B_t4b4<T> { v: T; constructor(v: T) { this.v = v; } } class S1_t4b4<T> extends B_t4b4<T> { constructor(v: T) { super(v); } } class K_t4b4<A, T> extends B_t4b4<T> { a: A; constructor(a: A, v: T) { super(v); this.a = a; } }
const c_t4b4 = true; const o_t4b4: B_t4b4<number> = c_t4b4 ? new S1_t4b4(2) : new B_t4b4(1); console.log(o_t4b4.v); const k_t4b4: B_t4b4<number> = new K_t4b4("x", 3); console.log(k_t4b4.v); const s_t4b4: B_t4b4<string> = new S1_t4b4("q"); console.log(s_t4b4.v);
const m_t4b4 = new Map<string, B_t4b4<number>>(); m_t4b4.set("a", new S1_t4b4(8)); console.log(m_t4b4.get("a")!.v); let w_t4b4: B_t4b4<string | number> = new S1_t4b4("z"); console.log(w_t4b4.v); w_t4b4 = new S1_t4b4(4); console.log(w_t4b4.v);
console.log("--");
console.log("done.");
