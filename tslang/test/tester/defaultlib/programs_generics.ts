// generic methods of classes and interfaces, what a generator gives (#3004, #3005, #3013, #3021, #3022)
interface IO_t3h3<T> { or(d: T): T }
function IO_map_t3h3<T, U>(self: IO_t3h3<T>, f: (v: T) => U): IO_t3h3<U> { if (self instanceof S1_t3h3) return (self as S1_t3h3<T>).map_<U>(f); if (self instanceof N_t3h3) return (self as N_t3h3<T>).map_<U>(f); throw new TypeError("no map"); }
class S1_t3h3<T> implements IO_t3h3<T> { v: T; constructor(v: T) { this.v = v; } map_<U>(f: (v: T) => U): IO_t3h3<U> { return new S1_t3h3(f(this.v)); } or(d: T) { return this.v; } }
class N_t3h3<T> implements IO_t3h3<T> { map_<U>(f: (v: T) => U): IO_t3h3<U> { return new N_t3h3<U>(); } or(d: T) { return d; } }
const o_t3h3: IO_t3h3<number> = new S1_t3h3(2); console.log(IO_map_t3h3(o_t3h3, (x) => "v" + x).or("none")); const q_t3h3: IO_t3h3<number> = new N_t3h3<number>(); console.log(IO_map_t3h3(q_t3h3, (x) => "v" + x).or("none"));
console.log("--");
interface IO_t3i1<T> { map<U>(f: (v: T) => U): IO_t3i1<U>; or(d: T): T }
class S1_t3i1<T> implements IO_t3i1<T> { constructor(readonly v: T) {} map<U>(f: (v: T) => U): IO_t3i1<U> { return new S1_t3i1(f(this.v)); } or(d: T) { return this.v; } }
class N_t3i1<T> implements IO_t3i1<T> { map<U>(f: (v: T) => U): IO_t3i1<U> { return new N_t3i1<U>(); } or(d: T) { return d; } }
const o_t3i1: IO_t3i1<number> = new S1_t3i1(2); console.log(o_t3i1.map((x) => "v" + x).or("none"), new N_t3i1<number>().map((x) => x + 1).or(7));
console.log("--");
interface IO_t3i2<T> { map<U>(f: (v: T) => U): O_t3i2<U>; }
abstract class O_t3i2<T> implements IO_t3i2<T> { map<U>(f: (v: T) => U): O_t3i2<U> { throw new Error("abstract"); } abstract or(d: T): T; }
class S1_t3i2<T> extends O_t3i2<T> { constructor(readonly v: T) { super(); } or(d: T) { return this.v; } }
const o_t3i2: IO_t3i2<number> = new S1_t3i2(2); try { console.log(o_t3i2.map((x) => "v" + x).or("none")); } catch (e) { console.log((e as Error).message); }
console.log("--");
interface IO_t3i3<T> { map<U>(f: (v: T) => U): IO_t3i3<U>; or(d: T): T }
class S1_t3i3<T> implements IO_t3i3<T> { v: T; constructor(v: T) { this.v = v; } map<U>(f: (v: T) => U): IO_t3i3<U> { return new S1_t3i3(f(this.v)); } or(d: T) { return this.v; } }
const o_t3i3: IO_t3i3<number> = new S1_t3i3(2); const q_t3i3 = o_t3i3.map((x) => "v" + x); console.log(q_t3i3.or("none")); console.log(o_t3i3.map<string>((x) => "w" + x).or("none"));
console.log("--");
interface Base_t3i7<T> { to<R>(f: (v: T) => R): R } interface Ext_t3i7<T> extends Base_t3i7<T> { name: string } class A1_t3i7<T> implements Ext_t3i7<T> { name = "a"; v: T; constructor(v: T) { this.v = v; } to<R>(f: (v: T) => R): R { return f(this.v); } }
const e_t3i7: Ext_t3i7<string> = new A1_t3i7("x"); console.log(e_t3i7.to((s) => s + "!"));
console.log("--");
interface IO_t3j1<T> { map<U>(f: (v: T) => U): IO_t3j1<U>; or(d: T): T }
class S1_t3j1<T> implements IO_t3j1<T> { v: T; constructor(v: T) { this.v = v; } map<U>(f: (v: T) => U): IO_t3j1<U> { return new S1_t3j1(f(this.v)); } or(d: T) { return this.v; } }
class N_t3j1<T> implements IO_t3j1<T> { map<U>(f: (v: T) => U): IO_t3j1<U> { return new N_t3j1<U>(); } or(d: T) { return d; } }
const o_t3j1: IO_t3j1<number> = new S1_t3j1(2); console.log(o_t3j1.map((x) => "v" + x).or("none"));
console.log("--");
interface IO_t3j2<T> { map<U>(f: (v: T) => U): IO_t3j2<U>; or(d: T): T }
class S1_t3j2<T> implements IO_t3j2<T> { v: T; constructor(v: T) { this.v = v; } map<U>(f: (v: T) => U): IO_t3j2<U> { return new S1_t3j2(f(this.v)); } or(d: T) { return this.v; } }
class Nn_t3j2<T> implements IO_t3j2<T> { map<U>(f: (v: T) => U): IO_t3j2<U> { return new Nn_t3j2<U>(); } or(d: T) { return d; } }
const o_t3j2: IO_t3j2<number> = new S1_t3j2(2); console.log(o_t3j2.map((x) => "v" + x).or("none"), new Nn_t3j2<number>().map((x) => x + 1).or(7));
console.log("--");
abstract class O_t3j3<T> { or(d: T): T { return d; } }
class S1_t3j3<T> extends O_t3j3<T> { a<U>(u: U): O_t3j3<U> { return new S1_t3j3<U>(); } }
class N_t3j3<T> extends O_t3j3<T> { a<U>(u: U): O_t3j3<U> { return new N_t3j3<U>(); } }
function m_t3j3<T, U>(self: O_t3j3<T>, u: U): O_t3j3<U> { if (self instanceof S1_t3j3) return (self as S1_t3j3<T>).a<U>(u);
if (self instanceof N_t3j3) return (self as N_t3j3<T>).a<U>(u); throw new TypeError("x"); }
const o_t3j3: O_t3j3<number> = new S1_t3j3<number>(); console.log(m_t3j3(o_t3j3, "x").or("y"));
console.log("--");
interface IO_t3j4<T> { bind<U>(f: (v: T) => U): IO_t3j4<U>; or(d: T): T }
class S1_t3j4<T> implements IO_t3j4<T> { v: T; constructor(v: T) { this.v = v; } bind<U>(f: (v: T) => U): IO_t3j4<U> { return new S1_t3j4(f(this.v)); } or(d: T) { return this.v; } }
class N_t3j4<T> implements IO_t3j4<T> { bind<U>(f: (v: T) => U): IO_t3j4<U> { return new N_t3j4<U>(); } or(d: T) { return d; } }
const o_t3j4: IO_t3j4<number> = new S1_t3j4(2); console.log(o_t3j4.bind((x) => "v" + x).or("none"));
console.log("--");
interface IO_t3j6<T> { map<U>(f: (v: T) => U): IO_t3j6<U>; or(d: T): T }
class S1_t3j6<T> implements IO_t3j6<T> { v: T; constructor(v: T) { this.v = v; } map<U>(f: (v: T) => U): IO_t3j6<U> { return new S1_t3j6(f(this.v)); } or(d: T) { return this.v; } }
class N_t3j6<T> implements IO_t3j6<T> { map<U>(f: (v: T) => U): IO_t3j6<U> { return new N_t3j6<U>(); } or(d: T) { return d; } }
const o_t3j6: IO_t3j6<number> = new S1_t3j6(2); const z_t3j6 = o_t3j6.map((x) => "v" + x).or("none"); console.log(z_t3j6);
console.log("--");
class Seq_t3k1<T> { constructor(private s: () => Iterable<T>) {} [Symbol.iterator]() { return this.s()[Symbol.iterator](); } }
const a_t3k1 = new Seq_t3k1<number>(function* () { for (let n = 1; n < 3; n++) yield n; }); console.log([...a_t3k1].join());
console.log("--");
function go_t3k2<T>(f: () => Iterable<T>): T[] { return [...f()]; }
console.log(go_t3k2<number>(function* () { yield 1; yield 2; }).join(), go_t3k2(function* () { yield "a"; }).join());
console.log("--");
class Gen_t3k4<T> { constructor(private s: () => Generator<T>) {} all() { return [...this.s()]; } } class It_t3k4<T> { constructor(private s: () => Iterator<T>) {} first() { return this.s().next().value; } }
const a_t3k4 = new Gen_t3k4(function* () { yield 1.5; }); console.log(a_t3k4.all().join()); const b_t3k4 = new It_t3k4(function* () { yield "q"; }); console.log(b_t3k4.first());
console.log("--");
class Seq_t3k5<T> { s: () => Iterable<T>; constructor(s: () => Iterable<T>) { this.s = s; } all() { return [...this.s()]; } }
const a_t3k5 = new Seq_t3k5<number>(function* () { yield 1; }); console.log(a_t3k5.all().join());
console.log("--");
interface Headers_t3w3 { a: string } interface Event_t3w3 { id: number; kind: string } interface Map2_t3w3 { x: number } interface Node_t3w3 { v: number; next: Node_t3w3 | null } interface Request_t3w3 { url: string } interface Timer_t3w3 { t: number }
const e_t3w3: Event_t3w3[] = [{ id: 1, kind: "k" }]; console.log(e_t3w3.map((x) => x.kind + x.id).join()); const n_t3w3: Node_t3w3 = { v: 1, next: { v: 2, next: null } }; console.log(n_t3w3.next!.v); const r_t3w3: Request_t3w3 = { url: "u" }, h_t3w3: Headers_t3w3 = { a: "h" }, t_t3w3: Timer_t3w3 = { t: 1 }; console.log(r_t3w3.url, h_t3w3.a, t_t3w3.t);
console.log("--");
class B_t4b3<T> { v: T; constructor(v: T) { this.v = v; } } class S1_t4b3<T> extends B_t4b3<T> { constructor(v: T) { super(v); } }
function g_t4b3(): B_t4b3<number> { return new S1_t4b3(2); } const l_t4b3: B_t4b3<number>[] = [new S1_t4b3(1), new B_t4b3(2)]; console.log(g_t4b3().v, l_t4b3.map((x) => x.v).join());
class H_t4b3 { b: B_t4b3<number> = new S1_t4b3(5); set() { this.b = new S1_t4b3(6); } } const h_t4b3 = new H_t4b3(); console.log(h_t4b3.b.v); h_t4b3.set(); console.log(h_t4b3.b.v);
console.log("--");
console.log("done.");
