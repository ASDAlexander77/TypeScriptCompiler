// generic methods of classes and interfaces, what a generator gives (#3004, #3005, #3013, #3021, #3022)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

interface Base_t3i8<T> { v: T; to<R>(f: (v: T) => R): R } interface Ext_t3i8<T> extends Base_t3i8<T> { name: string } class A1_t3i8<T> implements Ext_t3i8<T> { name = "a"; v: T; constructor(v: T) { this.v = v; } to<R>(f: (v: T) => R): R { return f(this.v); } }
const e_t3i8: Ext_t3i8<string> = new A1_t3i8("x"); note(e_t3i8.v);
check("t3i8", "x|");

interface Worker_t3w1 { name: string }
const w_t3w1: Worker_t3w1 = { name: "A" }; note(w_t3w1.name);
check("t3w1", "A|");

interface Worker_t3w2 { name: string; max: number }
function f_t3w2(w: Worker_t3w2) { return w.name + w.max; } note(f_t3w2({ name: "A", max: 4 })); const ws_t3w2: Worker_t3w2[] = [{ name: "A", max: 4 }]; note(ws_t3w2.length, ws_t3w2[0].max);
check("t3w2", "A4|1 4|");

abstract class O_t4b1<T> { abstract or(d: T): T; }
class S1_t4b1<T> extends O_t4b1<T> { v: T; constructor(v: T) { super(); this.v = v; } or(d: T) { return this.v; } }
const o_t4b1: O_t4b1<number> = new S1_t4b1(2); note(o_t4b1.or(7));
check("t4b1", "2|");

class B_t4b2<T> { v: T; constructor(v: T) { this.v = v; } } class S1_t4b2<T> extends B_t4b2<T> { constructor(v: T) { super(v); } }
const o_t4b2: B_t4b2<number> = new S1_t4b2(2); note(o_t4b2.v); function f_t4b2(b: B_t4b2<number>) { return b.v; } note(f_t4b2(new S1_t4b2(2)), f_t4b2(new B_t4b2(3)));
check("t4b2", "2|2 3|");

print("done.");
