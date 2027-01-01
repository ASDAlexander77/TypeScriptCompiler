// type parameters told by the other arguments, callbacks as defaults (#3006, #3009, #3017)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

interface Base_t5a1<T> { v: T } interface Ext_t5a1<T> extends Base_t5a1<T> { name: string }
class A1_t5a1<T> implements Ext_t5a1<T> { name = "a"; v: T; constructor(v: T) { this.v = v; } } const e_t5a1: Ext_t5a1<string> = new A1_t5a1("x"); note(e_t5a1.v);
check("t5a1", "x|");

interface Base_t5a2<T> { v: T } interface Ext_t5a2<T> extends Base_t5a2<T> { name: string } const e_t5a2: Ext_t5a2<string> = { v: "x", name: "n" }; note(e_t5a2.v);
check("t5a2", "x|");

interface Base_t5a3<T> { v: T } interface Ext_t5a3<T> extends Base_t5a3<T> { name: string } class A1_t5a3 implements Ext_t5a3<string> { name = "a"; v = "x"; } const e_t5a3: Ext_t5a3<string> = new A1_t5a3(); note(e_t5a3.v);
check("t5a3", "x|");

interface Base_t5a4<T> { v: T } interface Ext_t5a4<T> extends Base_t5a4<T> { name: string } class A1_t5a4<T> implements Ext_t5a4<T> { name = "a"; v: T; constructor(v: T) { this.v = v; } } const e_t5a4: Ext_t5a4<string> = new A1_t5a4<string>("x"); note(e_t5a4.v);
check("t5a4", "x|");

interface Base_t5a5<T> { v: T; to<R>(f: (v: T) => R): R } interface Ext_t5a5<T> extends Base_t5a5<T> { name: string } class A1_t5a5 implements Ext_t5a5<string> { name = "a"; v = "x"; to<R>(f: (v: string) => R): R { return f(this.v); } } const e_t5a5: Ext_t5a5<string> = new A1_t5a5(); note(e_t5a5.v, e_t5a5.name);
check("t5a5", "x a|");

interface Base_t5a6<T> { v: T; to<R>(f: (v: T) => R): R } class A1_t5a6 implements Base_t5a6<string> { v = "x"; to<R>(f: (v: string) => R): R { return f(this.v); } } const e_t5a6: Base_t5a6<string> = new A1_t5a6(); note(e_t5a6.v);
check("t5a6", "x|");

function a_t5e4<T>(x: T, k: (x: T) => number = (v) => +v): number { return k(x); } note(a_t5e4({ q: 1 }, (o) => o.q), a_t5e4(3));
check("t5e4", "1 3|");

function a_t5e7<T>(x: T, k: (x: T) => number = (v) => 1): number { return k(x); } note(a_t5e7(3));
check("t5e7", "1|");

function a_t5e8<T>(x: T, k: (x: T) => number = (v) => 1): number { return k(x); } note(a_t5e8({ q: 1 }, (o) => o.q));
check("t5e8", "1|");

function a_t5e9(x: number, k: (x: number) => number = (v) => v + 1): number { return k(x); } note(a_t5e9(3), a_t5e9(3, (o) => o * 2));
check("t5e9", "4 6|");

type K_t5f1 = { n: number }; function p_t5f1<A, B>(a: A, f: (a: A) => B): B { return f(a); } const g_t5f1 = (xs: K_t5f1[]) => xs.length; note(p_t5f1([{ n: 1 }], g_t5f1), p_t5f1([{ n: 1 }], (xs: K_t5f1[]) => xs[0].n));
check("t5f1", "1 1|");

type K_t5f2 = { n: number }; function p_t5f2<A, B>(a: A, f: (a: A) => B): B { return f(a); } const g_t5f2 = (x: K_t5f2) => x.n; note(p_t5f2({ n: 1 }, g_t5f2), p_t5f2(3, (x: number) => x / 2)); const h_t5f2 = (x: number[]) => x.length; note(p_t5f2([1, 2], h_t5f2));
check("t5f2", "1 1.5|2|");

// an interface with a generic method, declared in a function
function local_if() { interface Base<T> { v: T; to<R>(f: (v: T) => R): R } class A1 implements Base<string> { v = "x"; to<R>(f: (v: string) => R): R { return f(this.v); } } const e: Base<string> = new A1(); note(e.v, new A1().to((v) => v + "!")); }
local_if();
check("local_if", "x x!|");

print("done.");
