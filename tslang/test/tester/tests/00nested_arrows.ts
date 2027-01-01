// arrow functions in arrow functions, each made a fixed number of times: twice at each level, and given to generics three times, before (#2943)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_na1() {
    function each<T>(xs: T[], f: (x: T) => void) { for (const x of xs) f(x); } function m<T, R>(xs: T[], f: (x: T) => R): R[] { const r: R[] = []; for (const x of xs) r.push(f(x)); return r; } const a = [1, 2]; let s = 0; each(a, x => { each(a, y => { each(a, z => { s += x * y * z; }); }); }); note(s); note(m(a, x => m(a, y => m(a, z => x + y + z)))[1][1][1]);
}
in_na1();
check("na1", "27|6|");

function in_na2() {
    function m<T, R>(xs: T[], f: (x: T) => R): R[] { const r: R[] = []; for (const x of xs) r.push(f(x)); return r; } function g(k: number) { const t = "t"; return m([1, 2], x => m(["a", "b"], y => { const w = y + t; return m([true, false], z => (z ? w : t) + k + x); })); } note(g(7)[1][0][0], g(7)[0][1][1]);
}
in_na2();
check("na2", "at72 t71|");

function in_na3() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } const got: string[] = []; const r = m(1, a => { got.push("a" + a); return m("s", b => { got.push(b + a); return m({ n: 3 }, c => { got.push(b + c.n); return c.n + a; }); }); }); note(r); for (const q of got) note(q);
}
in_na3();
check("na3", "4|a1|s1|s3|");

function in_na4() {
    function run(f: () => void) { f(); } let v: string | number = 1; run(() => { v = "abc"; run(() => { if (typeof v == "string") { note(v.length); v = 5; } run(() => { note(typeof v); }); }); }); note(typeof v);
}
in_na4();
check("na4", "3|number|number|");

function in_na5() {
    function run<T>(f: () => T): T { return f(); } const o = run(() => ({ a: 1, f: () => run(() => ({ b: "x", g: (n: number) => run(() => n + 1) })) })); note(o.a, o.f().b, o.f().g(4));
}
in_na5();
check("na5", "1 x 5|");

function in_na6() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } function opt(n: number) { return m(n, x => { if (x > 1) { return m(x, y => y > 2 ? "big" : null); } return null; }); } note(opt(3)); note(opt(2) === null, opt(1) === null);
}
in_na6();
check("na6", "big|true true|");

function in_na8() {
    function run(f: () => void) { f(); } const log: number[] = []; for (let i = 0; i < 3; i++) { run(() => { const j = i * 2; run(() => { log.push(i + j); run(() => { log.push(j); }); }); }); } let t = ""; for (const x of log) t += x + ","; note(t);
}
in_na8();
check("na8", "0,0,3,2,6,4,|");

function in_na9() {
    class C { k = 3; m<T, R>(x: T, f: (x: T) => R): R { return f(x); } go() { return this.m(1, a => this.m(2, b => this.m(3, c => a + b + c + this.k))); } } note(new C().go());
}
in_na9();
check("na9", "9|");

function in_na10() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } function fold<T, A>(xs: T[], a: A, f: (a: A, x: T) => A): A { for (const x of xs) a = f(a, x); return a; } note(fold([1, 2, 3], 0, (s, x) => s + fold([10, 20], 0, (q, y) => q + m(y, z => z * x))));
}
in_na10();
check("na10", "180|");

function in_na11() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } function rec(n: number): number { return n <= 0 ? 0 : m(n, x => m(x, y => y + rec(y - 1))); } note(rec(4));
}
in_na11();
check("na11", "10|");

function in_na12() {
    function run(f: () => void) { f(); } run(() => { class D { v = 2; get() { return this.v; } } run(() => { const d = new D(); run(() => { d.v++; note(d.get()); }); }); function h(x: number) { return x * 2; } run(() => { note(h(21)); }); });
}
in_na12();
check("na12", "3|42|");

function in_na13() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } try { m(1, a => m(2, b => { if (a + b == 3) { throw 1; } return 1; })); } catch (e) { note("caught"); }
}
in_na13();
check("na13", "caught|");

function in_na15() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } let n = 0; const count = () => ++n; note(m(count(), a => m(count(), b => m(count(), c => [a, b, c].length + n)))); note(n);
}
in_na15();
check("na15", "6|3|");

function in_na16() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } const k = m(0.5, a => m(1, b => m(2, c => a + b * c))); note(k); const l = m(1, a => m(a, b => b / 2)); note(l);
}
in_na16();
check("na16", "2.5|0.5|");

function in_na17() {
    function two<A, B, R>(a: A, f: (a: A) => B, g: (b: B) => R): R { return g(f(a)); } note(two(2, x => two(x, y => y + 1, z => "v" + z), w => two(w, u => u.length, t => t * 2)));
}
in_na17();
check("na17", "4|");

function in_na18() {
    function* g(n: number) { const f = (a: number) => (b: number) => a * b; for (let i = 0; i < n; i++) yield f(i)(i + 1); } let s = 0; for (const x of g(4)) s += x; note(s);
}
in_na18();
check("na18", "20|");

function in_na19() {
    function m<T, R>(x: T, f: (x: T) => R): R { return f(x); } function later() { return m(1, a => m(2, b => helper(a, b))); } function helper(a: number, b: number) { return m(a, x => m(b, y => ({ x, y }))); } const q = later(); note(q.x, q.y);
}
in_na19();
check("na19", "1 2|");

print("done.");
