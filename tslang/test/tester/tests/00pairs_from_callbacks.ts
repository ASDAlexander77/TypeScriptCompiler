// what a callback gives for a [K, V][] parameter is a pair (#2972)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function mapTo_pa1<T, U>(a: T[], f: (x: T, i: number) => U): U[] { const r: U[] = []; let i = 0; for (const x of a) r.push(f(x, i++)); return r; } function toObj_pa1<V>(e: [string, V][]) { const ks: string[] = []; const vs: V[] = []; for (const [k, v] of e) { ks.push(k); vs.push(v); } return { ks, vs }; } const r1_pa1 = toObj_pa1(mapTo_pa1(["x", "yy"], w => [w + "!", w.length])); note(r1_pa1.vs[1] + 1, r1_pa1.ks[0]);
check("pa1", "3 x!|");

function first_pa2<K, V>(e: [K, V][]) { return e[0]; } const [a1, b1] = first_pa2([...["x", "yy"].map(w => [w, w.length])]); note(a1 + "!", b1 + 1);
check("pa2", "x! 2|");

function mapTo_pa3<T, U>(a: T[], f: (x: T, i: number) => U): U[] { const r: U[] = []; let i = 0; for (const x of a) r.push(f(x, i++)); return r; } class Pairs_pa3<K, V> { e: [K, V][]; constructor(e: [K, V][]) { this.e = e; } keyAt(i: number) { return this.e[i][0]; } valAt(i: number) { return this.e[i][1]; } } const p1_pa3 = new Pairs_pa3(mapTo_pa3(["x", "yy"], (w, i) => [i, { w: w + "." }])); note(p1_pa3.keyAt(1) + 1, p1_pa3.valAt(1).w);
check("pa3", "2 yy.|");

function f3_pa4<A, B, C>(e: [A, B, C][]) { return e[0]; } const t3_pa4 = f3_pa4([...[1, 2].map(x => [x, x * 1.5, x > 1])]); note(t3_pa4[0] + 1, t3_pa4[1] * 2, !t3_pa4[2]);
check("pa4", "2 3 true|");

function one_pa5<A, B>(f: () => [A, B]) { return f(); } const [n1, s1] = one_pa5(() => [1, "b" + 2]); note(n1 + 1, s1.length);
check("pa5", "2 2|");

function conv_pa6<T, A, B>(x: T[], f: (x: T) => [A, B]) { const ks: A[] = []; const vs: B[] = []; for (const y of x) { const [a, b] = f(y); ks.push(a); vs.push(b); } return { ks, vs }; } const c1_pa6 = conv_pa6(["p", "qq"], w => [w.length, w]); note(c1_pa6.ks[1] + 1, c1_pa6.vs[1].length);
check("pa6", "3 2|");

function mapTo_pa9<T, U>(a: T[], f: (x: T, i: number) => U): U[] { const r: U[] = []; let i = 0; for (const x of a) r.push(f(x, i++)); return r; } function firstOf_pa9<K, V>(e: [K, V][]) { return e[0]; } const [k9, v9] = firstOf_pa9(mapTo_pa9([3, 4], function (x) { return [x, "v" + x]; })); note(k9 + 1, v9.length);
check("pa9", "4 2|");

function mapTo_pa10<T, U>(a: T[], f: (x: T, i: number) => U): U[] { const r: U[] = []; let i = 0; for (const x of a) r.push(f(x, i++)); return r; } const q10_pa10 = mapTo_pa10(["x", "yy"], (w, i) => [w + i, w.length] as const); for (const [a, b] of q10_pa10) note(a.length, b + 1);
check("pa10", "2 2|3 3|");

function mapTo_pa11<T, U>(a: T[], f: (x: T, i: number) => U): U[] { const r: U[] = []; let i = 0; for (const x of a) r.push(f(x, i++)); return r; } function wide_pa11<V>(e: [string, V][]) { return e[0][1]; } note(wide_pa11(mapTo_pa11(["a"], x => [x, x.length > 3 ? "long" : null])) === null);
check("pa11", "true|");

print("done.");
