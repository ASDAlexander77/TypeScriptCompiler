// Members of a union told apart by a field of two values (#2749), classes by theirs (#2750)
let got = "";
function put(text: string) { got += text + ";"; }

class P { kind: "p" = "p"; x = 1; } class Q { kind: "q" = "q"; y = 2; } class R { kind: "r" | "s" = "s"; z = 3; }
type T = P | Q | R;
function h(o: T): number { if (o.kind === "p") return o.x; if (o.kind === "q") return o.y; return o.z; }
function s(o: T): number { switch (o.kind) { case "p": return o.x; case "q": return o.y; case "r": case "s": return o.z; } }
function n(o: T): number { if (o.kind !== "q") return 0; return o.y; }
function e(o: P | Q): number { return o.kind === "p" ? o.x : o.y; }
put(`${h(new P())} ${h(new Q())} ${h(new R())} ${s(new P())} ${s(new Q())} ${s(new R())} ${n(new P())} ${n(new Q())} ${e(new P())} ${e(new Q())}`);
class B { constructor(public readonly k: "a" | "b") { } } class D extends B { d = 4; constructor() { super("a"); } } class F { k: "z" = "z"; f = 5; }
function i(o: D | F): number { return o.k === "z" ? o.f : o.d; } put(`${i(new D())} ${i(new F())}`);
type E = { k: "num"; v: number } | { k: "add" | "mul"; l: number } | { k: "neg"; q: number };
function ev(e: E): number { if (e.k === "num") return e.v; if (e.k === "add") return e.l; if (e.k === "mul") return -e.l; return e.q; }
function ev2(e: E): number { return e.k !== "add" ? e.k === "mul" ? -e.l : e.k === "num" ? e.v : e.q : e.l; }
function ev3(e: E): number { if (e.k === "add" || e.k === "mul") return e.l; return e.k === "num" ? e.v : e.q; }
const all: E[] = [{ k: "num", v: 1 }, { k: "add", l: 2 }, { k: "mul", l: 3 }, { k: "neg", q: 4 }];
for (const x of all) put(`${ev(x)} ${ev2(x)} ${ev3(x)}`);
type Res = { ok: true; v: string } | { ok: false; code: 1 | 2; m: string }; const f = (r: Res) => r.ok ? r.v : r.code === 1 ? "one" + r.m : "two" + r.m; put(`${f({ ok: true, v: "V" })} ${f({ ok: false, code: 2, m: "M" })}`);
class V { readonly kind = "v"; x = 1; } class W { readonly kind = "w"; y = 2; } class X { kind = "x" as const; z = 3; }
function j(o: V | W | X): number { if (o.kind === "v") return o.x; return o.kind === "w" ? o.y : o.z; }
function l(o: V | W | X): number { switch (o.kind) { case "v": return o.x; case "w": return o.y; case "x": return o.z; } }
put(`${j(new V())} ${j(new W())} ${j(new X())} ${l(new V())} ${l(new W())} ${l(new X())}`);
type Expr = { k: "num"; v: number } | { k: "add" | "mul"; l: Expr; r: Expr } | { k: "neg"; e: Expr };
function val(e: Expr): number { switch (e.k) { case "num": return e.v; case "add": return val(e.l) + val(e.r); case "mul": return val(e.l) * val(e.r); case "neg": return -val(e.e); } }
function num(v: number): Expr { return { k: "num", v }; }
put(`${val({ k: "add", l: num(2), r: { k: "mul", l: num(3), r: { k: "neg", e: num(4) } } })}`);
assert(got == "1 2 3 1 2 3 0 2 1 2;4 5;1 1 1;2 2 2;-3 -3 3;4 4 4;V twoM;1 2 3 1 2 3;-10;", got);
print("done.");
