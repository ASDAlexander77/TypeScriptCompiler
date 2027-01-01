// ...those -mm=own refuses: a function given to a field, a parameter, a list or an interface's field is made by its declared type (#2949, #2953, #2954)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_rl9(k: number) { let p = (a: number) => ({ r: (b: number) => a + b }); p = (a: number) => ({ r: (b: number) => a * b * k }); return p(2).r(3); } note(f_rl9(2));
check("rl9", "12|");

type G_rl12 = (a: number) => { r: (b: number) => number }[]; const p_rl12: G_rl12 = a => [{ r: b => a + b }, { r: b => a - b }]; const o_rl12 = p_rl12(2); note(o_rl12[0].r(3), o_rl12[1].r(3));
check("rl12", "5 -1|");

type G_rl13 = (a: string) => { o: { r: () => string } }; const p_rl13: G_rl13 = a => ({ o: { r: () => a + "!" } }); note(p_rl13("x").o.r());
check("rl13", "x!|");

type St_rl14 = { get: () => number, set: (v: number) => void }; const mk_rl14: () => St_rl14 = () => { let v = 1; return { get: () => v, set: (x: number) => { v = x; } }; }; const s_rl14 = mk_rl14(); s_rl14.set(5); note(s_rl14.get());
check("rl14", "5|");

type St_rl15 = { get: () => number, set: (v: number) => void }; const mk_rl15: (i: number) => St_rl15 = i => ({ get: () => i, set: x => { i = x; } }); const s_rl15 = mk_rl15(3); note(s_rl15.get()); s_rl15.set(5); note(s_rl15.get());
check("rl15", "3|5|");

type O_rl20 = { r: (b: number) => string, n: string }; const p_rl20: (n: string) => O_rl20 = n => ({ n, r(b: number) { return this.n + b; } }); note(p_rl20("a").r(3));
check("rl20", "a3|");

type O_rf3 = { r: (b: number) => number }; class C_rf3 { k = 3; mk: (a: number) => O_rf3 = a => ({ r: b => a + b + this.k }); } note(new C_rf3().mk(2).r(3));
check("rf3", "8|");

class C_rf7 { mk = (a: number) => ({ r: (b: number) => a + b }); } const c_rf7 = new C_rf7(); note(c_rf7.mk(2).r(3)); function g_rf7(k: number) { c_rf7.mk = (a: number) => ({ r: (b: number) => a * b * k }); } g_rf7(4); note(c_rf7.mk(2).r(3));
check("rf7", "5|24|");

let p_rf8 = (a: number) => ({ r: (b: number) => a + b }); function g_rf8(k: number) { p_rf8 = (a: number) => ({ r: (b: number) => a * b * k }); } note(p_rf8(2).r(3)); g_rf8(4); note(p_rf8(2).r(3));
check("rf8", "5|24|");

let p_rf10 = (a: string) => ({ r: () => a, n: 1 }); function g_rf10(k: string) { p_rf10 = (a: string) => ({ r: () => a + k, n: 2 }); } g_rf10("z"); const o_rf10 = p_rf10("x"); note(o_rf10.r(), o_rf10.n);
check("rf10", "xz 2|");

let p_rf11 = (a: string) => { const o = { r: () => a }; return o; }; note(p_rf11("x").r());
check("rf11", "x|");

let p_rf12 = (a: string) => { if (a == "") return { r: () => "none" }; return { r: () => a }; }; note(p_rf12("x").r(), p_rf12("").r());
check("rf12", "x none|");

const mk_rf13 = (i: number) => ({ inc() { i++; return this; }, get: () => i }); note(mk_rf13(3).inc().inc().get());
check("rf13", "5|");

let mk_rf14 = (i: number) => ({ inc() { i++; return this; }, get: () => i }); note(mk_rf14(3).inc().inc().get());
check("rf14", "5|");

class B_st9<T> { static f: (a: number) => number = a => a + 7; v: T; constructor(v: T) { this.v = v; } } note(B_st9.f(3), new B_st9("x").v);
check("st9", "10 x|");

print("done.");
