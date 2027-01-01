// a function given to a field, a parameter, a list or an interface's field is made by its declared type (#2949, #2953, #2954)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type G_rl1 = (a: number) => { r: (b: number) => number }; const p_rl1: G_rl1 = (a: number) => ({ r: (b: number) => a + b }); note(p_rl1(2).r(3));
check("rl1", "5|");

type G_rl2 = (a: number) => { r: (b: number) => number }; const p_rl2: G_rl2 = a => ({ r: b => a + b }); note(p_rl2(2).r(3));
check("rl2", "5|");

type O_rl3 = { r: (b: number) => number }; function p_rl3(a: number): O_rl3 { return { r: (b: number) => a + b }; } note(p_rl3(2).r(3));
check("rl3", "5|");

type O_rl4 = { r: (b: number) => number }; function app_rl4(g: (a: number) => O_rl4) { return g(2).r(3); } note(app_rl4(a => ({ r: b => a * b })));
check("rl4", "6|");

type O_rl5 = { r: (b: number) => number }; const p_rl5 = (a: number): O_rl5 => ({ r: (b: number) => a + b }); note(p_rl5(2).r(3));
check("rl5", "5|");

type O_rl6 = { r: (b: number) => number, v: number }; type G_rl6 = (a: number) => O_rl6; const p_rl6: G_rl6 = a => { const w = a * 2; return { r: b => w + b, v: w }; }; const o_rl6 = p_rl6(2); note(o_rl6.r(3), o_rl6.v);
check("rl6", "7 4|");

interface I_rl7 { r(b: number): number } type G_rl7 = (a: number) => I_rl7; const p_rl7: G_rl7 = a => ({ r: b => a + b }); note(p_rl7(2).r(3));
check("rl7", "5|");

type G_rl8 = (a: number) => { r: (b: number) => number }; function f_rl8(k: number) { let p: G_rl8 = a => ({ r: b => a + b }); p = a => ({ r: b => a * b * k }); return p(2).r(3); } note(f_rl8(2));
check("rl8", "12|");

function f_rl9(k: number) { let p = (a: number) => ({ r: (b: number) => a + b }); p = (a: number) => ({ r: (b: number) => a * b * k }); return p(2).r(3); } note(f_rl9(2));
check("rl9", "12|");

type G_rl10 = (a: number) => { r(b: number): number }; const p_rl10: G_rl10 = a => ({ r(b) { return a + b; } }); note(p_rl10(2).r(3));
check("rl10", "5|");

type G_rl11 = (a: number) => { r: () => number, s: () => number }; const p_rl11: G_rl11 = a => ({ r: () => a, s: () => a + 1 }); const o_rl11 = p_rl11(2); note(o_rl11.r(), o_rl11.s());
check("rl11", "2 3|");

type O_rl16 = { r: (b: number) => number }; class C_rl16 { mk: (a: number) => O_rl16 = a => ({ r: b => a + b }); } note(new C_rl16().mk(2).r(3));
check("rl16", "5|");

type O_rl18 = { r: (b: number) => number } | null; const p_rl18: (a: number) => O_rl18 = a => a > 0 ? { r: b => a + b } : null; const o_rl18 = p_rl18(2); if (o_rl18) note(o_rl18.r(3)); note(p_rl18(0) === null);
check("rl18", "5|true|");

type O_rl19 = { r: (b: number) => number }; const fs_rl19: ((a: number) => O_rl19)[] = [a => ({ r: b => a + b }), a => ({ r: b => a - b })]; for (const g_rl19 of fs_rl19) note(g_rl19(2).r(3));
check("rl19", "5|-1|");

type G_rl21 = (a: number) => { r: () => number }; const p_rl21: G_rl21 = function (a) { return { r: () => a }; }; note(p_rl21(4).r());
check("rl21", "4|");

type G_rl22 = (a: number) => (b: number) => { r: () => number }; const p_rl22: G_rl22 = a => b => ({ r: () => a * b }); note(p_rl22(4)(5).r());
check("rl22", "20|");

type O_rf1 = { r: (b: number) => number }; class C_rf1 { mk: (a: number) => O_rf1 = a => ({ r: b => a + b }); } note(new C_rf1().mk(2).r(3));
check("rf1", "5|");

type O_rf2 = { r: (b: number) => number }; class C_rf2 { static mk: (a: number) => O_rf2 = a => ({ r: b => a + b }); } note(C_rf2.mk(2).r(3));
check("rf2", "5|");

type O_rf4 = { r: (b: number) => number }; class C_rf4 { mk: (a: number) => O_rf4; constructor() { this.mk = a => ({ r: b => a + b }); } } note(new C_rf4().mk(2).r(3));
check("rf4", "5|");

type O_rf5 = { r: (b: number) => number }; class C_rf5 { o: { mk: (a: number) => O_rf5 } = { mk: a => ({ r: b => a + b }) }; } note(new C_rf5().o.mk(2).r(3));
check("rf5", "5|");

type O_rf6 = { r: (b: number) => number }; function f_rf6(mk: (a: number) => O_rf6 = a => ({ r: b => a + b })) { return mk(2).r(3); } note(f_rf6(), f_rf6(a => ({ r: b => a * b })));
check("rf6", "5 6|");

class C_rf7 { mk = (a: number) => ({ r: (b: number) => a + b }); } const c_rf7 = new C_rf7(); note(c_rf7.mk(2).r(3)); function g_rf7(k: number) { c_rf7.mk = (a: number) => ({ r: (b: number) => a * b * k }); } g_rf7(4); note(c_rf7.mk(2).r(3));
check("rf7", "5|24|");

let p_rf8 = (a: number) => ({ r: (b: number) => a + b }); function g_rf8(k: number) { p_rf8 = (a: number) => ({ r: (b: number) => a * b * k }); } note(p_rf8(2).r(3)); g_rf8(4); note(p_rf8(2).r(3));
check("rf8", "5|24|");

let mk_rf15 = (i: number) => ({ v: i, dbl() { return this.v * 2; } }); note(mk_rf15(3).dbl());
check("rf15", "6|");

let mk_rf16 = function (i: number) { return { v: i, get w() { return this.v + i; } }; }; note(mk_rf16(3).w);
check("rf16", "6|");

class C_st1 { static mk: (a: number) => number = a => a + 1; } note(C_st1.mk(2));
check("st1", "3|");

class C_st2 { static mk: (a: number) => () => number = a => () => a; } note(C_st2.mk(2)());
check("st2", "2|");

class C_st3 { static k = 3; static mk: (a: number) => number = a => a + C_st3.k; static run(a: number) { return C_st3.mk(a); } } note(C_st3.run(2));
check("st3", "5|");

class C_st4 { static ops: ((a: number) => number)[] = [a => a + 1, a => a * 2]; } note(C_st4.ops[0](3), C_st4.ops[1](3));
check("st4", "4 6|");

type F_st5 = (s: string, n: number) => string; class C_st5 { static f: F_st5 = (s, n) => s + n; static g: F_st5 = s => s + "!"; } note(C_st5.f("a", 1), C_st5.g("b", 2));
check("st5", "a1 b!|");

class C_st6 { static f: ((a: number) => number) | null = a => a - 1; } if (C_st6.f) note(C_st6.f(3));
check("st6", "2|");

class C_st7 { static f?: (a: number) => number = a => a - 1; } note(C_st7.f!(3));
check("st7", "2|");

class C_st8 { static f: (a: number) => number = function (a) { return a * 3; }; } note(C_st8.f(3));
check("st8", "9|");

class C_st10 { private static h: (a: number) => string = a => "h" + a; static call() { return this.h(1); } } note(C_st10.call());
check("st10", "h1|");

class C_st11 { static f: (a: number, b?: number) => number = (a, b) => a + (b ?? 10); } note(C_st11.f(1), C_st11.f(1, 2));
check("st11", "11 3|");

class C_st12 { static f: (...a: number[]) => number = (...a) => a.length; } note(C_st12.f(1, 2, 3));
check("st12", "3|");

class C_st13 { static f: (a: number) => number = a => a; } class D_st13 extends C_st13 { static g: (a: number) => number = a => C_st13.f(a) + 1; } note(D_st13.g(1), D_st13.f(5));
check("st13", "2 5|");

class C_st14 { static async: boolean = true; static t: { f: (a: number) => number } = { f: a => a + 2 }; } note(C_st14.t.f(1), C_st14.async);
check("st14", "3 true|");

interface I_ia1 { f: (x: number) => number } class A_ia1 { f: (x: number) => number = (x) => x; } const a_ia1 = new A_ia1(); const i_ia1: I_ia1 = a_ia1; let k_ia1 = 3; i_ia1.f = (x) => x * k_ia1; note(i_ia1.f(2), a_ia1.f(2));
check("ia1", "6 6|");

interface I_ia3 { f: () => string } class A_ia3 { f = () => "a"; } const i_ia3: I_ia3 = new A_ia3(); i_ia3.f = () => "b"; note(i_ia3.f());
check("ia3", "b|");

interface I_ia4 { f: (() => string) | null } class A_ia4 { f: (() => string) | null = null; } const i_ia4: I_ia4 = new A_ia4(); const t_ia4 = "x" + 1; i_ia4.f = () => t_ia4; if (i_ia4.f) note(i_ia4.f());
check("ia4", "x1|");

print("done.");
