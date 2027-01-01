// a closure put where a named function gave the type (#2945)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function one_oj3(a: number) { return a; } class C_oj3 { fs = [one_oj3]; m = { a: one_oj3 }; } function f_oj3(k: number) { const c = new C_oj3(); c.m.a = a => a * k; c.fs = [a => a + k]; return c.m.a(3) + c.fs[0](1); } note(f_oj3(2));
check("oj3", "9|");

function one_oj4(a: number) { return a; } function put_oj4(t: ((a: number) => number)[], k: number) { t_oj4[0] = a => a * k; } const t_oj4 = [one_oj4]; put_oj4(t_oj4, 3); note(t_oj4[0](2));
check("oj4", "6|");

function one_oj5(a: number) { return a; } const t_oj5 = [[one_oj5]]; function f_oj5(k: number) { t_oj5.push([a => a + k]); t_oj5[0] = [a => a - k]; return t_oj5[1][0](1) + t_oj5[0][0](1); } note(f_oj5(2));
check("oj5", "2|");

function one_oj7(a: number) { return a; } class B_oj7 { m(a: number) { return a + this.v; } v = 5; } let g_oj7 = one_oj7; const b_oj7 = new B_oj7(); g_oj7 = a => b_oj7.m(a); note(g_oj7(1));
check("oj7", "6|");

function one_oj8(a: number) { return a; } let g_oj8 = one_oj8; function set_oj8(h: (a: number) => number) { g_oj8 = h; } let k_oj8 = 4; function q_oj8() { const z = k_oj8; set_oj8(a => a + z); } q_oj8(); note(g_oj8(1));
check("oj8", "5|");

function one_oj9(a: number) { return a; } function mk_oj9(k: number) { return (a: number) => a + k; } let g_oj9 = one_oj9; g_oj9 = mk_oj9(2); const t_oj9 = [one_oj9]; t_oj9[0] = mk_oj9(3); note(g_oj9(1), t_oj9[0](1));
check("oj9", "3 4|");

function one_oj10(a: number) { return a; } function f_oj10(k: number) { let g = one_oj10; const s = () => { g = a => a + k; }; s(); return g(1); } note(f_oj10(2));
check("oj10", "3|");

function one_oj11(a: number) { return a; } function pick_oj11(c: boolean, k: number) { return c ? (one_oj11) : (a: number) => a + k; } let g_oj11 = one_oj11; g_oj11 = pick_oj11(false, 3); note(g_oj11(1));
check("oj11", "4|");

function one_oj12(a: number) { return a; } const m_oj12: { [k: string]: typeof one_oj12 } | null = null; let u_oj12: typeof one_oj12 | undefined = undefined; function f_oj12(k: number) { u_oj12 = a => a * k; return u_oj12(2); } note(f_oj12(3), m_oj12 === null);
check("oj12", "6 true|");

function one_oj15(a: number) { return a; } function f_oj15(g = one_oj15, k = 2) { g = a => a * k; return g(4); } note(f_oj15());
check("oj15", "8|");

function one_oj16() { return 1; } let g_oj16 = one_oj16; g_oj16 = () => 2.5; note(g_oj16());
check("oj16", "2.5|");

function one_oj17() { return 1; } const t_oj17 = [one_oj17, one_oj17]; for (let i_oj17 = 0; i_oj17 < 2; i_oj17++) { const k = i_oj17; t_oj17[i_oj17] = () => k + 5; } note(t_oj17[0](), t_oj17[1]());
check("oj17", "5 6|");

function one_ok2(a: number) { return a; } type I_ok2 = { f: (a: number) => number, n: number }; function put_ok2(t: I_ok2, k: number) { t.f = a => a * k; t.n = 7; } const o_ok2 = { f: one_ok2, n: 1 }; put_ok2(o_ok2, 3); note(o_ok2.f(2), o_ok2.n);
check("ok2", "6 7|");

function one_ok3(a: number) { return a; } class C_ok3 { f = one_ok3; t = [one_ok3]; } function put_ok3(c: C_ok3, k: number) { c_ok3.f = a => a * k; c_ok3.t.push(a => a + k); } const c_ok3 = new C_ok3(); put_ok3(c_ok3, 3); note(c_ok3.f(2), c_ok3.t.length, c_ok3.t[1](1));
check("ok3", "6 2 4|");

function one_ok4(a: number) { return a; } const t_ok4 = [one_ok4]; const u_ok4: ((a: number) => number)[] = t_ok4; u_ok4.push(one_ok4); u_ok4[0] = a => a * 9; note(t_ok4.length, t_ok4[0](1));
check("ok4", "2 9|");

function one_ok5(a: number) { return a; } function all_ok5(fs: ((a: number) => number)[]) { let s = 0; for (const f of fs) s += f(1); return s; } const t_ok5 = [one_ok5, one_ok5]; note(all_ok5(t_ok5));
check("ok5", "2|");

function one_ok6(a: number) { return a; } const o_ok6 = { t: [one_ok6] }; const u_ok6: { t: ((a: number) => number)[] } = o_ok6; u_ok6.t.push(a => a * 2); note(o_ok6.t.length);
check("ok6", "2|");

function inc_ok8(x: number) { return x + 1; } function neg_ok8(x: number) { return 3 - x; } let cur_ok8 = inc_ok8; function pick_ok8(f: (x: number) => number) { cur_ok8 = f; } pick_ok8(neg_ok8); note(cur_ok8(1));
check("ok8", "2|");

print("done.");
