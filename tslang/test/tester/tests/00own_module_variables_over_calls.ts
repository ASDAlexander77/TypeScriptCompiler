// a module variable no function writes stays over a call of a function value (#2944, #2947)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const ops_or1 = [(a: number) => a + 1]; let s_or1 = ""; for (const op_or1 of ops_or1) s_or1 += op_or1(5) + ","; note(s_or1);
check("or1", "6,|");

function f_or2() { const ops = [(a: number) => a + 1]; let s = ""; for (const op of ops) s += op(5) + ","; note(s); } f_or2();
check("or2", "6,|");

const ops_or3: ((a: number) => number)[] = [(a: number) => a + 1]; let s_or3 = ""; for (const op_or3 of ops_or3) s_or3 += op_or3(5) + ","; note(s_or3);
check("or3", "6,|");

function f_or4() { const os = [{ h: (a: number) => a + 1 }]; return os[0].h(3); } note(f_or4());
check("or4", "4|");

function f_or5() { const o = { h: (a: number) => a + 1 }; return o.h(3); } note(f_or5());
check("or5", "4|");

const os_or6 = [{ h: (a: number) => a + 1 }]; function f_or6() { return os_or6[0].h(3); } note(f_or6());
check("or6", "4|");

function f_or7(i: number) { const os = [{ n: "a", h: (a: number) => a + 1 }, { n: "b", h: (a: number) => a + 2 }]; let t = 0; for (const o of os) t += o.h(i); return t; } note(f_or7(3));
check("or7", "9|");

function inc_or8(a: number) { return a + 1; } const os_or8 = [inc_or8, inc_or8]; let t_or8 = 0; for (let i_or8 = 0; i_or8 < 2; i_or8++) t_or8 += os_or8[i_or8](i_or8); note(t_or8);
check("or8", "3|");

function inc_or9(a: number) { return a + 1; } let g_or9 = inc_or9; let t_or9 = ""; t_or9 += g_or9(4) + "x"; note(t_or9);
check("or9", "5x|");

interface Cmd_or10 { name: string; run: (n: number) => number; } function use_or10(l: Cmd_or10[]) { return l[0].run(3); } note(use_or10([{ name: "x", run: (n: number) => n + 1 }]));
check("or10", "4|");

const m_or11 = { a: [() => "x", () => "y"] }; let s_or11 = ""; for (const f_or11 of m_or11.a) { s_or11 += f_or11(); } note(s_or11, m_or11.a[0]());
check("or11", "xy x|");

function names_or12() { const fs = [(s: string) => s + "!", (s: string) => s + "?"]; let r = "a"; for (const f of fs) r = f(r); return r; } note(names_or12());
check("or12", "a!?|");

class V_or13 { checks = [(n: number) => n > 1, (n: number) => n < 9]; ok(n: number) { for (const c of this.checks) { if (!c(n)) return false; } return true; } } note(new V_or13().ok(5), new V_or13().ok(10));
check("or13", "true false|");

class V_or14 { static checks = [(n: number) => n > 1]; static one = (n: number) => n + 1; } let s_or14 = ""; for (const c_or14 of V_or14.checks) s_or14 += c_or14(3) ? "y" : "n"; s_or14 += V_or14.one(3); note(s_or14);
check("or14", "y4|");

let s_or15 = "a"; function change_or15() { s_or15 = s_or15 + "b"; } const fs_or15 = [change_or15]; for (const f_or15 of fs_or15) { const before = s_or15; f_or15(); note(before, s_or15); }
check("or15", "a ab|");

let list_or17 = [1, 2]; const each_or17 = (f: (n: number) => void) => { for (const n of list_or17) f(n); }; let t_or17 = ""; each_or17(n => { t_or17 += n; }); list_or17 = [3]; each_or17(n => { t_or17 += n; }); note(t_or17, list_or17.length);
check("or17", "123 1|");

class B_or18 { n = "x"; } let b_or18 = new B_or18(); const show_or18 = [(v: B_or18) => v.n + "1"]; const r_or18 = show_or18[0](b_or18); b_or18 = new B_or18(); note(r_or18, show_or18[0](b_or18));
check("or18", "x1 x1|");

let s_or19 = "q"; const g_or19 = () => { s_or19 = "changed" + s_or19; return 1; }; let n_or19 = 0; const h_or19 = [g_or19]; const keep_or19 = s_or19; n_or19 += h_or19[0](); note(keep_or19.length, s_or19, n_or19);
check("or19", "1 changedq 1|");

const add_oc1 = (a: number) => (b: number) => a + b; const p_oc1 = add_oc1(9); note(p_oc1(1));
check("oc1", "10|");

const add_oc2 = (a: number) => (b: number) => (c: number) => a + b + c; const p_oc2 = add_oc2(9); note(p_oc2(1)(2));
check("oc2", "12|");

const add_oc3 = (a: number) => (b: number) => (c: number) => a + b + c; const p_oc3 = add_oc3(9); const q_oc3 = p_oc3(1); note(q_oc3(2));
check("oc3", "12|");

function f_oc4() { const add = (a: number) => (b: number) => (c: number) => a + b + c; const p = add(9); note(p(1)(2)); } f_oc4();
check("oc4", "12|");

function f_oc5() { const add = (a: number) => (b: number) => (c: number) => a + b + c; const p = add(9); const q = p(1); note(q(2), p(3)(4)); } f_oc5();
check("oc5", "12 16|");

let p_oc9 = (a: number) => (b: number) => a + b; const set_oc9 = (k: number) => { p_oc9 = (a: number) => (b: number) => a * b * k; }; const q_oc9 = (f: () => number) => f(); note(p_oc9(2)(3)); set_oc9(2); note(p_oc9(2)(3)); note(q_oc9(() => p_oc9(1)(1)));
check("oc9", "5|12|2|");

class N_oc10 { v: number; constructor(v: number) { this.v = v; } } const mk_oc10 = (k: number) => new N_oc10(k); const n_oc10 = mk_oc10(4); const go_oc10 = (f: () => void) => f(); function t_oc10() { const m = n_oc10; go_oc10(() => { note("x"); }); note(m.v, n_oc10.v); } t_oc10();
check("oc10", "x|4 4|");

class N_oc11 { v: number; constructor(v: number) { this.v = v; } } const mk_oc11 = (k: number) => new N_oc11(k); let n_oc11 = mk_oc11(4); const fs_oc11: (() => void)[] = [() => { n_oc11 = mk_oc11(5); }]; function t_oc11() { const m = n_oc11; fs_oc11[0](); note(m.v, n_oc11.v); } t_oc11();
check("oc11", "4 5|");

function mk_oc12(k: number): string[] { const r: string[] = []; for (let i = 0; i < k; i++) r.push("a" + i); return r; } const xs_oc12 = mk_oc12(3); function each_oc12(f: (s: string) => void) { for (const x of xs_oc12) f(x); } let s_oc12 = ""; each_oc12(x => { s_oc12 = s_oc12 + x; }); note(s_oc12, xs_oc12.length);
check("oc12", "a0a1a2 3|");

print("done.");
