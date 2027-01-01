// a variable, a field, an element or a result whose type a plain function gave holds a closure (#2945)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

let p_fp1 = (a: number) => a + 1; function set_fp1(k: number) { p_fp1 = (a: number) => a * k; } note(p_fp1(3)); set_fp1(5); note(p_fp1(3));
check("fp1", "4|15|");

function f_fp2(k: number) { const ps = [(a: number) => a + 1]; ps.push((a: number) => a * k); let s = 0; for (const q of ps) s += q(3); return s; } note(f_fp2(5));
check("fp2", "19|");

function f_fp3(k: number) { const ps = [(a: number) => a + 1, (a: number) => a + 2]; ps[0] = (a: number) => a * k; return ps[0](3) + ps[1](3); } note(f_fp3(5));
check("fp3", "20|");

class C_fp4 { h = (a: number) => a + 1; set(k: number) { this.h = (a: number) => a * k; } } const c_fp4 = new C_fp4(); c_fp4.set(5); note(c_fp4.h(3));
check("fp4", "15|");

class C_fp5 { static h = (a: number) => a + 1; static set(k: number) { C_fp5.h = (a: number) => a * k; } } C_fp5.set(5); note(C_fp5.h(3));
check("fp5", "15|");

const o_fp6 = { h: (a: number) => a + 1 }; function set_fp6(k: number) { o_fp6.h = (a: number) => a * k; } set_fp6(5); note(o_fp6.h(3));
check("fp6", "15|");

function base_fp8(a: number) { return a + 1; } let p_fp8 = base_fp8; function set_fp8(k: number) { p_fp8 = (a: number) => a * k; } set_fp8(5); note(p_fp8(3));
check("fp8", "15|");

function base_fp9(a: number) { return a + 1; } const ps_fp9 = [base_fp9]; function set_fp9(k: number) { ps_fp9.push((a: number) => a * k); ps_fp9[0] = (a: number) => a - k; } set_fp9(5); note(ps_fp9[0](3), ps_fp9[1](3));
check("fp9", "-2 15|");

function f_fp11(k: number, g = (a: number) => a + 1) { const was = g(3); g = (a: number) => a * k; return was + g(3); } note(f_fp11(5), f_fp11(5, a => a * 2));
check("fp11", "19 21|");

let cb_fp12 = () => {}; let n_fp12 = 0; function on_fp12(k: number) { cb_fp12 = () => { n_fp12 += k; }; } on_fp12(4); cb_fp12(); cb_fp12(); note(n_fp12);
check("fp12", "8|");

function f_fp14(k: number) { let t = [1, (a: number) => a + 1] as [number, (a: number) => number]; t[1] = (a: number) => a * k; return t[1](3); } note(f_fp14(5));
check("fp14", "15|");

function f_fp16(k: number) { const ps = [(a: number) => a + 1]; ps.unshift((a: number) => a * k); return ps[0](3) + ps.length; } note(f_fp16(5));
check("fp16", "17|");

function f_fp17(k: number) { const ps = [[(a: number) => a + 1]]; ps.push([(a: number) => a * k]); ps[0].push((a: number) => a - k); return ps[1][0](3) * 10 + ps[0][1](3); } note(f_fp17(5));
check("fp17", "148|");

class B_fp18 { fs = [(a: number) => a + 1]; add(k: number) { this.fs.push((a: number) => a * k); } run() { let s = ""; for (const f of this.fs) s += f(3) + ","; return s; } } const b_fp18 = new B_fp18(); b_fp18.add(5); b_fp18.add(6); note(b_fp18.run());
check("fp18", "4,15,18,|");

function base_fp19(a: number) { return a + 1; } let p_fp19: typeof base_fp19 = base_fp19; function set_fp19(k: number) { p_fp19 = (a: number) => a * k; } set_fp19(5); note(p_fp19(3));
check("fp19", "15|");

function base_fp20(a: number) { return a + 1; } function f_fp20(g: typeof base_fp20) { return g(3); } function h_fp20(k: number) { return f_fp20((a: number) => a * k); } note(h_fp20(5), f_fp20(base_fp20));
check("fp20", "15 4|");

function base_fp22(a: number) { return a + 1; } class C_fp22 { b: typeof base_fp22 = base_fp22; } function h_fp22(k: number) { const c = new C_fp22(); c.b = (a: number) => a * k; return c.b(3); } note(h_fp22(5));
check("fp22", "15|");

const table_fp23 = { a: [() => 1], b: [() => 2] }; function reg_fp23(k: number) { table_fp23.a.push(() => k); table_fp23.b = [() => k + 1]; } reg_fp23(7); note(table_fp23.a[1](), table_fp23.b[0](), table_fp23.a.length);
check("fp23", "7 8 2|");

const ops_fp24 = [(a: number, b: number) => a + b, (a: number, b: number) => a - b]; let s_fp24 = ""; for (const op_fp24 of ops_fp24) s_fp24 += op_fp24(5, 3) + ","; note(s_fp24, ops_fp24[1](9, 4), ops_fp24.length);
check("fp24", "8,2, 5 2|");

class E_fp26 { private hs = [(s: string) => {}]; on(h: (s: string) => void) { this.hs.push(h); } emit(s: string) { for (const h of this.hs) h(s); } } const e_fp26 = new E_fp26(); let log_fp26 = ""; { const pre = "<"; e_fp26.on(s => { log_fp26 += pre + s; }); } e_fp26.on(s => { log_fp26 += s + ">"; }); e_fp26.emit("m"); note(log_fp26);
check("fp26", "<mm>|");

let hook_fp27: (() => number) | null = null; function set_fp27(k: number) { hook_fp27 = () => k; } note(hook_fp27 === null); set_fp27(6); if (hook_fp27) note(hook_fp27());
check("fp27", "true|6|");

function f_fp30(k: number) { let [g1] = [(a: number) => a + 1]; let { h } = { h: (a: number) => a + 1 }; g1 = (a: number) => a * k; h = (a: number) => a - k; return g1(5) + h(5); } note(f_fp30(4));
check("fp30", "21|");

const m2_fp32 = [[() => 1], [() => 2, () => 3]]; function add_fp32(k: number) { m2_fp32.push([() => k]); m2_fp32[0][0] = () => k * 2; } add_fp32(4); note(m2_fp32[2][0](), m2_fp32[0][0](), m2_fp32[1][1]());
check("fp32", "4 8 3|");

const cs_fp38 = [{ v: 2, run(n: number) { return n * this.v; } }]; note(cs_fp38[0].run(4)); const ds_fp38 = [{ v: 2, run: function (n: number) { return n * 3; } }]; note(ds_fp38[0].run(4));
check("fp38", "8|12|");

let g_fp39 = () => () => 1; function set_fp39(k: number) { g_fp39 = () => () => k; } set_fp39(4); note(g_fp39()());
check("fp39", "4|");

function f_fp40(k: number) { let g = (a: number) => (b: number) => a + b; g = (a: number) => (b: number) => a * b * k; return g(2)(3); } note(f_fp40(5));
check("fp40", "30|");

function mk_fp41(k: number) { return () => k; } function f_fp41(k: number) { let g = mk_fp41; g = (a: number) => () => a * k; return g(3)(); } note(f_fp41(5));
check("fp41", "15|");

function f_fp42(k: number) { const ms = [() => (x: number) => x]; ms.push(() => (x: number) => x * k); let s = 0; for (const m of ms) s += m()(3); return s; } note(f_fp42(5));
check("fp42", "18|");

function pick_fp44(b: boolean) { const t = { a: () => () => "a", b: () => () => "b" }; return b ? t.a : t.b; } note(pick_fp44(true)()(), pick_fp44(false)()());
check("fp44", "a b|");

function f_cf1(k: number) { let p = (a: number) => (b: number) => a + b; p = (a: number) => (b: number) => a * b * k; return p(2)(3); } note(f_cf1(2));
check("cf1", "12|");

let k_cf2 = 2; let p_cf2 = (a: number) => (b: number) => a + b; p_cf2 = (a: number) => (b: number) => a * b * k_cf2; note(p_cf2(2)(3));
check("cf2", "12|");

function f_cf3(k: number) { let p = (a: number) => (b: number) => a + b; p = (x: number) => { const w = x * k; return (b: number) => b * w * k; }; return p(2)(3); } note(f_cf3(2));
check("cf3", "24|");

function f_cf4(k: number) { const ps = [(a: number) => (b: number) => a + b]; ps.push((a: number) => (b: number) => a * b * k); return ps[0](2)(3) + ps[1](2)(3); } note(f_cf4(2));
check("cf4", "17|");

function f_cf5(k: number) { const o = { g: (a: number) => (b: number) => a + b }; o.g = (a: number) => (b: number) => a * b * k; return o.g(2)(3); } note(f_cf5(2));
check("cf5", "12|");

function f_cf6(k: number) { let p: (a: number) => (b: number) => number = (a: number) => (b: number) => a + b; p = (a: number) => (b: number) => a * b * k; return p(2)(3); } note(f_cf6(2));
check("cf6", "12|");

function f_cf7(k: number) { const c = k > 1 ? (a: number) => (b: number) => a + b : (a: number) => (b: number) => a * b * k; return c(2)(3); } note(f_cf7(2), f_cf7(1));
check("cf7", "5 6|");

function f_cf8(k: number) { if (k > 1) return (a: number) => (b: number) => a + b; return (a: number) => (b: number) => a * b * k; } note(f_cf8(2)(2)(3), f_cf8(1)(2)(3));
check("cf8", "5 6|");

function f_cf9(k: string) { let p = (a: number) => () => "n" + a; p = (a: number) => () => k + a; return p(2)(); } note(f_cf9("s"));
check("cf9", "s2|");

function f_cf12(k: number) { let p = (a: number) => [(b: number) => a + b]; p = (a: number) => [(b: number) => a * b * k]; return p(2)[0](3); } note(f_cf12(2));
check("cf12", "12|");

function app_cf13(f: (a: number) => (b: number) => number) { return f(2)(3); } function t_cf13(k: number) { return app_cf13(a => b => a * b * k) + app_cf13(a => b => a + b); } note(t_cf13(2));
check("cf13", "17|");

function f_cf14(k: number) { let p = () => 1; p = () => k; let q = (a: number) => a; q = (a: number) => a * k; return p() + q(3); } note(f_cf14(5));
check("cf14", "20|");

print("done.");
