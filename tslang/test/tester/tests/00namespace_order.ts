// the code of namespaces, and the static fields of their classes, run where they are written (#2948, #2960)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

namespace A_ns2 { let n = 1; n = n + 1; export function get() { return n; } } note(A_ns2.get());
check("ns2", "2|");

namespace A_ns3 { export let n = 1; for (let i = 0; i < 3; i++) n += i; } note(A_ns3.n);
check("ns3", "4|");

namespace A_ns4 { const xs = [1, 2]; xs.push(3); export const len = xs.length; } note(A_ns4.len);
check("ns4", "3|");

namespace A_ns5 { let f = (a: number) => a + 1; export function call(k: number) { f = (a: number) => a * k; return f(2); } } note(A_ns5.call(5));
check("ns5", "10|");

namespace A_ns7 { class C { n = 2; } const c = new C(); c.n = 5; export function get() { return c.n; } } note(A_ns7.get());
check("ns7", "5|");

let got_nt2 = "a"; namespace A_nt2 { got_nt2 += "x"; } note(got_nt2);
check("nt2", "ax|");

let n_nt3 = 1; namespace A_nt3 { n_nt3 = n_nt3 + 1; } note(n_nt3); namespace B_nt3 { n_nt3 = n_nt3 * 10; } note(n_nt3);
check("nt3", "2|20|");

namespace A_nt4 { export let n = 1; n = 5; } note(A_nt4.n);
check("nt4", "5|");

namespace A_nt5 { export const o = { v: 1 }; o.v = 7; } note(A_nt5.o.v);
check("nt5", "7|");

namespace A_nt6 { const o = { v: 1 }; o.v = 7; export const w = o.v; } note(A_nt6.w);
check("nt6", "7|");

const t_nt7 = [1]; namespace A_nt7 { t_nt7.push(2); } note(t_nt7.length);
check("nt7", "2|");

const prefix_nu1 = "p" + 1; namespace A_nu1 { export const v = prefix_nu1 + "a"; } note(A_nu1.v);
check("nu1", "p1a|");

let log_nu2 = ""; namespace A_nu2 { log_nu2 += "a"; export const x = log_nu2 + "!"; log_nu2 += "b"; } log_nu2 += "c"; namespace B_nu2 { log_nu2 += A_nu2.x; } note(log_nu2);
check("nu2", "abca!|");

class R_nu3 { n = 2; } const r_nu3 = new R_nu3(); namespace A_nu3 { r_nu3.n = 7; export const m = r_nu3.n * 2; } note(r_nu3.n, A_nu3.m);
check("nu3", "7 14|");

let c_nu4 = 0; function next_nu4() { return ++c_nu4; } const a_nu4 = next_nu4(); namespace A_nu4 { export const b = next_nu4(); export namespace I { export const d = next_nu4(); } export const e = next_nu4(); } const z_nu4 = next_nu4(); note(a_nu4, A_nu4.b, A_nu4.I.d, A_nu4.e, z_nu4);
check("nu4", "1 2 3 4 5|");

namespace A_nu5.B { export let n = 1; n++; } namespace A_nu5 { export const t = A_nu5.B.n * 10; } note(A_nu5.B.n, A_nu5.t);
check("nu5", "2 20|");

let d_nu7 = 1; namespace A_nu7 { export class K { static s = d_nu7 + 1; v = d_nu7; } export const k = new K(); } d_nu7 = 5; note(A_nu7.K.s, A_nu7.k.v, new A_nu7.K().v);
check("nu7", "2 1 5|");

namespace A_nu8 { export enum E { X = 2, Y } export const y = E.Y; let q = 0; q += y; export const w = q; } note(A_nu8.y, A_nu8.w, A_nu8.E[2]);
check("nu8", "3 3 X|");

const o_nu9 = { k: 1 }; namespace A_nu9 { const { k } = o_nu9; export const two = k + 1; if (two > 1) { o_nu9.k = two; } } note(o_nu9.k, A_nu9.two);
check("nu9", "2 2|");

let s_nu10 = ""; namespace A_nu10 { for (const w of ["a", "b"]) { s_nu10 += w; } let i = 0; while (i < 2) { i++; s_nu10 += i; } export const len = s_nu10.length; } note(s_nu10, A_nu10.len);
check("nu10", "ab12 4|");

namespace A_nu12 { let n = 0; export function inc() { return ++n; } inc(); export const f = () => n * 2; inc(); } note(A_nu12.f(), A_nu12.inc());
check("nu12", "4 3|");

const fs_nu13: (() => number)[] = []; namespace A_nu13 { let n = 3; fs_nu13.push(() => n++); } note(fs_nu13[0](), fs_nu13[0]());
check("nu13", "3 4|");

namespace A_nu16 { export const max = 5; } let m_nu16 = A_nu16.max; namespace A_nu16 { export const more = max + m_nu16; } note(A_nu16.more);
check("nu16", "10|");

namespace A_nu17 { interface P { n: number } const p: P = { n: 1 }; p.n = 4; export const q: P = { n: p.n + 1 }; } note(A_nu17.q.n);
check("nu17", "5|");

let v_nu18 = 1; namespace A_nu18 { export let w = v_nu18; v_nu18 = 2; export function get() { return v_nu18 + w; } } v_nu18 = 10; note(A_nu18.get(), A_nu18.w);
check("nu18", "11 1|");

namespace A_nu19 { let n: number | undefined; n = 4; export const r = n + 1; } note(A_nu19.r);
check("nu19", "5|");

function f_nu20() { return A_nu20.n; } namespace A_nu20 { export let n = 1; n = 9; } note(f_nu20());
check("nu20", "9|");

let d_nv1 = 1; namespace A_nv1 { export class K { static s = d_nv1 + 1; } } note(A_nv1.K.s);
check("nv1", "2|");

let d_nv2 = 1; d_nv2++; namespace A_nv2 { export class K { static s = d_nv2 + 1; static { K.s += 10; } } export const t = K.s; } note(A_nv2.K.s, A_nv2.t);
check("nv2", "13 13|");

namespace A_nv3 { export class K { static s = 5; static xs = [1, 2]; } } note(A_nv3.K.s, A_nv3.K.xs.length);
check("nv3", "5 2|");

const t_nv4: string[] = []; namespace A_nv4 { t_nv4.push("a"); export class K { static s = t_nv4.push("k"); } t_nv4.push("b"); } class L_nv4 { static s = t_nv4.push("l"); } note(t_nv4.length, t_nv4[0], t_nv4[1], t_nv4[2], t_nv4[3]);
check("nv4", "4 a k b l|");

namespace A_nv5 { export namespace B { export let n = 2; n *= 3; } export const m = B.n + 1; } note(A_nv5.m);
check("nv5", "7|");

namespace A_nv6 { export let n = 2; n *= 3; export namespace B { export const m = n + 1; } } note(A_nv6.B.m);
check("nv6", "7|");

namespace A_nv7 { export const max = 5; } namespace B_nv7 { export const twice = A_nv7.max * 2; } note(B_nv7.twice); const z_nv7 = B_nv7.twice + 1; note(z_nv7);
check("nv7", "10|11|");

class P_nv8 { static base = 3; } namespace A_nv8 { export class K extends P_nv8 { static s = P_nv8.base + 1; } } note(A_nv8.K.s, A_nv8.K.base);
check("nv8", "4 3|");

enum E_nv9 { a = 2, b } namespace A_nv9 { export const e = E_nv9.b; export class K { static e = E_nv9.a; } } note(A_nv9.e, A_nv9.K.e);
check("nv9", "3 2|");

namespace A_nv10 { export class K { static count = 0; static next() { return ++K.count; } } } const a_nv10 = A_nv10.K.next(); namespace B_nv10 { export const b = A_nv10.K.next(); } note(a_nv10, B_nv10.b);
check("nv10", "1 2|");

let s_nv12 = "x"; namespace A_nv12.B.C { export const v = s_nv12 + "!"; export class K { static w = v + "?"; } } s_nv12 = "y"; note(A_nv12.B.C.v, A_nv12.B.C.K.w);
check("nv12", "x! x!?|");

const t_nv13: string[] = []; class L_nv13 { static s = t_nv13.push("l"); } t_nv13.push("z"); namespace A_nv13 { export const max = 5; } note(t_nv13.length, t_nv13[0], t_nv13[1], A_nv13.max);
check("nv13", "2 l z 5|");

class P_nv14 { static base = 3; static { P_nv14.base = 8; } } const z_nv14 = 1; namespace A_nv14 { export const b = P_nv14.base; } note(A_nv14.b, z_nv14);
check("nv14", "8 1|");

const g_nv15 = 2; class P_nv15 { static v = g_nv15 * 2; } namespace A_nv15 { export class K extends P_nv15 { static w = P_nv15.v + 1; } } namespace B_nv15 { export const max = 1; } class Q_nv15 extends A_nv15.K { static u = A_nv15.K.w + B_nv15.max; } note(P_nv15.v, A_nv15.K.w, Q_nv15.u);
check("nv15", "4 5 6|");

print("done.");
