// A `number` stored where a whole number gave the type - a variable, a field, an element of a list, and
// another name of any - makes it a `number` (#2911): the fraction was dropped, with a warning or with none
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

let s_1 = 0; s_1 += 0.5; log(`${s_1};`);
check("1", "0.5;");
let s_2 = 0; const xs_2 = [0.5, 1.5]; for (const x of xs_2) s_2 += x; log(`${s_2};`);
check("2", "2;");
function sum_3(xs: number[]) { let t = 0; for (let i = 0; i < xs.length; i++) t += xs[i]; return t; } log(`${sum_3([0.5, 1.5, 1])};`);
check("3", "3;");
{ function f(v: number) { let n = 1; n = v; return n; } log(`${f(2.5)};`); }
check("4", "2.5;");
let x_5 = 5; x_5 /= 2; log(`${x_5};`);
check("5", "2.5;");
let n_6 = 1; function g_6() { return 0.5; } n_6 = g_6(); log(`${n_6};`);
check("6", "0.5;");
interface P_7 { v: number; } function f_7(ps: P_7[]) { let t = 0; ps.length; for (const p of ps) t = t + p.v; return t; } log(`${f_7([{ v: 0.5 }, { v: 1 }])};`);
check("7", "1.5;");
{ class C { v: number = 1.5; get() { return this.v; } } const c = new C(); let t = 0; t = c.get(); t += c.v; log(`${t};`); }
check("8", "3;");
let t_9 = 0; const add_9 = (p: number) => { t_9 += p; }; add_9(1.5); add_9(0.25); log(`${t_9};`);
check("9", "1.75;");
{ let a = 1, b = 1; for (let i = 0; i < 5; i++) { const c = a + b; a = b; b = c; } log(`${a} ${b};`); }
check("10", "8 13;");
{ let lo = 0, hi = 10; while (lo < hi) { const mid = (lo + hi) >> 1; if (mid * mid < 30) lo = mid + 1; else hi = mid; } log(`${lo};`); }
check("11", "6;");
{ function f(n: number) { let r = 1; for (let i = 0; i < 3; i++) r *= n; return r; } log(`${f(1.5)};`); }
check("12", "3.375;");
let m_13 = 0; const xs_13: number[] = [1.5, 3.5, 2]; for (const x of xs_13) { if (x > m_13) m_13 = x; } log(`${m_13};`);
check("13", "3.5;");
let x_14 = 0; { let x_14 = 1; x_14 = 0.5; log(`${x_14};`); } x_14 = 3; log(`${x_14};`);
check("14", "0.5;3;");
let i_15 = 0; const xs_15 = [1, 2, 3]; let t_15 = 0; while (i_15 < xs_15.length) { t_15 += xs_15[i_15]; i_15++; } log(`${t_15} ${i_15};`);
check("15", "6 3;");
{ let p = 0; function next(k: number) { return k + 1; } p = next(p); log(`${p} ${[5, 6][p]};`); }
check("16", "1 6;");
let v_17 = -1; v_17 = 2.5; log(`${v_17};`);
check("17", "2.5;");
let u_18 = 0; let w_18 = 0; w_18 = 0.5; u_18 = w_18; log(`${u_18};`);
check("18", "0.5;");
let t_19 = 0; const d_19: { [k: string]: number } = {}; t_19 = 1; log(`${t_19};`);
check("19", "1;");
{ for (let y = 0; y < 1; y += 0.25) log(`${y};`); }
check("20", "0;0.25;0.5;0.75;");
let q_21 = 0; q_21 = q_21 + 0.5; q_21 = q_21 * 3; log(`${q_21};`);
check("21", "1.5;");
let x_22 = 1.0; x_22 = 0.5; log(`${x_22};`);
check("22", "0.5;");
const o_23 = { n: 1.0 }; o_23.n = 0.5; log(`${o_23.n};`);
check("23", "0.5;");
{ let x = 0; x = 5000000000; log(`${x};`); }
check("24", "5000000000;");
let x_25 = 0; const f_25 = () => 5000000000; x_25 = f_25(); log(`${x_25};`);
check("25", "5000000000;");
const xs_26 = [1, 2, 3]; let n_26 = xs_26.length; n_26 = 0.5; log(`${n_26};`);
check("26", "0.5;");
let i_27 = 1; let j_27 = i_27; j_27 = 0.5; log(`${j_27};`);
check("27", "0.5;");
{ const o = { n: 0 }; o.n = 0.5; log(`${o.n};`); }
check("28", "0.5;");
const o_29 = { n: 0, l: [1, 2] }; const k_29: number[] = [0.5]; o_29.l[0] = k_29[0]; o_29.n += k_29[0]; log(`${o_29.n} ${o_29.l[0]} ${o_29.l[1]};`);
check("29", "0.5 0.5 2;");
const a_30 = [1, 2]; a_30.push(2.5); log(`${a_30[2]} ${a_30.length};`);
check("30", "2.5 3;");
class X_31 { a = 1; t = [0, 0]; static s = 3; } const x_31 = new X_31(); x_31.a = 2.5; x_31.t[1] = 0.25; X_31.s = 1.5; log(`${x_31.a} ${x_31.t[1]} ${X_31.s};`);
check("31", "2.5 0.25 1.5;");
{ class E { code = 2.5; } let n = 0; try { throw new E(); } catch (e) { n = (<E>e).code; } log(`${n};`); }
check("32", "2.5;");
function call_33(f: (x: number) => void) { f(1.5); } function g_33() { let c = 0; call_33(x => { c += x; }); call_33(x => { c += x; }); return c; } log(`${g_33()};`);
check("33", "3;");
{ let a = 0, b = 0; function s(v: number) { a = v; } s(1.5); b = a; log(`${a} ${b};`); }
check("34", "1.5 1.5;");
let h_35 = 0; for (const c of [104, 105]) h_35 = (h_35 * 31 + c) | 0; log(`${h_35};`);
check("35", "3329;");
{ const g = [[0, 0], [0, 0]]; g[1][0] = 0.5; log(`${g[1][0]} ${g[0][0]};`); }
check("36", "0.5 0;");
{ const xs = [1, 2]; const [p, q] = xs; let m = p; m = q / 4; log(`${m};`); }
check("37", "0.5;");
class S_38 { static n = 0; static add(k: number) { S_38.n += k; } } S_38.add(0.5); S_38.add(1); log(`${S_38.n};`);
check("38", "1.5;");
class P_39 { x = 0; move(d: number) { this.x += d; } } const p_39 = new P_39(); p_39.move(1.25); log(`${p_39.x};`);
check("39", "1.25;");
{ class Q { x = 0; } const q = new Q(); const r = q; r.x = 0.75; log(`${q.x};`); }
check("40", "0.75;");
function g_41(s = 0, e = 3) { let t = 0; for (let i = s; i < e; i++) t += i; return t; } log(`${g_41(1)} ${g_41(0, 4)};`);
check("41", "3 6;");
interface I_42 { a: number; } const o_42 = { a: 1 }; const i_42: I_42 = o_42; i_42.a = 0.5; log(`${o_42.a};`);
check("42", "0.5;");
const o_43 = { n: 1 }; const p_43 = o_43; p_43.n = 0.5; log(`${o_43.n} ${p_43 === o_43};`);
check("43", "0.5 true;");
{ function make() { let n = 0; return { add: (v: number) => { n += v; return n; } }; } const m = make(); m.add(0.5); log(`${m.add(0.25)};`); }
check("44", "0.75;");
function* gen() { let t = 0; for (const x of [0.5, 1.5]) { t += x; yield t; } } for (const v of gen()) log(`${v};`);
check("45", "0.5;2;");
let h_46 = 7; for (let i = 0; i < 20; i++) h_46 = (h_46 * 31 + i) & 0xffff; log(`${h_46} ${h_46 >> 3};`);
check("46", "27281 3410;");
const xs_47 = [5, 6, 7]; let i_47 = 0; const half_47: number = xs_47.length / 2; i_47 = half_47; log(`${i_47} ${xs_47[i_47 - 0.5]};`);
check("47", "1.5 6;");
{ let best = 0; const ws: number[] = [3, 9, 4]; let at = 0; for (let i = 0; i < ws.length; i++) if (ws[i] > best) { best = ws[i]; at = i; } log(`${best} ${at} ${ws[at]};`); }
check("48", "9 1 9;");
class V_49 { x = 0; y = 0; add(o: V_49) { this.x += o.x; this.y += o.y; return this; } } const v_49 = new V_49(); const u_49 = new V_49(); u_49.x = 1.5; log(`${v_49.add(u_49).x} ${v_49.y};`);
check("49", "1.5 0;");
class A_50 { n = 1; } class B_50 extends A_50 { up(k: number) { this.n *= k; } } const b_50 = new B_50(); b_50.up(0.5); const a_50: A_50 = b_50; log(`${a_50.n};`);
check("50", "0.5;");
{ let a = 1, b = 2.5; [a, b] = [b, a]; log(`${a} ${b};`); }
check("51", "2.5 1;");
{ let x = 1; const r = { v: 0.5 }; ({ v: x } = r); log(`${x};`); }
check("52", "0.5;");
let n_53 = 3; n_53--; n_53 /= 2; n_53++; log(`${n_53};`);
check("53", "2;");
{ let t = 0; for (const [k, v] of [["a", 0.5], ["b", 1]] as [string, number][]) t += v; log(`${t};`); }
check("54", "1.5;");
{ let lo = 0, hi = 1; for (let i = 0; i < 4; i++) { const mid = (lo + hi) / 2; if (mid * mid < 0.5) lo = mid; else hi = mid; } log(`${lo} ${hi};`); }
check("55", "0.6875 0.75;");
{ let min = 100; for (const v of [3.5, 2.25]) min = Math.min(min, v); log(`${min};`); }
check("56", "2.25;");
let s_57 = "" + 0; let k_57 = 0; switch (k_57) { case 0: k_57 = 1.5; break; } log(`${s_57} ${k_57};`);
check("57", "0 1.5;");
{ function avg(xs: number[]) { let n = 0, t = 0; for (const x of xs) { t += x; n++; } return n ? t / n : 0; } log(`${avg([1, 2])} ${avg([])};`); }
check("58", "1.5 0;");
let z_59 = 0; const mb_59: number | undefined = 0.5; z_59 = mb_59 ?? 1; log(`${z_59};`);
check("59", "0.5;");
{ let q = 0; q ||= 0.5; log(`${q};`); }
check("60", "0.5;");
let d_61 = 1; d_61 **= 0.5; d_61 = 2 ** -1; log(`${d_61};`);
check("61", "0.5;");
let w_62 = 0; w_62 = true ? 0.5 : 1; log(`${w_62};`);
check("62", "0.5;");
const st_63 = { count: 0, sum: 0 }; for (const v of [0.5, 1]) { st_63.count++; st_63.sum += v; } log(`${st_63.count} ${st_63.sum};`);
check("63", "2 1.5;");
{ const g = [[1, 2], [3, 4]]; for (const r of g) r[0] = 0.5; log(`${g[0][0]} ${g[1][0]};`); }
check("64", "0.5 0.5;");
const ps_65 = [{ n: 1 }, { n: 2 }]; for (const p of ps_65) p.n += 0.5; log(`${ps_65[0].n} ${ps_65[1].n};`);
check("65", "1.5 2.5;");
class C_66 { t = [1, 2]; o = { n: 1 }; f() { const t = this.t; t[0] = 0.5; const o = this.o; o.n = 1.5; return this.t[0] + this.o.n; } } log(`${new C_66().f()};`);
check("66", "2;");
const o_67 = { n: 1 }; const f_67 = (q: { n: number }) => { q.n = 0.25; }; f_67(o_67); log(`${o_67.n};`);
check("67", "0.25;");
{ let i = 2; const o = { n: i }; o.n = 0.5; log(`${o.n} ${i};`); }
check("68", "0.5 2;");
{ const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("69", "0.25;");
function g_70() { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } g_70();
check("70", "0.25;");
function g_71() { const o = { n: 1 }; f_71(o); log(`${o.n};`); } function f_71(q: { n: number }) { q.n = 0.25; } g_71();
check("71", "0.25;");
{ { const o = { n: 1 }; f(o); log(`${o.n};`); } function f(q: { n: number }) { q.n = 0.25; } }
check("72", "0.25;");
{ const o = [1, 2]; f_73(o); log(`${o[0]};`); } function f_73(q: number[]) { q[0] = 0.25; }
check("73", "0.25;");
{ const o = { n: 1 }; const f = function (q: { n: number }) { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("74", "0.25;");
{ const o = { n: 1 }; const f = (q: { m: string }) => q.m; log(`${f({ m: "a" })} ${o.n};`); } { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("75", "a 1;0.25;");
{ const f = (x: number, k = 2) => x * k; { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } log(`${f(1)};`); }
check("76", "0.25;2;");
const o_77 = { a: 1 }; { const o_77 = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o_77); log(`${o_77.n};`); } log(`${o_77.a};`);
check("77", "0.25;1;");
let t_78 = 5000000000; t_78 = 0.5; log(`${t_78};`);
check("78", "0.5;");
let t_79 = 5000000000; t_79 += 1; log(`${t_79};`);
check("79", "5000000001;");
{ const o = { t: 5000000000 }; o.t = 0.5; log(`${o.t};`); }
check("80", "0.5;");
const a_81 = [5000000000, 1]; a_81[0] = 0.5; log(`${a_81[0]} ${a_81[1]};`);
check("81", "0.5 1;");
class C_82 { t = 5000000000; half() { this.t = this.t / 8; } } const c_82 = new C_82(); c_82.t = 5; c_82.half(); log(`${c_82.t};`);
check("82", "0.625;");
let crc_83 = 0xffffffff; crc_83 = crc_83 / 2; log(`${crc_83};`);
check("83", "2147483647.5;");
{ let m = 1; m = 5000000000; log(`${m};`); }
check("84", "5000000000;");
let m_85 = 1; m_85 = 5000000000; m_85 = 0.5; log(`${m_85};`);
check("85", "0.5;");
let k_86 = 0; for (let i = 0; i < 3; i++) k_86 += 5000000000; log(`${k_86};`);
check("86", "15000000000;");
let crc_87 = 0xffffffff; for (let i = 0; i < 3; i++) crc_87 = (crc_87 >>> 1) ^ 0x1234; log(`${crc_87 >>> 0};`);
check("87", "536862812;");
{ let i = 0, j = i; j = 0.5; log(`${i} ${j};`); }
check("88", "0 0.5;");
let h_89 = 1; h_89 = h_89 * 0x100000000; log(`${h_89};`);
check("89", "4294967296;");
{ let a = 0, b = 0; [a, b] = [0.5, 1.5]; log(`${a} ${b};`); }
check("90", "0.5 1.5;");
{ let { x, y } = { x: 1, y: 2 }; x = 0.5; log(`${x} ${y};`); }
check("91", "0.5 2;");
{ let [p, q] = [1, 2]; q = 0.5; log(`${p} ${q};`); }
check("92", "1 0.5;");
let s_93 = 0; const add_93 = () => { s_93 += 0.5; }; add_93(); add_93(); log(`${s_93};`);
check("93", "1;");
let s_94 = 0; [0.5, 1.5].forEach(v => { s_94 += v; }); log(`${s_94};`);
check("94", "2;");
let best_95 = -1; for (const v of [0.5, 2.5, 1.5]) if (v > best_95) best_95 = v; log(`${best_95};`);
check("95", "2.5;");
{ let lo = 0, hi = 10; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (mid > 4) hi = mid; else lo = mid; } log(`${lo} ${hi};`); }
check("96", "4 5;");
let t_97 = 0; try { t_97 = 0.5; throw 1; } catch (e) { t_97 += 1; } log(`${t_97};`);
check("97", "1.5;");
let r_98 = 1; switch (3) { case 3: r_98 = 0.25; break; default: r_98 = 2; } log(`${r_98};`);
check("98", "0.25;");
let x_99 = 0; x_99 = true ? 0.5 : 1; log(`${x_99};`);
check("99", "0.5;");
{ let x = 3; x /= 2; log(`${x};`); }
check("100", "1.5;");
let x_101 = 2; x_101 **= -1; log(`${x_101};`);
check("101", "0.5;");
let x_102 = 0; x_102 ||= 0.5; log(`${x_102};`);
check("102", "0.5;");
let i_103 = 0; i_103++; i_103--; --i_103; log(`${i_103};`);
check("103", "-1;");
{ const o = { a: { b: [1, 2] } }; o.a.b[1] /= 4; log(`${o.a.b[1]};`); }
check("104", "0.5;");
const m_105 = [[1, 2], [3, 4]]; m_105[1] = [0.5, 1]; log(`${m_105[1][0]} ${m_105[0][0]};`);
check("105", "0.5 1;");
const o_106 = { n: 1 }; const k_106 = "n"; o_106[k_106] = 0.5; log(`${o_106.n};`);
check("106", "0.5;");
class A_107 { static total = 0; static add(v: number) { A_107.total += v; } } A_107.add(0.5); A_107.add(1); log(`${A_107.total};`);
check("107", "1.5;");
{ class A { v = 0; } class B extends A { set(n: number) { this.v = n; } } const b = new B(); b.set(0.5); log(`${b.v};`); }
check("108", "0.5;");
class A_109 { private v = 0; get w() { return this.v; } set w(n: number) { this.v = n; } } const a_109 = new A_109(); a_109.w = 0.5; log(`${a_109.w};`);
check("109", "0.5;");
let v_110 = 0; v_110 = parseFloatish_110(); function parseFloatish_110() { return 0.75; } log(`${v_110};`);
check("110", "0.75;");
let avg_111 = 0; const xs_111 = [1, 2]; for (const x of xs_111) avg_111 += x; avg_111 /= xs_111.length; log(`${avg_111};`);
check("111", "1.5;");
{ const c = [0, 0, 0]; c[1]++; c[2] += 0.5; log(`${c[0]} ${c[1]} ${c[2]};`); }
check("112", "0 1 0.5;");
const fs_113 = { count: 0, add(v: number) { this.count += v; } }; fs_113.add(0.5); log(`${fs_113.count};`);
check("113", "0.5;");
let w_114 = 0; function outer_114() { function inner() { w_114 = 0.125; } inner(); } outer_114(); log(`${w_114};`);
check("114", "0.125;");
{ const t = [1, 2]; const [f0] = t; t.push(0.5); log(`${f0} ${t[2]} ${t.length};`); }
check("115", "1 0.5 3;");
{ let n = 0; do { n += 0.5; } while (n < 2); log(`${n};`); }
check("116", "2;");
let u_117 = 0; for (u_117 = 0.5; u_117 < 2; u_117 += 1) { } log(`${u_117};`);
check("117", "2.5;");
const e_118 = { x: 0 }; function step_118(d: number) { e_118.x += d; } step_118(0.5); step_118(0.25); log(`${e_118.x};`);
check("118", "0.75;");
const list_119 = [{ w: 1 }]; list_119.push({ w: 0.5 }); log(`${list_119[1].w} ${list_119[0].w};`);
check("119", "0.5 1;");
{ const list = [{ w: 1 }]; list[0] = { w: 0.5 }; log(`${list[0].w};`); }
check("120", "0.5;");
enum E { A, B } let e_121 = E.A; e_121 = E.B; log(`${e_121};`);
check("121", "1;");
let a_122 = 1; let b_122 = a_122; b_122 = 0.5; a_122 = 2; log(`${a_122} ${b_122};`);
check("122", "2 0.5;");
let max_123 = 0; for (const o of [{ v: 1.5 }, { v: 0.5 }]) max_123 = o.v > max_123 ? o.v : max_123; log(`${max_123};`);
check("123", "1.5;");
{ let z = 0; z = -0.5; log(`${z};`); }
check("124", "-0.5;");
const cfg_125 = { rate: 1, on: true }; const f_125 = (c: typeof cfg_125) => { c.rate = 0.5; }; f_125(cfg_125); log(`${cfg_125.rate};`);
check("125", "0.5;");
const cfg_126 = { rate: 1 }; type Cfg = typeof cfg_126; function set_126(c: Cfg) { c.rate = 0.5; } set_126(cfg_126); log(`${cfg_126.rate};`);
check("126", "0.5;");
const cfg_127 = { rate: 1, n: 2 }; let other_127: typeof cfg_127 = { rate: 0.5, n: 3 }; log(`${other_127.rate} ${cfg_127.rate};`);
check("127", "0.5 1;");
{ function g() { let { x, y: [z, w] } = { x: 1, y: [2, 3] }; x /= 4; w = 0.5; log(`${x} ${z} ${w};`); } g(); }
check("128", "0.25 2 0.5;");
{ function g(xs: number[]) { let [lo, hi] = [0, xs.length]; hi = hi / 4; lo += 1; log(`${lo} ${hi};`); } g([1, 2]); }
check("129", "1 0.5;");
{ for (let [a, b] of [[1, 2], [3, 4]]) { a = a / 8; log(`${a} ${b};`); } }
check("130", "0.125 2;0.375 4;");
function f_131(n: number, i = 0) { while (i < n) i = i + 1; return i; } log(`${f_131(3)} ${f_131(2.5)};`);
check("131", "3 3;");
{ const [a, b] = [1, 2]; const c = a / b; log(`${c} ${a} ${b};`); }
check("132", "0.5 1 2;");

print("done.");
