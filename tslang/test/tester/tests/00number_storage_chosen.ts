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
const a_43 = [1, 2]; const b_43 = a_43; b_43[0] = 0.5; a_43.push(3); log(`${a_43[0]} ${b_43.length} ${a_43 === b_43};`);
check("43", "0.5 3 true;");
{ const o = { n: 1 }; const p = o; p.n = 0.5; log(`${o.n} ${p === o};`); }
check("44", "0.5 true;");
const a_45 = [1, 2]; const w_45 = { l: a_45 }; w_45.l[1] = 2.5; log(`${a_45[1]} ${w_45.l === a_45};`);
check("45", "2.5 true;");
const g_46 = [[1, 2], [3, 4]]; const r_46 = g_46[1]; r_46[0] = 0.25; log(`${g_46[1][0]} ${r_46 === g_46[1]};`);
check("46", "0.25 true;");
const o_47 = { p: { x: 1, y: 2 } }; const q_47 = o_47.p; q_47.x = 1.5; log(`${o_47.p.x} ${q_47 === o_47.p};`);
check("47", "1.5 true;");
{ function make() { let n = 0; return { add: (v: number) => { n += v; return n; } }; } const m = make(); m.add(0.5); log(`${m.add(0.25)};`); }
check("48", "0.75;");
function* gen() { let t = 0; for (const x of [0.5, 1.5]) { t += x; yield t; } } for (const v of gen()) log(`${v};`);
check("49", "0.5;2;");
let h_50 = 7; for (let i = 0; i < 20; i++) h_50 = (h_50 * 31 + i) & 0xffff; log(`${h_50} ${h_50 >> 3};`);
check("50", "27281 3410;");
const xs_51 = [5, 6, 7]; let i_51 = 0; const half_51: number = xs_51.length / 2; i_51 = half_51; log(`${i_51} ${xs_51[i_51 - 0.5]};`);
check("51", "1.5 6;");
{ let best = 0; const ws: number[] = [3, 9, 4]; let at = 0; for (let i = 0; i < ws.length; i++) if (ws[i] > best) { best = ws[i]; at = i; } log(`${best} ${at} ${ws[at]};`); }
check("52", "9 1 9;");
class V_53 { x = 0; y = 0; add(o: V_53) { this.x += o.x; this.y += o.y; return this; } } const v_53 = new V_53(); const u_53 = new V_53(); u_53.x = 1.5; log(`${v_53.add(u_53).x} ${v_53.y};`);
check("53", "1.5 0;");
class A_54 { n = 1; } class B_54 extends A_54 { up(k: number) { this.n *= k; } } const b_54 = new B_54(); b_54.up(0.5); const a_54: A_54 = b_54; log(`${a_54.n};`);
check("54", "0.5;");
{ let a = 1, b = 2.5; [a, b] = [b, a]; log(`${a} ${b};`); }
check("55", "2.5 1;");
{ let x = 1; const r = { v: 0.5 }; ({ v: x } = r); log(`${x};`); }
check("56", "0.5;");
let n_57 = 3; n_57--; n_57 /= 2; n_57++; log(`${n_57};`);
check("57", "2;");
{ let t = 0; for (const [k, v] of [["a", 0.5], ["b", 1]] as [string, number][]) t += v; log(`${t};`); }
check("58", "1.5;");
let c_59 = 0; const f_59 = (n: number): number => { c_59 += n / 2; return n > 0 ? f_59(n - 1) : c_59; }; log(`${f_59(3)};`);
check("59", "3;");
{ let lo = 0, hi = 1; for (let i = 0; i < 4; i++) { const mid = (lo + hi) / 2; if (mid * mid < 0.5) lo = mid; else hi = mid; } log(`${lo} ${hi};`); }
check("60", "0.6875 0.75;");
let min_61 = 100; for (const v of [3.5, 2.25]) min_61 = Math.min(min_61, v); log(`${min_61};`);
check("61", "2.25;");
let s_62 = "" + 0; let k_62 = 0; switch (k_62) { case 0: k_62 = 1.5; break; } log(`${s_62} ${k_62};`);
check("62", "0 1.5;");
{ function avg(xs: number[]) { let n = 0, t = 0; for (const x of xs) { t += x; n++; } return n ? t / n : 0; } log(`${avg([1, 2])} ${avg([])};`); }
check("63", "1.5 0;");
{ let z = 0; const mb: number | undefined = 0.5; z = mb ?? 1; log(`${z};`); }
check("64", "0.5;");
let q_65 = 0; q_65 ||= 0.5; log(`${q_65};`);
check("65", "0.5;");
let d_66 = 1; d_66 **= 0.5; d_66 = 2 ** -1; log(`${d_66};`);
check("66", "0.5;");
let w_67 = 0; w_67 = true ? 0.5 : 1; log(`${w_67};`);
check("67", "0.5;");
{ const st = { count: 0, sum: 0 }; for (const v of [0.5, 1]) { st.count++; st.sum += v; } log(`${st.count} ${st.sum};`); }
check("68", "2 1.5;");
const g_69 = [[1, 2], [3, 4]]; for (const r of g_69) r[0] = 0.5; log(`${g_69[0][0]} ${g_69[1][0]};`);
check("69", "0.5 0.5;");
const ps_70 = [{ n: 1 }, { n: 2 }]; for (const p of ps_70) p.n += 0.5; log(`${ps_70[0].n} ${ps_70[1].n};`);
check("70", "1.5 2.5;");
class C_71 { t = [1, 2]; o = { n: 1 }; f() { const t = this.t; t[0] = 0.5; const o = this.o; o.n = 1.5; return this.t[0] + this.o.n; } } log(`${new C_71().f()};`);
check("71", "2;");
{ const ps = [{ n: 1 }, { n: 2 }]; const p = ps[1]; p.n = 2.5; log(`${ps[1].n};`); }
check("72", "2.5;");
{ const a = [1, 2], b = [3, 4]; const c = a.length > 1 ? a : b; c[0] = 0.5; log(`${a[0]} ${b[0]} ${c === a};`); }
check("73", "0.5 3 true;");
{ const n = { v: 1 }; const l = { n, k: [n] }; l.k[0].v = 0.5; log(`${n.v} ${l.n.v};`); }
check("74", "0.5 0.5;");
const o_75 = { n: 1 }; function f_75() { const q = o_75; q.n = 0.25; } f_75(); log(`${o_75.n};`);
check("75", "0.25;");
{ const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("76", "0.25;");
let i_77 = 2; const o_77 = { n: i_77 }; o_77.n = 0.5; log(`${o_77.n} ${i_77};`);
check("77", "0.5 2;");
{ const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("78", "0.25;");
function g_79() { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } g_79();
check("79", "0.25;");
{ function g() { const o = { n: 1 }; f(o); log(`${o.n};`); } function f(q: { n: number }) { q.n = 0.25; } g(); }
check("80", "0.25;");
{ const o = { n: 1 }; f_81(o); log(`${o.n};`); } function f_81(q: { n: number }) { q.n = 0.25; }
check("81", "0.25;");
{ const o = [1, 2]; f_82(o); log(`${o[0]};`); } function f_82(q: number[]) { q[0] = 0.25; }
check("82", "0.25;");
{ const o = { n: 1 }; const f = function (q: { n: number }) { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("83", "0.25;");
{ { const o = { n: 1 }; const f = (q: { m: string }) => q.m; log(`${f({ m: "a" })} ${o.n};`); } { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } }
check("84", "a 1;0.25;");
function f_85(a: number) { return a; } { const o = { n: 1 }; const f_85 = (q: { n: number }) => { q.n = 0.25; }; f_85(o); log(`${o.n};`); } log(`${f_85(1)};`);
check("85", "0.25;1;");
const f_86 = (x: number, k = 2) => x * k; { const o = { n: 1 }; const f_86 = (q: { n: number }) => { q.n = 0.25; }; f_86(o); log(`${o.n};`); } log(`${f_86(1)};`);
check("86", "0.25;2;");
const o_87 = { a: 1 }; { const o_87 = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o_87); log(`${o_87.n};`); } log(`${o_87.a};`);
check("87", "0.25;1;");
{ let t = 5000000000; t = 0.5; log(`${t};`); }
check("88", "0.5;");
let t_89 = 5000000000; t_89 += 1; log(`${t_89};`);
check("89", "5000000001;");
const o_90 = { t: 5000000000 }; o_90.t = 0.5; log(`${o_90.t};`);
check("90", "0.5;");
const a_91 = [5000000000, 1]; a_91[0] = 0.5; log(`${a_91[0]} ${a_91[1]};`);
check("91", "0.5 1;");
{ class C { t = 5000000000; half() { this.t = this.t / 8; } } const c = new C(); c.t = 5; c.half(); log(`${c.t};`); }
check("92", "0.625;");
let crc_93 = 0xffffffff; crc_93 = crc_93 / 2; log(`${crc_93};`);
check("93", "2147483647.5;");
let m_94 = 1; m_94 = 5000000000; log(`${m_94};`);
check("94", "5000000000;");
let m_95 = 1; m_95 = 5000000000; m_95 = 0.5; log(`${m_95};`);
check("95", "0.5;");
{ let k = 0; for (let i = 0; i < 3; i++) k += 5000000000; log(`${k};`); }
check("96", "15000000000;");
let crc_97 = 0xffffffff; for (let i = 0; i < 3; i++) crc_97 = (crc_97 >>> 1) ^ 0x1234; log(`${crc_97 >>> 0};`);
check("97", "536862812;");
{ let i = 0, j = i; j = 0.5; log(`${i} ${j};`); }
check("98", "0 0.5;");
let h_99 = 1; h_99 = h_99 * 0x100000000; log(`${h_99};`);
check("99", "4294967296;");
{ let a = 0, b = 0; [a, b] = [0.5, 1.5]; log(`${a} ${b};`); }
check("100", "0.5 1.5;");
{ let { x, y } = { x: 1, y: 2 }; x = 0.5; log(`${x} ${y};`); }
check("101", "0.5 2;");
{ let [p, q] = [1, 2]; q = 0.5; log(`${p} ${q};`); }
check("102", "1 0.5;");
let s_103 = 0; const add_103 = () => { s_103 += 0.5; }; add_103(); add_103(); log(`${s_103};`);
check("103", "1;");
{ let s = 0; [0.5, 1.5].forEach(v => { s += v; }); log(`${s};`); }
check("104", "2;");
let best_105 = -1; for (const v of [0.5, 2.5, 1.5]) if (v > best_105) best_105 = v; log(`${best_105};`);
check("105", "2.5;");
{ let lo = 0, hi = 10; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (mid > 4) hi = mid; else lo = mid; } log(`${lo} ${hi};`); }
check("106", "4 5;");
let t_107 = 0; try { t_107 = 0.5; throw 1; } catch (e) { t_107 += 1; } log(`${t_107};`);
check("107", "1.5;");
{ let r = 1; switch (3) { case 3: r = 0.25; break; default: r = 2; } log(`${r};`); }
check("108", "0.25;");
let x_109 = 0; x_109 = true ? 0.5 : 1; log(`${x_109};`);
check("109", "0.5;");
let x_110 = 3; x_110 /= 2; log(`${x_110};`);
check("110", "1.5;");
let x_111 = 2; x_111 **= -1; log(`${x_111};`);
check("111", "0.5;");
{ let x = 0; x ||= 0.5; log(`${x};`); }
check("112", "0.5;");
let i_113 = 0; i_113++; i_113--; --i_113; log(`${i_113};`);
check("113", "-1;");
const o_114 = { a: { b: [1, 2] } }; o_114.a.b[1] /= 4; log(`${o_114.a.b[1]};`);
check("114", "0.5;");
const m_115 = [[1, 2], [3, 4]]; m_115[1] = [0.5, 1]; log(`${m_115[1][0]} ${m_115[0][0]};`);
check("115", "0.5 1;");
{ const o = { n: 1 }; const k = "n"; o[k] = 0.5; log(`${o.n};`); }
check("116", "0.5;");
class A_117 { static total = 0; static add(v: number) { A_117.total += v; } } A_117.add(0.5); A_117.add(1); log(`${A_117.total};`);
check("117", "1.5;");
class A_118 { v = 0; } class B_118 extends A_118 { set(n: number) { this.v = n; } } const b_118 = new B_118(); b_118.set(0.5); log(`${b_118.v};`);
check("118", "0.5;");
class A_119 { private v = 0; get w() { return this.v; } set w(n: number) { this.v = n; } } const a_119 = new A_119(); a_119.w = 0.5; log(`${a_119.w};`);
check("119", "0.5;");
{ let v = 0; v = parseFloatish(); function parseFloatish() { return 0.75; } log(`${v};`); }
check("120", "0.75;");
let avg_121 = 0; const xs_121 = [1, 2]; for (const x of xs_121) avg_121 += x; avg_121 /= xs_121.length; log(`${avg_121};`);
check("121", "1.5;");
const c_122 = [0, 0, 0]; c_122[1]++; c_122[2] += 0.5; log(`${c_122[0]} ${c_122[1]} ${c_122[2]};`);
check("122", "0 1 0.5;");
const fs_123 = { count: 0, add(v: number) { this.count += v; } }; fs_123.add(0.5); log(`${fs_123.count};`);
check("123", "0.5;");
{ let w = 0; function outer() { function inner() { w = 0.125; } inner(); } outer(); log(`${w};`); }
check("124", "0.125;");
{ const t = [1, 2]; const [f0] = t; t.push(0.5); log(`${f0} ${t[2]} ${t.length};`); }
check("125", "1 0.5 3;");
let n_126 = 0; do { n_126 += 0.5; } while (n_126 < 2); log(`${n_126};`);
check("126", "2;");
let u_127 = 0; for (u_127 = 0.5; u_127 < 2; u_127 += 1) { } log(`${u_127};`);
check("127", "2.5;");
{ const e = { x: 0 }; function step(d: number) { e.x += d; } step(0.5); step(0.25); log(`${e.x};`); }
check("128", "0.75;");
const list_129 = [{ w: 1 }]; list_129.push({ w: 0.5 }); log(`${list_129[1].w} ${list_129[0].w};`);
check("129", "0.5 1;");
const list_130 = [{ w: 1 }]; list_130[0] = { w: 0.5 }; log(`${list_130[0].w};`);
check("130", "0.5;");
enum E { A, B } let e_131 = E.A; e_131 = E.B; log(`${e_131};`);
check("131", "1;");
{ let a = 1; let b = a; b = 0.5; a = 2; log(`${a} ${b};`); }
check("132", "2 0.5;");
let max_133 = 0; for (const o of [{ v: 1.5 }, { v: 0.5 }]) max_133 = o.v > max_133 ? o.v : max_133; log(`${max_133};`);
check("133", "1.5;");
let z_134 = 0; z_134 = -0.5; log(`${z_134};`);
check("134", "-0.5;");
const cfg_135 = { rate: 1, on: true }; const f_135 = (c: typeof cfg_135) => { c.rate = 0.5; }; f_135(cfg_135); log(`${cfg_135.rate};`);
check("135", "0.5;");
{ const cfg = { rate: 1 }; type Cfg = typeof cfg; function set(c: Cfg) { c.rate = 0.5; } set(cfg); log(`${cfg.rate};`); }
check("136", "0.5;");
const cfg_137 = { rate: 1, n: 2 }; let other_137: typeof cfg_137 = { rate: 0.5, n: 3 }; log(`${other_137.rate} ${cfg_137.rate};`);
check("137", "0.5 1;");
const cfg_138 = { rate: 1, n: 2 }; const all_138: (typeof cfg_138)[] = [cfg_138]; all_138[0].rate = 0.25; log(`${cfg_138.rate};`);
check("138", "0.25;");
{ function g() { let { x, y: [z, w] } = { x: 1, y: [2, 3] }; x /= 4; w = 0.5; log(`${x} ${z} ${w};`); } g(); }
check("139", "0.25 2 0.5;");
{ function g(xs: number[]) { let [lo, hi] = [0, xs.length]; hi = hi / 4; lo += 1; log(`${lo} ${hi};`); } g([1, 2]); }
check("140", "1 0.5;");
{ for (let [a, b] of [[1, 2], [3, 4]]) { a = a / 8; log(`${a} ${b};`); } }
check("141", "0.125 2;0.375 4;");
function f_142(n: number, i = 0) { while (i < n) i = i + 1; return i; } log(`${f_142(3)} ${f_142(2.5)};`);
check("142", "3 3;");
{ const [a, b] = [1, 2]; const c = a / b; log(`${c} ${a} ${b};`); }
check("143", "0.5 1 2;");

print("done.");
