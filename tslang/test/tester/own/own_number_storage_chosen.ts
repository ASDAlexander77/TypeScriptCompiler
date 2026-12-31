// A `number` stored where a whole number gave the type - a variable, a field, an element of a list, a parameter's default, and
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
function f_27(a = 1) { return a; } log(`${f_27(2.5)};`);
check("27", "2.5;");
{ let i = 1; let j = i; j = 0.5; log(`${j};`); }
check("28", "0.5;");
const o_29 = { n: 0 }; o_29.n = 0.5; log(`${o_29.n};`);
check("29", "0.5;");
const o_30 = { n: 0, l: [1, 2] }; const k_30: number[] = [0.5]; o_30.l[0] = k_30[0]; o_30.n += k_30[0]; log(`${o_30.n} ${o_30.l[0]} ${o_30.l[1]};`);
check("30", "0.5 0.5 2;");
const a_31 = [1, 2]; a_31.push(2.5); log(`${a_31[2]} ${a_31.length};`);
check("31", "2.5 3;");
{ class X { a = 1; t = [0, 0]; static s = 3; } const x = new X(); x.a = 2.5; x.t[1] = 0.25; X.s = 1.5; log(`${x.a} ${x.t[1]} ${X.s};`); }
check("32", "2.5 0.25 1.5;");
class E_33 { code = 2.5; } let n_33 = 0; try { throw new E_33(); } catch (e) { n_33 = (<E_33>e).code; } log(`${n_33};`);
check("33", "2.5;");
function call_34(f: (x: number) => void) { f(1.5); } function g_34() { let c = 0; call_34(x => { c += x; }); call_34(x => { c += x; }); return c; } log(`${g_34()};`);
check("34", "3;");
{ let a = 0, b = 0; function s(v: number) { a = v; } s(1.5); b = a; log(`${a} ${b};`); }
check("35", "1.5 1.5;");
{ let h = 0; for (const c of [104, 105]) h = (h * 31 + c) | 0; log(`${h};`); }
check("36", "3329;");
const g_37 = [[0, 0], [0, 0]]; g_37[1][0] = 0.5; log(`${g_37[1][0]} ${g_37[0][0]};`);
check("37", "0.5 0;");
{ const xs = [1, 2]; const [p, q] = xs; let m = p; m = q / 4; log(`${m};`); }
check("38", "0.5;");
function f_39(a = 1) { return a; } log(`${f_39(2.5)} ${f_39()};`);
check("39", "2.5 1;");
{ const f = (x: number, k = 2) => x * k; log(`${f(3, 0.5)} ${f(3)};`); }
check("40", "1.5 6;");
class C_41 { constructor(public v = 1) {} scale(k = 1) { return this.v * k; } } const c_41 = new C_41(0.5); log(`${c_41.v} ${c_41.scale(1.5)};`);
check("41", "0.5 0.75;");
class S_42 { static n = 0; static add(k: number) { S_42.n += k; } } S_42.add(0.5); S_42.add(1); log(`${S_42.n};`);
check("42", "1.5;");
class P_43 { x = 0; move(d: number) { this.x += d; } } const p_43 = new P_43(); p_43.move(1.25); log(`${p_43.x};`);
check("43", "1.25;");
{ class Q { x = 0; } const q = new Q(); const r = q; r.x = 0.75; log(`${q.x};`); }
check("44", "0.75;");
function f_45(n = 0) { n += 0.5; return n; } log(`${f_45()} ${f_45(1)};`);
check("45", "0.5 1.5;");
function g_46(s = 0, e = 3) { let t = 0; for (let i = s; i < e; i++) t += i; return t; } log(`${g_46(1)} ${g_46(0, 4)};`);
check("46", "3 6;");
interface I_47 { a: number; } const o_47 = { a: 1 }; const i_47: I_47 = o_47; i_47.a = 0.5; log(`${o_47.a};`);
check("47", "0.5;");
{ const o = { n: 1 }; const p = o; p.n = 0.5; log(`${o.n} ${p === o};`); }
check("48", "0.5 true;");
function make_49() { let n = 0; return { add: (v: number) => { n += v; return n; } }; } const m_49 = make_49(); m_49.add(0.5); log(`${m_49.add(0.25)};`);
check("49", "0.75;");
function* gen() { let t = 0; for (const x of [0.5, 1.5]) { t += x; yield t; } } for (const v of gen()) log(`${v};`);
check("50", "0.5;2;");
let h_51 = 7; for (let i = 0; i < 20; i++) h_51 = (h_51 * 31 + i) & 0xffff; log(`${h_51} ${h_51 >> 3};`);
check("51", "27281 3410;");
{ const xs = [5, 6, 7]; let i = 0; const half: number = xs.length / 2; i = half; log(`${i} ${xs[i - 0.5]};`); }
check("52", "1.5 6;");
let best_53 = 0; const ws_53: number[] = [3, 9, 4]; let at_53 = 0; for (let i = 0; i < ws_53.length; i++) if (ws_53[i] > best_53) { best_53 = ws_53[i]; at_53 = i; } log(`${best_53} ${at_53} ${ws_53[at_53]};`);
check("53", "9 1 9;");
class V_54 { x = 0; y = 0; add(o: V_54) { this.x += o.x; this.y += o.y; return this; } } const v_54 = new V_54(); const u_54 = new V_54(); u_54.x = 1.5; log(`${v_54.add(u_54).x} ${v_54.y};`);
check("54", "1.5 0;");
class A_55 { n = 1; } class B_55 extends A_55 { up(k: number) { this.n *= k; } } const b_55 = new B_55(); b_55.up(0.5); const a_55: A_55 = b_55; log(`${a_55.n};`);
check("55", "0.5;");
{ let a = 1, b = 2.5; [a, b] = [b, a]; log(`${a} ${b};`); }
check("56", "2.5 1;");
let x_57 = 1; const r_57 = { v: 0.5 }; ({ v: x_57 } = r_57); log(`${x_57};`);
check("57", "0.5;");
let n_58 = 3; n_58--; n_58 /= 2; n_58++; log(`${n_58};`);
check("58", "2;");
{ let t = 0; for (const [k, v] of [["a", 0.5], ["b", 1]] as [string, number][]) t += v; log(`${t};`); }
check("59", "1.5;");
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
{ const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("72", "0.25;");
let i_73 = 2; const o_73 = { n: i_73 }; o_73.n = 0.5; log(`${o_73.n} ${i_73};`);
check("73", "0.5 2;");
{ const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("74", "0.25;");
function g_75() { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } g_75();
check("75", "0.25;");
{ function g() { const o = { n: 1 }; f(o); log(`${o.n};`); } function f(q: { n: number }) { q.n = 0.25; } g(); }
check("76", "0.25;");
{ const o = { n: 1 }; f_77(o); log(`${o.n};`); } function f_77(q: { n: number }) { q.n = 0.25; }
check("77", "0.25;");
{ const o = [1, 2]; f_78(o); log(`${o[0]};`); } function f_78(q: number[]) { q[0] = 0.25; }
check("78", "0.25;");
{ const o = { n: 1 }; const f = function (q: { n: number }) { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("79", "0.25;");
{ { const o = { n: 1 }; const f = (q: { m: string }) => q.m; log(`${f({ m: "a" })} ${o.n};`); } { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } }
check("80", "a 1;0.25;");
function f_81(a: number) { return a; } { const o = { n: 1 }; const f_81 = (q: { n: number }) => { q.n = 0.25; }; f_81(o); log(`${o.n};`); } log(`${f_81(1)};`);
check("81", "0.25;1;");
const f_82 = (x: number, k = 2) => x * k; { const o = { n: 1 }; const f_82 = (q: { n: number }) => { q.n = 0.25; }; f_82(o); log(`${o.n};`); } log(`${f_82(1)};`);
check("82", "0.25;2;");
const o_83 = { a: 1 }; { const o_83 = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o_83); log(`${o_83.n};`); } log(`${o_83.a};`);
check("83", "0.25;1;");
{ let t = 5000000000; t = 0.5; log(`${t};`); }
check("84", "0.5;");
let t_85 = 5000000000; t_85 += 1; log(`${t_85};`);
check("85", "5000000001;");
const o_86 = { t: 5000000000 }; o_86.t = 0.5; log(`${o_86.t};`);
check("86", "0.5;");
const a_87 = [5000000000, 1]; a_87[0] = 0.5; log(`${a_87[0]} ${a_87[1]};`);
check("87", "0.5 1;");
{ class C { t = 5000000000; half() { this.t = this.t / 8; } } const c = new C(); c.t = 5; c.half(); log(`${c.t};`); }
check("88", "0.625;");
let crc_89 = 0xffffffff; crc_89 = crc_89 / 2; log(`${crc_89};`);
check("89", "2147483647.5;");
let m_90 = 1; m_90 = 5000000000; log(`${m_90};`);
check("90", "5000000000;");
let m_91 = 1; m_91 = 5000000000; m_91 = 0.5; log(`${m_91};`);
check("91", "0.5;");
{ let k = 0; for (let i = 0; i < 3; i++) k += 5000000000; log(`${k};`); }
check("92", "15000000000;");
function f_93(a = 5000000000) { return a; } log(`${f_93(0.5)} ${f_93()};`);
check("93", "0.5 5000000000;");
let crc_94 = 0xffffffff; for (let i = 0; i < 3; i++) crc_94 = (crc_94 >>> 1) ^ 0x1234; log(`${crc_94 >>> 0};`);
check("94", "536862812;");
{ let i = 0, j = i; j = 0.5; log(`${i} ${j};`); }
check("95", "0 0.5;");
{ let h = 1; h = h * 0x100000000; log(`${h};`); }
check("96", "4294967296;");
{ let a = 0, b = 0; [a, b] = [0.5, 1.5]; log(`${a} ${b};`); }
check("97", "0.5 1.5;");
{ let { x, y } = { x: 1, y: 2 }; x = 0.5; log(`${x} ${y};`); }
check("98", "0.5 2;");
{ let [p, q] = [1, 2]; q = 0.5; log(`${p} ${q};`); }
check("99", "1 0.5;");
{ let s = 0; const add = () => { s += 0.5; }; add(); add(); log(`${s};`); }
check("100", "1;");
let s_101 = 0; [0.5, 1.5].forEach(v => { s_101 += v; }); log(`${s_101};`);
check("101", "2;");
function g_102(n = 1, k = n) { k = k / 2; return n + k; } log(`${g_102()} ${g_102(3)};`);
check("102", "1.5 4.5;");
let best_103 = -1; for (const v of [0.5, 2.5, 1.5]) if (v > best_103) best_103 = v; log(`${best_103};`);
check("103", "2.5;");
{ let lo = 0, hi = 10; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (mid > 4) hi = mid; else lo = mid; } log(`${lo} ${hi};`); }
check("104", "4 5;");
let t_105 = 0; try { t_105 = 0.5; throw 1; } catch (e) { t_105 += 1; } log(`${t_105};`);
check("105", "1.5;");
let r_106 = 1; switch (3) { case 3: r_106 = 0.25; break; default: r_106 = 2; } log(`${r_106};`);
check("106", "0.25;");
let x_107 = 0; x_107 = true ? 0.5 : 1; log(`${x_107};`);
check("107", "0.5;");
{ let x = 3; x /= 2; log(`${x};`); }
check("108", "1.5;");
let x_109 = 2; x_109 **= -1; log(`${x_109};`);
check("109", "0.5;");
let x_110 = 0; x_110 ||= 0.5; log(`${x_110};`);
check("110", "0.5;");
let i_111 = 0; i_111++; i_111--; --i_111; log(`${i_111};`);
check("111", "-1;");
{ const o = { a: { b: [1, 2] } }; o.a.b[1] /= 4; log(`${o.a.b[1]};`); }
check("112", "0.5;");
const m_113 = [[1, 2], [3, 4]]; m_113[1] = [0.5, 1]; log(`${m_113[1][0]} ${m_113[0][0]};`);
check("113", "0.5 1;");
const o_114 = { n: 1 }; const k_114 = "n"; o_114[k_114] = 0.5; log(`${o_114.n};`);
check("114", "0.5;");
class A_115 { static total = 0; static add(v: number) { A_115.total += v; } } A_115.add(0.5); A_115.add(1); log(`${A_115.total};`);
check("115", "1.5;");
{ class A { v = 0; } class B extends A { set(n: number) { this.v = n; } } const b = new B(); b.set(0.5); log(`${b.v};`); }
check("116", "0.5;");
class A_117 { constructor(public v = 1) {} } const a_117 = new A_117(); a_117.v = 0.5; log(`${a_117.v} ${new A_117(2.5).v};`);
check("117", "0.5 2.5;");
class A_118 { private v = 0; get w() { return this.v; } set w(n: number) { this.v = n; } } const a_118 = new A_118(); a_118.w = 0.5; log(`${a_118.w};`);
check("118", "0.5;");
let v_119 = 0; v_119 = parseFloatish_119(); function parseFloatish_119() { return 0.75; } log(`${v_119};`);
check("119", "0.75;");
{ let avg = 0; const xs = [1, 2]; for (const x of xs) avg += x; avg /= xs.length; log(`${avg};`); }
check("120", "1.5;");
const c_121 = [0, 0, 0]; c_121[1]++; c_121[2] += 0.5; log(`${c_121[0]} ${c_121[1]} ${c_121[2]};`);
check("121", "0 1 0.5;");
const fs_122 = { count: 0, add(v: number) { this.count += v; } }; fs_122.add(0.5); log(`${fs_122.count};`);
check("122", "0.5;");
let w_123 = 0; function outer_123() { function inner() { w_123 = 0.125; } inner(); } outer_123(); log(`${w_123};`);
check("123", "0.125;");
{ const t = [1, 2]; const [f0] = t; t.push(0.5); log(`${f0} ${t[2]} ${t.length};`); }
check("124", "1 0.5 3;");
let n_125 = 0; do { n_125 += 0.5; } while (n_125 < 2); log(`${n_125};`);
check("125", "2;");
let u_126 = 0; for (u_126 = 0.5; u_126 < 2; u_126 += 1) { } log(`${u_126};`);
check("126", "2.5;");
const e_127 = { x: 0 }; function step_127(d: number) { e_127.x += d; } step_127(0.5); step_127(0.25); log(`${e_127.x};`);
check("127", "0.75;");
{ const list = [{ w: 1 }]; list.push({ w: 0.5 }); log(`${list[1].w} ${list[0].w};`); }
check("128", "0.5 1;");
const list_129 = [{ w: 1 }]; list_129[0] = { w: 0.5 }; log(`${list_129[0].w};`);
check("129", "0.5;");
enum E { A, B } let e_130 = E.A; e_130 = E.B; log(`${e_130};`);
check("130", "1;");
let a_131 = 1; let b_131 = a_131; b_131 = 0.5; a_131 = 2; log(`${a_131} ${b_131};`);
check("131", "2 0.5;");
{ let max = 0; for (const o of [{ v: 1.5 }, { v: 0.5 }]) max = o.v > max ? o.v : max; log(`${max};`); }
check("132", "1.5;");
let z_133 = 0; z_133 = -0.5; log(`${z_133};`);
check("133", "-0.5;");
const cfg_134 = { rate: 1, on: true }; const f_134 = (c: typeof cfg_134) => { c.rate = 0.5; }; f_134(cfg_134); log(`${cfg_134.rate};`);
check("134", "0.5;");
function f_135(xs: number[], end = xs.length) { return end; } log(`${f_135([1, 2])} ${f_135([1, 2], 0.5)};`);
check("135", "2 0.5;");
{ function f(a: number, b = a > 1 ? 1 : 2) { b *= 0.5; return b; } log(`${f(3)} ${f(0)};`); }
check("136", "0.5 1;");
const cfg_137 = { rate: 1 }; type Cfg = typeof cfg_137; function set_137(c: Cfg) { c.rate = 0.5; } set_137(cfg_137); log(`${cfg_137.rate};`);
check("137", "0.5;");
const cfg_138 = { rate: 1, n: 2 }; let other_138: typeof cfg_138 = { rate: 0.5, n: 3 }; log(`${other_138.rate} ${cfg_138.rate};`);
check("138", "0.5 1;");
const cfg_139 = { rate: 1, n: 2 }; const all_139: (typeof cfg_139)[] = [cfg_139]; all_139[0].rate = 0.25; log(`${cfg_139.rate};`);
check("139", "0.25;");
{ function g() { let { x, y: [z, w] } = { x: 1, y: [2, 3] }; x /= 4; w = 0.5; log(`${x} ${z} ${w};`); } g(); }
check("140", "0.25 2 0.5;");
{ function g(xs: number[]) { let [lo, hi] = [0, xs.length]; hi = hi / 4; lo += 1; log(`${lo} ${hi};`); } g([1, 2]); }
check("141", "1 0.5;");
{ for (let [a, b] of [[1, 2], [3, 4]]) { a = a / 8; log(`${a} ${b};`); } }
check("142", "0.125 2;0.375 4;");
class C_143 { m(k = 1) { k = k / 2; return k; } } log(`${new C_143().m()} ${new C_143().m(3)};`);
check("143", "0.5 1.5;");
{ const f = (k = 1) => { k = k / 2; return k; }; log(`${f()} ${f(3)};`); }
check("144", "0.5 1.5;");
function f_145(n: number, i = 0) { while (i < n) i = i + 1; return i; } log(`${f_145(3)} ${f_145(2.5)};`);
check("145", "3 3;");
{ const [a, b] = [1, 2]; const c = a / b; log(`${c} ${a} ${b};`); }
check("146", "0.5 1 2;");

print("done.");
