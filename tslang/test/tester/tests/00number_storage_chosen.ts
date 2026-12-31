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
{ const a = [1, 2]; const b = a; b[0] = 0.5; a.push(3); log(`${a[0]} ${b.length} ${a === b};`); }
check("48", "0.5 3 true;");
const o_49 = { n: 1 }; const p_49 = o_49; p_49.n = 0.5; log(`${o_49.n} ${p_49 === o_49};`);
check("49", "0.5 true;");
const a_50 = [1, 2]; const w_50 = { l: a_50 }; w_50.l[1] = 2.5; log(`${a_50[1]} ${w_50.l === a_50};`);
check("50", "2.5 true;");
const g_51 = [[1, 2], [3, 4]]; const r_51 = g_51[1]; r_51[0] = 0.25; log(`${g_51[1][0]} ${r_51 === g_51[1]};`);
check("51", "0.25 true;");
{ const o = { p: { x: 1, y: 2 } }; const q = o.p; q.x = 1.5; log(`${o.p.x} ${q === o.p};`); }
check("52", "1.5 true;");
function make_53() { let n = 0; return { add: (v: number) => { n += v; return n; } }; } const m_53 = make_53(); m_53.add(0.5); log(`${m_53.add(0.25)};`);
check("53", "0.75;");
function* gen() { let t = 0; for (const x of [0.5, 1.5]) { t += x; yield t; } } for (const v of gen()) log(`${v};`);
check("54", "0.5;2;");
let h_55 = 7; for (let i = 0; i < 20; i++) h_55 = (h_55 * 31 + i) & 0xffff; log(`${h_55} ${h_55 >> 3};`);
check("55", "27281 3410;");
{ const xs = [5, 6, 7]; let i = 0; const half: number = xs.length / 2; i = half; log(`${i} ${xs[i - 0.5]};`); }
check("56", "1.5 6;");
let best_57 = 0; const ws_57: number[] = [3, 9, 4]; let at_57 = 0; for (let i = 0; i < ws_57.length; i++) if (ws_57[i] > best_57) { best_57 = ws_57[i]; at_57 = i; } log(`${best_57} ${at_57} ${ws_57[at_57]};`);
check("57", "9 1 9;");
class V_58 { x = 0; y = 0; add(o: V_58) { this.x += o.x; this.y += o.y; return this; } } const v_58 = new V_58(); const u_58 = new V_58(); u_58.x = 1.5; log(`${v_58.add(u_58).x} ${v_58.y};`);
check("58", "1.5 0;");
class A_59 { n = 1; } class B_59 extends A_59 { up(k: number) { this.n *= k; } } const b_59 = new B_59(); b_59.up(0.5); const a_59: A_59 = b_59; log(`${a_59.n};`);
check("59", "0.5;");
{ let a = 1, b = 2.5; [a, b] = [b, a]; log(`${a} ${b};`); }
check("60", "2.5 1;");
let x_61 = 1; const r_61 = { v: 0.5 }; ({ v: x_61 } = r_61); log(`${x_61};`);
check("61", "0.5;");
let n_62 = 3; n_62--; n_62 /= 2; n_62++; log(`${n_62};`);
check("62", "2;");
{ let t = 0; for (const [k, v] of [["a", 0.5], ["b", 1]] as [string, number][]) t += v; log(`${t};`); }
check("63", "1.5;");
{ let c = 0; const f = (n: number): number => { c += n / 2; return n > 0 ? f(n - 1) : c; }; log(`${f(3)};`); }
check("64", "3;");
{ let lo = 0, hi = 1; for (let i = 0; i < 4; i++) { const mid = (lo + hi) / 2; if (mid * mid < 0.5) lo = mid; else hi = mid; } log(`${lo} ${hi};`); }
check("65", "0.6875 0.75;");
let min_66 = 100; for (const v of [3.5, 2.25]) min_66 = Math.min(min_66, v); log(`${min_66};`);
check("66", "2.25;");
let s_67 = "" + 0; let k_67 = 0; switch (k_67) { case 0: k_67 = 1.5; break; } log(`${s_67} ${k_67};`);
check("67", "0 1.5;");
{ function avg(xs: number[]) { let n = 0, t = 0; for (const x of xs) { t += x; n++; } return n ? t / n : 0; } log(`${avg([1, 2])} ${avg([])};`); }
check("68", "1.5 0;");
let z_69 = 0; const mb_69: number | undefined = 0.5; z_69 = mb_69 ?? 1; log(`${z_69};`);
check("69", "0.5;");
let q_70 = 0; q_70 ||= 0.5; log(`${q_70};`);
check("70", "0.5;");
let d_71 = 1; d_71 **= 0.5; d_71 = 2 ** -1; log(`${d_71};`);
check("71", "0.5;");
{ let w = 0; w = true ? 0.5 : 1; log(`${w};`); }
check("72", "0.5;");
const st_73 = { count: 0, sum: 0 }; for (const v of [0.5, 1]) { st_73.count++; st_73.sum += v; } log(`${st_73.count} ${st_73.sum};`);
check("73", "2 1.5;");
const g_74 = [[1, 2], [3, 4]]; for (const r of g_74) r[0] = 0.5; log(`${g_74[0][0]} ${g_74[1][0]};`);
check("74", "0.5 0.5;");
const ps_75 = [{ n: 1 }, { n: 2 }]; for (const p of ps_75) p.n += 0.5; log(`${ps_75[0].n} ${ps_75[1].n};`);
check("75", "1.5 2.5;");
{ class C { t = [1, 2]; o = { n: 1 }; f() { const t = this.t; t[0] = 0.5; const o = this.o; o.n = 1.5; return this.t[0] + this.o.n; } } log(`${new C().f()};`); }
check("76", "2;");
const ps_77 = [{ n: 1 }, { n: 2 }]; const p_77 = ps_77[1]; p_77.n = 2.5; log(`${ps_77[1].n};`);
check("77", "2.5;");
{ const a = [1, 2], b = [3, 4]; const c = a.length > 1 ? a : b; c[0] = 0.5; log(`${a[0]} ${b[0]} ${c === a};`); }
check("78", "0.5 3 true;");
{ const n = { v: 1 }; const l = { n, k: [n] }; l.k[0].v = 0.5; log(`${n.v} ${l.n.v};`); }
check("79", "0.5 0.5;");
{ const o = { n: 1 }; function f() { const q = o; q.n = 0.25; } f(); log(`${o.n};`); }
check("80", "0.25;");
const o_81 = { n: 1 }; const f_81 = (q: { n: number }) => { q.n = 0.25; }; f_81(o_81); log(`${o_81.n};`);
check("81", "0.25;");
let i_82 = 2; const o_82 = { n: i_82 }; o_82.n = 0.5; log(`${o_82.n} ${i_82};`);
check("82", "0.5 2;");
{ const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("83", "0.25;");
{ function g() { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } g(); }
check("84", "0.25;");
function g_85() { const o = { n: 1 }; f_85(o); log(`${o.n};`); } function f_85(q: { n: number }) { q.n = 0.25; } g_85();
check("85", "0.25;");
{ const o = { n: 1 }; f_86(o); log(`${o.n};`); } function f_86(q: { n: number }) { q.n = 0.25; }
check("86", "0.25;");
{ const o = [1, 2]; f_87(o); log(`${o[0]};`); } function f_87(q: number[]) { q[0] = 0.25; }
check("87", "0.25;");
{ { const o = { n: 1 }; const f = function (q: { n: number }) { q.n = 0.25; }; f(o); log(`${o.n};`); } }
check("88", "0.25;");
{ const o = { n: 1 }; const f = (q: { m: string }) => q.m; log(`${f({ m: "a" })} ${o.n};`); } { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); }
check("89", "a 1;0.25;");
function f_90(a: number) { return a; } { const o = { n: 1 }; const f_90 = (q: { n: number }) => { q.n = 0.25; }; f_90(o); log(`${o.n};`); } log(`${f_90(1)};`);
check("90", "0.25;1;");
const f_91 = (x: number, k = 2) => x * k; { const o = { n: 1 }; const f_91 = (q: { n: number }) => { q.n = 0.25; }; f_91(o); log(`${o.n};`); } log(`${f_91(1)};`);
check("91", "0.25;2;");
{ const o = { a: 1 }; { const o = { n: 1 }; const f = (q: { n: number }) => { q.n = 0.25; }; f(o); log(`${o.n};`); } log(`${o.a};`); }
check("92", "0.25;1;");
let t_93 = 5000000000; t_93 = 0.5; log(`${t_93};`);
check("93", "0.5;");
let t_94 = 5000000000; t_94 += 1; log(`${t_94};`);
check("94", "5000000001;");
const o_95 = { t: 5000000000 }; o_95.t = 0.5; log(`${o_95.t};`);
check("95", "0.5;");
{ const a = [5000000000, 1]; a[0] = 0.5; log(`${a[0]} ${a[1]};`); }
check("96", "0.5 1;");
class C_97 { t = 5000000000; half() { this.t = this.t / 8; } } const c_97 = new C_97(); c_97.t = 5; c_97.half(); log(`${c_97.t};`);
check("97", "0.625;");
let crc_98 = 0xffffffff; crc_98 = crc_98 / 2; log(`${crc_98};`);
check("98", "2147483647.5;");
let m_99 = 1; m_99 = 5000000000; log(`${m_99};`);
check("99", "5000000000;");
{ let m = 1; m = 5000000000; m = 0.5; log(`${m};`); }
check("100", "0.5;");
let k_101 = 0; for (let i = 0; i < 3; i++) k_101 += 5000000000; log(`${k_101};`);
check("101", "15000000000;");
function f_102(a = 5000000000) { return a; } log(`${f_102(0.5)} ${f_102()};`);
check("102", "0.5 5000000000;");
let crc_103 = 0xffffffff; for (let i = 0; i < 3; i++) crc_103 = (crc_103 >>> 1) ^ 0x1234; log(`${crc_103 >>> 0};`);
check("103", "536862812;");
{ let i = 0, j = i; j = 0.5; log(`${i} ${j};`); }
check("104", "0 0.5;");
let h_105 = 1; h_105 = h_105 * 0x100000000; log(`${h_105};`);
check("105", "4294967296;");
{ let a = 0, b = 0; [a, b] = [0.5, 1.5]; log(`${a} ${b};`); }
check("106", "0.5 1.5;");
{ let { x, y } = { x: 1, y: 2 }; x = 0.5; log(`${x} ${y};`); }
check("107", "0.5 2;");
{ let [p, q] = [1, 2]; q = 0.5; log(`${p} ${q};`); }
check("108", "1 0.5;");
let s_109 = 0; const add_109 = () => { s_109 += 0.5; }; add_109(); add_109(); log(`${s_109};`);
check("109", "1;");
let s_110 = 0; [0.5, 1.5].forEach(v => { s_110 += v; }); log(`${s_110};`);
check("110", "2;");
function g_111(n = 1, k = n) { k = k / 2; return n + k; } log(`${g_111()} ${g_111(3)};`);
check("111", "1.5 4.5;");
{ let best = -1; for (const v of [0.5, 2.5, 1.5]) if (v > best) best = v; log(`${best};`); }
check("112", "2.5;");
{ let lo = 0, hi = 10; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (mid > 4) hi = mid; else lo = mid; } log(`${lo} ${hi};`); }
check("113", "4 5;");
let t_114 = 0; try { t_114 = 0.5; throw 1; } catch (e) { t_114 += 1; } log(`${t_114};`);
check("114", "1.5;");
let r_115 = 1; switch (3) { case 3: r_115 = 0.25; break; default: r_115 = 2; } log(`${r_115};`);
check("115", "0.25;");
{ let x = 0; x = true ? 0.5 : 1; log(`${x};`); }
check("116", "0.5;");
let x_117 = 3; x_117 /= 2; log(`${x_117};`);
check("117", "1.5;");
let x_118 = 2; x_118 **= -1; log(`${x_118};`);
check("118", "0.5;");
let x_119 = 0; x_119 ||= 0.5; log(`${x_119};`);
check("119", "0.5;");
{ let i = 0; i++; i--; --i; log(`${i};`); }
check("120", "-1;");
const o_121 = { a: { b: [1, 2] } }; o_121.a.b[1] /= 4; log(`${o_121.a.b[1]};`);
check("121", "0.5;");
const m_122 = [[1, 2], [3, 4]]; m_122[1] = [0.5, 1]; log(`${m_122[1][0]} ${m_122[0][0]};`);
check("122", "0.5 1;");
const o_123 = { n: 1 }; const k_123 = "n"; o_123[k_123] = 0.5; log(`${o_123.n};`);
check("123", "0.5;");
{ class A { static total = 0; static add(v: number) { A.total += v; } } A.add(0.5); A.add(1); log(`${A.total};`); }
check("124", "1.5;");
class A_125 { v = 0; } class B_125 extends A_125 { set(n: number) { this.v = n; } } const b_125 = new B_125(); b_125.set(0.5); log(`${b_125.v};`);
check("125", "0.5;");
class A_126 { constructor(public v = 1) {} } const a_126 = new A_126(); a_126.v = 0.5; log(`${a_126.v} ${new A_126(2.5).v};`);
check("126", "0.5 2.5;");
class A_127 { private v = 0; get w() { return this.v; } set w(n: number) { this.v = n; } } const a_127 = new A_127(); a_127.w = 0.5; log(`${a_127.w};`);
check("127", "0.5;");
{ let v = 0; v = parseFloatish(); function parseFloatish() { return 0.75; } log(`${v};`); }
check("128", "0.75;");
let avg_129 = 0; const xs_129 = [1, 2]; for (const x of xs_129) avg_129 += x; avg_129 /= xs_129.length; log(`${avg_129};`);
check("129", "1.5;");
const c_130 = [0, 0, 0]; c_130[1]++; c_130[2] += 0.5; log(`${c_130[0]} ${c_130[1]} ${c_130[2]};`);
check("130", "0 1 0.5;");
const fs_131 = { count: 0, add(v: number) { this.count += v; } }; fs_131.add(0.5); log(`${fs_131.count};`);
check("131", "0.5;");
{ let w = 0; function outer() { function inner() { w = 0.125; } inner(); } outer(); log(`${w};`); }
check("132", "0.125;");
{ const t = [1, 2]; const [f0] = t; t.push(0.5); log(`${f0} ${t[2]} ${t.length};`); }
check("133", "1 0.5 3;");
let n_134 = 0; do { n_134 += 0.5; } while (n_134 < 2); log(`${n_134};`);
check("134", "2;");
let u_135 = 0; for (u_135 = 0.5; u_135 < 2; u_135 += 1) { } log(`${u_135};`);
check("135", "2.5;");
{ const e = { x: 0 }; function step(d: number) { e.x += d; } step(0.5); step(0.25); log(`${e.x};`); }
check("136", "0.75;");
const list_137 = [{ w: 1 }]; list_137.push({ w: 0.5 }); log(`${list_137[1].w} ${list_137[0].w};`);
check("137", "0.5 1;");
const list_138 = [{ w: 1 }]; list_138[0] = { w: 0.5 }; log(`${list_138[0].w};`);
check("138", "0.5;");
enum E { A, B } let e_139 = E.A; e_139 = E.B; log(`${e_139};`);
check("139", "1;");
{ let a = 1; let b = a; b = 0.5; a = 2; log(`${a} ${b};`); }
check("140", "2 0.5;");
let max_141 = 0; for (const o of [{ v: 1.5 }, { v: 0.5 }]) max_141 = o.v > max_141 ? o.v : max_141; log(`${max_141};`);
check("141", "1.5;");
let z_142 = 0; z_142 = -0.5; log(`${z_142};`);
check("142", "-0.5;");
const cfg_143 = { rate: 1, on: true }; const f_143 = (c: typeof cfg_143) => { c.rate = 0.5; }; f_143(cfg_143); log(`${cfg_143.rate};`);
check("143", "0.5;");
{ function f(xs: number[], end = xs.length) { return end; } log(`${f([1, 2])} ${f([1, 2], 0.5)};`); }
check("144", "2 0.5;");
function f_145(a: number, b = a > 1 ? 1 : 2) { b *= 0.5; return b; } log(`${f_145(3)} ${f_145(0)};`);
check("145", "0.5 1;");
const cfg_146 = { rate: 1 }; type Cfg = typeof cfg_146; function set_146(c: Cfg) { c.rate = 0.5; } set_146(cfg_146); log(`${cfg_146.rate};`);
check("146", "0.5;");
const cfg_147 = { rate: 1, n: 2 }; let other_147: typeof cfg_147 = { rate: 0.5, n: 3 }; log(`${other_147.rate} ${cfg_147.rate};`);
check("147", "0.5 1;");
{ const cfg = { rate: 1, n: 2 }; const all: (typeof cfg)[] = [cfg]; all[0].rate = 0.25; log(`${cfg.rate};`); }
check("148", "0.25;");
{ function g() { let { x, y: [z, w] } = { x: 1, y: [2, 3] }; x /= 4; w = 0.5; log(`${x} ${z} ${w};`); } g(); }
check("149", "0.25 2 0.5;");
{ function g(xs: number[]) { let [lo, hi] = [0, xs.length]; hi = hi / 4; lo += 1; log(`${lo} ${hi};`); } g([1, 2]); }
check("150", "1 0.5;");
{ for (let [a, b] of [[1, 2], [3, 4]]) { a = a / 8; log(`${a} ${b};`); } }
check("151", "0.125 2;0.375 4;");
{ class C { m(k = 1) { k = k / 2; return k; } } log(`${new C().m()} ${new C().m(3)};`); }
check("152", "0.5 1.5;");
const f_153 = (k = 1) => { k = k / 2; return k; }; log(`${f_153()} ${f_153(3)};`);
check("153", "0.5 1.5;");
function f_154(n: number, i = 0) { while (i < n) i = i + 1; return i; } log(`${f_154(3)} ${f_154(2.5)};`);
check("154", "3 3;");
{ const [a, b] = [1, 2]; const c = a / b; log(`${c} ${a} ${b};`); }
check("155", "0.5 1 2;");

print("done.");
