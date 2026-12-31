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
const xs_38 = [1, 2]; const [p, q] = xs_38; let m_38 = p; m_38 = q / 4; log(`${m_38};`);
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
let t_59 = 0; for (const [k, v] of [["a", 0.5], ["b", 1]] as [string, number][]) t_59 += v; log(`${t_59};`);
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

print("done.");
