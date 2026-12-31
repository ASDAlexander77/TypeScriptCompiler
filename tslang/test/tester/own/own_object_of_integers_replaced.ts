// An object of whole numbers replaced by one with fractions, `let o = { n: 1 }; o = { n: 0.5 }`: its fields are `number`s, as in
// TypeScript (#2909). It was copied into one of integers. One replaced by another of whole numbers is that same object
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

let o_1 = { n: 1 }; function g_1() { return { n: 0.5 }; } o_1 = g_1(); log(`${o_1.n};`);
check("1", "0.5;");
let o_2 = { n: 1 }; function g_2(): { n: number } { return { n: 0.5 }; } o_2 = g_2(); log(`${o_2.n};`);
check("2", "0.5;");
let o_3 = { n: 1 }; o_3 = { n: 0.5 }; log(`${o_3.n};`);
check("3", "0.5;");
let o_4 = { n: 1 }; const p_4 = { n: 0.5 }; o_4 = p_4; p_4.n = 1.5; log(`${o_4.n};`);
check("4", "1.5;");
let o_5 = { n: 1, s: "a", k: 2 }; const g_5 = () => ({ n: 0.5, s: "b", k: 3 }); o_5 = g_5(); log(`${o_5.n} ${o_5.s} ${o_5.k};`);
check("5", "0.5 b 3;");
let c_6 = [{ n: 1 }]; function g_6() { return [{ n: 0.5 }]; } c_6 = g_6(); log(`${c_6[0].n};`);
check("6", "0.5;");
let c_7 = [{ n: 1 }]; function g_7(): { n: number }[] { return [{ n: 0.5 }]; } c_7 = g_7(); log(`${c_7[0].n};`);
check("7", "0.5;");
let c_8 = [{ n: 1 }]; c_8 = [{ n: 0.5 }]; log(`${c_8[0].n};`);
check("8", "0.5;");
let c_9 = [{ n: 1 }]; c_9[0] = { n: 0.5 }; log(`${c_9[0].n};`);
check("9", "0.5;");
let c_10 = [{ n: 1 }]; function g_10() { return { n: 0.5 }; } c_10[0] = g_10(); log(`${c_10[0].n};`);
check("10", "0.5;");
function main_11() { let o = { n: 1 }; function g() { return { n: 0.5 }; } o = g(); log(`${o.n};`); } main_11();
check("11", "0.5;");
function step_12(p: { x: number }) { return { x: p.x / 2 }; } let o_12 = { x: 1 }; o_12 = step_12(o_12); log(`${o_12.x};`); o_12 = step_12(o_12); log(`${o_12.x};`);
check("12", "0.5;0.25;");
let o_13 = { x: 1, y: 2 }; const step_13 = (p: { x: number, y: number }) => ({ x: p.x / 2, y: p.y }); for (let i = 0; i < 3; i++) o_13 = step_13(o_13); log(`${o_13.x} ${o_13.y};`);
check("13", "0.125 2;");
let o_14 = { n: 1 }; let b_14 = true; o_14 = b_14 ? g_14() : { n: 2 }; function g_14() { return { n: 0.5 }; } log(`${o_14.n};`);
check("14", "0.5;");
let o_15 = { p: { n: 1 } }; function g_15() { return { n: 0.5 }; } o_15.p = g_15(); log(`${o_15.p.n};`);
check("15", "0.5;");
class A_16 { o = { n: 1 }; f() { this.o = g_16(); return this.o.n; } } function g_16() { return { n: 0.5 }; } log(`${new A_16().f()};`);
check("16", "0.5;");
class A_17 { o = { n: 1 }; f(p: { n: number }) { this.o = p; p.n = 0.5; return this.o.n; } } log(`${new A_17().f({ n: 3 })};`);
check("17", "0.5;");
let o_18 = { n: 1 }; const f_18 = () => { o_18 = g_18(); }; function g_18() { return { n: 0.5 }; } f_18(); log(`${o_18.n};`);
check("18", "0.5;");
let o_19 = { n: 1 }; function g_19() { return { n: 5 }; } o_19 = g_19(); log(`${o_19.n / 2};`);
check("19", "2.5;");
let o_20 = { l: [1, 2] }; function g_20() { return { l: [0.5] }; } o_20 = g_20(); log(`${o_20.l[0]};`);
check("20", "0.5;");
class P_21 { pos = { x: 0, y: 0 }; go() { move_21(this.pos); return this.pos.x; } } function move_21(p: { x: number, y: number }) { p.x += 1.5; } log(`${new P_21().go()};`);
check("21", "1.5;");
class P_22 { q = { x: 0, y: 0 }; go() { const p: { x: number, y: number } = this.q; p.x = 2.5; return this.q.x; } } log(`${new P_22().go()};`);
check("22", "2.5;");
class P_23 { at = [{ x: 0 }]; go() { this.at[0] = { x: 0.5 }; return this.at[0].x; } } log(`${new P_23().go()};`);
check("23", "0.5;");
class P_24 { at = [{ x: 0 }]; go() { this.at.push({ x: 0.5 }); return this.at[1].x; } } log(`${new P_24().go()};`);
check("24", "0.5;");
class P_25 { w = { in: { x: 0 } }; go() { this.w.in = { x: 0.5 }; return this.w.in.x; } } log(`${new P_25().go()};`);
check("25", "0.5;");
class P_26 { static z = { x: 0 }; } P_26.z = { x: 0.5 }; log(`${P_26.z.x};`);
check("26", "0.5;");
let o_27 = { n: 1 }; const p_27 = { n: 5 }; o_27 = p_27; p_27.n = 7; log(`${o_27.n};`); o_27 = { n: 0.5 }; log(`${o_27.n};`);
check("27", "7;0.5;");
const p_28 = { n: 5 }; let o_28 = { n: 1 }; o_28 = p_28; p_28.n = 7; log(`${o_28.n};`); o_28 = { n: 0.5 }; log(`${o_28.n};`);
check("28", "7;0.5;");
let o_29 = { p: { n: 1 } }; o_29 = { p: { n: 0.5 } }; log(`${o_29.p.n};`);
check("29", "0.5;");
const o_30 = { p: { n: 1 } }; function f_30(q: { p: { n: number } }) { q.p.n = 1.5; } f_30(o_30); log(`${o_30.p.n};`);
check("30", "1.5;");
let o_31 = { l: [1, 2], k: { z: [1] } }; o_31 = { l: [0.5], k: { z: [1.5] } }; log(`${o_31.l[0]} ${o_31.k.z[0]};`);
check("31", "0.5 1.5;");
let s_32 = { x: 0, y: 0, on: true, t: "a" }; s_32 = { ... s_32, x: s_32.x + 0.5 }; log(`${s_32.x} ${s_32.on} ${s_32.t};`);
check("32", "0.5 true a;");

print("done.");
