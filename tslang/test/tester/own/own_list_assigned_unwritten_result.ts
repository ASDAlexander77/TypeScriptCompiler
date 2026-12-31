// A list of whole numbers assigned what a function with no written result type returns is a `number[]` where that is one (#2905),
// and stays the same list as the one assigned where it is of whole numbers
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

let c_1 = [3, 1, 2]; function g_1() { return [0.5, 1]; } c_1 = g_1(); log(`${c_1[0]};`);
check("1", "0.5;");
let c_2 = [3, 1, 2]; const g_2 = () => [0.5, 1]; c_2 = g_2(); log(`${c_2[0]};`);
check("2", "0.5;");
const g_3 = () => [0.5, 1]; let c_3 = [3, 1, 2]; c_3 = g_3(); log(`${c_3[0]};`);
check("3", "0.5;");
class A_4 { gInh14() { return [0.5, 1]; } } let c_4 = [3, 1, 2]; const a_4 = new A_4(); c_4 = a_4.gInh14(); log(`${c_4[0]};`);
check("4", "0.5;");
let c_5 = [3, 1, 2]; class A_5 { gInh15() { return [0.5, 1]; } } const a_5 = new A_5(); c_5 = a_5.gInh15(); log(`${c_5[0]};`);
check("5", "0.5;");
class A_6 { static gInh16() { return [0.5, 1]; } } let c_6 = [3, 1, 2]; c_6 = A_6.gInh16(); log(`${c_6[0]};`);
check("6", "0.5;");
let c_7 = [3, 1, 2]; function g_7(n: number) { const r = [0]; for (let i = 0; i < 3; i++) r.push(i * n); return r; } c_7 = g_7(0.5); log(`${c_7[1]} ${c_7.length};`);
check("7", "0 4;");
let c_8 = [3, 1, 2]; function g_8(n: number) { const r: number[] = []; for (let i = 0; i < 3; i++) r.push(i * n); return r; } c_8 = g_8(0.5); log(`${c_8[1]} ${c_8.length};`);
check("8", "0.5 3;");
let c_9 = [3, 1, 2]; function g_9() { return [5, 1]; } c_9 = g_9(); log(`${c_9[0]} ${c_9[1]};`);
check("9", "5 1;");
function main_10() { let c = [3, 1, 2]; c = g_10(); log(`${c[0]};`); } function g_10() { return [0.5, 1]; } main_10();
check("10", "0.5;");
let c_11 = [[3, 1], [2, 2]]; function g_11() { return [[0.5, 1]]; } c_11 = g_11(); log(`${c_11[0][0]};`);
check("11", "0.5;");
let c_12 = [[3, 1], [2, 2]]; function g_12() { return [0.5, 1]; } c_12[1] = g_12(); log(`${c_12[1][0]} ${c_12[0][0]};`);
check("12", "0.5 3;");
class A_13 { cInh113 = [3, 1, 2]; fInh113() { this.cInh113 = g_13(); return this.cInh113[0]; } } function g_13() { return [0.5, 1]; } log(`${new A_13().fInh113()};`);
check("13", "0.5;");
class A_14 { cInh114 = [3, 1, 2]; gInh114() { return [0.5, 1]; } f() { this.cInh114 = this.gInh114(); return this.cInh114[0]; } } log(`${new A_14().f()};`);
check("14", "0.5;");
let c_15 = [3, 1, 2]; function g_15() { return h_15(); } function h_15() { return [0.5, 1]; } c_15 = g_15(); log(`${c_15[0]};`);
check("15", "0.5;");
let c_16 = [3, 1, 2]; function g_16(k: number) { if (k > 0) return [1, 2]; return [0.5, 1]; } c_16 = g_16(1); log(`${c_16[0] / 2};`); c_16 = g_16(0); log(`${c_16[0]};`);
check("16", "0.5;0.5;");
let c_17 = [3, 1, 2]; function step_17(a: number[]) { return [a[0] / 2, a[1]]; } c_17 = step_17(c_17); log(`${c_17[0]};`); c_17 = step_17(c_17); log(`${c_17[0]};`);
check("17", "1.5;0.75;");
let o_18 = { k: [3, 1] }; function g_18() { return [0.5, 1]; } o_18.k = g_18(); log(`${o_18.k[0]};`);
check("18", "0.5;");
let c_19 = [3, 1, 2]; const x_19 = [0.5, 1]; c_19 = x_19; log(`${c_19[0]};`);
check("19", "0.5;");
let c_20 = [3, 1, 2]; c_20 = [0.5, 1]; log(`${c_20[0]};`);
check("20", "0.5;");
let c_21 = [3, 1, 2]; let b_21 = true; c_21 = b_21 ? g_21() : [1]; function g_21() { return [0.5, 1]; } log(`${c_21[0]};`);
check("21", "0.5;");
let c_22 = [3, 1, 2]; function g_22<T>(v: T) { return [v]; } c_22 = g_22(0.5); log(`${c_22[0]};`);
check("22", "0.5;");
let c_23 = [0, 0]; const d_23 = [5, 6]; const pick_23 = () => d_23; c_23 = pick_23(); c_23[0] = 7; log(`${d_23[0]};`);
check("23", "7;");
let o_24 = { n: 1 }; const p_24 = { n: 5 }; o_24 = p_24; p_24.n = 7; log(`${o_24.n};`);
check("24", "7;");
const p_25 = { n: 5 }; let o_25 = { n: 1 }; o_25 = p_25; p_25.n = 7; log(`${o_25.n};`);
check("25", "7;");
class A_26 { oInh318 = { n: 1 }; } const a_26 = new A_26(); const p_26 = { n: 3 }; a_26.oInh318 = p_26; p_26.n = 8; log(`${a_26.oInh318.n};`);
check("26", "8;");

print("done.");
