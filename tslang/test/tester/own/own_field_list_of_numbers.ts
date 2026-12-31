// A class field that is a list of whole numbers is a `number[]`: one of integers was copied wherever a `number[]` is expected, and
// what was written there was lost (#2885). A variable's list returned as one, or assigned one, is too (#2904)
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

function clear_1(a: number[]) { a[0] = 0; } class G_1 { c = [3, 1, 2]; r() { clear_1(this.c); } } const g_1 = new G_1(); g_1.r(); log(`${g_1.c[0]};`);
check("1", "0;");
function clear_2(a: number[]) { a[0] = 0; } class G_2 { c = [3, 1, 2]; } const g_2 = new G_2(); clear_2(g_2.c); log(`${g_2.c[0]};`);
check("2", "0;");
function clear_3(a: number[]) { a[0] = 0; } class G_3 { c = [3, 1, 2]; } function m_3() { const g = new G_3(); clear_3(g.c); log(`${g.c[0]};`); } m_3();
check("3", "0;");
class G_4 { c = [3, 1, 2]; get(): number[] { return this.c; } } const g_4 = new G_4(); g_4.get()[0] = 9; log(`${g_4.c[0]};`);
check("4", "9;");
class G_5 { c = [3, 1, 2]; get list(): number[] { return this.c; } } const g_5 = new G_5(); g_5.list[0] = 9; log(`${g_5.c[0]};`);
check("5", "9;");
class G_6 { c = [3, 1, 2]; z(a: number[]) { a[0] = 0; } r() { this.z(this.c); } } const g_6 = new G_6(); g_6.r(); log(`${g_6.c[0]};`);
check("6", "0;");
class H_7 { z(a: number[]) { a[0] = 0; } } class G_7 { c = [3, 1, 2]; h = new H_7(); r() { this.h.z(this.c); } } const g_7 = new G_7(); g_7.r(); log(`${g_7.c[0]};`);
check("7", "0;");
class G_8 { c = [3, 1, 2]; r() { const a: number[] = this.c; a[0] = 7; } } const g_8 = new G_8(); g_8.r(); log(`${g_8.c[0]};`);
check("8", "7;");
function clear_9(a: number[]) { a[0] = 0; } class G_9 { c = [3, 1, 2]; r() { const a = this.c; clear_9(a); } } const g_9 = new G_9(); g_9.r(); log(`${g_9.c[0]};`);
check("9", "0;");
class G_10 { c = [3, 1, 2]; } const g_10 = new G_10(); g_10.c = [1.5, 2]; log(`${g_10.c[0]};`);
check("10", "1.5;");
function clear_11(a: number[]) { a[0] = 0; } class G_11 { static c = [3, 1, 2]; } clear_11(G_11.c); log(`${G_11.c[0]};`);
check("11", "0;");
function clear_12(a: number[]) { a[0] = 0; } class G_12 { rows = [[3, 1], [2, 4]]; r() { clear_12(this.rows[1]); } } const g_12 = new G_12(); g_12.r(); log(`${g_12.rows[1][0]};`);
check("12", "0;");
function clear_13(a: number[]) { a[0] = 0; } class B_13 { c = [3, 1, 2]; } class G_13 extends B_13 { r() { clear_13(this.c); } } const g_13 = new G_13(); g_13.r(); log(`${g_13.c[0]};`);
check("13", "0;");
interface I_14 { a: number[] } class G_14 { c = [3, 1, 2]; r(): I_14 { return { a: this.c }; } } const g_14 = new G_14(); g_14.r().a[0] = 5; log(`${g_14.c[0]};`);
check("14", "5;");
interface I_15 { c: number[] } class G_15 implements I_15 { c = [3, 1, 2]; } const g_15 = new G_15(); const i_15: I_15 = g_15; i_15.c[0] = 5; log(`${g_15.c[0]};`);
check("15", "5;");
interface I_16 { c: number[] } class G_16 { c = [3, 1, 2]; } const g_16 = new G_16(); const i_16: I_16 = g_16; i_16.c[0] = 5; log(`${g_16.c[0]};`);
check("16", "5;");
function clear_17(a: number[]) { a[0] = 0; } class G_17<T> { c = [3, 1, 2]; v: T; constructor(v: T) { this.v = v; } r() { clear_17(this.c); } } const g_17 = new G_17<string>("a"); g_17.r(); log(`${g_17.c[0]};`);
check("17", "0;");
class G_18 { c = [3, 1, 2]; sum() { let t = 0; for (const v of this.c) t += v; return t; } } const g_18 = new G_18(); g_18.c[1] = 5; log(`${g_18.sum()} ${g_18.c[0] / 2};`);
check("18", "10 1.5;");
function clear_19(a: number[]) { a[0] = 0; } class G_19 { c: number[] = [3, 1, 2]; r() { clear_19(this.c); } } const g_19 = new G_19(); g_19.r(); log(`${g_19.c[0]};`);
check("19", "0;");
class G_20 { c = [3, 1, 2]; r() { this.c[0] = 1.5; } } const g_20 = new G_20(); g_20.r(); log(`${g_20.c[0]};`);
check("20", "1.5;");
class G_21 { c = [3, 1, 2]; r() { this.c.push(1.5); } } const g_21 = new G_21(); g_21.r(); log(`${g_21.c[3]};`);
check("21", "1.5;");
let c_22 = [3, 1, 2]; function get_22(): number[] { return c_22; } get_22()[0] = 9; log(`${c_22[0]};`);
check("22", "9;");
const o_23 = { c: [3, 1, 2] }; const n_23: number[] = [1.5]; o_23.c = n_23; log(`${o_23.c[0]};`);
check("23", "1.5;");
let c_24 = [3, 1, 2]; const n_24: number[] = [1.5]; c_24 = n_24; log(`${c_24[0]};`);
check("24", "1.5;");
function mk_25(): number[] { const a = [1, 2]; a.push(3); return a; } const r_25 = mk_25(); r_25.push(1.5); log(`${r_25.length} ${r_25[3]} ${r_25[0]};`);
check("25", "4 1.5 1;");
let c_26 = [3, 1, 2]; const get_26 = (): number[] => c_26; get_26()[0] = 9; log(`${c_26[0]};`);
check("26", "9;");
let c_27 = [3, 1, 2]; const o_27 = { get(): number[] { return c_27; } }; o_27.get()[0] = 9; log(`${c_27[0]};`);
check("27", "9;");
let c_28 = [3, 1, 2]; class K_28 { get l(): number[] { return c_28; } } new K_28().l[0] = 9; log(`${c_28[0]};`);
check("28", "9;");
interface I_29 { a: number[] } let c_29 = [3, 1, 2]; function get_29(): I_29 { return { a: c_29 }; } get_29().a[0] = 9; log(`${c_29[0]};`);
check("29", "9;");
function f_30() { let c = [3, 1, 2]; const n: number[] = [1.5]; c = n; return c[0]; } log(`${f_30()};`);
check("30", "1.5;");
let c_31 = [3, 1, 2]; c_31 = [1.5, 2]; log(`${c_31[0]};`);
check("31", "1.5;");
function f_32(): number[] { const a = [1, 2]; const g = (): string[] => { return ["x"]; }; g(); return a; } log(`${f_32()[1]};`);
check("32", "2;");
class G_33 { static c = [3, 1, 2]; static t = [[1, 2]]; static g(): number[] { return G_33.c; } } G_33.g()[0] = 1.5; G_33.t[0][0] = 2.5; log(`${G_33.c[0]} ${G_33.t[0][0]};`);
check("33", "1.5 2.5;");
const N_34 = 2; class G_34 { static c = [N_34, 0]; d = [N_34, N_34 + 1]; } G_34.c[0] = 1.5; const g_34 = new G_34(); g_34.d[1] = 2.5; log(`${G_34.c[0]} ${g_34.d[1]};`);
check("34", "1.5 2.5;");
class G_35 { private readonly t = [0, 0, 0]; add(i: number) { this.t[i]++; return this.t[i]; } } const g_35 = new G_35(); g_35.add(1); log(`${g_35.add(1)} ${g_35.add(0)};`);
check("35", "2 1;");
class G_36 { e = []; s = ["a"]; b = [true, false]; m = [1, 2.5]; } const g_36 = new G_36(); log(`${g_36.s[0]} ${g_36.b[1]} ${g_36.m[0]} ${g_36.m[1]};`);
check("36", "a false 1 2.5;");
class B_37 { c = [1, 2]; } class D_37 extends B_37 { c = [3, 4]; } const d_37: B_37 = new D_37(); d_37.c[0] = 0.5; log(`${d_37.c[0]};`);
check("37", "0.5;");
class G_38 { mask = [1, 2, 4]; t(v: number, i: number) { return (v & this.mask[i]) !== 0; } } log(`${new G_38().t(6, 0)} ${new G_38().t(6, 1)};`);
check("38", "false true;");

print("done.");
