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
class G_10 { c = [3, 1, 2]; set(n: number[]) { this.c = n_10; } } const g_10 = new G_10(); const n_10: number[] = [1.5, 2]; g_10.set(n_10); n_10[1] = 4; log(`${g_10.c[0]} ${g_10.c[1]};`);
check("10", "1.5 4;");
class G_11 { c = [3, 1, 2]; } const g_11 = new G_11(); g_11.c = [1.5, 2]; log(`${g_11.c[0]};`);
check("11", "1.5;");
function clear_12(a: number[]) { a[0] = 0; } class G_12 { static c = [3, 1, 2]; } clear_12(G_12.c); log(`${G_12.c[0]};`);
check("12", "0;");
function clear_13(a: number[]) { a[0] = 0; } class G_13 { rows = [[3, 1], [2, 4]]; r() { clear_13(this.rows[1]); } } const g_13 = new G_13(); g_13.r(); log(`${g_13.rows[1][0]};`);
check("13", "0;");
function clear_14(a: number[]) { a[0] = 0; } class B_14 { c = [3, 1, 2]; } class G_14 extends B_14 { r() { clear_14(this.c); } } const g_14 = new G_14(); g_14.r(); log(`${g_14.c[0]};`);
check("14", "0;");
class S_15 { a: number[]; constructor(a: number[]) { this.a = a; } } class G_15 { c = [3, 1, 2]; r() { return new S_15(this.c); } } const g_15 = new G_15(); g_15.r().a[0] = 5; log(`${g_15.c[0]};`);
check("15", "5;");
interface I_16 { a: number[] } class G_16 { c = [3, 1, 2]; r(): I_16 { return { a: this.c }; } } const g_16 = new G_16(); g_16.r().a[0] = 5; log(`${g_16.c[0]};`);
check("16", "5;");
interface I_17 { c: number[] } class G_17 implements I_17 { c = [3, 1, 2]; } const g_17 = new G_17(); const i_17: I_17 = g_17; i_17.c[0] = 5; log(`${g_17.c[0]};`);
check("17", "5;");
interface I_18 { c: number[] } class G_18 { c = [3, 1, 2]; } const g_18 = new G_18(); const i_18: I_18 = g_18; i_18.c[0] = 5; log(`${g_18.c[0]};`);
check("18", "5;");
function clear_19(a: number[]) { a[0] = 0; } class G_19<T> { c = [3, 1, 2]; v: T; constructor(v: T) { this.v = v; } r() { clear_19(this.c); } } const g_19 = new G_19<string>("a"); g_19.r(); log(`${g_19.c[0]};`);
check("19", "0;");
class G_20 { c = [3, 1, 2]; sum() { let t = 0; for (const v of this.c) t += v; return t; } } const g_20 = new G_20(); g_20.c[1] = 5; log(`${g_20.sum()} ${g_20.c[0] / 2};`);
check("20", "10 1.5;");
function clear_21(a: number[]) { a[0] = 0; } class G_21 { c: number[] = [3, 1, 2]; r() { clear_21(this.c); } } const g_21 = new G_21(); g_21.r(); log(`${g_21.c[0]};`);
check("21", "0;");
class G_22 { c = [3, 1, 2]; r() { this.c[0] = 1.5; } } const g_22 = new G_22(); g_22.r(); log(`${g_22.c[0]};`);
check("22", "1.5;");
class G_23 { c = [3, 1, 2]; r() { this.c.push(1.5); } } const g_23 = new G_23(); g_23.r(); log(`${g_23.c[3]};`);
check("23", "1.5;");
let c_24 = [3, 1, 2]; function get_24(): number[] { return c_24; } get_24()[0] = 9; log(`${c_24[0]};`);
check("24", "9;");
const o_25 = { c: [3, 1, 2] }; const n_25: number[] = [1.5]; o_25.c = n_25; log(`${o_25.c[0]};`);
check("25", "1.5;");
let c_26 = [3, 1, 2]; const n_26: number[] = [1.5]; c_26 = n_26; log(`${c_26[0]};`);
check("26", "1.5;");
function mk_27(): number[] { const a = [1, 2]; a.push(3); return a; } const r_27 = mk_27(); r_27.push(1.5); log(`${r_27.length} ${r_27[3]} ${r_27[0]};`);
check("27", "4 1.5 1;");
let c_28 = [3, 1, 2]; const get_28 = (): number[] => c_28; get_28()[0] = 9; log(`${c_28[0]};`);
check("28", "9;");
let c_29 = [3, 1, 2]; const o_29 = { get(): number[] { return c_29; } }; o_29.get()[0] = 9; log(`${c_29[0]};`);
check("29", "9;");
let c_30 = [3, 1, 2]; class K_30 { get l(): number[] { return c_30; } } new K_30().l[0] = 9; log(`${c_30[0]};`);
check("30", "9;");
interface I_31 { a: number[] } let c_31 = [3, 1, 2]; function get_31(): I_31 { return { a: c_31 }; } get_31().a[0] = 9; log(`${c_31[0]};`);
check("31", "9;");
function f_32() { let c = [3, 1, 2]; const n: number[] = [1.5]; c = n; return c[0]; } log(`${f_32()};`);
check("32", "1.5;");
let c_33 = [3, 1, 2]; c_33 = [1.5, 2]; log(`${c_33[0]};`);
check("33", "1.5;");
let rows_34 = [[1, 2], [3, 4]]; function row_34(i: number): number[] { return rows_34[i]; } row_34(1)[0] = 7; log(`${rows_34[1][0]};`);
check("34", "7;");
function f_35(): number[] { const a = [1, 2]; const g = (): string[] => { return ["x"]; }; g(); return a; } log(`${f_35()[1]};`);
check("35", "2;");
class G_36 { static c = [3, 1, 2]; static t = [[1, 2]]; static g(): number[] { return G_36.c; } } G_36.g()[0] = 1.5; G_36.t[0][0] = 2.5; log(`${G_36.c[0]} ${G_36.t[0][0]};`);
check("36", "1.5 2.5;");
const N_37 = 2; class G_37 { static c = [N_37, 0]; d = [N_37, N_37 + 1]; } G_37.c[0] = 1.5; const g_37 = new G_37(); g_37.d[1] = 2.5; log(`${G_37.c[0]} ${g_37.d[1]};`);
check("37", "1.5 2.5;");
class G_38 { private readonly t = [0, 0, 0]; add(i: number) { this.t[i]++; return this.t[i]; } } const g_38 = new G_38(); g_38.add(1); log(`${g_38.add(1)} ${g_38.add(0)};`);
check("38", "2 1;");
class G_39 { e = []; s = ["a"]; b = [true, false]; m = [1, 2.5]; } const g_39 = new G_39(); log(`${g_39.s[0]} ${g_39.b[1]} ${g_39.m[0]} ${g_39.m[1]};`);
check("39", "a false 1 2.5;");
class B_40 { c = [1, 2]; } class D_40 extends B_40 { c = [3, 4]; } const d_40: B_40 = new D_40(); d_40.c[0] = 0.5; log(`${d_40.c[0]};`);
check("40", "0.5;");
class G_41 { c = [1, 2]; } const { c } = new G_41(); c[0] = 1.5; log(`${c[0]};`); const k_41 = [...new G_41().c, 2.5]; log(`${k_41[2]};`);
check("41", "1.5;2.5;");
class G_42 { mask = [1, 2, 4]; t(v: number, i: number) { return (v & this.mask[i]) !== 0; } } log(`${new G_42().t(6, 0)} ${new G_42().t(6, 1)};`);
check("42", "false true;");

print("done.");
