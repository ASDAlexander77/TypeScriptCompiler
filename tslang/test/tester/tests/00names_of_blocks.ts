// A `const`, `let` or caught error of an inner block with the name of a function, a class, an enum or a namespace around it:
// in the block the name is the variable, out of it what it was (#2915). Each line is a program compared with Node
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

{ function f_1(a: number) { return a; } { const f_1 = (q: { n: number }) => { q.n = 0.25; }; const o_1 = { n: 1.5 }; f_1(o_1); log(`${o_1.n};`); } log(`${f_1(1)};`); }
check("1", "0.25;1;");
{ function f_2(a: number) { return a; } { const f_2 = (q: number[]) => q[0]; log(`${f_2([5])};`); } log(`${f_2(1)};`); }
check("2", "5;1;");
{ function f_3(a: number) { return a; } { let f_3 = (q: number[]) => q[0]; log(`${f_3([5])};`); } log(`${f_3(1)};`); }
check("3", "5;1;");
{ function f_4(a: number) { return a; } { const f_4 = function (q: number[]) { return q[0]; }; log(`${f_4([5])};`); } log(`${f_4(1)};`); }
check("4", "5;1;");
{ function f_5(a: number, b: number) { return a + b; } { const f_5 = (q: number[]) => q[0]; log(`${f_5([5])};`); } log(`${f_5(1, 2)};`); }
check("5", "5;3;");
{ function f_6(a: number) { return a; } { const h_6 = (q: number[]) => q[0]; const f_6 = h_6; log(`${f_6([5])};`); } log(`${f_6(1)};`); }
check("6", "5;1;");
{ function f_7(a: number) { return a; } try { throw 7; } catch (f_7) { log(`${"c"};`); } log(`${f_7(1)};`); }
check("7", "c;1;");
{ function f_8(a: number) { return a; } try { throw 7; } catch (f_8: number) { log(`${f_8};`); } log(`${f_8(1)};`); }
check("8", "7;1;");
{ function f_9(a: number) { return a; } for (const f_9 of [(q: number[]) => q[0]]) log(`${f_9([5])};`); log(`${f_9(1)};`); }
check("9", "5;1;");
{ function f_10(a: number) { return a; } for (let f_10 = 0; f_10 < 2; f_10++) log(`${f_10};`); log(`${f_10(1)};`); }
check("10", "0;1;1;");
{ function f_11(a: number) { return a; } if (f_11(1) == 1) { const f_11 = [3]; log(`${f_11[0]};`); } log(`${f_11(1)};`); }
check("11", "3;1;");
{ function f_12(a: number) { return a; } switch (f_12(1)) { case 1: { const f_12 = [3]; log(`${f_12[0]};`); } } log(`${f_12(1)};`); }
check("12", "3;1;");
{ function f_13(a: number) { return a; } { { const f_13 = (q: number[]) => q[0]; log(`${f_13([5])};`); } log(`${f_13(2)};`); } log(`${f_13(1)};`); }
check("13", "5;2;1;");
{ { const f_14 = (q: number[]) => q[0]; log(`${f_14([5])};`); } function f_14(a: number) { return a; } log(`${f_14(1)};`); }
check("14", "5;1;");
{ { const f_15 = (q: number[]) => q[0]; { log(`${f_15([5])};`); } } { log(`${f_15(3)};`); } function f_15(a: number) { return a; } log(`${f_15(1)};`); }
check("15", "5;3;1;");
{ const f_16 = (q: number[]) => q[0]; log(`${f_16([5])};`); { function f_16(a: number) { return a; } log(`${f_16(1)};`); } log(`${f_16([6])};`); }
check("16", "5;1;6;");
{ function f_17(a: number) { return a; } { const g_17 = () => f_17(4); log(`${g_17()};`); const h_17 = (f_17: number[]) => f_17[0]; log(`${h_17([8])};`); } log(`${f_17(1)};`); }
check("17", "4;8;1;");
{ function f_18(a: number) { return a; } { const [f_18] = [[5]]; log(`${f_18[0]};`); } log(`${f_18(1)};`); }
check("18", "5;1;");
{ function f_19(a: number) { return a; } { const { f_19 } = { f_19: [5] }; log(`${f_19[0]};`); } log(`${f_19(1)};`); }
check("19", "5;1;");
class A_20 { x = 1; } { const A_20 = 5; log(`${A_20};`); } log(`${new A_20().x};`);
check("20", "5;1;");
class A_21 { x = 1; } { let A_21 = 5; A_21++; log(`${A_21};`); } log(`${new A_21().x};`);
check("21", "6;1;");
class A_22 { x = 1; } for (const A_22 of [5]) log(`${A_22};`); log(`${new A_22().x};`);
check("22", "5;1;");
class A_23 { static x = 1; } { const A_23 = 5; log(`${A_23};`); } log(`${A_23.x};`);
check("23", "5;1;");
class A_24 { x = 1; } { const A_24 = 5; log(`${A_24};`); } function g_24() { return new A_24().x; } log(`${g_24()};`);
check("24", "5;1;");
class A_25 { x = 1; } function g_25() { return new A_25().x; } { const A_25 = 5; log(`${A_25} ${g_25()};`); } log(`${g_25()};`);
check("25", "5 1;1;");
class A_26 { x = 1; } { const A_26 = 5; log(`${A_26};`); } class B_26 extends A_26 { y = 2; } log(`${new B_26().x};`);
check("26", "5;1;");
class A_27 { x = 1; } { const A_27 = 5; log(`${A_27};`); } const h_27 = () => new A_27().x; log(`${h_27()};`);
check("27", "5;1;");
enum E_28 { a = 1 } { const E_28 = 5; log(`${E_28};`); } log(`${E_28.a};`);
check("28", "5;1;");
enum E_29 { a = 1 } { const E_29 = 5; log(`${E_29};`); } function g_29() { return E_29.a; } log(`${g_29()};`);
check("29", "5;1;");
namespace N_30 { export const z_30 = 3; } { const N_30 = 5; log(`${N_30};`); } log(`${N_30.z_30};`);
check("30", "5;3;");
namespace N_31 { export function z_31() { return 3; } } { const N_31 = 5; log(`${N_31};`); } function g_31() { return N_31.z_31(); } log(`${g_31()} ${N_31.z_31()};`);
check("31", "5;3 3;");
{ const A_32 = 5; log(`${A_32};`); } class A_32 { x = 1; } log(`${new A_32().x};`);
check("32", "5;1;");
{ const E_33 = 5; log(`${E_33};`); } enum E_33 { a = 1 } log(`${E_33.a};`);
check("33", "5;1;");
class A_34 { x = 1; } { const A_34 = 5; const g_34 = () => A_34; log(`${g_34()};`); } log(`${new A_34().x};`);
check("34", "5;1;");
class A_35 { x = 1; } { const A_35 = 5; function g_35() { return A_35; } log(`${g_35()};`); } log(`${new A_35().x};`);
check("35", "5;1;");
class A_36 { x = 1; } { const A_36 = 5; class C_36 { f() { return A_36; } } log(`${new C_36().f()};`); } log(`${new A_36().x};`);
check("36", "5;1;");
class A_37 { x = 1; } try { throw 7; } catch (A_37) { log(`${"c"};`); } log(`${new A_37().x};`);
check("37", "c;1;");
class A_38 { x = 1; } function g_38(a: A_38) { return a.x; } { const A_38 = 5; log(`${A_38};`); } log(`${g_38(new A_38())};`);
check("38", "5;1;");
class A_39 { x = 1; } { const A_39 = 5; log(`${A_39};`); } const l_39: A_39[] = [new A_39()]; log(`${l_39[0].x};`);
check("39", "5;1;");
class A_40<T> { constructor(public x: T) {} } { const A_40 = 5; log(`${A_40};`); } log(`${new A_40<number>(2).x} ${new A_40("s").x};`);
check("40", "5;2 s;");
function id_41<T>(x: T) { return x; } { const id_41 = 5; log(`${id_41};`); } log(`${id_41(3)};`);
check("41", "5;3;");

print("done.");
