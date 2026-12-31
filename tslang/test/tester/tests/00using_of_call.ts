// `using r = make()`: disposed when an error passes through its block too, not `new R()` alone (#2912), nothing where it is null,
// and under -mm=own the variable takes the value as a `const` does (#2908). Each line is a program compared with Node
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

class R_1 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_1(n: string) { return new R_1(n); } function b_1() { using r_1 = mk_1("b_1"); throw 1; } try { b_1(); } catch (e) { log(`${"c"};`); }
check("1", "d b_1;c;");
class R_2 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_2(n: string): R_2 { return new R_2(n); } function b_2() { using r_2: R_2 = mk_2("b_2"); throw 1; } try { b_2(); } catch (e) { log(`${"c"};`); }
check("2", "d b_2;c;");
class R_3 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_3(n: string) { return new R_3(n); } function b_3() { const o_3 = mk_3("b_3"); using r_3 = o_3; throw 1; } try { b_3(); } catch (e) { log(`${"c"};`); }
check("3", "d b_3;c;");
class R_4 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_4(n: string) { return new R_4(n); } function b_4() { using r_4 = mk_4("b_4"); log(`${r_4.n};`); } b_4(); log(`${"e"};`);
check("4", "b_4;d b_4;e;");
class R_5 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_5(n: string) { return new R_5(n); } function b_5() { using r_5 = mk_5("b_5"); return r_5.n.length; } log(`${b_5()};`);
check("5", "d b_5;3;");
class R_6 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_6(n: string) { return new R_6(n); } function b_6() { using r_6 = mk_6("1"); using s_6 = mk_6("2"); using t_6 = new R_6("3"); throw 1; } try { b_6(); } catch (e) { log(`${"c"};`); }
check("6", "d 3;d 2;d 1;c;");
class R_7 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_7(n: string) { return new R_7(n); } function m_7() { try { using r_7 = mk_7("b"); log(`${r_7.n};`); } catch (e) { log(`${"c"};`); } } m_7();
check("7", "b;d b;");
class R_8 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_8(n: string) { return new R_8(n); } function m_8() { try { using r_8 = mk_8("b"); log(`${r_8.n};`); throw 1; } catch (e) { log(`${"c"};`); } } m_8();
check("8", "b;d b;c;");
class R_9 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_9(n: string) { return new R_9(n); } function m_9() { try { using r_9 = mk_9("b"); log(`${r_9.n};`); } finally { log(`${"f"};`); } } m_9();
check("9", "b;d b;f;");
class R_10 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_10(n: string) { return new R_10(n); } function m_10() { try { { using r_10 = mk_10("b"); log(`${r_10.n};`); throw 1; } } catch (e) { log(`${"c"};`); } } m_10();
check("10", "b;d b;c;");
class R_11 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_11(n: string) { return new R_11(n); } function m_11() { for (let i_11 = 0; i_11 < 3; i_11++) { using r_11 = mk_11("x" + i_11); if (i_11 == 1) continue; log(`${i_11};`); } } m_11();
check("11", "0;d x0;d x1;2;d x2;");
class R_12 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_12(n: string) { return new R_12(n); } function m_12() { for (let i_12 = 0; i_12 < 3; i_12++) { try { using r_12 = mk_12("x" + i_12); if (i_12 == 1) throw 1; log(`${i_12};`); } catch (e) { log(`${"c"};`); } } } m_12();
check("12", "0;d x0;d x1;c;2;d x2;");
class R_13 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } class M_13 { mk(n: string) { return new R_13(n); } static s(n: string) { return new R_13(n); } } function b_13() { using r_13 = new M_13().mk("b_13"); using q_13 = M_13.s("q_13"); throw 1; } try { b_13(); } catch (e) { log(`${"c"};`); }
check("13", "d q_13;d b_13;c;");
class R_14<T> { constructor(public n: T) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_14<T>(n: T) { return new R_14<T>(n); } function b_14() { using r_14 = mk_14<string>("b_14"); using q_14 = mk_14<number>(5); throw 1; } try { b_14(); } catch (e) { log(`${"c"};`); }
check("14", "d 5;d b_14;c;");
class R_15 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } class S_15 extends R_15 { [Symbol.dispose]() { log(`${"s"};`); super[Symbol.dispose](); } } function mk_15(n: string): R_15 { return new S_15(n); } function b_15() { using r_15 = mk_15("b_15"); throw 1; } try { b_15(); } catch (e) { log(`${"c"};`); }
check("15", "s;d b_15;c;");
function mk_16() { return { n: 1, [Symbol.dispose]() { log(`${"d"};`); } }; } function b_16() { using r_16 = mk_16(); log(`${r_16.n};`); } b_16();
check("16", "1;d;");
function mk_17() { return { n: 1, [Symbol.dispose]() { log(`${"d"};`); } }; } function b_17() { using r_17 = mk_17(); throw 1; } try { b_17(); } catch (e) { log(`${"c"};`); }
check("17", "d;c;");
function b_18() { using r_18 = { n: 1, [Symbol.dispose]() { log(`${"d"};`); } }; throw 1; } try { b_18(); } catch (e) { log(`${"c"};`); }
check("18", "d;c;");
function b_19() { using r_19 = { n: 1, [Symbol.dispose]() { log(`${"d"};`); } }; log(`${r_19.n};`); } b_19();
check("19", "1;d;");
class R_20 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_20(n: string): R_20 | null { return n == "" ? null : new R_20(n); } function b_20(n: string) { using r_20 = mk_20(n); throw 1; } try { b_20("b_20"); } catch (e) { log(`${"c"};`); } try { b_20(""); } catch (e) { log(`${"c"};`); }
check("20", "d b_20;c;c;");
class R_21 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_21(n: string) { return new R_21(n); } function b_21(k: boolean) { using r_21 = k ? mk_21("t") : mk_21("f"); throw 1; } try { b_21(true); } catch (e) { log(`${"c"};`); }
check("21", "d t;c;");
class R_22 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_22(n: string) { if (n == "x") throw 2; return new R_22(n); } function b_22() { using r_22 = mk_22("a"); using q_22 = mk_22("x"); log(`${"no"};`); } try { b_22(); } catch (e) { log(`${"c"};`); }
check("22", "d a;c;");
class R_23 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_23(n: string) { return new R_23(n); } { using r_23 = mk_23("b"); log(`${r_23.n};`); } log(`${"e"};`);
check("23", "b;d b;e;");
class R_24 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_24(n: string) { return new R_24(n); } try { using r_24 = mk_24("b"); throw 1; } catch (e) { log(`${"c"};`); }
check("24", "d b;c;");
class R_25 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_25(n: string) { return new R_25(n); } class U_25 { go() { using r_25 = mk_25("b"); throw 1; } } try { new U_25().go(); } catch (e) { log(`${"c"};`); }
check("25", "d b;c;");
class R_26 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_26(n: string) { return new R_26(n); } const f_26 = () => { using r_26 = mk_26("b"); throw 1; }; try { f_26(); } catch (e) { log(`${"c"};`); }
check("26", "d b;c;");
class R_27 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_27(n: string) { return new R_27(n); } function m_27() { try { using r_27 = mk_27("b"); throw 1; } catch (e) { log(`${"c"};`); } finally { log(`${"f"};`); } } m_27();
check("27", "d b;c;f;");
class R_28 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_28(n: string) { return new R_28(n); } function m_28() { try { using r_28 = mk_28("b"); return 1; } finally { log(`${"f"};`); } } log(`${m_28()};`);
check("28", "d b;f;1;");
class R_29 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function b_29(p: R_29) { using r_29 = p; throw 1; } try { b_29(new R_29("p")); } catch (e) { log(`${"c"};`); }
check("29", "d p;c;");
class R_30 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } class H_30 { r_30 = new R_30("h_30"); } function b_30(h_30: H_30) { using r_30 = h_30.r_30; throw 1; } const h_30 = new H_30(); try { b_30(h_30); } catch (e) { log(`${"c"};`); } log(`${h_30.r_30.n};`);
check("30", "d h_30;c;h_30;");
interface D_31 { [Symbol.dispose](): void; } class R_31 implements D_31 { constructor(public n: string) {} [Symbol.dispose]() { log(`${"d"} ${this.n};`); } } function mk_31(n: string): D_31 { return new R_31(n); } function b_31() { using r_31 = mk_31("i"); throw 1; } try { b_31(); } catch (e) { log(`${"c"};`); }
check("31", "d i;c;");

print("done.");
