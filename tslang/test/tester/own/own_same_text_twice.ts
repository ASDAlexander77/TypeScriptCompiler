// The same text made twice of the same parts, `r + "a" + sep()`: two texts, each released once. They were merged into
// one, which -mm=rc read and freed after its release (#2917). Each line is a program compared with Node
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

let w_1 = 1; function sep_1() { return w_1 ? "\\" : "/"; } function m_1() { const r_1 = sep_1(); log(`${r_1 + "a" + sep_1()};`); log(`${r_1 + "a" + sep_1()};`); } m_1();
check("1", "\\a\\;\\a\\;");
let w_2 = 1; function sep_2() { return w_2 ? "b" : "c"; } function m_2() { const r_2 = sep_2(); const x_2 = r_2 + "a"; log(`${x_2};`); const y_2 = r_2 + "a"; log(`${y_2};`); } m_2();
check("2", "ba;ba;");
let w_3 = 1; function sep_3() { return w_3 ? "b" : "c"; } function m_3() { const r_3 = sep_3(); { const x_3 = r_3 + "a"; log(`${x_3};`); } { const y_3 = r_3 + "a"; log(`${y_3};`); } } m_3();
check("3", "ba;ba;");
let w_4 = 1; function sep_4() { return w_4 ? "b" : "c"; } function m_4() { const r_4 = w_4 ? "x_4" : "y"; for (let i_4 = 0; i_4 < 3; i_4++) { const x_4 = r_4 + "a" + sep_4(); log(`${x_4 + i_4};`); } } m_4();
check("4", "x_4ab0;x_4ab1;x_4ab2;");
let w_5 = 1; function sep_5() { return w_5 ? "b" : "c"; } function m_5() { const r_5 = sep_5(); let s_5 = r_5 + "a"; s_5 = r_5 + "a"; s_5 = r_5 + "a" + sep_5(); log(`${s_5};`); s_5 = r_5 + "a" + sep_5(); log(`${s_5};`); } m_5();
check("5", "bab;bab;");
let w_6 = 1; function sep_6() { return w_6 ? "b" : "c"; } function m_6() { const r_6 = sep_6(); const o_6 = { a: r_6 + "a", b: r_6 + "a" }; log(`${o_6.a} ${o_6.b};`); o_6.a = r_6 + "a"; log(`${o_6.a} ${o_6.b};`); } m_6();
check("6", "ba ba;ba ba;");
let w_7 = 1; function sep_7() { return w_7 ? "b" : "c"; } function m_7() { const r_7 = sep_7(); const l_7 = [r_7 + "a", r_7 + "a", r_7 + "a"]; l_7.pop(); log(`${l_7[0]} ${l_7[1]};`); } m_7();
check("7", "ba ba;");
let w_8 = 1; function sep_8() { return w_8 ? "b" : "c"; } function m_8() { const r_8 = sep_8(); const t_8 = `${r_8}a`; log(`${t_8};`); const u_8 = `${r_8}a`; log(`${u_8};`); } m_8();
check("8", "ba;ba;");
let w_9 = 1; function sep_9() { return w_9 ? "b" : "c"; } function m_9() { const r_9 = sep_9(); log(`${r_9 + 1 + sep_9()};`); log(`${r_9 + 1 + sep_9()};`); log(`${1 + r_9 + sep_9()};`); log(`${1 + r_9 + sep_9()};`); } m_9();
check("9", "b1b;b1b;1bb;1bb;");
let w_10 = 1; function sep_10() { return w_10 ? "b" : "c"; } function m_10() { const r_10 = sep_10(); log(`${r_10 + true + sep_10()};`); log(`${r_10 + true + sep_10()};`); log(`${r_10 + null};`); log(`${r_10 + null};`); } m_10();
check("10", "btrueb;btrueb;bnull;bnull;");
let w_11 = 1; function sep_11() { return w_11 ? "b" : "c"; } function m_11() { const r_11 = sep_11(); log(`${(r_11 + "a").length};`); log(`${(r_11 + "a").length};`); log(`${(r_11 + "a") == (r_11 + "a")};`); } m_11();
check("11", "2;2;true;");
let w_12 = 1; function sep_12() { return w_12 ? "b" : "c_12"; } class C_12 { s = ""; set(s: string) { this.s = s; } } function m_12() { const r_12 = sep_12(); const c_12 = new C_12(); c_12.set(r_12 + "a"); log(`${c_12.s};`); c_12.set(r_12 + "a"); log(`${c_12.s};`); } m_12();
check("12", "ba;ba;");
let w_13 = 1; function sep_13() { return w_13 ? "b" : "c"; } function m_13() { const r_13 = sep_13(); const f_13 = (p: string) => p + p; log(`${f_13(r_13 + "a")};`); log(`${f_13(r_13 + "a")};`); } m_13();
check("13", "baba;baba;");
let w_14 = 1; function sep_14(): "b" | "c" { return w_14 ? "b" : "c"; } function m_14(r: "b" | "c") { log(`${r + "a" + sep_14()};`); log(`${r + "a" + sep_14()};`); } m_14(sep_14());
check("14", "bab;bab;");
let w_15 = 1; function sep_15() { return w_15 ? "b" : "c"; } function m_15() { const r_15 = sep_15(); if (w_15) { log(`${r_15 + "a" + r_15};`); } else { log(`${"no"};`); } log(`${r_15 + "a" + r_15};`); if (w_15) { log(`${r_15 + "a" + r_15};`); } } m_15();
check("15", "bab;bab;bab;");
let w_16 = 1; function sep_16() { return w_16 ? "b" : "c"; } function g_16() { const r_16 = sep_16(); return [r_16 + "a" + sep_16(), r_16 + "a" + sep_16()]; } const l_16 = g_16(); log(`${l_16[0]} ${l_16[1]};`); log(`${g_16()[1]};`);
check("16", "bab bab;bab;");
let w_17 = 1; function sep_17() { return w_17 ? "b" : "c"; } const r_17 = sep_17(); log(`${r_17 + "a" + sep_17()};`); log(`${r_17 + "a" + sep_17()};`); function z_17() { log(`${r_17 + "a" + sep_17()};`); log(`${r_17 + "a" + sep_17()};`); } z_17();
check("17", "bab;bab;bab;bab;");
let w_18 = 1; function sep_18() { return w_18 ? "b" : undefined; } function m_18() { const r_18 = sep_18(); log(`${r_18 + "a"};`); log(`${r_18 + "a"};`); } m_18();
check("18", "ba;ba;");
let w_19 = 1; function sep_19() { return w_19 ? "b" : 5; } function m_19() { const r_19 = sep_19(); log(`${r_19 + "a"};`); log(`${r_19 + "a"};`); } m_19();
check("19", "ba;ba;");
let w_20 = 1; function sep_20() { return w_20 ? "b" : "c"; } function m_20() { const r_20 = sep_20(); let a_20 = r_20 + "a_20", b = r_20 + "a_20"; a_20 += "1"; b += "2"; log(`${a_20} ${b};`); a_20 = b; log(`${a_20} ${r_20 + "a_20"};`); } m_20();
check("20", "ba_201 ba_202;ba_202 ba_20;");

print("done.");
