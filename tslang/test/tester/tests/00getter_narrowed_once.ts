// A test that narrows a getter (`typeof g.u === "string"`, `g.b !== null`) calls it once: what the narrowing read of it was called too (#2899)
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

let n_1 = 0; class G_1 { get u(): string | number { n_1++; return n_1 % 2 ? "u" : 1; } } const g_1 = new G_1(); if (typeof g_1.u === "string") log(`${g_1.u};`); log(`${n_1};`);
check("1", "1;2;");
let n_2 = 0; class G_2 { get u(): string | number { n_2++; return "u"; } } const g_2 = new G_2(); if (typeof g_2.u === "string") log(`${"s"};`); log(`${n_2};`);
check("2", "s;1;");
let n_3 = 0; class B_3 { v = 5; } class G_3 { get b(): B_3 | null { n_3++; return new B_3(); } } const g_3 = new G_3(); if (g_3.b !== null) log(`${g_3.b.v};`); log(`${n_3};`);
check("3", "5;2;");
let n_4 = 0; class B_4 { v = 5; } class G_4 { get b(): B_4 | null { n_4++; return new B_4(); } } const g_4 = new G_4(); if (g_4.b) log(`${g_4.b.v};`); log(`${n_4};`);
check("4", "5;2;");
let n_5 = 0; class B_5 { v = 5; } class G_5 { get b(): B_5 | undefined { n_5++; return new B_5(); } } const g_5 = new G_5(); if (g_5.b !== undefined) log(`${"y"};`); log(`${n_5};`);
check("5", "y;1;");
let n_6 = 0; class A_6 { a = 1; } class B_6 extends A_6 { v = 5; } class G_6 { get b(): A_6 { n_6++; return new B_6(); } } const g_6 = new G_6(); if (g_6.b instanceof B_6) log(`${g_6.b.v};`); log(`${n_6};`);
check("6", "5;2;");
let n_7 = 0; class G_7 { get u(): string | number { n_7++; return "u"; } } const g_7 = new G_7(); switch (typeof g_7.u) { case "string": log(`${"s"};`); break; case "number": log(`${"n"};`); break; } log(`${n_7};`);
check("7", "s;1;");
let n_8 = 0; interface I_8 { readonly u: string | number } class G_8 implements I_8 { get u(): string | number { n_8++; return "u"; } } const g_8: I_8 = new G_8(); if (typeof g_8.u === "string") log(`${g_8.u};`); log(`${n_8};`);
check("8", "u;2;");
let n_9 = 0; class B_9 { v = 5; } interface I_9 { readonly b: B_9 | null } class G_9 implements I_9 { get b(): B_9 | null { n_9++; return new B_9(); } } const g_9: I_9 = new G_9(); if (g_9.b !== null) log(`${g_9.b.v};`); log(`${n_9};`);
check("9", "5;2;");
let n_10 = 0; class G_10 { get u(): string | number { n_10++; return "ab"; } } const g_10 = new G_10(); const l_10 = typeof g_10.u === "string" ? g_10.u.length : 0; log(`${l_10} ${n_10};`);
check("10", "2 2;");
let n_11 = 0; class G_11 { get u(): string | number { n_11++; return "ab"; } } const g_11 = new G_11(); const l_11 = typeof g_11.u === "string" && g_11.u.length > 1; log(`${l_11} ${n_11};`);
check("11", "true 2;");
let n_12 = 0; const g_12 = { get u(): string | number { n_12++; return "ab"; } }; if (typeof g_12.u === "string") log(`${g_12.u.length};`); log(`${n_12};`);
check("12", "2;2;");
let n_13 = 0; class G_13 { get u(): string | number { n_13++; return "u"; } } const g_13 = new G_13(); if (typeof g_13.u !== "string") { log(`${"n"};`); } else { log(`${g_13.u.length};`); } log(`${n_13};`);
check("13", "1;2;");
let n_14 = 0; class G_14 { get u(): string | number { n_14++; return "u"; } t() { if (typeof this.u === "string") return this.u.length; return 0; } } const g_14 = new G_14(); log(`${g_14.t()} ${n_14};`);
check("14", "1 2;");
let n_15 = 0; class G_15 { static get u(): string | number { n_15++; return "u"; } } if (typeof G_15.u === "string") log(`${G_15.u.length};`); log(`${n_15};`);
check("15", "1;2;");
let n_16 = 0; class G_16 { get u(): string | number { n_16++; return "u"; } } function f_16(g: G_16) { if (typeof g.u === "string") return 1; return 0; } log(`${f_16(new G_16())} ${n_16};`);
check("16", "1 1;");
let n_17 = 0; class G_17 { get u(): string | number { n_17++; return "u" + n_17; } } function f_17(g: G_17) { if (typeof g.u === "string") return g.u.length; return 0; } log(`${f_17(new G_17())} ${n_17};`);
check("17", "2 2;");
let n_18 = 0; class B_18 { v = 5; } class G_18 { get b(): B_18 | null { n_18++; return new B_18(); } } function f_18(g: G_18) { if (g.b !== null) return 1; return 0; } log(`${f_18(new G_18())} ${n_18};`);
check("18", "1 1;");
let n_19 = 0; class B_19 { v = 5; } class G_19 { get b(): B_19 | null { n_19++; return new B_19(); } } function f_19(g: G_19) { if (g.b) return g.b.v; return 0; } log(`${f_19(new G_19())} ${n_19};`);
check("19", "5 2;");
let n_20 = 0; class B_20 { v = 5; } class G_20 { get b(): B_20 | undefined { n_20++; return n_20 > 9 ? undefined : new B_20(); } } function f_20(g: G_20) { if (g.b !== undefined) return g.b.v; return 0; } log(`${f_20(new G_20())} ${n_20};`);
check("20", "5 2;");
let n_21 = 0; class A_21 { a = 1; } class B_21 extends A_21 { v = 5; } class G_21 { get b(): A_21 { n_21++; return new B_21(); } } function f_21(g: G_21) { if (g.b instanceof B_21) return g.b.v; return 0; } log(`${f_21(new G_21())} ${n_21};`);
check("21", "5 2;");
let n_22 = 0; class G_22 { get u(): string | number { n_22++; return "u" + n_22; } } function f_22(g: G_22) { switch (typeof g.u) { case "string": return 1; case "number": return 2; } return 0; } log(`${f_22(new G_22())} ${n_22};`);
check("22", "1 1;");
let n_23 = 0; interface I_23 { readonly u: string | number } class G_23 implements I_23 { get u(): string | number { n_23++; return "u" + n_23; } } function f_23(g: I_23) { if (typeof g.u === "string") return 1; return 0; } log(`${f_23(new G_23())} ${n_23};`);
check("23", "1 1;");
let n_24 = 0; interface I_24 { readonly u: string | number } class G_24 implements I_24 { get u(): string | number { n_24++; return "u" + n_24; } } function f_24(g: I_24) { if (typeof g.u === "string") return g.u.length; return 0; } log(`${f_24(new G_24())} ${n_24};`);
check("24", "2 2;");
let n_25 = 0; class B_25 { v = 5; } interface I_25 { readonly b: B_25 | null } class G_25 implements I_25 { get b(): B_25 | null { n_25++; return new B_25(); } } function f_25(g: I_25) { if (g.b !== null) return g.b.v; return 0; } log(`${f_25(new G_25())} ${n_25};`);
check("25", "5 2;");
let n_26 = 0; class G_26 { get u(): string | number { n_26++; return "ab" + n_26; } } function f_26(g: G_26) { return typeof g.u === "string" ? g.u.length : 0; } log(`${f_26(new G_26())} ${n_26};`);
check("26", "3 2;");
let n_27 = 0; class G_27 { get u(): string | number { n_27++; return "ab" + n_27; } } function f_27(g: G_27) { return typeof g.u === "string" && g.u.length > 1; } log(`${f_27(new G_27())} ${n_27};`);
check("27", "true 2;");
let n_28 = 0; class G_28 { get u(): string | number { n_28++; return "ab" + n_28; } } function f_28(g: G_28) { let t = 0; while (typeof g.u === "string" && t < 3) t++; return t; } log(`${f_28(new G_28())} ${n_28};`);
check("28", "3 4;");
let n_29 = 0; class G_29 { get u(): string | number | null { n_29++; return "ab" + n_29; } } function f_29(g: G_29) { if (g.u !== null && typeof g.u === "string") return g.u.length; return 0; } log(`${f_29(new G_29())} ${n_29};`);
check("29", "3 3;");
let n_30 = 0; class G_30 { get u(): string | number { n_30++; return "ab" + n_30; } } function f_30(g: G_30) { if (typeof g.u !== "string") return 0; return g.u.length; } log(`${f_30(new G_30())} ${n_30};`);
check("30", "3 2;");
let n_31 = 0; class V_31 { get u(): string | number { n_31++; return "v" + n_31; } } class G_31 extends V_31 { get u(): string | number { n_31++; return n_31; } } function f_31(g: V_31) { if (typeof g.u === "number") return 1; return 0; } log(`${f_31(new G_31())} ${f_31(new V_31())} ${n_31};`);
check("31", "1 0 2;");

print("done.");
