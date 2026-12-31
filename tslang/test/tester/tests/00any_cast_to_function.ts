// An `any` that holds no function, cast to a function type: a TypeError. -mm=own called it, and crashed (#2898)
let out = "";

function log(text: string) {
    out += text;
}

function check(name: string, wanted: string) {
    assert(out == wanted, name);
    out = "";
}

function g_1(w: any): number { try { const f = w as (x: number) => number; return f(1); } catch (e) { return -1; } } log(`${g_1(5)};`); log(`${g_1("a")};`); log(`${g_1(null)};`); log(`${g_1(undefined)};`); log(`${g_1(true)};`); log(`${g_1([1])};`); log(`${g_1({ a: 1 })};`); log(`${g_1((x: number) => x + 1)};`);
check("1", "-1;-1;-1;-1;-1;-1;-1;2;");
function g_2(w: any): number { try { return (<(x: number) => number>w)(1); } catch (e) { return -1; } } log(`${g_2(5)};`); log(`${g_2((x: number) => x + 1)};`);
check("2", "-1;2;");
class C_3 { v = 1; } function g_3(w: any): number { try { const f: () => number = w; return f(); } catch (e) { return -1; } } log(`${g_3(new C_3())};`); log(`${g_3((): number => 7)};`);
check("3", "-1;7;");
const w_4: any = 5; try { (w_4 as () => void)(); log(`${"no"};`); } catch (e) { log(`${"T"};`); }
check("4", "T;");
function mk_5(k: number) { const w: any = (x: number) => x + k; const f = w as (x: number) => number; return f(1); } log(`${mk_5(4)};`);
check("5", "5;");
function g_6(w: any): number { if (typeof w === "function") { const f = w as (x: number) => number; return f(1); } return -1; } log(`${g_6((x: number) => x + 1)};`); log(`${g_6(5)};`);
check("6", "2;-1;");
function run_7(f: (x: number) => number) { return f(2); } function g_7(w: any) { try { return run_7(w); } catch (e) { return -1; } } log(`${g_7(5)};`); log(`${g_7((x: number) => x * 5)};`);
check("7", "-1;10;");
function g_8(w: any): number { const f = w as (x: number) => number; return f(1); } log(`${g_8((x: number) => x + 1)};`);
check("8", "2;");
function h_9(x: number): number { return x * 2; } function g_9(w: any): number { const f = w as (x: number) => number; return f(4); } log(`${g_9(h_9)};`);
check("9", "8;");
function g_10(w: any): number { const f = w as () => number; return f(); } log(`${g_10(() => 1.5)};`); log(`${g_10((): number => 8)};`);
check("10", "1.5;8;");
function g_11(w: any): string { const f = w as (s: string) => string; return f("q"); } log(`${g_11((s: string) => s + "!")};`);
check("11", "q!;");
function g_12(w: any): boolean { const f = w as (s: string) => boolean; return f("q"); } log(`${g_12((s: string) => s == "q")};`);
check("12", "true;");
class C_13 { v = 3; } function g_13(w: any): number { const f = w as (c: C_13) => number; const c = new C_13(); return f(c); } log(`${g_13((c: C_13): number => c.v)};`);
check("13", "3;");
function g_14(w: any) { (w as () => void)(); } g_14(() => { log(`${"v"};`); }); g_14(() => 8);
check("14", "v;");
function mk_15(k: number) { const w: any = (x: number) => x + k; const f = w as (x: number) => number; return f(1); } log(`${mk_15(4)};`);
check("15", "5;");
function g_16(w: any): number { try { const f = w as () => number; return f(); } catch (e) { return -1; } } log(`${g_16((): number => 1.5)};`);
check("16", "1.5;");
interface I_17 { a: number } function g_17(w: any): number { const f = w as (c: I_17) => number; const c: I_17 = { a: 5 }; return f(c); } log(`${g_17((c: I_17) => c.a)};`);
check("17", "5;");
function g_18(w: any): number { const f = w as (x: number, ...r: number[]) => number; return f(1, 2, 3); } log(`${g_18((x: number, ...r: number[]) => x + r.length)};`);
check("18", "3;");
function g_19(w: any): number { const f = w as (x?: number) => number; return f(); } log(`${g_19((x?: number) => x === undefined ? 1.5 : 2.5)};`);
check("19", "1.5;");
class C_20 { v = 3; } function g_20(w: any): number { const f = w as (c: C_20) => number; const c = new C_20(); return f(c); } log(`${g_20((c: C_20): number => c.v)};`); 
check("20", "3;");
function g_21(w: any): number { const f = w as (x?: number) => number; return f(); } log(`${g_21((x?: number): number => x === undefined ? 1.5 : 2.5)};`);
check("21", "1.5;");
function g_22(w: any): number { const f = w as (x?: number) => number; return f(2); } log(`${g_22((x?: number): number => 2.5)};`);
check("22", "2.5;");
interface I_23 { a: number } function g_23(w: any): number { const f = w as (c: I_23) => number; const c: I_23 = { a: 5 }; return f(c); } log(`${g_23((c: I_23): number => c.a)};`);
check("23", "5;");
class C_24 { v = 3; } class D_24 extends C_24 { w = 4; } function g_24(w: any): number { const f = w as (c: D_24) => number; const c = new D_24(); return f(c); } log(`${g_24((c: D_24): number => c.v)};`); 
check("24", "3;");
class C_25 { n: C_25 | null = null; v = 3; } function g_25(w: any): number { const f = w as (c: C_25) => number; const c = new C_25(); return f(c); } log(`${g_25((c: C_25): number => c.v)};`); 
check("25", "3;");
function g_26(w: any): number { const f = w as (c: C_26) => number; const c = new C_26(); return f(c); } class C_26 { v = 3; } log(`${g_26((c: C_26): number => c.v)};`); 
check("26", "3;");
function g_27(w: any): number { const f = w as (c: number[]) => number; const c = [1.5]; return f(c); } log(`${g_27((c: number[]): number => c[0])};`); 
check("27", "1.5;");
function g_28(w: any): number { const f = w as (x: number) => number; return f(1); } log(`${g_28((x: number) => x > 0 ? 1.5 : 2.5)};`);
check("28", "1.5;");
function g_29(w: any): number { const f = w as (x: number) => number; return f(1); } log(`${g_29((x: number) => { if (x > 0) return 1.5; return 2.5; })};`);
check("29", "1.5;");
function g_30(w: any): number { const f = w as (x: number) => number; return f(1); } log(`${g_30((x: number) => x > 0 ? x : 2.5)};`);
check("30", "1;");
function g_31(w: any): string { const f = w as (x: number) => string; return f(1); } log(`${g_31((x: number) => x > 0 ? "a" : "b")};`);
check("31", "a;");
function g_32(w: any): boolean { const f = w as (x: number) => boolean; return f(1); } log(`${g_32((x: number) => x > 0 ? true : false)};`);
check("32", "true;");
function g_33(w: any): string { const f = w as (x: number) => string; return f(1); } log(`${g_33((x: number) => "a")};`);
check("33", "a;");

print("done.");
