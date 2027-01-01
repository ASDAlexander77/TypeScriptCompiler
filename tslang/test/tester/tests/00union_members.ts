// a field of a union of classes, shapes, text and arrays: its length, its elements, a function in it, written (#2957)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function k_oe1(v: number[] | string) { return v.length; } note(k_oe1("abc"));
check("oe1", "3|");

function k_oe2(v: string | number[]) { const n = v.length; note(n); } k_oe2("abc"); k_oe2([1, 2]);
check("oe2", "3|2|");

function k_oe3(v: string | string[]) { note(v.length); } k_oe3("abc"); k_oe3(["a", "b"]);
check("oe3", "3|2|");

function k_oe4(v: number[] | string[]) { note(v.length); } k_oe4([1]); k_oe4(["a", "b"]);
check("oe4", "1|2|");

class A_oe5 { length = 5; } function k_oe5(v: A_oe5 | string) { note(v.length); } k_oe5("abc"); k_oe5(new A_oe5());
check("oe5", "3|5|");

class A_oe6 { length: number = 5; } function k_oe6(v: A_oe6 | number[]) { note(v.length); } k_oe6([1, 2]); k_oe6(new A_oe6());
check("oe6", "2|5|");

function k_oe7(v: { length: number } | string) { note(v.length); } k_oe7("abc"); k_oe7({ length: 9 });
check("oe7", "3|9|");

let v_oe8: string | number[] = "abc"; note(v_oe8.length); v_oe8 = [1, 2, 3, 4]; note(v_oe8.length);
check("oe8", "3|4|");

function k_oe9(v: string | number[]) { let s = 0; for (let i = 0; i < v.length; i++) s++; return s; } note(k_oe9("abc"), k_oe9([1]));
check("oe9", "3 1|");

function k_oe10(v: (string | number[])[]) { let s = 0; for (const x of v) s += x.length; return s; } note(k_oe10(["abc", [1]]));
check("oe10", "4|");

class A_oe11 { n = 1; } class B_oe11 { n = 2; } function k_oe11(v: A_oe11 | B_oe11) { v.n = 7; note(v.n); } k_oe11(new A_oe11()); k_oe11(new B_oe11());
check("oe11", "7|7|");

function k_oe12(v: string | number[] | undefined) { note(v?.length); } k_oe12("abc"); k_oe12([1]); k_oe12(undefined);
check("oe12", "3|1|undefined|");

class A_oe13 { n = 1; } class B_oe13 { n = 2; } function k_oe13(v: A_oe13 | B_oe13) { v.n += 7; v.n++; ++v.n; const w = v.n = 9; note(v.n, w); } const a_oe13 = new A_oe13(), b = new B_oe13(); k_oe13(a_oe13); k_oe13(b); note(a_oe13.n, b.n);
check("oe13", "9 9|9 9|9 9|");

class A_oe14 { s = ""; n = 1; } class B_oe14 { n = 2; s = "b"; } function k_oe14(v: A_oe14 | B_oe14, t: string) { v.s = t + "!"; v.s += "?"; note(v.s, v.n); } for (let i_oe14 = 0; i_oe14 < 3; i_oe14++) { k_oe14(new A_oe14(), "x" + i_oe14); k_oe14(new B_oe14(), "y" + i_oe14); }
check("oe14", "x0!? 1|y0!? 2|x1!? 1|y1!? 2|x2!? 1|y2!? 2|");

class A_oe16 { n: number[] = []; } class B_oe16 { z = 1; n: number[] = []; } function k_oe16(v: A_oe16 | B_oe16) { v.n = [1, 2, 3]; v.n.push(4); note(v.n.length); } k_oe16(new A_oe16()); k_oe16(new B_oe16());
check("oe16", "4|4|");

function k_oe17(v: "all" | string[]) { note(v.length); } k_oe17("all"); k_oe17(["a", "b"]);
check("oe17", "3|2|");

function k_oe18(v: string | number[] | string[]) { note(v.length); } k_oe18("abc"); k_oe18([1]); k_oe18(["a", "b"]);
check("oe18", "3|1|2|");

class A_oe19 { length = 5; } class B_oe19 { z = 1; length = 6; } function k_oe19(v: A_oe19 | B_oe19 | string | number[]) { note(v.length); } k_oe19("abc"); k_oe19(new A_oe19()); k_oe19(new B_oe19()); k_oe19([1]);
check("oe19", "3|5|6|1|");

function k_oe20(v: string | string[] | null) { if (v) note(v.length); else note("none"); } k_oe20("abc"); k_oe20(["a", "b"]); k_oe20(null);
check("oe20", "3|2|none|");

const o_oe21: { v: string | number[] } = { v: [1, 2] }; note(o_oe21.v.length); o_oe21.v = "abcd"; note(o_oe21.v.length);
check("oe21", "2|4|");

class A_oe22 { get n() { return 4; } set n(v: number) { note("set", v); } } class B_oe22 { n = 2; } function k_oe22(v: A_oe22 | B_oe22) { v.n = 7; note(v.n); } k_oe22(new A_oe22()); k_oe22(new B_oe22());
check("oe22", "set 7|4|7|");

function k_oe23(v: string | number[]) { return v.length > 2 ? "long" : "short"; } note(k_oe23("abc"), k_oe23([1]), k_oe23(""));
check("oe23", "long short short|");

type T_oe24 = string | T_oe24[]; function depth_oe24(v: T_oe24): number { return v.length; } note(depth_oe24("abc"), depth_oe24(["a", ["b"]]));
check("oe24", "3 2|");

class A_oe25 { n = 1; } class B_oe25 { m = 0; n = 2; } class C_oe25 { q = "s"; o = 0; n = 3; } function k_oe25(v: A_oe25 | B_oe25 | C_oe25) { v.n *= 2; return v.n; } note(k_oe25(new A_oe25()), k_oe25(new B_oe25()), k_oe25(new C_oe25()));
check("oe25", "2 4 6|");

class A_oe26 { v: string = "a"; } class B_oe26 { v: number = 1; } function k_oe26(x: A_oe26 | B_oe26) { note(x.v); } k_oe26(new A_oe26()); k_oe26(new B_oe26());
check("oe26", "a|1|");

class A_of1 { n = 1; f = () => 5; } class B_of1 { z = ""; n = 2; f = () => 6; } function k_of1(v: A_of1 | B_of1) { return v.f(); } note(k_of1(new A_of1()), k_of1(new B_of1()));
check("of1", "5 6|");

class A_of2 { o = { a: 1 }; } class B_of2 { z = ""; o = { a: 2 }; } function k_of2(v: A_of2 | B_of2) { v.o.a += 1; return v.o.a; } note(k_of2(new A_of2()), k_of2(new B_of2()));
check("of2", "2 3|");

class A_of3 { xs = [1]; } class B_of3 { z = ""; xs = [1, 2]; } function k_of3(v: A_of3 | B_of3) { v.xs.push(9); v.xs[0] = 5; return v.xs.length + v.xs[0]; } note(k_of3(new A_of3()), k_of3(new B_of3()));
check("of3", "7 8|");

class A_of4 { n = 1; } class B_of4 { z = ""; n = 2; } function k_of4(v: A_of4 | B_of4 | null) { if (!v) return 0; v.n = 4; return v.n; } note(k_of4(new A_of4()), k_of4(new B_of4()), k_of4(null));
check("of4", "4 4 0|");

class A_of5 { n = 1; } class B_of5 { z = ""; n = 2; } const xs_of5: (A_of5 | B_of5)[] = [new A_of5(), new B_of5()]; for (const x_of5 of xs_of5) x_of5.n *= 10; note(xs_of5[0].n, xs_of5[1].n); xs_of5[1].n = 3; note(xs_of5[1].n);
check("of5", "10 20|3|");

class A_of6 { n = 1; } class B_of6 { z = ""; n = 2; } class H_of6 { v: A_of6 | B_of6 = new B_of6(); inc() { this.v.n++; return this.v.n; } } note(new H_of6().inc());
check("of6", "3|");

class A_of7 { n: number | undefined = 1; } class B_of7 { z = ""; n: number | undefined = undefined; } function k_of7(v: A_of7 | B_of7) { v.n ??= 8; return v.n; } note(k_of7(new A_of7()), k_of7(new B_of7()));
check("of7", "1 8|");

class A_of8 { on = true; } class B_of8 { z = ""; on = false; } function k_of8(v: A_of8 | B_of8) { v.on = !v.on; return v.on; } note(k_of8(new A_of8()), k_of8(new B_of8()));
check("of8", "false true|");

class A_of9 { n = 1; } class B_of9 { z = ""; n = 2; } function k_of9(v: A_of9 | B_of9) { const { n } = v; return n; } note(k_of9(new A_of9()), k_of9(new B_of9()));
check("of9", "1 2|");

class A_of10 { n = 1; } class B_of10 { z = ""; n = 2; } function k_of10(v: A_of10 | B_of10) { return v["n"]; } note(k_of10(new A_of10()), k_of10(new B_of10()));
check("of10", "1 2|");

class A_of11 { n = 1; } class B_of11 { z = ""; n = 2; } function k_of11(v: A_of11 | B_of11) { v["n"] = 6; return v["n"]; } note(k_of11(new A_of11()), k_of11(new B_of11()));
check("of11", "6 6|");

function k_of13(v: string | number[]) { let s = ""; for (const x of v) s += x + ";"; return s; } note(k_of13("ab"), k_of13([1, 2]));
check("of13", "a;b; 1;2;|");

function k_of14(v: string | string[]) { return v[0]; } note(k_of14("ab"), k_of14(["xy", "z"]));
check("of14", "a xy|");

function k_of15(v: string | number[]) { return "" + v[1]; } note(k_of15("ab"), k_of15([7, 8]));
check("of15", "b 8|");

interface S_of16 { side: number } interface R_of16 { w: number; side: number } function k_of16(v: S_of16 | R_of16) { v.side *= 2; return v.side; } const s_of16: S_of16 = { side: 2 }; const r_of16: R_of16 = { w: 1, side: 3 }; note(k_of16(s_of16), k_of16(r_of16), s_of16.side, r_of16.side);
check("of16", "4 6 4 6|");

type P_of17 = { k: "a"; n: number } | { k: "b"; t: string; n: number }; function f_of17(q: P_of17) { q.n++; return q.n; } const p_of17: P_of17 = { k: "b", t: "", n: 4 }; note(f_of17(p_of17), p_of17.n); note(f_of17({ k: "a", n: 1 }));
check("of17", "5 5|2|");

class A_of18 { n = 1; } class B_of18 { z = ""; n = 2; } function k_of18(v?: A_of18 | B_of18) { return v?.n; } note(k_of18(new A_of18()), k_of18(new B_of18()), k_of18() === undefined);
check("of18", "1 2 true|");

function k_of20(v: string | string[], i: number) { const c = v[i]; return c + "!"; } note(k_of20("ab", 1), k_of20(["xy", "z"], 0));
check("of20", "b! xy!|");

function k_of21(v: string | number[]) { let n = 0; for (let i = 0; i < v.length; i++) { const c = v[i]; if (typeof c === "number") n += c; else n += c.length; } return n; } note(k_of21("abc"), k_of21([10, 20]));
check("of21", "3 30|");

function k_of22(v: "x" | "yz" | string[]) { return v[0] + v.length; } note(k_of22("yz"), k_of22(["q"]));
check("of22", "y2 q1|");

class A_og1 { n = 1; f = () => 5; } class B_og1 { z = ""; n = 2; f = () => 6; } function k_og1(v: A_og1 | B_og1) { return v.f(); } note(k_og1(new A_og1()), k_og1(new B_og1()));
check("og1", "5 6|");

class A_og2 { f: (x: number) => number = (x) => x + 1; } class B_og2 { z = ""; f: (x: number) => number = (x) => x * 2; } function k_og2(v: A_og2 | B_og2) { return v.f(5); } note(k_og2(new A_og2()), k_og2(new B_og2()));
check("og2", "6 10|");

class A_og3 { f: () => number = () => 5; } class B_og3 { z = ""; f: () => number = () => 6; } function k_og3(v: A_og3 | B_og3) { const g = v.f; return g(); } note(k_og3(new A_og3()), k_og3(new B_og3()));
check("og3", "5 6|");

class A_og4 { f: () => number = () => 5; } class B_og4 { z = ""; f() { return 6; } } function k_og4(v: A_og4 | B_og4) { return v.f(); } note(k_og4(new A_og4()), k_og4(new B_og4()));
check("og4", "5 6|");

class A_og5 { cb: ((x: number) => void) | null = null; } class B_og5 { z = ""; cb: ((x: number) => void) | null = null; } function k_og5(v: A_og5 | B_og5, t: string) { v.cb = (x) => note(t, x); if (v.cb) v.cb(3); } k_og5(new A_og5(), "a"); k_og5(new B_og5(), "b");
check("og5", "a 3|b 3|");

class A_og7 { n = 1; f = () => this.n; } class B_og7 { z = ""; n = 2; f = () => this.n * 10; } function k_og7(v: A_og7 | B_og7) { return v.f(); } note(k_og7(new A_og7()), k_og7(new B_og7()));
check("og7", "1 20|");

class A_og8 { f: () => number = () => 5; } class B_og8 { z = ""; f: () => string = () => "s"; } function k_og8(v: A_og8 | B_og8) { return v.f(); } note(k_og8(new A_og8()), k_og8(new B_og8()));
check("og8", "5 s|");

class A_og9 { m() { return 1; } } class B_og9 { z = ""; m() { return 2; } } function k_og9(v: A_og9 | B_og9) { const g = v.m(); return g; } note(k_og9(new A_og9()), k_og9(new B_og9()));
check("og9", "1 2|");

class A_og10 { m() { return 1; } } class B_og10 { z = ""; m() { return "two"; } } function k_og10(v: A_og10 | B_og10) { return v.m(); } note(k_og10(new A_og10()), k_og10(new B_og10()));
check("og10", "1 two|");

class A_og11 { m(x: number) { return x; } } class B_og11 { z = ""; m(x: number, y?: number) { return y === undefined ? -x : y; } } function k_og11(v: A_og11 | B_og11) { return v.m(3); } note(k_og11(new A_og11()), k_og11(new B_og11()));
check("og11", "3 -3|");

class A_og12 { m(x: number) { return x; } } class B_og12 { z = ""; m() { return 7; } } function k_og12(v: A_og12 | B_og12) { return v.m(3); } note(k_og12(new A_og12()), k_og12(new B_og12()));
check("og12", "3 7|");

interface I_og13 { m(): number } class B_og13 { z = ""; m() { return 7; } } class C_og13 { m() { return 8; } } function k_og13(v: I_og13 | B_og13) { return v.m(); } const i_og13: I_og13 = new C_og13(); note(k_og13(i_og13), k_og13(new B_og13()));
check("og13", "8 7|");

class A_og14 { static s = 1; get g() { return 4; } } class B_og14 { z = ""; get g() { return 5; } } function k_og14(v: A_og14 | B_og14) { return v.g; } note(k_og14(new A_og14()), k_og14(new B_og14()));
check("og14", "4 5|");

class A_og15 { f?: () => number; } class B_og15 { z = ""; f?: () => number = () => 6; } function k_og15(v: A_og15 | B_og15) { return v.f?.() ?? -1; } note(k_og15(new A_og15()), k_og15(new B_og15()));
check("og15", "-1 6|");

print("done.");
