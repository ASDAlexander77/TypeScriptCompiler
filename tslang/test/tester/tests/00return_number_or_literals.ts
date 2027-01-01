// a function that returns a number in one place and `c ? 1 : 0` in another returns a number (#2936)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_rt1() {
    function f(v: number | boolean) { switch (typeof v) { case "number": return v + 0.5; case "boolean": return v ? 1 : 0; default: return -1; } }
    note(f(1), f(true));
}
in_rt1();
check("rt1", "1.5 1|");

function in_rt2() {
    function f(v: boolean) { if (v) return 1.5; return v ? 1 : 0; }
    note(f(true), f(false));
}
in_rt2();
check("rt2", "1.5 0|");

function in_rt3() {
    function f(v: number | boolean) { if (typeof v == "boolean") return v ? 1 : 0; return v + 0.5; }
    note(f(1), f(true));
}
in_rt3();
check("rt3", "1.5 1|");

function in_rt4() {
    function f(v: number, b: boolean) { if (v > 1) return v + 0.5; return b ? 1 : 0; }
    const r = f(2, true); note(r, f(1, false), f(1, true) + 1);
}
in_rt4();
check("rt4", "2.5 0 2|");

function in_rt5() {
    function f(v: number, b: boolean) { if (v > 1) return "s"; return b ? 1 : 0; }
    note(f(2, true), f(1, false));
}
in_rt5();
check("rt5", "s 0|");

function in_rt6() {
    function f(v: number, b: boolean) { return b ? 1 : v > 1 ? v + 0.5 : 0; }
    note(f(2, true), f(1, false), f(2, false));
}
in_rt6();
check("rt6", "1 0 2.5|");

function in_y1() {
    function f(v: number) { if (v > 1) return v; return 0; }
    note(f(2.5), f(1));
}
in_y1();
check("y1", "2.5 0|");

function in_y2() {
    function f(v: number, b: boolean) { if (v > 1) return v; if (b) return 1; return 0; }
    note(f(2.5, true), f(1, false));
}
in_y2();
check("y2", "2.5 0|");

function in_y3() {
    function f(v: number, b: boolean) { if (v > 1) return v; return b ? 1 : 2.5; }
    note(f(2.5, true), f(1, false));
}
in_y3();
check("y3", "2.5 2.5|");

function in_y4() {
    function f(v: string, b: boolean) { if (b) return v; return v == "a" ? "x" : "y"; }
    note(f("q", true), f("a", false));
}
in_y4();
check("y4", "q x|");

function in_y5() {
    const g = (v: number, b: boolean) => { if (v > 1) return v; return b ? 1 : 0; }; 
    note(g(2.5, true), g(1, false), g(1, true) * 2);
}
in_y5();
check("y5", "2.5 0 2|");

function in_y6() {
    class K { m(v: number, b: boolean) { if (v > 1) return v; return b ? 1 : 0; } }
    const k = new K(); const z = k.m(2.5, true); note(z, k.m(1, false), z + k.m(1, true));
}
in_y6();
check("y6", "2.5 0 3.5|");

function in_ret_mix_null() {
    function f(a: number) { if (a > 2) return a; if (a > 1) return null; return a > 0 ? 1 : 0; }
    const r = f(3); note(r === null ? "n" : r, f(2) === null, f(1));
}
in_ret_mix_null();
check("ret_mix_null", "3 true 1|");

function in_ret_mix_undefined() {
    function f(a: number, b: boolean) { if (a > 2) return a + 0.5; if (a > 1) return; return b ? 1 : 0; }
    note(f(3, true), f(2, true) === undefined, f(1, true));
}
in_ret_mix_undefined();
check("ret_mix_undefined", "3.5 true 1|");

function in_ret_strings_lits() {
    function f(a: number, s: string) { if (a > 2) return s; return a > 1 ? "x" : "y"; }
    note(f(3, "q"), f(2, "q"), f(1, "q"), f(2, "q").length);
}
in_ret_strings_lits();
check("ret_strings_lits", "q x y 1|");

function in_ret_bool_lits() {
    function f(a: number, s: boolean) { if (a > 2) return s; return a > 1 ? true : false; }
    note(f(3, false), f(2, false), f(1, true));
}
in_ret_bool_lits();
check("ret_bool_lits", "false true false|");

function in_ret_arr_lits() {
    function f(a: number, s: number[]) { if (a > 2) return s; return a > 1 ? [1] : [2.5]; }
    note(f(3, [7])[0], f(2, [7])[0], f(1, [7])[0]);
}
in_ret_arr_lits();
check("ret_arr_lits", "7 1 2.5|");

function in_getter_ret() {
    class V { x = 1.5; get s() { if (this.x > 1) return this.x; return this.x > 0 ? 1 : 0; } } const v = new V(); note(v.s); v.x = 0.5; note(v.s);
}
in_getter_ret();
check("getter_ret", "1.5|1|");

function in_closure_lits() {
    const mk = (k: number) => (b: boolean, v: number) => { if (v > k) return v; return b ? 1 : 0; }; note(mk(2)(true, 2.5), mk(3)(true, 2.5));
}
in_closure_lits();
check("closure_lits", "2.5 1|");

function in_bigger_lits() {
    function f(a: number) { if (a > 2) return 4000000000; return a > 1 ? 1 : 0; } note(f(3), f(2));
}
in_bigger_lits();
check("bigger_lits", "4000000000 1|");

function in_neg_lits() {
    function f(a: number, v: number) { if (a > 2) return -v; return a > 1 ? -1 : 0; } note(f(3, 1.5), f(2, 1));
}
in_neg_lits();
check("neg_lits", "-1.5 -1|");

function in_compare_fn() {
    function cmp(a: { n: number }, b: { n: number }) { if (a.n != b.n) return a.n - b.n; return a === b ? 0 : 1; }
    note(cmp({ n: 1.5 }, { n: 1 }), cmp({ n: 1 }, { n: 1 }));
}
in_compare_fn();
check("compare_fn", "0.5 1|");

function in_switch_ret_lits() {
    function f(k: string, v: number) { switch (k) { case "a": return v; case "b": return v > 1 ? 1 : 0; case "c": return 7; } return -1; } note(f("a", 1.5), f("b", 1.5), f("c", 0), f("d", 0));
}
in_switch_ret_lits();
check("switch_ret_lits", "1.5 1 7 -1|");

function in_try_ret_lits() {
    function f(k: number, v: number) { try { if (k == 0) throw 1; if (k > 1) return v; return k > 0 ? 1 : 0; } catch { return 9; } finally { } } note(f(2, 1.5), f(1, 1), f(0, 1));
}
in_try_ret_lits();
check("try_ret_lits", "1.5 1 9|");

print("done.");
