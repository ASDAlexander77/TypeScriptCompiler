// what an assignment leaves a variable of a union: a parameter, a block, both branches of an `if` (#2941)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_pa1() {
    function f(v: string | number) { v = "abc"; return v.length; } note(f(1));
}
in_pa1();
check("pa1", "3|");

function in_pa2() {
    function f(x: string | number) { let v: string | number = x; v = "abc"; return v.length; } note(f(1));
}
in_pa2();
check("pa2", "3|");

function in_pa3() {
    class P { a = 1; } class Q { b = 2; } function f(v: P | Q) { v = new Q(); return v.b; } note(f(new P()));
}
in_pa3();
check("pa3", "2|");

function in_pa6() {
    function f(v: string | number, b: boolean) { v = "abc"; if (b) v = 3; return typeof v; } note(f(1, true), f(1, false));
}
in_pa6();
check("pa6", "number string|");

function in_pa7() {
    function f(v: string | number | undefined = 3) { v = "abc"; return v.length; } note(f());
}
in_pa7();
check("pa7", "3|");

function in_pa8() {
    function f(v: string | number) { for (let i = 0; i < 2; i++) { v = i == 0 ? "abc" : "de"; note(v.length); v = i; } return v; } note(f(1));
}
in_pa8();
check("pa8", "3|2|1|");

function in_pa9() {
    const f = (v: string | number) => { v = "abc"; return v.length; }; class C { m(v: string | null) { v = "xy"; return v.length; } } note(f(1), new C().m(null));
}
in_pa9();
check("pa9", "3 2|");

function in_st1() {
    function f(v: string | number) { { v = v + "!"; } return typeof v; } note(f(1));
}
in_st1();
check("st1", "string|");

function in_st2() {
    function f(v: string | number) { { if (typeof v == "string") return v; v = v + 1; } return typeof v; } note(f(1), f("a"));
}
in_st2();
check("st2", "number a|");

function in_st3() {
    function f(v: string | number, b: boolean) { { if (b) { v = "in"; } } return typeof v; } note(f(1, true), f(1, false));
}
in_st3();
check("st3", "string number|");

function in_st4() {
    function f(v: string | number) { { let v: string | number = 3; v = "inner"; } return typeof v; } note(f(1));
}
in_st4();
check("st4", "number|");

function in_st5() {
    function f(v: string | number | null) { { const k = 2; v = k; } return v + 1; } note(f("a"));
}
in_st5();
check("st5", "3|");

function in_st6() {
    function f(v: string | number | null) { { v = null; } return v === null; } note(f("a"));
}
in_st6();
check("st6", "true|");

function in_st7() {
    function f(v: string | number) { try { v = "abc"; } finally { v = 7; } return v + 1; } note(f(1));
}
in_st7();
check("st7", "8|");

function in_st8() {
    function f(v: string | number) { try { v = "abc"; } catch { v = 7; } return typeof v; } note(f(1));
}
in_st8();
check("st8", "string|");

function in_st10() {
    function f(v: string | number) { out: { if (typeof v == "number") break out; v = 5; } return typeof v; } note(f(1), f("a"));
}
in_st10();
check("st10", "number number|");

function in_st11() {
    function f(v: string | number) { for (let i = 0; i < 2; i++) { { if (i == 0) continue; v = "abc"; } note(v.length); } return typeof v; } note(f(1));
}
in_st11();
check("st11", "3|string|");

function in_st12() {
    class P { a = 1; } class Q { b = 2; } function f(v: P | Q) { { v = new Q(); } return v.b; } note(f(new P()));
}
in_st12();
check("st12", "2|");

function in_st14() {
    function f(v: string | number, n: number) { { if (n > 1) v = "a"; else v = "bc"; } return v.length; } note(f(1, 2), f(1, 1));
}
in_st14();
check("st14", "1 2|");

function in_st15() {
    function f(v: string | number) { { { v = "abc"; } } return v.length; } note(f(1));
}
in_st15();
check("st15", "3|");

function in_st16() {
    function f(v: string | number | null) { { v = null; v = 4; v++; } return v * 2; } note(f("a"));
}
in_st16();
check("st16", "10|");

function in_st18() {
    function f() { let v: string | number = 1; for (let i = 0; i < 2; i++) { { if (typeof v == "string") { v = 2; continue; } v = "s"; } note(v.length); } return v; } note(f());
}
in_st18();
check("st18", "1|2|");

function in_ie1() {
    function f(v: string | number | null, n: number) { if (n == 0) v = "abc"; else if (n == 1) v = 5; else v = 7; return typeof v == "string" ? v.length : v + 1; } note(f(null, 0), f(null, 1), f(null, 2));
}
in_ie1();
check("ie1", "3 6 8|");

function in_ie2() {
    function f(v: string | number, n: number) { if (n == 0) { v = "abc"; } else { return -1; } return v.length; } note(f(1, 0), f(1, 1));
}
in_ie2();
check("ie2", "3 -1|");

function in_ie3() {
    function f(v: string | number, n: number) { if (n == 0) { return -1; } else { v = "abc"; } return v.length; } note(f(1, 0), f(1, 1));
}
in_ie3();
check("ie3", "-1 3|");

function in_ie4() {
    function f(v: string | number, n: number) { if (n == 0) v = "abc"; else note("no"); return typeof v; } note(f(1, 0), f(1, 1));
}
in_ie4();
check("ie4", "no|string number|");

function in_ie5() {
    function f(v: string | number) { if (typeof v == "number") v = "n"; else v = v + "!"; return v.length; } note(f(1), f("ab"));
}
in_ie5();
check("ie5", "1 3|");

function in_ie6() {
    function f(v: string | number | boolean, n: number) { if (n > 0) { v = "a"; if (n > 1) v = 2; } else v = "ccc"; if (typeof v == "number") return v; return v.length; } note(f(true, 2), f(true, 1), f(true, 0));
}
in_ie6();
check("ie6", "2 1 3|");

function in_ie7() {
    function f(n: number) { let v: string | null; if (n > 0) v = "a"; else v = null; return v === null ? "null" : v; } note(f(1), f(0));
}
in_ie7();
check("ie7", "a null|");

function in_ie8() {
    function f(n: number) { let v: string | null = "q"; if (n > 0) v = null; else v = null; if (v) return 1; v = "z"; return v.length + 1; } note(f(1), f(0));
}
in_ie8();
check("ie8", "2 2|");

function in_ie9() {
    function f(v: string | number, n: number) { let s = 0; for (let i = 0; i < 4; i++) { if (i % 2) v = "ab"; else v = i; if (typeof v == "string") s += v.length; else s += v; } return s; } note(f(1, 1));
}
in_ie9();
check("ie9", "6|");

function in_ie11() {
    class P { a = 1; } class Q { b = 2; } class R { c = 3; } function f(n: number) { let v: P | Q | R = new P(); if (n) v = new Q(); else v = new R(); if (v instanceof Q) return v.b; return v.c; } note(f(1), f(0));
}
in_ie11();
check("ie11", "2 3|");

function in_ie12() {
    function f(v: string | number, n: number) { if (n) { try { v = "abc"; } finally { } } else { { v = "de"; } } return v.length; } note(f(1, 1), f(1, 0));
}
in_ie12();
check("ie12", "3 2|");

function in_store_in_block() {
    function f(v: string | number) { { v = "abc"; } return v.length; } note(f(1));
}
in_store_in_block();
check("store_in_block", "3|");

function in_store_in_if_else() {
    function f(v: string | number) { if (typeof v == "number") { v = "n" + v; } return v.length; } note(f(1), f("ab"));
}
in_store_in_if_else();
check("store_in_if_else", "2 2|");

function in_store_in_try() {
    function f(v: string | number) { try { v = "abc"; } finally { } return v.length; } note(f(1));
}
in_store_in_try();
check("store_in_try", "3|");

function in_store_in_loop() {
    function f(v: string | number | null) { for (let i = 0; i < 2; i++) { if (v === null) v = "q"; else if (typeof v == "number") v = "n" + v; } return v; } note(f(null), f(3), f("z"));
}
in_store_in_loop();
check("store_in_loop", "q n3 z|");

print("done.");
