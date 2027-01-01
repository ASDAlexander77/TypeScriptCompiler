// a field or an element made from `b ? 1 : 0` holds any number (#2940)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_w1() {
    function f(b: boolean) { let r = b ? 1 : 0; r = 5; return r; } note(f(true));
}
in_w1();
check("w1", "5|");

function in_w2() {
    function f(b: boolean) { const o = { n: b ? 1 : 0 }; o.n = 5; return o.n; } note(f(true));
}
in_w2();
check("w2", "5|");

function in_w3() {
    function f(b: boolean) { const o = { n: b ? "x" : "y" }; o.n = "zz"; o.n += "w"; return o.n; } note(f(true));
}
in_w3();
check("w3", "zzw|");

function in_w4() {
    function f(b: boolean) { const a = [b ? 1 : 0]; a[0] = 5; a.push(7); return a[0] + a[1]; } note(f(true));
}
in_w4();
check("w4", "12|");

function in_w5() {
    class C { n; constructor(b: boolean) { this.n = b ? 1 : 0; } } const c = new C(true); c.n = 5; note(c.n);
}
in_w5();
check("w5", "5|");

function in_w6() {
    class C { n = 1 > 0 ? 1 : 0; } const c = new C(); c.n = 5; note(c.n);
}
in_w6();
check("w6", "5|");

function in_w7() {
    type K = "a" | "b"; function f(k: K) { const o = { k: k }; const r: K = o.k; return r; } note(f("a"));
}
in_w7();
check("w7", "a|");

function in_w8() {
    function f(b: boolean) { let o = { n: b ? 1 : 0, s: b ? "p" : "q" }; o = { n: 9, s: "long" }; return o.n + o.s; } note(f(false));
}
in_w8();
check("w8", "9long|");

function in_w9() {
    function f(b: boolean) { const o = { p: { n: b ? 1 : 0 } }; o.p.n++; o.p.n *= 2; return o.p.n; } note(f(true));
}
in_w9();
check("w9", "4|");

function in_w10() {
    function f(b: boolean) { const o = { n: (b ? 1 : 0) }; o.n -= 1.5; return o.n; } note(f(true));
}
in_w10();
check("w10", "-0.5|");

function in_w11() {
    function f(k: number) { const o = { n: k > 1 ? 2 : k > 0 ? 1 : 0 }; o.n += k; return o.n; } note(f(2), f(0.5));
}
in_w11();
check("w11", "4 1.5|");

function in_w12() {
    interface I { n: 0 | 1 } function f(b: boolean) { const o: I = { n: b ? 1 : 0 }; return o.n; } note(f(true));
}
in_w12();
check("w12", "1|");

function in_w13() {
    function f(b: boolean) { let n = b ? null : 1; if (n === null) n = 4; return n; } note(f(true), f(false));
}
in_w13();
check("w13", "4 1|");

function in_w14() {
    const o = { n: 3 > 2 ? 1 : 0 }; o.n = 2; note(o.n);
}
in_w14();
check("w14", "2|");

function in_w15() {
    function f(s: string | undefined) { const o = { n: s || "none" }; o.n = "other"; return o.n; } note(f(undefined));
}
in_w15();
check("w15", "other|");

function in_w16() {
    function f(s: 1 | 2 | undefined) { const o = { n: s ?? 3 }; o.n = 7; return o.n; } note(f(undefined));
}
in_w16();
check("w16", "7|");

function in_obj_field_tern() {
    function f(b: boolean) { const o = { n: b ? 1 : 0 }; o.n += 0.5; return o.n; } note(f(true), f(false));
}
in_obj_field_tern();
check("obj_field_tern", "1.5 0.5|");

function in_arr_of_tern() {
    function f(b: boolean, v: number) { const a = [b ? 1 : 0, v]; a.push(2.5); let s = 0; for (const x of a) s += x; return s; } note(f(true, 0.5));
}
in_arr_of_tern();
check("arr_of_tern", "4|");

function in_let_from_tern() {
    function f(b: boolean, v: number) { let r = b ? 1 : 0; r += v; return r; } note(f(true, 0.5), f(false, 0.25));
}
in_let_from_tern();
check("let_from_tern", "1.5 0.25|");

print("done.");
