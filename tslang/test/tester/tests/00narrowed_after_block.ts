// what an `if` that returns narrows after the block, label or `try` it stands in (#2937, #2938)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function in_lb1() {
    function f(v: string | number) { out: if (typeof v != "string") { return 5; } return v.length; }
    note(f(1), f("ab"));
}
in_lb1();
check("lb1", "5 2|");

function in_lb2() {
    class P { a = 1; } class Q { b = 2; }
    function f(v: P | Q) { out: if (v instanceof P) { return 5; } return v.b; }
    note(f(new P()), f(new Q()));
}
in_lb2();
check("lb2", "5 2|");

function in_lb3() {
    function f(v: string | null) { out: if (v === null) { return 5; } return v.length; }
    note(f(null), f("ab"));
}
in_lb3();
check("lb3", "5 2|");

function in_lb4() {
    function f(v: string | number) { out: { if (typeof v != "string") { return 5; } } return v.length; }
    note(f(1), f("ab"));
}
in_lb4();
check("lb4", "5 2|");

function in_lb5() {
    function f(v: string | number) { out: { if (typeof v != "string") break out; return v.length; } return typeof v == "string" ? 0 : v; }
    note(f(1), f("ab"));
}
in_lb5();
check("lb5", "1 2|");

function in_lb6() {
    function f(v: string | number) { { if (typeof v != "string") { return 5; } } return v.length; }
    note(f(1), f("ab"));
}
in_lb6();
check("lb6", "5 2|");

function in_x1() {
    function f(v: string | number) { { if (typeof v != "string") { return 5; } } return typeof v; }
    note(f(1), f("ab"));
}
in_x1();
check("x1", "5 string|");

function in_x2() {
    function f(v: string | number) { { if (typeof v == "string") { return 5; } } return v + 1; }
    note(f(1), f("ab"));
}
in_x2();
check("x2", "2 5|");

function in_x3() {
    function f(v: string | number) { { if (typeof v == "string") { v = 5; } } return v + 1; }
    note(f(1), f("ab"));
}
in_x3();
check("x3", "2 6|");

function in_x4() {
    function f(v: string | number) { { if (typeof v == "string") { return 5; } v = "abc"; } return v.length; }
    note(f(1), f("ab"));
}
in_x4();
check("x4", "3 5|");

function in_x5() {
    function f(v: string | number) { { const v = 3; if (v > 2) { } } return typeof v; }
    note(f(1), f("ab"));
}
in_x5();
check("x5", "number string|");

function in_x6() {
    function f(v: string | number) { try { if (typeof v != "string") { return 5; } } finally { } return v.length; }
    note(f(1), f("ab"));
}
in_x6();
check("x6", "5 2|");

function in_z1() {
    function f(v: string | number) { { const k = 2; if (typeof v != "string") { return 5 + k; } } return v.length; }
    note(f(1), f("ab"));
}
in_z1();
check("z1", "7 2|");

function in_z2() {
    function f(v: string | number) { { const v = 3 as string | number; if (typeof v != "number") { return 5; } } return typeof v; }
    note(f(1), f("ab"));
}
in_z2();
check("z2", "number string|");

function in_z3() {
    class P { a = 1; } class Q { b = 2; }
    function f(v: P | Q | null) { let n = 0; for (let i = 0; i < 3; i++) { { const k = i; if (v === null) { n += k; continue; } } { if (v instanceof P) { n += v.a; break; } } n += v.b; } return n; }
    note(f(new P()), f(new Q()), f(null));
}
in_z3();
check("z3", "1 6 3|");

function in_z4() {
    function f(h: { v: string | number }) { try { const k = 1; if (typeof h.v != "string") { return k; } } finally { note("fin"); } return h.v.length; }
    note(f({ v: 1 }), f({ v: "abc" }));
}
in_z4();
check("z4", "fin|fin|1 3|");

function in_z5() {
    function f(v: string | number) { { const k = 1; if (typeof v != "string") { return k; } v = 7; } return v + 1; }
    note(f(1), f("ab"));
}
in_z5();
check("z5", "1 8|");

function in_z6() {
    function f(v: string | number) { let s = ""; for (const t of ["a", "b"]) { { const u = t + "!"; if (typeof v == "string") { s += u + v; continue; } } s += v + 1; } return s; }
    note(f(1), f("x"));
}
in_z6();
check("z6", "22 a!xb!x|");

function in_guard_block_obj() {
    class T { v: number | null = null; get() { { if (this.v === null) { return -1; } } return this.v + 1; } } const o = new T(); note(o.get()); o.v = 2.5; note(o.get());
}
in_guard_block_obj();
check("guard_block_obj", "-1|3.5|");

function in_guard_block_or() {
    function f(a: string | null, b: string | null) { { if (a === null || b === null) { return 0; } } return a.length + b.length; } note(f(null, "q"), f("ab", "c"));
}
in_guard_block_or();
check("guard_block_or", "0 3|");

print("done.");
