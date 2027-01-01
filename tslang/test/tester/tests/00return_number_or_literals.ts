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

print("done.");
