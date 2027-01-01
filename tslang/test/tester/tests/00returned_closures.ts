// an object literal with arrows that capture, returned as a declared type (#2959)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

type O_ow1 = { r: (b: number) => number }; function p_ow1(a: number): O_ow1 { return { r: b => a + b }; } note(p_ow1(2).r(3));
check("ow1", "5|");

type O_ow2 = { r: (b: number) => number }; const p_ow2 = (a: number): O_ow2 => ({ r: b => a + b }); note(p_ow2(2).r(3));
check("ow2", "5|");

type O_ow4 = { r: (b: number) => number }; function p_ow4(a: number): O_ow4 { return { r: (b: number): number => a + b }; } note(p_ow4(2).r(3));
check("ow4", "5|");

type O_ow6 = { r: () => string }; function p_ow6(s: string): O_ow6 { return { r: () => s + "!" }; } for (let i_ow6 = 0; i_ow6 < 3; i_ow6++) { const o = p_ow6("x" + i_ow6); note(o.r(), o.r()); }
check("ow6", "x0! x0!|x1! x1!|x2! x2!|");

type O_ow7 = { a: () => string; b: () => number }; function p_ow7(s: string, n: number): O_ow7 { const t = s + n; return { a: () => t, b: () => n + 1 }; } const o_ow7 = p_ow7("q", 4); note(o_ow7.a(), o_ow7.b());
check("ow7", "q4 5|");

type O_ow8 = { n: string; r?: (b: string) => string }; function p_ow8(a: string): O_ow8 { const k = a + "-"; return a.length > 1 ? { n: a, r: b => k + b } : { n: a }; } const o_ow8 = p_ow8("ab"); note(o_ow8.n, o_ow8.r ? o_ow8.r("c") : "none"); note(p_ow8("a").n);
check("ow8", "ab ab-c|a|");

type O_ow9 = { in: { r: (b: number) => number } }; function p_ow9(a: number): O_ow9 { return { in: { r: b => a * b } }; } note(p_ow9(2).in.r(3));
check("ow9", "6|");

type O_ow13 = { xs: number[]; sum: () => number }; function p_ow13(k: number): O_ow13 { const xs = [1, 2, k]; return { xs: [k], sum: () => { let s = 0; for (const x of xs) s += x; return s; } }; } const o_ow13 = p_ow13(5); note(o_ow13.sum(), o_ow13.xs[0]);
check("ow13", "8 5|");

type O_ox1 = { r: (b: number) => number }; function p_ox1(a: number): O_ox1 { const f = (b: number) => a + b; return { r: f }; } note(p_ox1(2).r(3));
check("ox1", "5|");

type F_ox2 = (b: number) => number; type O_ox2 = { r: F_ox2 }; function mk_ox2(a: number): F_ox2 { return b => a + b; } function p_ox2(a: number): O_ox2 { return { r: mk_ox2(a) }; } note(p_ox2(2).r(3));
check("ox2", "5|");

function p_ox3(a: number) { return { r: (b: number) => a + b }; } note(p_ox3(2).r(3));
check("ox3", "5|");

interface O_ox4 { r: (b: number) => number } function p_ox4(a: number): O_ox4 { return { r: (b: number) => a + b }; } note(p_ox4(2).r(3));
check("ox4", "5|");

interface O_ox5 { r(b: number): number } function p_ox5(a: number): O_ox5 { return { r(b: number) { return a + b; } }; } note(p_ox5(2).r(3));
check("ox5", "5|");

type O_ox6 = { r: (b: number) => number }; const o_ox6: O_ox6 = { r: b => b + 1 }; note(o_ox6.r(3));
check("ox6", "4|");

type O_ox7 = { r: (b: number) => number }; function f_ox7(k: number) { const o: O_ox7 = { r: b => b + k }; note(o.r(3)); } f_ox7(2);
check("ox7", "5|");

print("done.");
