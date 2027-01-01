// ...those -mm=own refuses: functions that capture nothing, in places of an inferred type: no closure is put into one here, and -mm=own takes them as plain functions (#2945)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function inc_oi4(x: number) { return x + 1; } function neg_oi4(x: number) { return 3 - x; } class C_oi4 { g = inc_oi4; set(i: number) { this.g = i == 0 ? (inc_oi4) : neg_oi4; } } const c_oi4 = new C_oi4(); c_oi4.set(1); note(c_oi4.g(1));
check("oi4", "2|");

function inc_oi10(x: number) { return x + 1; } function neg_oi10(x: number) { return 3 - x; } const o_oi10 = { f: inc_oi10, n: 1 }; function f_oi10(i: number) { o_oi10.f = i == 0 ? (inc_oi10) : neg_oi10; const p = o_oi10.f; return p(1); } note(f_oi10(1));
check("oi10", "2|");

function inc_oi12(x: number) { return x + 1; } const t_oi12: [string, typeof inc_oi12][] = [["a", inc_oi12]]; function f_oi12() { let g = inc_oi12; for (const [n, h] of t_oi12) { g = h; } return g(1); } note(f_oi12());
check("oi12", "2|");

print("done.");
