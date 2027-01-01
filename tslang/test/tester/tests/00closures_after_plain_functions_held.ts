// ...those -mm=own refuses: a closure put where a named function gave the type (#2945)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function one_oj6(a: number) { return a; } const t_oj6 = [{ f: one_oj6 }]; function f_oj6(k: number) { t_oj6.push({ f: a => a + k }); return t_oj6[1].f(1); } note(f_oj6(2));
check("oj6", "3|");

function one_oj14(a: number) { return a; } function f_oj14(k: number) { const [x, y] = [one_oj14, one_oj14]; let z = x; z = a => a + k; let { q } = { q: one_oj14 }; q = a => a - k; return z(1) + q(1) + y(1); } note(f_oj14(3));
check("oj14", "3|");

function one_ok7(a: number) { return a; } type H_ok7 = { f: (a: number) => number }; const hs_ok7 = [{ f: one_ok7 }]; function on_ok7(h: H_ok7[], k: number) { h[0].f = a => a + k; h.push({ f: a => a - k }); } on_ok7(hs_ok7, 2); note(hs_ok7.length, hs_ok7[0].f(1));
check("ok7", "2 3|");

print("done.");
