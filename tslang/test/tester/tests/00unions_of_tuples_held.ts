// ...those -mm=own refuses: a union of tuples: a literal given to it, its elements read, told apart and looped over (#2974)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function g_ta4(n: number, c: boolean) { const p = c ? [1, "a" + n] as [number, string] : ["x", "b" + n] as [string, string]; return p[1]; } note(g_ta4(1, true), g_ta4(1, false));
check("ta4", "a1 b1|");

function g_ta5(n: number, c: boolean) { const p = c ? [1, "a" + n] as [number, string] : ["x", "b" + n] as [string, string]; return p[0]; } note(g_ta5(1, true), g_ta5(1, false));
check("ta5", "1 x|");

type U_ta6 = [number, string] | [string, string]; function h_ta6(p: U_ta6) { return p[1]; } note(h_ta6([1, "a"]), h_ta6(["b", "c"]));
check("ta6", "a c|");

type U_ta15 = [number, string] | [string, string]; class C_ta15 { u: U_ta15 = [1, "x"]; set(u: U_ta15) { this.u = u; } } const c_ta15 = new C_ta15(); note(c_ta15.u[0], c_ta15.u[1]); c_ta15.set(["k", "v"]); note(c_ta15.u[0], c_ta15.u[1]); c_ta15.u = [5, "w"]; note(c_ta15.u[0], c_ta15.u[1]);
check("ta15", "1 x|k v|5 w|");

type U_ta18 = { k: [number, string] | [string, string] }; const o_ta18: U_ta18 = { k: [1, "a"] }; const o2_ta18: U_ta18 = { k: ["s", "b"] }; note(o_ta18.k[0], o_ta18.k[1], o2_ta18.k[0], o2_ta18.k[1]);
check("ta18", "1 a s b|");

type U_ta22 = [number, string] | [boolean, number[]]; function h_ta22(p: U_ta22) { const x = p[1]; return typeof x === "string" ? x : x.length; } note(h_ta22([1, "a"]), h_ta22([true, [1, 2, 3]]));
check("ta22", "a 3|");

function f_tc5(n: number) { const a = ["ok", n] as const, b = ["err", "e" + n] as const; return n > 0 ? a : b; } const r_tc5 = f_tc5(1); note(r_tc5[0]);
check("tc5", "ok|");

type R_tc6 = ["ok", number] | ["err", string]; function f_tc6(n: number) { const a: R_tc6 = n > 0 ? ["ok", n] : ["err", "e" + n]; return a; } const r_tc6 = f_tc6(1); note(r_tc6[0]);
check("tc6", "ok|");

type U_te8 = [number, string] | [string, number]; const m_te8 = { a: [1, "x"] as U_te8, b: ["y", 2] as U_te8 }; note(m_te8.a[0], m_te8.b[0]); function g_te8(...us: U_te8[]) { let s = ""; for (const u of us) s += u[0] + ":" + u[1] + ";"; return s; } note(g_te8([1, "a"], ["b", 2]));
check("te8", "1 y|1:a;b:2;|");

type U_te9 = [number, string] | [string, number]; let u_te9: U_te9 = [1, "a"]; note(u_te9[0], u_te9[1]); u_te9 = ["b", 2]; note(u_te9[0], u_te9[1]); const n_te9 = 5, k = "key"; u_te9 = [n_te9, k]; note(u_te9[0]); u_te9 = [k, n_te9]; note(u_te9[0]);
check("te9", "1 a|b 2|5|key|");

print("done.");
