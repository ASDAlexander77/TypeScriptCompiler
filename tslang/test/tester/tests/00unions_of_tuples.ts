// a union of tuples: a literal given to it, its elements read, told apart and looped over (#2974)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_ta1(n: number) { return n > 0 ? ["ok", n] as const : ["err", "e" + n] as const; } const r_ta1 = f_ta1(1); if (r_ta1[0] === "ok") note(r_ta1[1] + 1); else note(r_ta1[1].length); const q_ta1 = f_ta1(-1); if (q_ta1[0] === "ok") note(q_ta1[1] + 1); else note(q_ta1[1].length);
check("ta1", "2|3|");

function f_ta2(n: number) { if (n > 0) return ["ok", n] as const; return ["err", "e" + n] as const; } for (const w_ta2 of [1, -1]) { const r = f_ta2(w_ta2); if (r[0] === "ok") note(r[1] + 1); else note(r[1].length); }
check("ta2", "2|3|");

function f_ta3(n: number) { if (n > 0) return ["ok", n] as const; return ["err", "e" + n] as const; } for (const w_ta3 of [1, -1]) { const [k, v] = f_ta3(w_ta3); note(k, v); }
check("ta3", "ok 1|err e-1|");

type U_ta7 = [number, string] | [string, number]; function h_ta7(p: U_ta7) { return p[0] + "/" + p[1]; } note(h_ta7([1, "a"]), h_ta7(["b", 2])); const u_ta7: U_ta7 = ["z", 3]; note(u_ta7[0], u_ta7[1]);
check("ta7", "1/a b/2|z 3|");

type U_ta8 = [string, string] | [string, number]; const l_ta8: U_ta8[] = [["a", "b"], ["c", 4]]; for (const [k, v] of l_ta8) note(k, v, typeof v);
check("ta8", "a b string|c 4 number|");

type U_ta9 = [number] | [number, number] | [number, number, number]; function s_ta9(p: U_ta9) { let t = 0; for (const x of p) t += x; return t + p.length; } note(s_ta9([1]), s_ta9([1, 2]), s_ta9([1, 2, 3]));
check("ta9", "2 5 9|");

type M_ta10 = ["add", number, number] | ["neg", number] | ["say", string]; function run_ta10(m: M_ta10) { switch (m[0]) { case "add": return m[1] + m[2]; case "neg": return -m[1]; case "say": return m[1].length; } } note(run_ta10(["add", 1, 2]), run_ta10(["neg", 5]), run_ta10(["say", "hey"]));
check("ta10", "3 -5 3|");

type M_ta11 = ["add", number, number] | ["neg", number]; const ms_ta11: M_ta11[] = [["add", 1, 2], ["neg", 3]]; let t_ta11 = 0; for (const m_ta11 of ms_ta11) if (m_ta11[0] === "add") t_ta11 += m_ta11[1] * m_ta11[2]; else t_ta11 += m_ta11[1]; note(t_ta11);
check("ta11", "5|");

type M_ta12 = [1, string] | [2, number]; function f_ta12(m: M_ta12) { return m[0] === 1 ? m[1].length : m[1] + 1; } note(f_ta12([1, "abc"]), f_ta12([2, 9]));
check("ta12", "3 10|");

type M_ta13 = [true, string] | [false, number]; function f_ta13(m: M_ta13) { if (m[0]) return m[1].length; return m[1] + 1; } note(f_ta13([true, "abc"]), f_ta13([false, 9]));
check("ta13", "3 10|");

type U_ta14 = [number, string] | [string, string]; function mk_ta14(n: number): U_ta14 { return n > 0 ? [n, "p"] : ["m", "q" + n]; } const a_ta14 = mk_ta14(1); const b_ta14 = mk_ta14(-1); note(a_ta14[0], a_ta14[1], b_ta14[0], b_ta14[1]);
check("ta14", "1 p m q-1|");

type U_ta16 = [number, string] | string; function h_ta16(p: U_ta16) { return typeof p === "string" ? p : p[1] + p[0]; } note(h_ta16([1, "a"]), h_ta16("zz"));
check("ta16", "a1 zz|");

type U_ta17 = [number, string] | null; function h_ta17(p: U_ta17) { return p ? p[1] + p[0] : "none"; } note(h_ta17([1, "a"]), h_ta17(null));
check("ta17", "a1 none|");

type U_ta19 = [number, string] | [string, string]; const l_ta19: U_ta19[] = []; l_ta19.push([1, "a"]); l_ta19.push(["s", "b"]); for (const e_ta19 of l_ta19) note(typeof e_ta19[0], e_ta19[1]);
check("ta19", "number a|string b|");

type U_ta21 = readonly [number, string] | readonly [string, string]; function h_ta21(p: U_ta21) { const [a, b] = p; return b + a; } note(h_ta21([1, "a"]), h_ta21(["b", "c"]));
check("ta21", "a1 cb|");

type U_tb1 = [number] | [number, number]; function s_tb1(p: U_tb1) { return p.length; } note(s_tb1([1]), s_tb1([1, 2]));
check("tb1", "1 2|");

type U_tb2 = [number] | [number, number]; function s_tb2(p: U_tb2) { return p[0]; } note(s_tb2([1]), s_tb2([1, 2]));
check("tb2", "1 1|");

type U_tb3 = [number] | [number, number]; function s_tb3(p: U_tb3) { let t = 0; for (const x of p) t += x; return t; } note(s_tb3([1]), s_tb3([1, 2]));
check("tb3", "1 3|");

type U_tb4 = [number, number] | [number, number, number]; function s_tb4(p: U_tb4) { let t = 0; for (const x of p) t += x; return t; } note(s_tb4([1, 3]), s_tb4([1, 2, 3]));
check("tb4", "4 6|");

type U_tb5 = [string, number] | [number, string]; function s_tb5(p: U_tb5) { let t = ""; for (const x of p) t += x; return t; } note(s_tb5(["a", 3]), s_tb5([1, "b"]));
check("tb5", "a3 1b|");

type U_tb6 = [number, number] | [number, number, number]; function s_tb6(p: U_tb6) { let t = 0; for (let i = 0; i < p.length; i++) t += p[i]!; return t; } note(s_tb6([1, 3]), s_tb6([1, 2, 3]));
check("tb6", "4 6|");

function f_tc1(n: number, c: boolean) { const p = c ? ["ok", n] as const : ["err", "e" + n] as const; note(p[0], p[1]); } f_tc1(1, true); f_tc1(2, false);
check("tc1", "ok 1|err e2|");

function f_tc2(n: number) { return n > 0 ? ["ok", n] as const : ["err", "e" + n] as const; } const r_tc2 = f_tc2(1); note(r_tc2[0]);
check("tc2", "ok|");

function f_tc3(n: number) { if (n > 0) return ["ok", n] as const; return ["err", "e" + n] as const; } const r_tc3 = f_tc3(1); note(r_tc3[0]);
check("tc3", "ok|");

function f_tc4(n: number): readonly ["ok", number] | readonly ["err", string] { return n > 0 ? ["ok", n] as const : ["err", "e" + n] as const; } const r_tc4 = f_tc4(1); note(r_tc4[0]);
check("tc4", "ok|");

function f_tc7(n: number) { if (n == 0) return ["none", null] as const; if (n > 0) return ["ok", n] as const; return ["err", "e" + n] as const; } for (const w_tc7 of [0, 1, -1]) { const r = f_tc7(w_tc7); if (r[0] === "ok") note(r[1] + 1); else if (r[0] === "err") note(r[1].length); else note("none"); }
check("tc7", "none|2|3|");

function f_tc8(n: number) { return n > 0 ? ["ok", 5] as const : ["err", "e"] as const; } for (const w_tc8 of [1, -1]) { const r = f_tc8(w_tc8); if (r[0] === "ok") note(r[1] + 1); else note(r[1].length); }
check("tc8", "6|1|");

function f_tc9(n: number) { return n > 0 ? ["a", n] as const : ["b", n * 2] as const; } const r_tc9 = f_tc9(1), q = f_tc9(-1); note(r_tc9[0], r_tc9[1], q[0], q[1]); const t_tc9 = r_tc9[0] === "a" ? 1 : 2; note(t_tc9);
check("tc9", "a 1 b -2|1|");

const f_tc11 = (n: number) => n > 0 ? ["ok", 5] as const : ["err", "e"] as const; for (const w_tc11 of [1, -1]) { const r = f_tc11(w_tc11); if (r[0] === "ok") note(r[1] + 1); else note(r[1].length); }
check("tc11", "6|1|");

function f_tc12(n: number) { if (n > 0) return ["ok", 5] as const; return ["err", "e"] as const; } for (const w_tc12 of [1, -1]) { const r = f_tc12(w_tc12); if (r[0] === "ok") note(r[1] + 1); else note(r[1].length); }
check("tc12", "6|1|");

function f_tc13() { return ["a", "b", "c"] as const; } const l_tc13 = f_tc13(); let s_tc13 = ""; for (const x_tc13 of l_tc13) s_tc13 += x_tc13; for (let i_tc13 = 0; i_tc13 < l_tc13.length; i_tc13++) s_tc13 += l_tc13[i_tc13]; note(s_tc13, l_tc13.length, l_tc13[1]);
check("tc13", "abcabc 3 b|");

function f_tc14() { return [1, 2, 3] as const; } let t_tc14 = 0; for (const x_tc14 of f_tc14()) t_tc14 += x_tc14; const [a, b] = f_tc14(); note(t_tc14, a + b); const u_tc14: readonly number[] = f_tc14(); note(u_tc14.length, u_tc14[2]);
check("tc14", "6 3|3 3|");

function f_tc15() { return ["a", "b"] as const; } function g_tc15(l: readonly string[]) { let s = ""; for (const x of l) s += x; return s + l.length; } note(g_tc15(f_tc15()), g_tc15([...f_tc15(), "c"]));
check("tc15", "ab2 abc3|");

function f_tc16(k: string) { switch (k) { case "a": return ["num", 1] as const; case "b": return ["str", "x"] as const; default: return ["none", false] as const; } } for (const w_tc16 of ["a", "b", "c"]) { const r = f_tc16(w_tc16); switch (r[0]) { case "num": note(r[1] + 1); break; case "str": note(r[1] + "!"); break; default: note(r[1] === false); } }
check("tc16", "2|x!|true|");

type Parsed_te1 = [number, string] | [null, string]; function parse_te1(s: string): Parsed_te1 { const n = parseInt(s); return n > 0 ? [n, s + "!"] : [null, "bad " + s]; } for (const w_te1 of ["7x", "q"]) { const [n, rest] = parse_te1(w_te1); note(n === null ? "null" : n + 1, rest); }
check("te1", "8 7x!|null bad q|");

type Msg_te2 = ["move", number, number] | ["text", string] | ["quit"]; const log_te2: string[] = []; function send_te2(m: Msg_te2) { if (m[0] === "move") log_te2.push("m" + (m[1] + m[2])); else if (m[0] === "text") log_te2.push(m[1]); else log_te2.push("q"); } send_te2(["move", 1, 2]); send_te2(["text", "hi"]); send_te2(["quit"]); for (const l_te2 of log_te2) note(l_te2);
check("te2", "m3|hi|q|");

type V_te3 = [string, (n: number) => number] | [string, string]; const vs_te3: V_te3[] = [["f", n => n + 1], ["s", "text"]]; for (const [k, v] of vs_te3) note(k, typeof v === "string" ? v : v(1));
check("te3", "f 2|s text|");

type V_te4 = [string, number[]] | [string, number]; function t_te4(v: V_te4) { const x = v[1]; return typeof x === "number" ? x : x.length; } note(t_te4(["a", [1, 2, 3]]), t_te4(["b", 9]));
check("te4", "3 9|");

type V_te5 = [{ n: number }, string] | [string, string]; function t_te5(v: V_te5) { const x = v[0]; return typeof x === "string" ? x + v[1] : x.n + v[1]; } note(t_te5([{ n: 1 }, "a"]), t_te5(["b", "c"]));
check("te5", "1a bc|");

function next_te6(s: string) { switch (s_te6) { case "idle": return ["busy", 1] as const; case "busy": return ["done", 2] as const; default: return ["idle", 0] as const; } } let s_te6: string = "idle", t = 0; for (let i_te6 = 0; i_te6 < 4; i_te6++) { const [n, c] = next_te6(s_te6); s_te6 = n; t += c; } note(s_te6, t);
check("te6", "busy 4|");

type U_te7 = [boolean, string] | [number, string]; function f_te7(u: U_te7) { return typeof u[0] === "boolean" ? "b" + u[1] : "n" + (u[0] + 1) + u[1]; } note(f_te7([true, "x"]), f_te7([4, "y"]), f_te7([1 < 2, "z"]));
check("te7", "bx n5y bz|");

type U_te10 = [number | undefined, string] | [string, number]; const f_te10 = (u: U_te10) => u[0] === undefined ? "none" : "" + u[0]; note(f_te10([undefined, "x"]), f_te10(["s", 1]), f_te10([2, "x"]));
check("te10", "none s 2|");

type A_tf1 = [null, string]; const a_tf1: A_tf1 = [null, "x"]; note(a_tf1[0] === null, a_tf1[1]);
check("tf1", "true x|");

type A_tf2 = [number | null, string]; const a_tf2: A_tf2 = [null, "x"]; note(a_tf2[0] === null, a_tf2[1]);
check("tf2", "true x|");

type A_tf3 = [undefined, string]; const a_tf3: A_tf3 = [undefined, "x"]; note(a_tf3[0] === undefined, a_tf3[1]);
check("tf3", "true x|");

function f_tf4(u: [number | string, string]) { return typeof u[0] === "string" ? u[0].length : u[0] + 1; } note(f_tf4(["abc", "x"]), f_tf4([4, "x"]));
check("tf4", "3 5|");

function f_tf5(u: [number | boolean, string]) { return typeof u[0] === "boolean" ? "b" : u[0] + 1; } note(f_tf5([true, "x"]), f_tf5([4, "x"]));
check("tf5", "b 5|");

function f_tf6(u: (number | string)[]) { return typeof u[0] === "string" ? u[0].length : u[0] + 1; } note(f_tf6(["abc", "x"]), f_tf6([4, "x"]));
check("tf6", "3 5|");

type U_tf7 = [boolean, string] | [number, string]; function f_tf7(u: U_tf7) { if (typeof u[0] === "number") return u[0] + 1; return u[1].length; } note(f_tf7([true, "xyz"]), f_tf7([4, "y"]));
check("tf7", "3 5|");

type U_tf8 = [string, string] | [number, string]; function f_tf8(u: U_tf8) { if (typeof u[0] === "number") return u[0] + 1; return u[0].length; } note(f_tf8(["true", "xyz"]), f_tf8([4, "y"]));
check("tf8", "4 5|");

type O_tf9 = { a: number } | { a: string }; function f_tf9(u: O_tf9) { return typeof u.a === "string" ? u.a.length : u.a + 1; } note(f_tf9({ a: "abc" }), f_tf9({ a: 1 }));
check("tf9", "3 2|");

type O_tf10 = { v: null, e: string } | { v: number, e: null }; function f_tf10(o: O_tf10) { return o.v === null ? o.e : "" + (o.v + 1); } note(f_tf10({ v: null, e: "bad" }), f_tf10({ v: 1, e: null }));
check("tf10", "bad 2|");

print("done.");
