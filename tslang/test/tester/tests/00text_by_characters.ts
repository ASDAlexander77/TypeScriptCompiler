// text taken apart by its characters through unions, any and patterns, and held for its loop (#2966, #2967)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_ua1(v: string | string[]) { let s = ""; for (const c of v) s += c + "|"; return s; } note(f_ua1("hé")); note(f_ua1(["a", "b"]));
check("ua1", "h|é||a|b||");

function f_ua2(v: string | number[]) { let s = ""; for (const c of v) s += typeof c + c + "|"; return s; } note(f_ua2("hé€")); note(f_ua2([1, 2.5]));
check("ua2", "stringh|stringé|string€||number1|number2.5||");

for (const c_ua3 of "hé😀x") note(c_ua3); let n_ua3 = 0; for (const c_ua3 of "é") n_ua3++; note(n_ua3);
check("ua3", "h|é|😀|x|1|");

function g_ua4<T extends string | string[]>(v: T) { let s = ""; for (const c of v) s += c + "|"; return s; } note(g_ua4("hé")); note(g_ua4(["é"]));
check("ua4", "h|é||é||");

const a_ua7 = [..."hé😀"]; note(a_ua7.length, a_ua7[1]); const [p, q] = "éx"; note(p, q);
check("ua7", "3 é|é x|");

function k_ua8(v: string | string[]) { const [a, b] = v; return a + "-" + b; } note(k_ua8("éx")); note(k_ua8(["1", "2"]));
check("ua8", "é-x|1-2|");

function m_ua9(v: string | string[]) { const r = [...v]; return r.length + r[0]; } note(m_ua9("éx")); note(m_ua9(["1", "2"]));
check("ua9", "2é|21|");

function w_ua10(v?: string) { let s = ""; if (v) for (const c_ua10 of v) s += c_ua10 + "|"; return s; } note(w_ua10("hé"), w_ua10() === ""); const o_ua10: { v: string | null } = { v: "éé" }; let t_ua10 = 0; if (o_ua10.v) for (const c_ua10 of o_ua10.v) t_ua10++; note(t_ua10);
check("ua10", "h|é| true|2|");

function z_ua11(v: string[] | string[][]) { let s = ""; for (const c of v) for (const d of c) s += d + "|"; return s; } note(z_ua11(["hé", "ô"])); note(z_ua11([["é", "x"]]));
check("ua11", "h|é|ô||é|x||");

function k_ua12([a, b]: string) { return a + "-" + b; } note(k_ua12("éx")); let p_ua12 = "", q = ""; [p_ua12, q] = "éx"; note(p_ua12, q); const [r, ...rest] = "éôx"; note(r, rest.length, rest[0]);
check("ua12", "é-x|é x|é 2 ô|");

const pairs_ua13: string[] = ["éa", "ôb"]; for (const [a, b] of pairs_ua13) note(a, b); const o_ua13 = { t: "éz" }; const { t: [x, y] } = o_ua13; note(x, y); const [m = "d", n2 = "e"] = "é"; note(m, n2);
check("ua13", "é a|ô b|é z|é e|");

function f_ua15(v: string | string[]) { outer: for (const c of v) { for (const d of v) { if (d == c) continue outer; note(c + d); } } } f_ua15("éô"); f_ua15(["é", "ô"]); let c2_ua15 = ""; function g_ua15(v: string | string[]) { for (c2_ua15 of v) { if (c2_ua15 == "ô") break; } return c2_ua15; } note(g_ua15("éôx"));
check("ua15", "ôé|ôé|ô|");

let s_ua16 = "éôx"; let t_ua16 = ""; for (const c_ua16 of s_ua16) { t_ua16 += c_ua16 + "|"; s_ua16 = ""; } note(t_ua16, s_ua16 === ""); function f_ua16(v: string | number[]) { let r = ""; for (const c_ua16 of v) { r += c_ua16; v = [7]; } return r; } note(f_ua16("éô"), f_ua16([1, 2]));
check("ua16", "é|ô|x| true|éô 12|");

class K_ua17 { t: string | null = null; n?: string; go() { let r = 0; if (this.t) for (const c of this.t) r++; if (this.n) for (const c of this.n) r += 10; const [a] = this.t!; return a + r; } } const k_ua17 = new K_ua17(); k_ua17.t = "éô"; k_ua17.n = "ô"; note(k_ua17.go());
check("ua17", "é12|");

function f_ua19(v: string | string[], k: number) { const [a = "A", b = "B", c_ua19 = "C"] = v; return a + b + c_ua19 + k; } note(f_ua19("é", 1)); note(f_ua19(["é", "q"], 2)); note(f_ua19("", 3)); const e_ua19 = ""; let n_ua19 = 0; for (const c_ua19 of e_ua19) n_ua19++; note(n_ua19, [...e_ua19].length);
check("ua19", "éBC1|éqC2|ABC3|0 0|");

function f_ua20(v: string | string[]) { const m = [...v, ..."é", "z"]; let t = ""; for (const x of m) t += x + "|"; return t; } note(f_ua20("ôé")); note(f_ua20(["ô", "é"])); function g_ua20(...x: string[]) { return x.length; } const w_ua20: string | string[] = "éé" as string | string[]; note(g_ua20(...w_ua20));
check("ua20", "ô|é|é|z||ô|é|é|z||2|");

print("done.");
