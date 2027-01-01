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

const [ag1, bg1, cg1, dg1] = "abc"; note(ag1, bg1, cg1, dg1 === undefined);
check("ug1", "a b c true|");

const [ag2, bg2 = "B", cg2 = "C"] = "é"; note(ag2, bg2, cg2);
check("ug2", "é B C|");

let ag3_ug3 = "1", bg3 = "2", cg3 = "3"; [ag3_ug3, bg3] = "xy"; note(ag3_ug3, bg3, cg3);
check("ug3", "x y 3|");

function f_ug4(v: string | string[]) { const [ag4, bg4] = v; return ag4 + (bg4 === undefined ? "none" : bg4); } note(f_ug4("x"), f_ug4("xy"), f_ug4(["p", "q"]));
check("ug4", "xnone xy pq|");

const [ag5, ...rg5] = "abc"; note(ag5, rg5.length, rg5[0] + rg5[1]); const [xg5, yg5, ...zg5] = "a"; note(xg5, yg5 === undefined, zg5.length);
check("ug5", "a 2 bc|a true 0|");

function g_ug6([a, b]: string) { return a + (b ?? "-"); } note(g_ug6("q"), g_ug6("éx"));
check("ug6", "q- éx|");

const [[ag7, bg7], cg7] = ["xy", "z"]; note(ag7, bg7, cg7); for (const [kg7, vg7] of ["ab", "c"]) note(kg7, vg7 === undefined);
check("ug7", "x y z|a false|c true|");

let ag8_ug8: string | undefined = "1", bg8: string | undefined = "2"; [ag8_ug8, bg8] = "x"; note(ag8_ug8, bg8 === undefined);
check("ug8", "x true|");

const tg9_ug9 = "p" + 1; const [ag9, bg9, cg9] = tg9_ug9; note(ag9 + bg9, cg9 === undefined); function h_ug9(s: string) { const [xg9, yg9] = s; return yg9 ? xg9 + yg9 : xg9; } note(h_ug9("m"), h_ug9("mn"));
check("ug9", "p1 true|m mn|");

function f_uh1(v: string | string[]) { let a = "-", b = "-"; [a, b] = v; return a + b; } note(f_uh1("éx"), f_uh1(["p", "q"]), f_uh1("xyz"));
check("uh1", "éx pq xy|");

function f_uh2(v: string | null) { let a = "-", b = "-"; if (v) [a, b] = v; return a + b; } note(f_uh2("éx"), f_uh2(null));
check("uh2", "éx --|");

let ah3_uh3 = "-"; let rh3_uh3: string[] = []; [ah3_uh3, ...rh3_uh3] = "éxy"; note(ah3_uh3, rh3_uh3.length, rh3_uh3[1]);
check("uh3", "é 2 y|");

function f_uh4(v: string | string[]) { const [ah4, ...rh4] = v; return ah4.length + rh4.length; } note(f_uh4("xyz"), f_uh4(["pq"]));
check("uh4", "3 2|");

const [ah5, , ch5] = "xyz"; note(ah5.length, ch5, ah5 + ch5); let th5_uh5 = ah5; th5_uh5 += ch5; note(th5_uh5); const uh5_uh5: string = ah5; note(uh5_uh5);
check("uh5", "1 z xz|xz|x|");

const oh6_uh6 = { k: "ab" }; const { k: [xh6, yh6, zh6] } = oh6_uh6; note(xh6, yh6, zh6 === undefined); for (const [ph6, qh6] of ["ab", "é"] ) note(ph6, qh6 === undefined);
check("uh6", "a b true|a false|é true|");

print("done.");
