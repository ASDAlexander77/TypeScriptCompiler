// `[...] as const` made at run time, chosen by a condition and taken apart (#2973)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const it_ac1 = { n: 1 }; const [k, v] = ["k" + 1, it_ac1] as const; note(k, v.n);
check("ac1", "k1 1|");

function f_ac2(n: number) { const [k, v] = ["k" + n, n] as const; return k + v; } note(f_ac2(1));
check("ac2", "k11|");

function f_ac3(n: number) { const p = ["k" + n, n] as const; return p[0] + p[1]; } note(f_ac3(1));
check("ac3", "k11|");

function f_ac4(n: number) { return ["k" + n, n] as const; } const p_ac4 = f_ac4(2); note(p_ac4[0], p_ac4[1] + 1);
check("ac4", "k2 3|");

function g_ac5(p: readonly [string, number]) { return p[0] + p[1]; } function f_ac5(n: number) { return g_ac5(["k" + n, n] as const); } note(f_ac5(1));
check("ac5", "k11|");

function f_ac6(n: number) { const l = [["a" + n, n] as const, ["b" + n, n + 1] as const]; let s = ""; for (const [a, b] of l) s += a + b; return s; } note(f_ac6(1));
check("ac6", "a11b12|");

function f_ac7(n: number) { const l: (readonly [string, number])[] = []; l.push(["a" + n, n] as const); return l[0][0] + l.length; } note(f_ac7(1));
check("ac7", "a11|");

function f_ac8(n: number) { let s = ""; for (const x of ["a" + n, "b" + n] as const) s += x; return s; } note(f_ac8(1));
check("ac8", "a1b1|");

function f_ac9(n: number) { const o = { p: ["a" + n, n] as const }; return o.p[0] + o.p[1]; } note(f_ac9(1));
check("ac9", "a11|");

function f_ac10(n: number, c: boolean) { const p = c ? ["a" + n, n] as const : ["b", 0] as const; return p[0] + p[1]; } note(f_ac10(1, true), f_ac10(1, false));
check("ac10", "a11 b0|");

function f_ac11(n: number) { let a = "", b = 0; [a, b] = ["a" + n, n] as const; return a + b; } note(f_ac11(1));
check("ac11", "a11|");

const R_ac12 = ["a", "b", "c"] as const; let s_ac12 = ""; for (const r_ac12 of R_ac12) s_ac12 += r_ac12; note(s_ac12, R_ac12.length, R_ac12[1]); const T_ac12 = [1, "x", true] as const; note(T_ac12[0] + 1, T_ac12[1].length);
check("ac12", "abc 3 b|2 1|");

function f_ac13(n: number) { const g = (k: string) => [k + n, n] as const; const [a, b] = g("z"); return a + b; } note(f_ac13(1));
check("ac13", "z11|");

function f_ac14(a: string, n: number) { const [k, ...r] = [a + "!", n, n + 1] as const; return k + r.length; } note(f_ac14("q", 1));
check("ac14", "q!2|");

function f_ac15(a: string) { return ([a + "!", a] as const)[0].length; } note(f_ac15("q"));
check("ac15", "2|");

function f_ac16(n: number) { const [o, [a, b]] = [{ n }, ["x" + n, n]] as const; return o.n + a + b; } note(f_ac16(1));
check("ac16", "1x11|");

function f_ad1(n: number) { const o = { p: ["a" + n, n] as [string, number] }; return o.p[0] + o.p[1]; } note(f_ad1(1));
check("ad1", "a11|");

function f_ad2(n: number) { const o = { p: ["a" + n, n] as const, q: 1 }; return o.p[1] + o.q; } note(f_ad2(1));
check("ad2", "2|");

function f_ad3(n: number) { const o = { p: { s: "a" + n, n } }; return o.p.s + o.p.n; } note(f_ad3(1));
check("ad3", "a11|");

function f_ad5(n: number) { const o: { p: [string, number] } = { p: ["a" + n, n] }; return o.p[0] + o.p[1]; } note(f_ad5(1));
check("ad5", "a11|");

function f_ae1(n: number, c: boolean) { const p = c ? ["a" + n, n] as const : ["b", 0] as const; return p[0] + p[1]; } note(f_ae1(1, true), f_ae1(1, false));
check("ae1", "a11 b0|");

function f_ae2(n: number, c: boolean) { const p = c ? ["a" + n, n] as [string, number] : ["b", 0] as [string, number]; return p[0] + p[1]; } note(f_ae2(1, true), f_ae2(1, false));
check("ae2", "a11 b0|");

function f_ae3(n: number, c: boolean) { const p: [string, number] = c ? ["a" + n, n] : ["b", 0]; return p[0] + p[1]; } note(f_ae3(1, true), f_ae3(1, false));
check("ae3", "a11 b0|");

function f_ae4(n: number, c: boolean) { const p = c ? { s: "a" + n, n } : { s: "b", n: 0 }; return p.s + p.n; } note(f_ae4(1, true), f_ae4(1, false));
check("ae4", "a11 b0|");

function f_ae5(n: number, c: boolean) { const p = c ? ["a" + n, n] as const : ["b" + n, n] as const; return p[0] + p[1]; } note(f_ae5(1, true), f_ae5(1, false));
check("ae5", "a11 b11|");

function f_ae6(n: number, c: boolean) { const z = ["z" + n, n] as const; const p = c ? ["a" + n, n] as const : z; return p[0] + p[1]; } note(f_ae6(1, true), f_ae6(1, false));
check("ae6", "a11 z11|");

function f_ae7(n: number, c?: readonly [string, number]) { const p = c ?? ["a" + n, n] as const; return p[0] + p[1]; } note(f_ae7(1), f_ae7(1, ["z", 2]));
check("ae7", "a11 z2|");

function f_ae8(n: number, c: boolean) { let p = ["q" + n, 0] as [string, number]; if (c) p = ["a" + n, n]; return p[0] + p[1]; } note(f_ae8(1, true), f_ae8(1, false));
check("ae8", "a11 q10|");

function f_ae10(n: number, c: boolean) { const p = c ? { s: "a" + n, n } as const : { s: "b", n: 0 } as const; return p.s + p.n; } note(f_ae10(1, true), f_ae10(1, false));
check("ae10", "a11 b0|");

function f_ae11(n: number, c: boolean) { const p = c ? [1, "a" + n] as const : [2, "b" + n] as const; return p[1] + p[0]; } note(f_ae11(1, true), f_ae11(1, false));
check("ae11", "a11 b12|");

function f_ae12(n: number) { const l = [["a" + n, { s: "x" + n }]] as const; const k = l[0]; return k[0] + k[1].s; } note(f_ae12(1));
check("ae12", "a1x1|");

function f_ag1() { const item = { v: 3 }; const [key, value] = ["k" + 1, item]; note(key, value.v); } f_ag1();
check("ag1", "k1 3|");

function f_ag2() { const item = { v: 3 }; const [key, value] = ["k" + 1, item] as const; note(key, value.v); } f_ag2();
check("ag2", "k1 3|");

function f_ag3() { const item = { v: 3 }; const [key, value] = ["k" + 1, item] as const; note(key, value.v, item.v); } f_ag3();
check("ag3", "k1 3 3|");

function f_ag4() { const item = { v: 3 }; const [key, value] = ["k" + 1, item]; note(key, value.v, item.v); } f_ag4();
check("ag4", "k1 3 3|");

function f_ag6() { const [a] = ["x" + 1, { v: 3 }]; note(a); } f_ag6();
check("ag6", "x1|");

function f_ag7() { const a = { v: 1 }, b = { v: 2 }; const [x, y] = [b, a]; note(x.v, y.v); } f_ag7();
check("ag7", "2 1|");

function f_ag8() { let s = "a" + 1, t = "b" + 1; const [x, y] = [t, s]; s = "c"; note(x, y, s, t); } f_ag8();
check("ag8", "b1 a1 c b1|");

function mk_ag9(n: number) { return { v: n, s: "s" + n }; } function f_ag9() { const [p, [q, r]] = [mk_ag9(1), ["q" + 1, mk_ag9(2)]]; note(p.s, q, r.s); } f_ag9();
check("ag9", "s1 q1 s2|");

function mk_ag10(n: number) { return { v: n, s: "s" + n }; } function f_ag10() { const [p, q = mk_ag10(5)] = [mk_ag10(1)]; note(p.s, q.s); } f_ag10();
check("ag10", "s1 s5|");

function mk_ag11(n: number) { return { v: n, s: "s" + n }; } function f_ag11() { let t = 0; for (let i = 0; i < 3; i++) { const [p, k] = [mk_ag11(i), i]; t += p.v + k; } note(t); } f_ag11();
check("ag11", "6|");

function f_ag13() { const a = [1, 2]; const [x, y] = [a, "s" + 1]; note(x.length, y, a.length); } f_ag13();
check("ag13", "2 s1 2|");

function f_ag14() { const [{ v, s }, t] = [{ v: 1, s: "s" + 1 }, "t"]; note(v, s, t); } f_ag14();
check("ag14", "1 s1 t|");

function f_ag15() { let [x, y] = ["x" + 1, 2]; x = x + "!"; y++; const g = () => x + y; note(g()); } f_ag15();
check("ag15", "x1!3|");

function f_ag16() { const m: [string, number] = ["a" + 1, 5]; const [k, n] = m; note(k, n, m[0], m[1], m.length); const [o] = m; note(o); } f_ag16();
check("ag16", "a1 5 a1 5 2|a1|");

function f_ag17(c: boolean) { const m = ["a", 5] as const; const [k, n] = m; const [p, q] = c ? m : m; note(k, n, p, q, m[0]); } f_ag17(true);
check("ag17", "a 5 a 5 a|");

print("done.");
