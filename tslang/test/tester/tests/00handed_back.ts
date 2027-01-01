// what a call hands back of what it was given, kept: an array, an object (#2978)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function srt_sq1(l: string[]) { return l; } const t_sq1 = srt_sq1(["b", "a"]); for (const x_sq1 of t_sq1) note(x_sq1);
check("sq1", "b|a|");

function id_sq2(l: number[]) { l.push(9); return l; } const a_sq2 = [1, 2]; const t_sq2 = id_sq2(a_sq2); for (const x_sq2 of t_sq2) note(x_sq2);
check("sq2", "1|2|9|");

class C_sq3 { n = 1; add() { this.n++; return this; } } const c_sq3 = new C_sq3().add().add(); function f_sq3() { return c_sq3.n; } note(f_sq3());
check("sq3", "3|");

class C_sq4 { n = 1; add() { this.n++; return this; } } const a_sq4 = new C_sq4(); const c_sq4 = a_sq4.add(); function f_sq4() { return c_sq4.n + a_sq4.n; } note(f_sq4());
check("sq4", "4|");

function id_sq5(l: number[]) { l.push(9); return l; } function f_sq5() { const a = [1, 2]; const t = id_sq5(a); return t; } note(f_sq5().length);
check("sq5", "3|");

function id_sq6(l: number[]) { l.push(9); return l; } function f_sq6() { const t = id_sq6([1, 2]); return t; } note(f_sq6().length);
check("sq6", "3|");

function id_sq7(l: number[]) { l.push(9); return l; } const o_sq7 = { l: id_sq7([1, 2]) }; note(o_sq7.l.length);
check("sq7", "3|");

function id_sq9(l: number[]) { l.push(9); return l; } let g_sq9: number[] = []; function h_sq9() { g_sq9 = id_sq9([1, 2]); } h_sq9(); h_sq9(); note(g_sq9.length);
check("sq9", "3|");

function id_sr1(l: string[]) { l.push("z" + l.length); return l; } function f_sr1(i: number) { const a = ["p" + i]; const t = id_sr1(a); return t; } let n_sr1 = 0; for (let w_sr1 = 0; w_sr1 < 500; w_sr1++) { const r = f_sr1(w_sr1); n_sr1 += r.length + r[1].length; } note(n_sr1);
check("sr1", "2000|");

function id_sr2(l: string[]) { return l; } let g_sr2: string[] = []; function h_sr2(i: number) { const a = ["p" + i, "q" + i]; g_sr2 = id_sr2(a); a.push("r"); } for (let w_sr2 = 0; w_sr2 < 300; w_sr2++) h_sr2(w_sr2); note(g_sr2.length, g_sr2[0], g_sr2[2]);
check("sr2", "3 p299 r|");

class C_sr3 { s: string; constructor(i: number) { this.s = "c" + i; } me() { return this; } } function f_sr3(i: number) { const a = new C_sr3(i); const b = a.me(); return b; } let n_sr3 = 0; for (let w_sr3 = 0; w_sr3 < 300; w_sr3++) n_sr3 += f_sr3(w_sr3).s.length; note(n_sr3);
check("sr3", "1090|");

function id_sr5(l: string[]) { return l; } function f_sr5(i: number) { let a = ["a" + i]; const t = id_sr5(a); a = ["b" + i]; return t; } let s_sr5 = ""; for (let w_sr5 = 0; w_sr5 < 300; w_sr5++) s_sr5 = f_sr5(w_sr5)[0]; note(s_sr5);
check("sr5", "a299|");

function id_sr6(l: string[]) { return l; } function f_sr6(i: number) { const a = ["a" + i]; if (i % 2 == 0) return id_sr6(a); const t = id_sr6(a); t.push("x"); return t; } let n_sr6 = 0; for (let w_sr6 = 0; w_sr6 < 300; w_sr6++) n_sr6 += f_sr6(w_sr6).length; note(n_sr6);
check("sr6", "450|");

function id_sr7(l: string[]) { return l; } const all_sr7: string[][] = []; function f_sr7(i: number) { const a = ["a" + i]; all_sr7.push(id_sr7(a)); return a.length; } let n_sr7 = 0; for (let w_sr7 = 0; w_sr7 < 50; w_sr7++) n_sr7 += f_sr7(w_sr7); note(n_sr7, all_sr7.length, all_sr7[49][0]);
check("sr7", "50 50 a49|");

function id_sr8(l: string[]) { return l; } function f_sr8(i: number) { const a = ["a" + i]; const t = id_sr8(a); if (i % 3 == 0) throw "e" + t[0]; return t; } let n_sr8 = 0; for (let w_sr8 = 0; w_sr8 < 300; w_sr8++) { try { n_sr8 += f_sr8(w_sr8)[0].length; } catch (e) { n_sr8 += 100; } } note(n_sr8);
check("sr8", "10728|");

function id_sr10(l: string[]) { return l; } const a_sr10 = ["x" + 1, "y" + 2]; const t_sr10 = id_sr10(a_sr10); const u_sr10 = id_sr10(t_sr10); function r_sr10() { return a_sr10[0] + t_sr10[1] + u_sr10.length; } note(r_sr10());
check("sr10", "x1y22|");

function id_sr11(l: string[]) { return l; } class H_sr11 { l: string[] = []; put(i: number) { const a = ["h" + i]; this.l = id_sr11(a); return this.l.length; } } const h_sr11 = new H_sr11(); let n_sr11 = 0; for (let w_sr11 = 0; w_sr11 < 300; w_sr11++) n_sr11 += h_sr11.put(w_sr11); note(n_sr11, h_sr11.l[0]);
check("sr11", "300 h299|");

function id_sr13(l: string[]) { return l; } const fs_sr13: (() => string)[] = []; function f_sr13(i: number) { const a = ["a" + i]; const t = id_sr13(a); fs_sr13.push(() => t[0]); } for (let w_sr13 = 0; w_sr13 < 20; w_sr13++) f_sr13(w_sr13); let s_sr13 = ""; for (const g_sr13 of fs_sr13) s_sr13 += g_sr13(); note(s_sr13.length);
check("sr13", "50|");

function id_su1(l: string[]) { return l; } let a_su1 = ["x" + 1]; const t_su1 = id_su1(a_su1); a_su1 = ["y" + 2]; note(t_su1[0], a_su1[0]);
check("su1", "x1 y2|");

function id_su2(l: string[]) { return l; } let a_su2 = ["x" + 1]; function re_su2() { a_su2 = ["n" + 3]; } const t_su2 = id_su2(a_su2); re_su2(); note(t_su2[0], a_su2[0]); re_su2(); note(t_su2.length);
check("su2", "x1 n3|1|");

class C_su4 { s: string; constructor(s: string) { this.s = s; } me() { return this; } } let c_su4 = new C_su4("a" + 1); const d_su4 = c_su4.me(); c_su4 = new C_su4("b" + 2); note(d_su4.s, c_su4.s);
check("su4", "a1 b2|");

function id_su5(l: string[]) { return l; } const a_su5 = ["x" + 1]; const t_su5 = id_su5(a_su5); t_su5.push("q"); a_su5.push("r"); function show_su5() { return a_su5.length + t_su5.length + t_su5[2]; } note(show_su5());
check("su5", "6r|");

function id_su6(l: string[]) { return l; } const o_su6 = { l: ["x" + 1] }; const t_su6 = id_su6(o_su6.l); o_su6.l = ["y" + 2]; note(t_su6[0], o_su6.l[0]);
check("su6", "x1 y2|");

function id_su7(l: string[]) { return l; } const all_su7 = [["x" + 1], ["y" + 2]]; const t_su7 = id_su7(all_su7[0]); all_su7[0] = ["z" + 3]; note(t_su7[0], all_su7[0][0]); all_su7.pop(); note(all_su7.length);
check("su7", "x1 z3|1|");

function id_sv1(l: string[]) { return l; } const all_sv1 = [["x" + 1], ["y" + 2]]; const t_sv1 = id_sv1(all_sv1[0]); all_sv1[0] = ["z" + 3]; all_sv1.pop(); note(t_sv1[0]);
check("sv1", "x1|");

function id_sv2(l: string[]) { return l; } function f_sv2() { const all = [["x" + 1], ["y" + 2]]; const t = id_sv2(all[0]); all[0] = ["z" + 3]; note(t[0], all[0][0]); all.pop(); note(all.length); } f_sv2();
check("sv2", "x1 z3|1|");

function id_sv3(l: string[]) { return l; } function f_sv3() { const all = [["x" + 1], ["y" + 2]]; const t = id_sv3(all[0]); all[0] = ["z" + 3]; return t[0]; } note(f_sv3());
check("sv3", "x1|");

function id_sv4(l: string[]) { return l; } function f_sv4() { const o = { l: ["x" + 1] }; const t = id_sv4(o.l); o.l = ["y" + 2]; return t[0] + o.l[0]; } note(f_sv4());
check("sv4", "x1y2|");

function f_sv5() { const all = [["x" + 1], ["y" + 2]]; const t = all[0]; all[0] = ["z" + 3]; return t[0]; } note(f_sv5());
check("sv5", "x1|");

function id_sv6(l: string[]) { return l; } function re_sv6(a: string[][]) { a[0] = ["r" + 1]; } function f_sv6() { const all = [["x" + 1], ["y" + 2]]; const t = id_sv6(all[0]); re_sv6(all); return t[0]; } note(f_sv6());
check("sv6", "x1|");

function id_sv7(l: string[]) { return l; } const a_sv7 = ["x" + 1]; const t_sv7 = id_sv7(a_sv7); try { if (a_sv7.length > 0) throw "e" + 1; } catch (e) { note(e, t_sv7[0]); } note(t_sv7.length);
check("sv7", "e1 x1|1|");

function id_sv9(l: string[]) { return l; } function f_sv9(i: number) { const a = ["x" + i]; const t = id_sv9(a); try { if (i % 2 == 0) throw "e" + t[0]; } finally { t.push("f"); } return t; } let n_sv9 = 0; for (let w_sv9 = 0; w_sv9 < 200; w_sv9++) { try { n_sv9 += f_sv9(w_sv9).length; } catch (e) { n_sv9 += 10; } } note(n_sv9);
check("sv9", "1200|");

class Item_sx1 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx1(os: Item_sx1[]) { try { let z = os[0].same(); const a = z[0]; z = os[1].m; return a + z[1]; } catch (e) { return 0; } } note(f_sx1([new Item_sx1(1), new Item_sx1(2)]));
check("sx1", "15|");

class Item_sx2 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx2(os: Item_sx2[]) { let z = os[0].same(); const a = z[0]; z = os[1].m; return a + z[1]; } note(f_sx2([new Item_sx2(1), new Item_sx2(2)]));
check("sx2", "15|");

class Item_sx3 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx3(os: Item_sx3[]) { try { const c = os[0].same(); const d = c; return d[0]; } catch (e) { return 0; } } note(f_sx3([new Item_sx3(1), new Item_sx3(2)]));
check("sx3", "7|");

class Item_sx4 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx4(os: Item_sx4[]) { const c = os[0].same(); const d = c; return d[0]; } note(f_sx4([new Item_sx4(1), new Item_sx4(2)]));
check("sx4", "7|");

class Item_sx5 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx5(os: Item_sx5[]) { try { const y = os[0].m; const x = y; const c = os[0].same(); const d = c; return d[0] + x[1]; } catch (e) { return 0; } } note(f_sx5([new Item_sx5(1), new Item_sx5(2)]));
check("sx5", "15|");

class Item_sx7 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx7(os: Item_sx7[]) { let z = os[0].same(); const a = z[0]; try { z = os[1].m; } catch (e) { return 0; } os[1].m = [3, 4]; return a + z[1]; } note(f_sx7([new Item_sx7(1), new Item_sx7(2)]));
check("sx7", "15|");

class Item_sx8 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function id_sx8(l: string[]) { return l; } function f_sx8(os: Item_sx8[]) { const a = ["q" + os.length]; const t = id_sx8(a); try { const c = os[0].same(); const d = c; if (d[0] > 100) throw 1; } catch (e) { return ["e"]; } return t; } note(f_sx8([new Item_sx8(1), new Item_sx8(2)])[0]);
check("sx8", "q2|");

class Item_sx9 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function id_sx9(l: string[]) { return l; } function f_sx9(os: Item_sx9[]) { const a = ["q" + os.length]; const t = id_sx9(a); const c = os[0].same(); const d = c; if (d[0] > 100) return ["e"]; return t; } note(f_sx9([new Item_sx9(1), new Item_sx9(2)])[0]);
check("sx9", "q2|");

class Item_sx10 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function id_sx10(l: string[]) { return l; } function f_sx10(os: Item_sx10[]) { const a = ["q" + os.length]; const t = id_sx10(a); try { const y = os[0].m; const x = y; const s = "s" + x[0]; const r = s; if (r.length > 100) throw r; } finally { a.push("z"); } return t; } note(f_sx10([new Item_sx10(1), new Item_sx10(2)]).length);
check("sx10", "2|");

print("done.");
