// a throw inside a try, and what the function holds there (#2979)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

let z_sw1 = 0; function f_sw1(i: number) { const s = "s" + i; const a = [s]; try { if (i % 2 == 0) throw s; } finally { z_sw1++; } return a.length + s.length; } for (let w_sw1 = 0; w_sw1 < 200; w_sw1++) { try { z_sw1 += f_sw1(w_sw1); } catch (e) { z_sw1 += (e + "").length; } } note(z_sw1);
check("sw1", "890|");

let z_sw2 = 0; function f_sw2(i: number) { const s = "s" + i; const a = [s]; try { if (i % 2 == 0) throw 1; if (i % 3 == 0) throw s + "x"; z_sw2 += s.length; } finally { z_sw2 += a[0].length; } return a.length + s.length; } for (let w_sw2 = 0; w_sw2 < 200; w_sw2++) { try { z_sw2 += f_sw2(w_sw2); } catch (e) { z_sw2 += (e + "").length; } } note(z_sw2);
check("sw2", "1003|");

let z_sw4 = 0; function f_sw4(i: number) { for (let k = 0; k < 4; k++) { const s = "k" + (i + k); try { if (k == i % 5) throw "t" + k; z_sw4 += s.length; } catch (e) { z_sw4 += (e + s).length; continue; } finally { z_sw4++; } z_sw4 += s.length; } return z_sw4; } for (let w_sw4 = 0; w_sw4 < 100; w_sw4++) f_sw4(w_sw4); note(z_sw4);
check("sw4", "2670|");

let z_sw5 = 0; function g_sw5(s: string) { if (s.length % 2 == 0) throw "g" + s; return s + "g"; } function f_sw5(i: number) { const s = "s" + i; try { const t = g_sw5(s); if (i % 3 == 0) throw t; z_sw5 += t.length; } finally { try { if (i % 5 == 0) throw s + "in"; } catch (e) { z_sw5 += (e + s).length; } } return s + "."; } for (let w_sw5 = 0; w_sw5 < 200; w_sw5++) { try { z_sw5 += f_sw5(w_sw5).length; } catch (e) { z_sw5 += (e + "").length; } } note(z_sw5);
check("sw5", "1150|");

let z_sw6 = 0; const kept_sw6: string[][] = []; function f_sw6(i: number) { const a = ["a" + i, "b" + i]; try { if (i % 2 == 0) throw "x" + i; kept_sw6.push(a); } finally { z_sw6++; } } for (let w_sw6 = 0; w_sw6 < 200; w_sw6++) { try { f_sw6(w_sw6); } catch (e) { z_sw6 += (e + "").length; } } note(z_sw6, kept_sw6.length, kept_sw6[3][1]);
check("sw6", "545 100 b7|");

let z_sw7 = 0; function f_sw7(i: number) { let s = "s" + i; if (i % 3 == 0) s = s + "long"; const t = s + "t"; try { switch (i % 4) { case 0: throw "c0" + s; case 1: throw 5; case 2: z_sw7 += t.length; break; default: z_sw7++; } } finally { z_sw7 += s.length; } return t; } for (let w_sw7 = 0; w_sw7 < 200; w_sw7++) { try { z_sw7 += f_sw7(w_sw7).length; } catch (e) { z_sw7 += (e + "").length; } } note(z_sw7);
check("sw7", "1448|");

let z_sw8 = 0; function f_sw8(i: number) { const s = "s" + i; const u = s + "u"; try { try { if (i % 2 == 0) throw "in" + u; } finally { z_sw8++; } } catch (e) { z_sw8 += (e + "").length; } return s + u; } for (let w_sw8 = 0; w_sw8 < 200; w_sw8++) z_sw8 += f_sw8(w_sw8).length; note(z_sw8);
check("sw8", "1580|");

let z_sw9 = 0; function* g(i: number) { const s = "s" + i; try { yield s; if (i % 2 == 0) throw "g" + s; yield s + "2"; } finally { z_sw9 += s.length; } } for (let w_sw9 = 0; w_sw9 < 200; w_sw9++) { try { for (const x of g(w_sw9)) z_sw9 += x.length; } catch (e) { z_sw9 += (e + "").length; } } note(z_sw9);
check("sw9", "2270|");

print("done.");
