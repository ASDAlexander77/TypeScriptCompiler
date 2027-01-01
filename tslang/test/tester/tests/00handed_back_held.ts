// ...those -mm=own refuses: what a call hands back of what it was given, kept: an array, an object (#2978)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function id_sq8(l: number[]) { l.push(9); return l; } const a_sq8 = [1]; const o_sq8 = { l: id_sq8(a_sq8) }; note(o_sq8.l.length);
check("sq8", "2|");

class C_sr4 { s: string; constructor(i: number) { this.s = "c" + i; } me() { return this; } } class B_sr4 { c: C_sr4; constructor(c: C_sr4) { this.c = c; } } function f_sr4(i: number) { const a = new C_sr4(i); const b = new B_sr4(a.me()); return b.c.s + a.s; } let n_sr4 = 0; for (let w_sr4 = 0; w_sr4 < 300; w_sr4++) n_sr4 += f_sr4(w_sr4).length; note(n_sr4);
check("sr4", "2180|");

function pick_sr12(a: string[], b: string[], c: boolean) { return c ? a : b; } function f_sr12(i: number) { const a = ["a" + i], b = ["b" + i]; const t = pick_sr12(a, b, i % 2 == 0); return t; } let n_sr12 = 0; for (let w_sr12 = 0; w_sr12 < 300; w_sr12++) n_sr12 += f_sr12(w_sr12)[0].length; note(n_sr12);
check("sr12", "1090|");

function id_sr14(l: string[]) { return l; } function f_sr14(i: number) { let t: string[] = ["z"]; for (let k = 0; k < 3; k++) { const a = ["a" + k]; t = id_sr14(a); } return t; } let n_sr14 = 0; for (let w_sr14 = 0; w_sr14 < 300; w_sr14++) n_sr14 += f_sr14(w_sr14)[0].length; note(n_sr14);
check("sr14", "600|");

function id_su3(l: string[]) { return l; } let a_su3 = ["x" + 1]; let t_su3 = id_su3(a_su3); function swap_su3() { const k = id_su3(t_su3); t_su3 = a_su3; a_su3 = ["s" + k.length]; } for (let i_su3 = 0; i_su3 < 100; i_su3++) swap_su3(); note(t_su3[0], a_su3[0]);
check("su3", "s1 s1|");

function id_sv8(l: string[]) { return l; } function f_sv8(i: number) { const a = ["x" + i]; try { const t = id_sv8(a); if (i % 2 == 0) throw "e" + t[0]; return t; } catch (e) { return [e + ""]; } finally { a.push("f"); } } let n_sv8 = 0; for (let w_sv8 = 0; w_sv8 < 200; w_sv8++) n_sv8 += f_sv8(w_sv8)[0].length; note(n_sv8);
check("sv8", "790|");

class Item_sx6 { v: number; m: number[] = [7, 8]; constructor(v: number) { this.v = v; } same() { return this.m; } } function f_sx6(os: Item_sx6[]) { try { let z = os[0].same(); const a = z[0]; z = os[1].same(); return a + z[1]; } catch (e) { return 0; } } note(f_sx6([new Item_sx6(1), new Item_sx6(2)]));
check("sx6", "15|");

print("done.");
