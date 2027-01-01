// a function giving a number, put where one giving an integer was, keeps its fraction (#2946)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function f_fr1() { let g = () => 1; const k = 2.5; g = () => k; note(g()); } f_fr1();
check("fr1", "2.5|");

let g_fr2 = () => 1; function set_fr2(k: number) { g_fr2 = () => k; } set_fr2(2.5); note(g_fr2());
check("fr2", "2.5|");

function f_fr3(k: number) { const fs = [() => 1]; fs.push(() => k); note(fs[1]()); } f_fr3(2.5);
check("fr3", "2.5|");

function f_fr4(k: number) { const o = { g: () => 1 }; o.g = () => k; note(o.g()); } f_fr4(2.5);
check("fr4", "2.5|");

class C_fr5 { g = () => 1; } function f_fr5(k: number) { const o = new C_fr5(); o.g = () => k; note(o.g()); } f_fr5(2.5);
check("fr5", "2.5|");

function one_fr6() { return 1; } function f_fr6(k: number) { let g = one_fr6; g = () => k; note(g()); } f_fr6(2.5);
check("fr6", "2.5|");

function f_fr7(k: number, g = () => 1) { return g(); } note(f_fr7(1, () => 2.5), f_fr7(1));
check("fr7", "2.5 1|");

function f_fr8(k: number) { const fs = [[() => 1]]; fs.push([() => k]); note(fs[1][0]()); } f_fr8(2.5);
check("fr8", "2.5|");

const o_fr9 = { g: () => 1 }; function set_fr9(k: number) { o_fr9.g = () => k; } set_fr9(2.5); note(o_fr9.g());
check("fr9", "2.5|");

function one_fr10() { return 1; } let g_fr10 = one_fr10; function set_fr10(k: number) { g_fr10 = () => k; } set_fr10(2); note(g_fr10());
check("fr10", "2|");

function f_fr11(k: number) { let g = () => { if (k > 9) return 1; return 2; }; g = () => k / 2; return g(); } note(f_fr11(5));
check("fr11", "2.5|");

function f_fr12(k: number, xs: number[]) { let g = () => xs.length; const a = g(); g = () => k; return a + g(); } note(f_fr12(2.5, [1, 2]));
check("fr12", "4.5|");

function f_fr14(h: () => number) { let g = () => 3; const t = [1, 2, 3, 4]; return t[g()]; } note(f_fr14(() => 2.5));
check("fr14", "4|");

class C_fr15 { static g = () => 1; fs = [() => 1]; } function f_fr15(k: number) { C_fr15.g = () => k; const c = new C_fr15(); c.fs.push(() => k); return C_fr15.g() + c.fs[1](); } note(f_fr15(2.5));
check("fr15", "5|");

function f_fr18(k: number) { const one = () => 1; let g = one; g = () => k; return g() + one(); } note(f_fr18(2.5));
check("fr18", "3.5|");

function f_fr19(k: number) { let g = () => () => 1; g = () => () => k; return g()(); } note(f_fr19(2.5));
check("fr19", "2.5|");

function f_fr20(k: number) { const o = { g: (a: number) => 1, n: 1 }; const t = [o, { g: (a: number) => a * k, n: 2 }]; return t[1].g(3); } note(f_fr20(2.5));
check("fr20", "7.5|");

function f_fr21(k: number) { const t = [() => 1, () => k]; return t[1]() + t[0](); } note(f_fr21(2.5));
check("fr21", "3.5|");

function f_fr22(k: number, c: boolean) { const g = c ? () => 1 : () => k; return g(); } note(f_fr22(2.5, false));
check("fr22", "2.5|");

function one_fr23(a: number, b: string) { return 1; } class C_fr23 { g = one_fr23; } let m_fr23 = one_fr23; function f_fr23(k: number) { let g = one_fr23; g = (a: number, b: string) => a * k; const c = new C_fr23(); c.g = (a: number, b: string) => a + k; m_fr23 = (a: number, b: string) => a - k; return g(3, "") + c.g(1, "") + m_fr23(1, "") + one_fr23(1, ""); } note(f_fr23(2.5));
check("fr23", "10.5|");

function one_fr24() { return 1; } function f_fr24() { let g = one_fr24; const t = [1, 2, 3]; const a = t[g()]; g = () => 2; return a + t[g()]; } note(f_fr24());
check("fr24", "5|");

// (an argument gives what its parameter says: this one, whose own result is a `number`, did not compile)
function gcd_fr25(a: number, b: number): number { return b ? gcd_fr25(b, a % b) : a; } function fold_fr25<T, V = T>(this: T[], f: (s: V, x: T, i: number, all: T[]) => V, initial?: V): V { let s: V = initial === undefined ? <V>this[0] : initial; for (let i = initial === undefined ? 1 : 0; i < this.length; i++) s = f(s, this[i], i, this); return s; } let calls_fr25 = 0; note([12, 18, 24].fold_fr25((a, b) => gcd_fr25(a, b)), [12, 18, 24].fold_fr25((a, b) => { calls_fr25++; return gcd_fr25(a, b); }), calls_fr25);
check("fr25", "6 6 2|");

print("done.");
