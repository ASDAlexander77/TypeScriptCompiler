// a tuple given where a readonly array is asked for: an array of its elements (#2975)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function g_ra1(l: readonly string[]) { return l.length; } const t_ra1: [string, string] = ["a", "b"]; note(g_ra1(t_ra1));
check("ra1", "2|");

function f_ra2(): [number, number] { return [1, 2]; } const xs_ra2: readonly number[] = f_ra2(); note(xs_ra2.length, xs_ra2[1]);
check("ra2", "2 2|");

function s_ra4(l: ReadonlyArray<number>) { let r = 0; for (const x of l) r += x; return r; } const t_ra4: [number, number] = [3, 4]; note(s_ra4(t_ra4));
check("ra4", "7|");

class C_ra5 { sum(l: readonly number[]) { let r = 0; for (const x of l) r += x; return r; } constructor(l: readonly number[]) { note(l.length); } } const t_ra5: [number, number] = [3, 4]; const c_ra5 = new C_ra5(t_ra5); note(c_ra5.sum(t_ra5));
check("ra5", "2|7|");

const s_ra6 = (l: readonly number[]) => l[0] + l[1]; const t_ra6: [number, number] = [3, 4]; note(s_ra6(t_ra6));
check("ra6", "7|");

interface I_ra7 { join(l: readonly string[]): string; } const o_ra7: I_ra7 = { join(l: readonly string[]) { let s = ""; for (const x of l) s += x; return s; } }; const t_ra7: [string, string] = ["a", "b"]; note(o_ra7.join(t_ra7));
check("ra7", "ab|");

function g_ra8(l?: readonly string[]) { return l ? l.length : 0; } const t_ra8: [string, string] = ["a", "b"]; note(g_ra8(t_ra8), g_ra8());
check("ra8", "2 0|");

function g_ra9<T>(l: readonly T[]) { return l[l.length - 1]; } const t_ra9: [number, number] = [5, 6]; note(g_ra9(t_ra9));
check("ra9", "6|");

function f_ra10(t: [number, number]): readonly number[] { return t; } note(f_ra10([7, 8]).length);
check("ra10", "2|");

const t_ra11: [number, string] = [1, "a"]; function g_ra11(l: readonly (number | string)[]) { return l.length; } note(g_ra11(t_ra11));
check("ra11", "2|");

const t_ra12: [number, number] = [1, 2]; let xs_ra12: readonly number[] = [9]; xs_ra12 = t_ra12; note(xs_ra12.length);
check("ra12", "2|");

class D_ra13 { l: readonly number[]; constructor(t: [number, number]) { this.l = t; } } note(new D_ra13([1, 2]).l.length);
check("ra13", "2|");

function g_ra15(l: readonly number[] | undefined) { return l ? l[1] : -1; } const t_ra15: [number, number] = [1, 2]; note(g_ra15(t_ra15));
check("ra15", "2|");

type L_ra16 = readonly number[]; function g_ra16(l: L_ra16) { return l[1]; } const t_ra16: [number, number] = [1, 2]; note(g_ra16(t_ra16));
check("ra16", "2|");

const a_ra17 = [4, 5]; const t_ra17: [number, number] = [1, 2]; function g_ra17(...ls: (readonly number[])[]) { let n = 0; for (const l of ls) n += l.length; return n; } note(g_ra17(a_ra17, t_ra17));
check("ra17", "4|");

const t_ra18: [number, number] = [1, 2]; function g_ra18(l: number[]) { l.push(1); return l.length; } note(g_ra18([...t_ra18]), t_ra18.length);
check("ra18", "3 2|");

class A_rb1 { l: readonly string[]; constructor(l: readonly string[]) { this.l = l; } } class B_rb1 extends A_rb1 { constructor(t: [string, string]) { super(t); } } note(new B_rb1(["a" + 1, "b"]).l[0]);
check("rb1", "a1|");

class S_rb2 { static n(l: readonly string[]) { return l[0] + l[1]; } } function f_rb2(i: number) { const t: [string, string] = ["a" + i, "b"]; return S_rb2.n(t) + t[0]; } note(f_rb2(1));
check("rb2", "a1ba1|");

namespace N_rb3 { export function g(l: readonly string[]) { return l.length; } } const t_rb3: [string, string] = ["a", "b"]; note(N_rb3.g(t_rb3));
check("rb3", "2|");

class Box_rb6<T> { l: readonly T[]; constructor(l: readonly T[]) { this.l = l; } last() { return this.l[this.l.length - 1]; } } const t_rb6: [number, number] = [1, 2]; const b_rb6 = new Box_rb6(t_rb6); note(b_rb6.last()); const c_rb6 = new Box_rb6<number>(t_rb6); note(c_rb6.last());
check("rb6", "2|2|");

function g_rb7(l: readonly string[]) { return l.length; } function f_rb7(i: number) { const t: [string, string] = ["a" + i, "b"]; const h = () => g_rb7(t); return h() + h(); } note(f_rb7(1));
check("rb7", "4|");

type F_rb8 = (l: readonly number[]) => number; const g_rb8: F_rb8 = (l) => l[0]; const t_rb8: [number, number] = [5, 6]; note(g_rb8(t_rb8));
check("rb8", "5|");

function g_rb10(l: readonly string[] = ["q"]) { return l[0]; } const t_rb10: [string, string] = ["a", "b"]; note(g_rb10(t_rb10), g_rb10());
check("rb10", "a q|");

function g_rb11(n: number, l: readonly number[]) { return n + l[0]; } const t_rb11: [number, number] = [5, 6]; note(g_rb11(1, t_rb11)); function h_rb11<T>(x: T, l: readonly number[]) { return l[1]; } note(h_rb11("a", t_rb11));
check("rb11", "6|6|");

const f_rb12 = (t: [string, string]): readonly string[] => t; note(f_rb12(["a" + 2, "b"])[0]);
check("rb12", "a2|");

function f_rb13(c: boolean, t: [string, string]): readonly string[] { if (c) return ["z"]; return t; } note(f_rb13(true, ["a", "b"])[0], f_rb13(false, ["a" + 1, "b"])[0]);
check("rb13", "z a1|");

let t_rb14: [number, number] = [1, 2]; function g_rb14(l: readonly number[]) { t_rb14[0] = 9; return l[0]; } note(g_rb14([...t_rb14]), t_rb14[0]);
check("rb14", "1 9|");

function g_rb15(ls: readonly (readonly number[])[]) { return ls.length; } const t_rb15: [number, number] = [1, 2]; note(g_rb15([t_rb15, t_rb15]));
check("rb15", "2|");

function g_rb18(l: readonly boolean[]) { return l.length; } const t_rb18: [boolean, boolean] = [true, false]; let n_rb18 = 0; for (let i_rb18 = 0; i_rb18 < 3; i_rb18++) n_rb18 += g_rb18(t_rb18); note(n_rb18);
check("rb18", "6|");

const t_rb19: [string, string] = ["a", "b"]; function g_rb19(...l: readonly string[]) { return l.length; } note(g_rb19(...t_rb19), g_rb19("x"));
check("rb19", "2 1|");

function g_rb20(l: readonly number[] | null) { return l ? l.length : -1; } const o_rb20 = { t: [1, 2] as [number, number] }; note(g_rb20(o_rb20.t), g_rb20(null));
check("rb20", "2 -1|");

print("done.");
