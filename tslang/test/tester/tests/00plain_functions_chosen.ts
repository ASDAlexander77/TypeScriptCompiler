// plain functions in the variables of a file that exports (#2955)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function inc_uc1(x: number) { return x + 1; } function neg_uc1(x: number) { return 3 - x; } let cur_uc1 = inc_uc1; export function pick_uc1(i: number) { cur_uc1 = i == 0 ? inc_uc1 : neg_uc1; } pick_uc1(1); note(cur_uc1(5)); pick_uc1(0); note(cur_uc1(5));
check("uc1", "-2|6|");

function inc_uc2(x: number) { return x + 1; } function neg_uc2(x: number) { return 3 - x; } let cur_uc2 = inc_uc2; export function pick_uc2(i: number) { if (i == 0) cur_uc2 = inc_uc2; else cur_uc2 = neg_uc2; } pick_uc2(1); note(cur_uc2(5)); pick_uc2(0); note(cur_uc2(5));
check("uc2", "-2|6|");

function inc_uc4(x: number) { return x + 1; } export let g_uc4 = inc_uc4; export function get_uc4(c: boolean) { const h = c ? inc_uc4 : g_uc4; return h(1); } note(get_uc4(true), get_uc4(false));
check("uc4", "2 2|");

class A_uc5 { f = (x: number) => x; on(c: boolean) { this.f = c ? inc_uc5 : neg_uc5; return this.f(4); } } function inc_uc5(x: number) { return x + 1; } function neg_uc5(x: number) { return -x; } export const a_uc5 = new A_uc5(); note(a_uc5.on(true), a_uc5.on(false));
check("uc5", "5 -4|");

function inc_uc6(x: number) { return x + 1; } function neg_uc6(x: number) { return -x; } export function table_uc6(k: string) { switch (k) { case "i": return inc_uc6; default: return neg_uc6; } } let h_uc6 = table_uc6("i"); note(h_uc6(1)); h_uc6 = table_uc6("n"); note(h_uc6(1));
check("uc6", "2|-1|");

function inc_uc7(x: number) { return x + 1; } let cur_uc7: ((x: number) => number) | null = null; export function set_uc7(c: boolean) { cur_uc7 = c ? inc_uc7 : null; } set_uc7(true); note(cur_uc7!(1)); set_uc7(false); note(cur_uc7 === null);
check("uc7", "2|true|");

print("done.");
