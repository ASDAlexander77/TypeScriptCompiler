// functions that capture nothing, in places of an inferred type: no closure is put into one here, and -mm=own takes them as plain functions (#2945)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

function inc_oi1(x: number) { return x + 1; } function neg_oi1(x: number) { return 3 - x; } let cur_oi1 = inc_oi1; function pick_oi1(i: number) { cur_oi1 = i == 0 ? (inc_oi1) : neg_oi1; } pick_oi1(1); note(cur_oi1(1));
check("oi1", "2|");

function inc_oi3(x: number) { return x + 1; } function neg_oi3(x: number) { return 3 - x; } const fs_oi3 = [inc_oi3, neg_oi3]; let cur_oi3 = inc_oi3; function pick_oi3(i: number) { cur_oi3 = fs_oi3[i]; } pick_oi3(1); note(cur_oi3(1));
check("oi3", "2|");

function inc_oi5(x: number) { return x + 1; } function neg_oi5(x: number) { return 3 - x; } function f_oi5(i: number) { const fs = [inc_oi5, neg_oi5]; const g = fs[i]; fs[0] = g; return fs[0](1) + g(1); } note(f_oi5(1));
check("oi5", "4|");

function inc_oi6(x: number) { return x + 1; } function neg_oi6(x: number) { return 3 - x; } function choose_oi6(i: number) { return i == 0 ? (inc_oi6) : neg_oi6; } let cur_oi6 = choose_oi6(0); cur_oi6 = choose_oi6(1); note(cur_oi6(1));
check("oi6", "2|");

function inc_oi7(x: number) { return x + 1; } function neg_oi7(x: number) { return 3 - x; } let cur_oi7 = inc_oi7; function swap_oi7() { const o_oi7 = cur_oi7; cur_oi7 = neg_oi7; return o_oi7; } const o_oi7 = swap_oi7(); note(o_oi7(1), cur_oi7(1));
check("oi7", "2 2|");

function inc_oi8(x: number) { return x + 1; } let a_oi8 = inc_oi8; let b_oi8 = a_oi8; function f_oi8() { b_oi8 = a_oi8; return b_oi8(1); } note(f_oi8(), a_oi8(1));
check("oi8", "2 2|");

function inc_oi9(x: number) { return x + 1; } function neg_oi9(x: number) { return 3 - x; } function f_oi9(i: number) { let g = inc_oi9; if (i == 1) g = neg_oi9; const h = g; return h(1) + g(1); } note(f_oi9(1));
check("oi9", "4|");

function inc_oi11(x: number) { return x + 1; } function neg_oi11(x: number) { return 3 - x; } let cur_oi11 = inc_oi11; function pick_oi11(i: number) { switch (i) { case 0: cur_oi11 = inc_oi11; break; default: cur_oi11 = neg_oi11; } } pick_oi11(1); note(cur_oi11(1));
check("oi11", "2|");

function inc_oi13(x: number) { return x + 1; } let cur_oi13 = inc_oi13; function get_oi13() { return cur_oi13; } function f_oi13() { const g = get_oi13(); return g(1); } note(f_oi13());
check("oi13", "2|");

function inc_oi15(x: number) { return x + 1; } function neg_oi15(x: number) { return 3 - x; } const fs_oi15 = [inc_oi15, neg_oi15]; function f_oi15() { const gs = [fs_oi15[0], fs_oi15[1]]; fs_oi15[0] = fs_oi15[1]; return gs[0](1) + fs_oi15[0](1); } note(f_oi15());
check("oi15", "4|");

print("done.");
