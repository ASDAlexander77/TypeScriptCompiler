// ...those -mm=own refuses: a tuple given where a readonly array is asked for: an array of its elements (#2975)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const ps_ra14: [string, number][] = [["a", 1], ["b", 2]]; function g_ra14(l: readonly (string | number)[]) { return l.length; } let n_ra14 = 0; for (const p_ra14 of ps_ra14) n_ra14 += g_ra14(p_ra14); note(n_ra14);
check("ra14", "4|");

class P_rb4 { n = 0; constructor(n: number) { this.n = n; } } function s_rb4(l: readonly P_rb4[]) { let r = 0; for (const p of l) r += p.n; return r; } const t_rb4: [P_rb4, P_rb4] = [new P_rb4(1), new P_rb4(2)]; note(s_rb4(t_rb4), t_rb4[0].n);
check("rb4", "3 1|");

function f_rb5(i: number): [string, string] { return ["x" + i, "y" + i]; } function g_rb5(l: readonly string[]) { return l[1]; } note(g_rb5(f_rb5(3)), g_rb5(f_rb5(4)));
check("rb5", "y3 y4|");

interface O_rb9 { l: readonly number[]; } function g_rb9(o: O_rb9) { return o.l.length; } const t_rb9: [number, number] = [5, 6]; note(g_rb9({ l: t_rb9 }));
check("rb9", "2|");

function pick_rb16<T>(l: readonly T[], i: number): T { return l[i]; } const t_rb16: [string, string] = ["a" + 1, "b"]; const r_rb16 = pick_rb16(t_rb16, 0); note(r_rb16, pick_rb16(t_rb16, 1).length);
check("rb16", "a1 1|");

class Q_rb17 { private xs: readonly string[] = []; set(t: [string, string]) { this.xs = t; } get() { return this.xs[0]; } } const q_rb17 = new Q_rb17(); q_rb17.set(["m" + 1, "n"]); note(q_rb17.get());
check("rb17", "m1|");

const ps_rb21: [string, number][] = [["a", 1], ["b", 2]]; function g_rb21(l: (string | number)[]) { return l.length; } let n_rb21 = 0; for (const p_rb21 of ps_rb21) n_rb21 += g_rb21([...p_rb21]); note(n_rb21);
check("rb21", "4|");

print("done.");
