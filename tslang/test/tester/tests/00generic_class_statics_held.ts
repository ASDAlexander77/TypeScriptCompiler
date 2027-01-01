// ...those -mm=own refuses: the static fields and blocks of a generic class: once, where the class is (#2961, #2968)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const log_ub10: string[] = []; function t_ub10(s: string) { log_ub10.push(s); return s; } t_ub10("1"); class F_ub10<T> { static x = t_ub10("2"); v?: T; } t_ub10("3"); function late_ub10() { return new F_ub10<number>(); } late_ub10(); note(F_ub10.x, log_ub10.length); for (const l_ub10 of log_ub10) note(l_ub10);
check("ub10", "2 3|1|2|3|");

print("done.");
