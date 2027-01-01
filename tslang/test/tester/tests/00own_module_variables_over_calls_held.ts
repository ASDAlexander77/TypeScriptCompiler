// ...those -mm=own refuses: a module variable no function writes stays over a call of a function value (#2944, #2947)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

let s_or16 = "a"; const fs_or16 = [(t: string) => t + "!"]; for (const f_or16 of fs_or16) s_or16 = f_or16(s_or16); note(s_or16);
check("or16", "a!|");

const mk_oc6 = (s: string) => () => s + "!"; const p_oc6 = mk_oc6("a"); const t_oc6 = p_oc6(); note(t_oc6, p_oc6());
check("oc6", "a! a!|");

const mk_oc7 = (s: string) => () => () => s + "!"; const p_oc7 = mk_oc7("a"); note(p_oc7()());
check("oc7", "a!|");

let mk_oc8 = (s: string) => () => () => s + "!"; let p_oc8 = mk_oc8("a"); note(p_oc8()()); p_oc8 = mk_oc8("b"); note(p_oc8()());
check("oc8", "a!|b!|");

print("done.");
