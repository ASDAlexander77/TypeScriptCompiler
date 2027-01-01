// ...those -mm=own refuses: text taken apart by its characters through unions, any and patterns, and held for its loop (#2966, #2967)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const x_ua5: any = "hé"; let s_ua5 = ""; for (const c_ua5 of x_ua5) s_ua5 += c_ua5 + "|"; note(s_ua5);
check("ua5", "h|é||");

class P_ua21 { t = "éôx"; v: string | string[] = ["a", "b"]; go() { let r = ""; for (const c of this.t) { r += c; this.t = "q"; } for (const c of this.v) { r += c; this.v = "zzzz"; } for (const c of this.v) { r += c; this.v = ["k"]; } return r + this.t; } } note(new P_ua21().go());
check("ua21", "éôxabzzzzq|");

function f_ua22(s: string) { let r = ""; for (const c of s) { if (c == "a") s = s + "a"; r += c; } return r + s.length; } note(f_ua22("aba")); function g_ua22(v: any) { let r = ""; for (const c of v) { v = null; r += c; } return r; } note(g_ua22("éô" as any), g_ua22([1, 2] as any));
check("ua22", "aba5|éô 12|");

print("done.");
