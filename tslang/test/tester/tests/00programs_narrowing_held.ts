// ...those -mm=own refuses: what a test says of a name or a field, and the members of a union made of it (#2990, #2991, #2998)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

class A_t1e5 { k = "a" as const; x = 1; } class B_t1e5 { k = "b" as const; y = "s"; }
interface P_t1e5 { k: "p"; n: number } interface Q_t1e5 { k: "q"; s: string }
function f_t1e5(v: A_t1e5 | B_t1e5 | undefined) { if (v?.k === "a") return v.x; return -1; }
function g_t1e5(v: P_t1e5 | Q_t1e5 | undefined) { if (v?.k === "q") return v.s; return "none"; }
function h_t1e5(v: P_t1e5 | Q_t1e5 | null) { return v?.k === "p" ? v.n : 0; }
note(f_t1e5(new A_t1e5()), f_t1e5(new B_t1e5()), f_t1e5(undefined), g_t1e5({ k: "q", s: "z" }), g_t1e5({ k: "p", n: 1 }), g_t1e5(undefined), h_t1e5(null), h_t1e5({ k: "p", n: 2.5 }));
check("t1e5", "1 -1 -1 z none none 0 2.5|");

print("done.");
