// what a test says of a name or a field, and the members of a union made of it (#2990, #2991, #2998)
let got = "";
function note(...a: any[]) { let s = ""; for (const x of a) s += (s == "" ? "" : " ") + x; got += s + "|"; }
function check(name: string, want: string) { if (got != want) print(name, "got", got, "want", want); assert(got == want, name); got = ""; }

const P_t1a1 = ["a", "b"] as const; for (const p of P_t1a1) note(p);
check("t1a1", "a|b|");

type L_t1a2 = "a" | "b"; const P_t1a2 = ["a", "b"] as const; function f_t1a2(p: L_t1a2) { note(p + "!"); } for (const p of P_t1a2) f_t1a2(p);
check("t1a2", "a!|b!|");

type L_t1a8 = "a" | "b"; const P_t1a8: readonly L_t1a8[] = ["a", "b"]; function f_t1a8(p: L_t1a8) { note(p + "!"); } for (const p of P_t1a8) f_t1a8(p);
check("t1a8", "a!|b!|");

type Tok_t1e1 = { kind: "num"; value: number } | { kind: "op"; value: "+" | "*" }; const ops_t1e1 = { "+": { p: 1 }, "*": { p: 2 } };
function g_t1e1(top: Tok_t1e1 | undefined) { if (top?.kind === "op") { return ops_t1e1[top.value].p; } return 0; }
note(g_t1e1({ kind: "op", value: "+" }), g_t1e1(undefined));
check("t1e1", "1 0|");

type Tok_t1e2 = { kind: "num"; value: number } | { kind: "op"; value: "+" | "*" }; const ops_t1e2 = { "+": { p: 1 }, "*": { p: 2 } };
function g_t1e2(top: Tok_t1e2 | undefined) { if (top && top.kind === "op") { return ops_t1e2[top.value].p; } return 0; }
note(g_t1e2({ kind: "op", value: "+" }), g_t1e2(undefined));
check("t1e2", "1 0|");

const ops_t1e3 = { "+": { p: 1 }, "*": { p: 2 } };
function g_t1e3(k?: "+" | "*") { return k ? ops_t1e3[k].p : 0; } function h_t1e3(o?: { k: "+" | "*" }) { return ops_t1e3[o!.k].p; } function m_t1e3(o?: { k: "+" | "*" }) { return ops_t1e3[o?.k ?? "*"].p; }
note(g_t1e3("*"), g_t1e3(), h_t1e3({ k: "+" }), m_t1e3());
check("t1e3", "2 0 1 2|");

type Tok_t1e4 = { kind: "num"; value: number } | { kind: "op"; value: "+" | "*" }; const ops_t1e4 = { "+": { p: 1 }, "*": { p: 2 } };
function g_t1e4(top: Tok_t1e4 | undefined) { if (top?.kind !== "op") return 0; return ops_t1e4[top.value].p; }
function h_t1e4(top: Tok_t1e4 | undefined) { return top?.kind === "num" ? top.value + 1 : top ? ops_t1e4[top.value].p : -1; }
note(g_t1e4({ kind: "op", value: "+" }), g_t1e4(undefined), h_t1e4({ kind: "num", value: 1.5 }), h_t1e4({ kind: "op", value: "*" }), h_t1e4(undefined));
check("t1e4", "1 0 2.5 2 -1|");

print("done.");
