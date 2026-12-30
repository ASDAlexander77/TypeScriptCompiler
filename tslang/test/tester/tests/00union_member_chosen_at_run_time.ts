// A field of two values, given by a variable (#2749)
let got = "";
function put(text: string) { got += text + ";"; }

type E = { k: "num"; v: number } | { k: "add" | "mul"; l: number };
function ev(e: E): number { if (e.k === "num") return e.v; return e.k === "add" ? e.l : -e.l; }
function made(mul: boolean): number { const op: "add" | "mul" = mul ? "mul" : "add"; const e: E = { k: op, l: 9 }; return ev(e); }
put(`${made(true)} ${made(false)}`);
assert(got == "-9 9;", got);
print("done.");
