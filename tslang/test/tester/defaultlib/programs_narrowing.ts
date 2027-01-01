// what a test says of a name or a field, and the members of a union made of it (#2990, #2991, #2998)
const P_t1a3 = ["a", "b"] as const; console.log(P_t1a3[1], P_t1a3.length, P_t1a3.join("-")); P_t1a3.forEach((x) => console.log(x)); console.log(P_t1a3.map((x) => x + "1").join(), P_t1a3.includes("a"), P_t1a3.indexOf("b"));
console.log("--");
type I_t1a4 = { op: "push"; v: number } | { op: "halt" };
const f_t1a4 = (op: string, v: number): I_t1a4 => { switch (op) { case "push": return { op, v }; default: return { op: "halt" }; } };
console.log(JSON.stringify(f_t1a4("push", 1)));
console.log("--");
type I_t1a5 = { op: "push"; v: number } | { op: "halt" };
function f_t1a5(op: string, v: number): I_t1a5 { if (op === "push") { return { op, v }; } return { op: "halt" }; }
console.log(JSON.stringify(f_t1a5("push", 1)));
console.log("--");
type V_t1a7 = string | V_t1a7[] | { [key: string]: V_t1a7 };
function look_t1a7(cur: V_t1a7 | undefined): V_t1a7 | undefined { if (typeof cur !== "object") return undefined; if (Array.isArray(cur)) return undefined; return cur["a"]; }
console.log(look_t1a7({ a: "x" }));
console.log("--");
const f_t1b1 = (line: string): string => { const [op, arg] = line.split(" "); return op + arg; };
console.log(f_t1b1("load x"));
console.log("--");
const f_t1b2 = (line: string): string => { const [op, arg] = line.split(" "); switch (op) { case "load": case "store": return op + arg; default: return "h"; } };
console.log(f_t1b2("load x"));
console.log("--");
type I_t1b3 = { op: "load" | "store"; n: string } | { op: "halt" };
function f_t1b3(line: string): I_t1b3 { const [op, arg] = line.split(" "); if (op === "load") { return { op, n: arg }; } return { op: "halt" }; }
console.log(JSON.stringify(f_t1b3("load x")));
console.log("--");
type I_t1c1 = { op: "load" | "store"; n: string } | { op: "halt" };
function f_t1c1(line: string): I_t1c1 { return { op: "load", n: line }; }
console.log(JSON.stringify(f_t1c1("load x")));
console.log("--");
type I_t1d1 = { op: "push" | "pop"; v: number } | { op: "halt" };
function f_t1d1(op: string, v: number): I_t1d1 { if (op === "push") { return { op, v }; } return { op: "halt" }; }
console.log(JSON.stringify(f_t1d1("push", 1)));
console.log("--");
console.log("done.");
