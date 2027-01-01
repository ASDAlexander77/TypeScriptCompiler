// ...those -mm=own refuses: what a test says of a name or a field, and the members of a union made of it (#2990, #2991, #2998)
type V_t1a6 = string | V_t1a6[] | { [key: string]: V_t1a6 };
function look_t1a6(c: V_t1a6): V_t1a6 | undefined { let cur: V_t1a6 | undefined = c; if (typeof cur !== "object" || Array.isArray(cur)) return undefined; return cur["a"]; }
console.log(look_t1a6({ a: "x" }));
console.log("--");
type I_t1a9 = { op: "push"; v: number } | { op: "load" | "store"; n: string } | { op: "halt" };
const f_t1a9 = (line: string): I_t1a9 => { const [op, arg] = line.split(" "); switch (op) { case "load": case "store": return { op, n: arg }; default: return { op: "halt" }; } };
console.log(JSON.stringify(f_t1a9("load x")));
console.log("--");
type I_t1c2 = { op: "load" | "store"; n: string } | { op: "halt" };
function f_t1c2(line: string): I_t1c2 { return { op: line as "load" | "store", n: line }; }
console.log(JSON.stringify(f_t1c2("load")));
console.log("--");
type I_t1c3 = { op: "load" | "store"; n: string } | { op: "halt" };
function f_t1c3(op: "load" | "store"): I_t1c3 { return { op, n: op }; }
console.log(JSON.stringify(f_t1c3("load")));
console.log("--");
type I_t1c4 = { op: "load"; n: string } | { op: "halt" };
function f_t1c4(op: "load"): I_t1c4 { return { op, n: op }; }
console.log(JSON.stringify(f_t1c4("load")));
console.log("--");
type I_t1c5 = { op: "load" | "store"; n: string } | { op: "halt" };
function f_t1c5(op: "load"): I_t1c5 { return { op, n: op }; }
console.log(JSON.stringify(f_t1c5("load")));
console.log("--");
type I_t1c6 = { op: "a" | "b" | "c"; n: string } | { op: "halt" };
function f_t1c6(op: "a" | "b"): I_t1c6 { return { op, n: op }; }
console.log(JSON.stringify(f_t1c6("b")));
console.log("--");
type I_t1c7 = { op: "a" | "b"; n: string } | { op: "c"; n: string };
function f_t1c7(op: "a" | "b" | "c"): I_t1c7 { return op === "c" ? { op, n: op } : { op, n: op }; }
console.log(JSON.stringify(f_t1c7("b")));
console.log("--");
console.log("done.");
