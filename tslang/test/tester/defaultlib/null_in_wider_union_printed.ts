// A null held as `T | null`, given to a wider union and printed (#2779), and top-level try/finally with errors (#2768)
type O = { a: number, b?: string };
const g = (o: O | null) => o && { a: 7, b: o.b };
console.log(g(null));
console.log(g({ a: 1, b: "t" }));

function objects(x: O | null) { const y: O | string | null = x; console.log(y); console.log(`${y === null}`); }
objects(null); objects({ a: 1, b: "s" });
function lists(x: number[] | null) { const y: number[] | string | null = x; console.log(y); console.log([y, "e"]); }
lists(null); lists([1, 2]);
function numbers(x: number[] | null) { const y: number[] | number | null = x; console.log(y); }
numbers(null); numbers([3]);

let steps = "";
try { steps += "1"; throw new Error("e" + steps); } catch (e) { steps += (e as Error).message; } finally { const f = "f" + steps.length; steps += f; }
console.log(steps);
const said = (e: Error) => { console.log(e.message); };
said(new Error("s" + steps.length));
console.log("done.");
