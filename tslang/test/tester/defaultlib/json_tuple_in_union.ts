// JSON.parse's array as the tuple of a union no other member of which is an array (#2677)
const v = JSON.parse('["x",1]') as number | [string, number];
if (typeof v !== "number") console.log(v[0], v[1]);
const n = JSON.parse('5') as number | [string, number];
console.log(typeof n === "number" ? n : "tuple");
const s = JSON.parse('[3,true]') as string | null | [number, boolean];
if (s !== null && typeof s !== "string") console.log(s[0], s[1]);
const a = JSON.parse('[1,2]') as string | number[];
console.log(typeof a === "string" ? a : a[1]);
const rows = JSON.parse('[["a",1],7,["b",2]]') as (number | [string, number])[];
for (const row of rows) console.log(typeof row === "number" ? "n" + row : row[0] + row[1]);
console.log("done.");
