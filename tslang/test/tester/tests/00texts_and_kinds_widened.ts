// arrays of a few texts, alone, in arrays and in fields, given as arrays of strings (#2769, #2774), and an array of
// numbers and texts as one of a wider union (#2777).
type Row = { k: string, n: number };
function made<T>(n: number, f: (i: number) => T): T[] { const r: T[] = []; for (let i = 0; i < n; i++) r.push(f(i)); return r; }
function all(rows: string[][]): string { let s = ""; for (const r of rows) { for (const c of r) s += c; s += "/"; } return s; }
function keys(rows: Row[]): string { let s = ""; for (const r of rows) s += r.k + r.n; return s; }

const grid = made(3, y => made(3, x => x === y ? "#" : "."));
const texts: string[][] = grid;
assert(all(texts) == "#../.#./..#/");
assert(all(grid) == "#../.#./..#/");
assert(all([["a", "b"], ["c"]]) == "ab/c/");

const rows = made(2, i => ({ k: i ? "x" : "y", n: i }));
assert(keys(rows) == "y0x1");
const given: Row[] = rows;
assert(given[1].k == "x" && given[1].n == 1);

const mixed = [1, "b"];
const wide: (string | number)[] = mixed;
const wider: (string | number | null)[] = mixed;
const also: (string | number | boolean)[] = mixed;
assert(wide.length == 2 && wide[0] === 1 && wide[1] === "b");
assert(wider.length == 2 && wider[0] === 1 && wider[1] === "b");
assert(also.length == 2 && also[0] === 1 && also[1] === "b");
wide.push(2.5);
assert(wide.length == 3 && wide[2] === 2.5);

const chosen = made(3, i => i > 0 ? i + 1 : "s");
const out: (string | number)[] = chosen;
assert(out[0] === "s" && out[1] === 2 && out[2] === 3);
print("done.");
