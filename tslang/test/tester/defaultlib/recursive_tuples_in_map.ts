// tuples that hold themselves, kept in a Map and an array, and with named elements (#2223)
type Ast = number | [string, Ast, Ast];
const kept = new Map<string, Ast>();
kept.set("a", ["+", 1, 2]);
kept.set("b", 3);
const got = kept.get("a");
if (got !== undefined && typeof got !== "number") console.log(got[0], got[1], got[2]);
console.log(kept);
const all: Ast[] = [1, ["*", 2, ["+", 3, 4]]];
console.log(all, String(all[1]));
function swap(x: Ast): Ast { return typeof x === "number" ? x : [x[0], swap(x[2]), swap(x[1])]; }
console.log(JSON.stringify(swap(all[1])));

// elements with names
type Named = number | [op: string, left: Named, right: Named];
const named: Named = ["-", 5, 6];
if (typeof named !== "number") console.log(named[0], named[1], named[2]);

// a list made in a loop
type List = null | [number, List];
let list: List = null;
for (const n of [3, 2, 1]) list = [n, list];
let digits = 0;
for (let p: List = list; p !== null; p = p[1]) digits = digits * 10 + p[0];
console.log(digits, JSON.stringify(list));

// made and given back many times: what is inside is given back once
function churn(): number {
    let total = 0;
    for (let i = 0; i < 2000; i++) {
        const some: Ast[] = [1, ["*" + i, 2, ["+" + i, 3, 4]]];
        const other = swap(some[1]);
        if (typeof other !== "number") total += other[0].length;
        let chain: List = null;
        for (const n of [3, 2, 1]) chain = [n, chain];
        for (let p: List = chain; p !== null; p = p[1]) total += p[0];
    }
    return total;
}
console.log(churn());
console.log("done.");
