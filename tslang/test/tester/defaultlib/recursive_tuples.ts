// a type alias naming itself in a tuple (#2223)
type Ast = number | [string, Ast, Ast];
function evaluate(x: Ast): number {
    if (typeof x === "number") return x;
    const a = evaluate(x[1]);
    const b = evaluate(x[2]);
    return x[0] === "+" ? a + b : a * b;
}
const sum: Ast = ["+", 1, ["*", 2, 3]];
console.log(evaluate(sum), evaluate(7));
console.log(sum);
console.log(JSON.stringify(sum));
console.log(String(sum), `${sum}`);

// deeper than console.log goes
const deep: Ast = ["+", 1, ["*", 2, ["-", 3, ["/", 4, ["%", 5, 6]]]]];
console.log(deep);

// one that ends with null, taken apart in the step of a `for`
type List = null | [number, List];
const list: List = [1, [2, [3, null]]];
let digits = 0;
for (let p: List = list; p !== null; p = p[1]) digits = digits * 10 + p[0];
console.log(digits);

// an array in the tuple
type Call = number | [string, Call[]];
const call: Call = ["f", [1, ["g", [2, 3]]]];
function count(c: Call): number { return typeof c === "number" ? 1 : c[1].map(count).reduce((a, b) => a + b, 0); }
console.log(count(call));

// the step of a `for` runs where the condition held, of any union
for (let v: string | number = "abc"; typeof v === "string"; v = v.length) console.log(v);
type Pair = null | [number, string];
for (let p: Pair = [1, "a"]; p !== null; p = p[0] > 2 ? null : [p[0] + 1, "b"]) console.log(p[0], p[1]);
console.log("done.");
