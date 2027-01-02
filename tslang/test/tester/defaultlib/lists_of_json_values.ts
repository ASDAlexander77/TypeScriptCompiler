// lists and dictionaries read out of a type that names itself, in callbacks (#3055, #3056)
type Expr = number | string | Expr[];
type J = null | number | boolean | string | J[] | { [k: string]: J };

const e: Expr = ["a", "b"];
console.log((e as string[]).join(), ([1, 2.5] as Expr as number[]).map((x) => x + 1).join());
const rows: J = [["a", "b"], ["c"]];
console.log((rows as string[][]).map((r) => r.join("")).join("|"));
const parsed: J = JSON.parse('{"names":["x","y"],"sizes":[1,2,3]}');
const o = parsed as { [k: string]: J };
console.log((o["names"] as string[]).join("+"), (o["sizes"] as number[]).reduce((a, b) => a + b, 0));
const saved = new Map<string, Expr>([["p", ["x", "y"]]]);
console.log((saved.get("p") as string[]).length);

const list: J[] = [{ a: 1 }, { a: 2 }];
console.log([list[0]].map((x) => (x as { [k: string]: J })["a"]).join());
console.log((list as { [k: string]: J }[]).map((x) => x["a"]).join());
console.log(list.map((x) => Object.keys(x as { [k: string]: J }).join()).join());

// a small Lisp
function run(x: Expr, env: Map<string, number>): number {
  if (typeof x === "number") return x;
  if (typeof x === "string") return env.get(x) ?? 0;
  const [head, ...rest] = x;
  if (head === "let") {
    const names = rest[0] as string[];
    const inner = new Map(env);
    names.forEach((name, i) => inner.set(name, run((rest[1] as Expr[])[i], env)));
    return run(rest[2], inner);
  }
  const args = rest.map((a) => run(a, env));
  return head === "+" ? args.reduce((a, b) => a + b, 0) : args.reduce((a, b) => a * b, 1);
}
console.log(run(["let", ["x", "y"], [2, ["+", 1, 2]], ["*", "x", "y", 1.5]], new Map<string, number>()));
console.log("done.");
