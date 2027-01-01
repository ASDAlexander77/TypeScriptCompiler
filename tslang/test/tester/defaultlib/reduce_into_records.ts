// reduce into a dictionary of items with a field of several types (#3050), a member read straight from a call of an overloaded
// function (#3052), and a text missing from split (#3049)
type Item = { c: string; r: "a" | "b" };
type Mixed = { c: string; v: string | number };

function groupBy<T, K extends PropertyKey>(key: (item: T) => K) {
  return (items: readonly T[]) =>
    items.reduce((groups, item) => {
      (groups[key(item)] ||= []).push(item);
      return groups;
    }, {} as Record<K, T[]>);
}

function pipe<A, B>(a: A, f: (a: A) => B): B;
function pipe<A, B, C>(a: A, f: (a: A) => B, g: (b: B) => C): C;
function pipe<A, B, C, D>(a: A, f: (a: A) => B, g: (b: B) => C, h: (c: C) => D): D;
function pipe(value: unknown, ...fns: ((x: any) => unknown)[]): unknown {
  return fns.reduce((acc, fn) => fn(acc), value);
}

const items: Item[] = [{ c: "x", r: "a" }, { c: "y", r: "b" }, { c: "x", r: "b" }];
const mixed: Mixed[] = [{ c: "p", v: 1.5 }, { c: "p", v: "q" }];

console.log(Object.keys(groupBy((i: Item) => i.c)(items)).join(), groupBy((i: Item) => i.r)(items)["b"].length);
console.log(groupBy((m: Mixed) => m.c)(mixed)["p"].map((m) => m.v).join());
console.log(items.reduce((g, i) => { g[i.c] = (g[i.c] ?? 0) + 1; return g; }, {} as Record<string, number>)["x"]);
const onlyX = (list: Item[]) => list.filter((i) => i.c === "x");
console.log(pipe(items, onlyX, groupBy((i: Item) => i.r))["b"][0].c);

console.log(pipe(5, String).padStart(4, "0"), pipe(5, (x) => "q" + x).repeat(2));
console.log(pipe("5", Number).toFixed(1), pipe(5, (x: number) => x + 1, String).split("").length);
console.log(pipe([1, 2], (l) => l.map((x) => "a" + x)).join("-"), (pipe(5, String)).padStart(3, "*"));
for (const text of ["1", "2"]) console.log(pipe(text, (t) => t + "!", (t) => t + "?").padEnd(5, "."));

const money = (v: string, symbol = "$") => symbol + Number(v).toFixed(2);
for (const spec of ["3", "4:E"]) {
  const [value, unit] = spec.split(":");
  console.log(money(value, unit), unit ?? "none", JSON.stringify({ value, unit }));
}
console.log("done.");
