// `any`, mapped types and inferred types that differed from Node (hunt 16).
interface List { v: number; next?: List }
type Expr = { k: "num"; v: number } | { k: "bin"; op: "+" | "*"; l: Expr; r: Expr } | { k: "neg"; e: Expr };
interface Left { r?: Right; n: number }
interface Right { l?: Left; m: number }
type T = { q: number; w?: string };
interface I { n: number; f(): number }
class C { v = 1; get() { return this.v; } }

function asList(x: any) { return <List>x; }
function asExpr(x: any) { return <Expr>x; }
function asLeft(x: any) { return <Left>x; }
function set(o: Partial<T>) { o.q = 7; }

function main() {
    // #2178: an any given as an object type with an optional field the object has not got
    const xs: any[] = [{ v: "b" }, { v: "c", c: 1 }];
    for (const i of xs) { const x = i as { v: string; c?: number }; console.log(x.v, x.c); }

    // #2185: a type that holds itself, in an any and as JSON
    const list: List = { v: 1, next: { v: 2 } };
    const a: any = list;
    console.log(a.v, asList(a).next!.v);
    console.log(JSON.stringify(list));
    const e: Expr = { k: "bin", op: "+", l: { k: "num", v: 2 }, r: { k: "neg", e: { k: "num", v: 3 } } };
    console.log(JSON.stringify(e));
    const n: any = { k: "num", v: 3 };
    console.log(asExpr(n).k);
    const left: Left = { n: 1, r: { l: { n: 3 }, m: 2 } };
    console.log(JSON.stringify(left), asLeft(left).r!.l!.n);

    // #2191
    console.log(Object.prototype.toString.call([]), Object.prototype.toString.call("a"), Object.prototype.toString.call(null));
    console.log(Array.prototype.slice.call([1, 2, 3], 1));

    // #2180: the literals a callback returns are strings
    const g = Array.from({ length: 2 }, (_, x) => x % 2 ? "#" : ".");
    g[0] = "@";
    console.log(g);
    const h = [1, 2].map(x => x > 1 ? "a" : "b");
    h.push("c");
    console.log(h);
    const kept: ("a" | "b")[] = [1, 2].map(x => x > 1 ? "a" : "b");
    console.log(kept);

    // #2179: an array of closures given as one of a function type
    const fs: (() => number)[] = [1, 2].map(n => () => n * 2);
    console.log(fs[1]());

    // #2190: a reducer whose returns are a number and an integer
    const red = (s: { c: number }, n: number) => { if (n > 0) return { ...s, c: s.c + n }; return { ...s, c: 0 }; };
    console.log([1, 0, 2].reduce(red, { c: 1 }));

    // #2197: mapped types are references, as other object types
    const b: { q: number } = { q: 1.5 };
    const same: Readonly<{ q: number }> = b;
    b.q = 3;
    console.log(same.q);
    const p: Partial<T> = {};
    const q = p;
    q.q = 1;
    console.log(p.q);
    set(p);
    console.log(p.q);
    const k: Pick<T, "q"> = { q: 1 };
    const k2 = k;
    k2.q = 5;
    console.log(k.q);
    const om: Omit<T, "w"> = { q: 1 };
    const om2 = om;
    om2.q = 3;
    console.log(om.q);
    const rec: Record<"x" | "y", number> = { x: 1, y: 2 };
    const rec2 = rec;
    rec2.x = 8;
    console.log(rec.x);
    const c: Readonly<C> = new C();
    console.log(c.get());
    const o: I = { n: 3, f() { return 4; } };
    const ro: Readonly<I> = o;
    o.n = 5;
    console.log(ro.n, ro.f());

    // #2199: an `any` holding rows of strings or numbers cast to an array of tuples
    const rows: any = [["a", "b"], ["c", "d"]];
    for (const [k, v] of <[string, string][]>rows) console.log(k, v);
    const points: any = [[1.5, 2]];
    console.log(<[number, number][]>points);

    // #2183: what setTimeout gives its function
    setTimeout((s: string, n: number) => { console.log(s, n); console.log("done."); }, 1, "x", 2);
}
