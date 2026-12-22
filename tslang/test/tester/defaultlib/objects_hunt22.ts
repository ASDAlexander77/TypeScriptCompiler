// Hunt 22, objects, records and callbacks (#2312-#2328)

// a literal's method given `this` as its interface (#2312)
interface V { num(n: number): string; add(a: C, b: C): string }
class C { constructor(private n: number) {} go(v: V): string { return v.num(this.n); } }
const show: V = { num: n => String(n), add(a, b) { return a.go(this) + "+" + b.go(this); } };

// a record of classes (#2314)
class A { hi() { return "A"; } }
class B extends A { hi() { return "B"; } }

// a record of functions with rest parameters (#2316)
interface Shape { kind: string; area(): number }
const make: Record<string, (...a: number[]) => Shape> = {
    circle: r => ({ kind: "circle", area: () => 3 * r * r }),
    rect: (w, h) => ({ kind: "rect", area() { return w * h; } })
};

// a write through an assertion to number of an integer field (#2315)
function writesThroughAssertions() {
    const b = { c: [1, { d: 3 }] };
    (b.c[1] as { d: number }).d = 8;
    const c = [{ d: 3 }, { e: "x" }];
    const y = c[0] as { d: number };
    y.d = 9;
    const o = { d: 3 };
    (o as { d: number }).d = 1.5;
    console.log(JSON.stringify(b), JSON.stringify(c), o);
}

// a function of a wider union given as a callback (#2325, #2327)
const kindOf = (v: number | string | null | undefined | (() => void) | object): string =>
    typeof v === "function" ? "fn" : v === null ? "null" : typeof v;
type Sh = { k: "c"; r: number } | { k: "s"; w: number };
const area = (s: Sh) => s.k === "c" ? s.r : s.w;

// the rest of an interface with methods (#2326)
interface Animal { name: string; speak?(): string }
interface Full { name: string; legs: number; walk(): string }

// a literal holding literals given for a generic type that names itself (#2328)
type Tree<T> = { v: T; l?: Tree<T>; r?: Tree<T> };
interface Node1<T> { v: T; kids: Node1<T>[] }
function* walk<T>(t?: Tree<T>): Generator<T> { if (!t) return; yield* walk(t.l); yield t.v; yield* walk(t.r); }
function count<T>(n: Node1<T>): number { let c = 1; for (const k of n.kids) c += count(k); return c; }

function main() {
    console.log(show.add(new C(1), new C(2)));
    const reg: Record<string, new () => A> = { a: A, b: B };
    console.log(new reg.b().hi(), new reg["a"]().hi());
    const reg2: { [k: string]: typeof A } = { a: A };
    reg2["b"] = B;
    console.log(new reg2["b"]().hi());
    console.log(make.circle(2).area(), make["rect"](2, 3).area());
    writesThroughAssertions();
    console.log([5.5, "s", null, undefined, () => {}, {}].map(kindOf));
    console.log([{ k: "c" as const, r: 1 }, { k: "s" as const, w: 2 }].map(area));
    const animals: Animal[] = [{ name: "cat", speak() { return this.name; } }];
    const { name, ...others } = animals[0];
    console.log(name, typeof others.speak);
    const full: Full = { name: "dog", legs: 4, walk: () => "walks" };
    const { name: dog, ...more } = full;
    console.log(dog, more.legs, more.walk());
    console.log([...walk({ v: 2, l: { v: 1 }, r: { v: 3 } })], [...walk({ v: "b", l: { v: "a" } })]);
    console.log([...walk({ v: 2, l: { v: 1.5 } })], count({ v: 1, kids: [{ v: 2, kids: [] }, { v: 3, kids: [] }] }));
    console.log("done.");
}
main();
