// #2138, #2151, #2153-#2155
type Nested = (number | Nested)[];
const depth = (n: Nested): number => 1 + Math.max(0, ...n.map(x => typeof x === "number" ? 0 : depth(x)));
const text = (x: number | undefined) => { if (!x) return "none"; return x.toFixed(); };

function main() {
    // an `as const` object, and an array, frozen (#2138)
    const f = Object.freeze({ A: 1, B: "x" } as const);
    assert(Object.isFrozen(f), "as const object");
    assert(f.A == 1 && f.B == "x", "its fields");
    const g = Object.freeze([1, 2]);
    assert(Object.isFrozen(g), "array");
    assert(g.length == 2 && g[1] == 2, "its elements");
    const h = [1, 2];
    assert(!Object.isFrozen(h), "an array not frozen");

    // Object.fromEntries read as an object type (#2151)
    const o = { a: 1, b: 2 };
    const p = Object.fromEntries(Object.entries(o)) as { a: number; b: number };
    assert(p.a + p.b == 3, "fromEntries as an object type");

    // String(x) of null among two or more types (#2153)
    const a: (number | string | null)[] = [1, "a", null];
    assert(a.map(x => String(x)).join() == "1,a,null", "String(x)");
    assert(a.map(String).join() == "1,a,null", "String as a callback");

    // an array type that holds itself (#2154)
    const n: Nested = [1, [2, [3]]];
    assert(n.length == 2, "length");
    assert(depth(n) == 3, "depth");

    // integers and undefined given to a callback of `number | undefined` (#2155)
    assert([0, undefined, 2].map(text).join() == "none,none,2", "map");
    print("done.");
}
