// Small things of everyday programs that were refused or gave another result (hunt 21), in every memory model.
type Leaf = { n: number };

// #2286: a method of an array's or a string's length
function lengths() {
    const xs = [1, 2, 3];
    console.log(xs.length.toString(), Object.keys({ a: 1 }).length.toFixed(1), "abc".length.toString());
}

// #2290: what is left after an else-if with a return
type Shape = { k: "c"; r: number } | { k: "s"; w: number };
function assertNever(x: never): never { throw new Error("bad"); }
const area = (s: Shape) => {
    if (s.k === "c") return s.r;
    else if (s.k === "s") return s.w ** 2;
    return assertNever(s);
};

// #2292: `?.` of a number that may be null
const maybe: number | null = [5][0] > 2 ? 1.5 : null;
function fixed(n: number | null) { return n?.toFixed(1); }

// #2294: String of an object with a toStringTag
class Tagged { get [Symbol.toStringTag]() { return "WW"; } }

// #2300: a character as a number
function characters() {
    const s = "42";
    let i = 0;
    console.log(Number(s[0]), +s[0], Number(s[i++]) * 10);
    for (const c of "13") console.log(Number(c) + 1);
}

// #2291: an array read as a tuple of numbers
class Vec {
    constructor(public x = 0, public y = 0) {}
    static of(...n: number[]) { return new Vec(...(n as [number, number])); }
}

// #2302: a string, an array and an object as an interface of a length
interface HasLen { length: number }
function longest(xs: HasLen[]) { return Math.max(...xs.map(x => x.length)); }

// #2307: typeof of a union that may be undefined
function notNumber(v: number | Leaf | undefined) { if (typeof v !== "number") console.log(v?.n); }
function afterReturn(v: number | Leaf | undefined) {
    if (typeof v === "number") return;
    if (v) console.log(v.n); else console.log("none");
}

// #2306: an array of integers given for a `number[]` is the same array
function add(a: number[]) { a.push(9); }
function shared() {
    const q = [1, 2];
    add(q);
    q.push(4);
    console.log(q);
}

// #2301: static fields and blocks are made where the class is written
function named(s: string) { console.log("make", s); return s; }
console.log("before the class");
const base = named("base");
class Made { static a = named(base + ".a"); static n = (console.log("init"), 3); static { console.log("block", Made.a, Made.n); } }
let count = 1;
count += 5;
class Counted { static c = count; }

// an array of a type given as an array of a union holding it, or of what may be undefined
function countOf(u: (number | string)[]) { return u.length; }
function joinsUnion() {
    const names: string[] = ["a", "b"];
    const numbers: number[] = [1.5, 2];
    const both: (number | string)[] = names;
    const more: (number | string)[] = numbers;
    const maybe: (string | undefined)[] = names;
    console.log(both, more, maybe, countOf(names), countOf(numbers));
}

function main() {
    lengths();
    console.log(area({ k: "c", r: 2 }), area({ k: "s", w: 3 }));
    console.log(maybe?.toFixed(2) ?? "none", fixed(2), fixed(null));
    console.log(String(new Tagged()), `${new Tagged()}`);
    characters();
    const v = Vec.of(1, 2);
    console.log(v.x, v.y);
    console.log((["a", [1, 2], { length: 9 }] as HasLen[]).map(x => x.length), longest(["abc", [1, 2, 3, 4]]));
    notNumber({ n: 1 }); notNumber(undefined); notNumber(4);
    afterReturn({ n: 2 }); afterReturn(undefined); afterReturn(5);
    shared();
    console.log(Made.a, Made.n, Counted.c);
    joinsUnion();
    console.log("done.");
}
main();
