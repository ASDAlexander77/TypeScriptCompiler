// Hunt 24's fixes that hold in every memory model (#2351-#2369)

// #2351: a function of the program named as an array method
const join = (xs: number[], sep = ",") => xs.join(sep);
console.log(join([1, 2]), join([1, 2], "-"));

// #2357, #2358: object literals of arrows, asserted as a Record and indexed at once
function compute(a: number, b: number, op: string) {
    return ({ add: () => a + b, sub: () => a - b } as Record<string, () => number>)[op]!();
}
console.log(compute(3, 1, "sub"), compute(3, 1, "add"));

// #2362: a function with only a rest parameter, for one with parameters of its own
function twice<T>(f: (a: T, ...r: T[]) => T, a: T) {
    return f(a, a);
}
console.log(twice(Math.max, 5));
const joined = (...xs: string[]) => xs.join("-") + xs.length;
const first: (a: string, b: string, ...r: string[]) => string = joined;
console.log(first("a", "b"), first("a", "b", "c", "d"));
class Counter {
    count(...x: number[]) {
        return x.length;
    }
}
const counter = new Counter();
const counts: (x: number, ...r: number[]) => number = counter.count;
console.log(counts(1), counts(1, 2, 3));

// #2363: the fields of an `as const` object keep their literal types
const options = { mode: "dark", inner: { side: "left" } } as const;
function setMode(mode: "dark" | "light") {
    return mode.length;
}
const side: "left" | "right" = options.inner.side;
console.log(setMode(options.mode), side);
const COLORS = { red: "#f00", blue: "#00f" } as const;
type Color = typeof COLORS[keyof typeof COLORS];
const all: Color[] = Object.values(COLORS);
console.log(all);
const next = { idle: "busy", busy: "idle" } as const;
let state: keyof typeof next = "idle";
state = next[state];
console.log(state, next[state]);

// #2365: a default that is an empty Map or Set
function sizeOf(m: Map<string, number> = new Map()) {
    return m.size;
}
console.log(sizeOf(), sizeOf(new Map([["a", 1]])));
const added = (s: Set<string> = new Set()) => s.add("x").size;
console.log(added());

// #2367: the reverse lookup of an enum with strings in it
enum Mixed { A, B = "b", C = 5 }
console.log(Mixed[0], Mixed[5]);

// #2368: classes in an array of `new () => A | B`
class Dog { s() { return "d"; } }
class Cat { s() { return "c"; } }
const kinds: (new () => Dog | Cat)[] = [Dog, Cat];
console.log(kinds.map(K => new K().s()).join());

// #2369: Object.setPrototypeOf in the constructor of an error
class Bad extends Error {
    constructor(m: string) {
        super(m);
        Object.setPrototypeOf(this, Bad.prototype);
    }
}
try {
    throw new Bad("bad");
} catch (e) {
    console.log(e instanceof Bad, (e as Error).message);
}

console.log("done.");
