// A member several types of an intersection have is of the intersection of its types (#1582). It was there once for each, and
// the first was found: indexed by every key, the old `Diff` kept every key.

type Diff<T extends keyof any, U extends keyof any> = ({ [P in T]: P } & { [P in U]: never } & { [x: string]: never })[T];
type Om<U, K extends keyof U> = Pick<U, Diff<keyof U, K>>;

type Narrow = { a: string } & { a: "q" };
type Common = { a: string | number } & { a: number | boolean };
type Deep = { a: { p: number } } & { a: { q: number } };
type Required1 = { a?: number, b?: string } & { a: number, b?: string };

// `never` where both can't be
type IsNever<T> = [T] extends [never] ? "never" : "some";
type Clash = IsNever<({ a: "a" } & { a: never })["a"]>;

// a mapped type keeps a member of `never`, and the next key is read as itself
type Others<T> = { [P in keyof T]: P extends "a" ? never : P }[keyof T];
type Data<T> = { [K in keyof T]: T[K] extends Function ? never : K }[keyof T];

// `{}` is any value
type Callback = { run?: {} } & { run?: (n: number) => number };

// a mapped type of an array is an array; a key of an index signature is its value
type Boxes<T> = { [K in keyof T]: { v: T[K] } };
type Numbers = { [s: string]: number };
type ToNumbers<U extends string[]> = { [K in keyof U]: Numbers[K] };

// the key of a mapped type has the name of a type parameter around it
type Copy<T> = { readonly [P in keyof T]: T[P] };
type CopyOf<P> = Copy<P>;

interface Thing {
    n: number;
    run(): void;
    s: string;
}

// (apart from main: -mm=own and #1585)
function callback() {
    const cb: Callback = { run: (n: number) => n + 1 };
    assert(cb.run!(1) == 2);
}

function main() {
    callback();
    const o: Om<{ a: number, b: string, c: boolean }, "a"> = { b: "b", c: true };
    assert(o.b == "b" && o.c);

    const n: Narrow = { a: "q" };
    assert(n.a == "q");
    const c: Common = { a: 3 };
    assert(c.a == 3);
    const d: Deep = { a: { p: 1, q: 2 } };
    assert(d.a.p + d.a.q == 3);
    const r: Required1 = { a: 1 };
    assert(r.a + 1 == 2 && r.b === undefined);

    const clash: Clash = "never";
    assert(clash == "never");
    const x: Others<{ a: number, b: string, c: string }> = "c";
    assert(x == "c");
    const union: ({ a: never, b: number })["a" | "b"] = 3;
    assert(union == 3);

    const t: Pick<Thing, Data<Thing>> = { n: 1, s: "s" };
    assert(t.n == 1 && t.s == "s");

    const copy: CopyOf<{ a: number }> = { a: 1 };
    assert(copy.a == 1);

    const boxes: Boxes<number[]> = [{ v: 1 }, { v: 2 }];
    assert(boxes.length == 2 && boxes[1].v == 2);
    const numbers: ToNumbers<string[]> = [1, 2];
    assert(numbers[1] == 2);
    const named: Numbers["any"] = 3;
    assert(named == 3);
    print("done.");
}
