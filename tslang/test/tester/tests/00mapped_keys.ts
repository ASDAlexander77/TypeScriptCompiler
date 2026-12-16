// #1562: K of `{ [P in K]?: V }` is inferred from the fields of what is given, in a rest parameter too; and the `?` of a
// mapped type is read: each field may be missing
type Flags = { [K in "a" | "b"]?: number };
type Always<T> = { [K in keyof T]-?: T[K] };
interface Maybe { n?: number }

function count<K extends string>(...c: { [P in K]?: number }[]): number { return c.length; }

function merge<K extends string>(...c: { [P in K]?: number }[]): { a: number, b: number } {
    return { a: c[0].a!, b: c[1].b! };
}

function read<K extends string>(c: { [P in K]: number }, k: K): number { return c[k]; }

function values<K extends string, V>(c: { [P in K]: V }, k: K): V { return c[k]; }

function main() {
    const f: Flags = { a: 1 };
    assert(f.a == 1 && f.b === undefined, "a missing field");
    const none: Flags = {};
    assert(none.a === undefined && none.b === undefined, "no field");
    const r: Always<Maybe> = { n: 4 };
    assert(r.n * 2 == 8, "-?");

    assert(count({ a: 1 }, { b: 2 }) == 2 && count<"a" | "b">({ a: 1 }, { b: 2 }) == 2, "a rest parameter");
    const m = merge({ a: 1 }, { b: 2 });
    assert(m.a == 1 && m.b == 2, "its fields");
    assert(read({ a: 1, b: 2 }, "b") == 2, "a key");
    assert(values({ x: "p", y: "q" }, "y") == "q", "a type of the values");
    print("done.");
}
