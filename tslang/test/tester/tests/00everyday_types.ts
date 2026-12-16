// Everyday programs that were refused: a union said to be what an object is (#1597), an arrow as the default of a destructured
// option (#1598), a recursive mapped type (#1600), an enum's values as keys (#1601), `pick` (#1602)

type Shape = { kind: "circle", r: number } | { kind: "sq", s: number };

function area(s: Shape): number {
    switch (s.kind) {
        case "circle":
            return 3 * s.r * s.r;
        case "sq":
            return s.s * s.s;
    }
}

function shapes() {
    const one = { kind: "circle", r: 2 };
    assert(area(one as Shape) == 12);

    const list = [{ kind: "circle", r: 2 }, { kind: "sq", s: 3 }];
    let sum = 0;
    for (const x of list) {
        sum += area(x as Shape);
    }

    assert(sum == 21);
}

interface Options {
    a?: number;
    format?: (x: number) => string;
}

function show({ a = 5, format = (x) => "d" + x }: Options) {
    return format(a);
}

function defaults() {
    assert(show({}) == "d5");
    assert(show({ a: 1 }) == "d1");
    assert(show({ format: (x) => `${x}!` }) == "5!");
}

type DeepPartial<T> = { [K in keyof T]?: T[K] extends object ? DeepPartial<T[K]> : T[K] };
type DeepReadonly<T> = { readonly [K in keyof T]: DeepReadonly<T[K]> };

interface Config {
    a: { b: { c: number, l: number[] } };
    s: string;
    f: (x: number) => number;
    o?: { z: number };
}

function recursive() {
    const p: DeepPartial<{ a: { b: number, c: string }, d: number }> = { a: { b: 1 } };
    assert(p.a!.b == 1 && p.a!.c === undefined && p.d === undefined);

    const c: DeepReadonly<Config> = { a: { b: { c: 1, l: [1, 2] } }, s: "q", f: (x: number) => x + 1 };
    assert(c.a.b.c == 1 && c.a.b.l.length == 2 && c.s == "q" && c.f(2) == 3 && c.o === undefined);
}

enum Color {
    Red = "red",
    Blue = "blue"
}

function enumKeys() {
    const t: Record<Color, number> = { [Color.Red]: 1, [Color.Blue]: 2 };
    let sum = 0;
    for (const k of [Color.Red, Color.Blue]) {
        sum += t[k];
    }

    for (const k of Object.values(Color)) {
        sum += t[k];
    }

    assert(sum == 6);
}

function pick<T, K extends keyof T>(o: T, keys: K[]): Pick<T, K> {
    const r = {} as Pick<T, K>;
    for (const k of keys) {
        r[k] = o[k];
    }

    return r;
}

function pickRest<T, K extends keyof T>(o: T, ...keys: K[]): Pick<T, K> {
    const r = {} as Pick<T, K>;
    for (const k of keys) {
        r[k] = o[k];
    }

    return r;
}

function picks() {
    const o = { a: 1, b: "x", c: true };
    const p = pick(o, ["a", "b"]);
    assert(p.a == 1 && p.b == "x");
    assert(pickRest(o, "b").b == "x");
    const q = pickRest(o, "a", "c");
    assert(q.a == 1 && q.c);
}

function main() {
    shapes();
    defaults();
    recursive();
    enumKeys();
    picks();
    print("done.");
}
