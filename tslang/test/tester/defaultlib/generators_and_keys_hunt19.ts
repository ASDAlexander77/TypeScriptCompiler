// Hunt 19's fixes that -mm=own refuses: keys read through an any, generators lending rows, a recursion over keys.

// #2246: a class with a readonly field, read by name
class HttpError extends Error {
    constructor(readonly status: number) {
        super("http");
    }
}

class Point {
    readonly x = 1;
    y = 2;
}

// #2245: rows of a field handed on by a generator method
class Rows {
    constructor(private d: number[][]) { }

    *[Symbol.iterator]() {
        for (const r of this.d) yield* r;
    }

    *cells() {
        for (const r of this.d) {
            for (const x of r) yield x;
        }
    }
}

// #2253: the code after a test of typeof that is true for the instance
function deepIn<T>(a: T): number {
    if (typeof a !== "object" || !a) return 0;
    const keys = Object.keys(a) as (keyof T)[];
    return keys.length;
}

const deepEqual = <T>(a: T, b: T): boolean => {
    if (typeof a !== "object" || typeof b !== "object" || !a || !b) return a === b;
    const ka = Object.keys(a) as (keyof T)[];
    return ka.every(k => deepEqual(a[k], b[k]));
};

const fail = async () => {
    throw new HttpError(4);
};

async function main() {
    const p: any = new Point();
    console.log(p.x, p["y"]);
    p.y = 5;
    console.log(p.y);

    try {
        throw new HttpError(3);
    } catch (e: any) {
        console.log(e.status, e.message);
    }

    console.log([...new Rows([[1, 2], [3]])], [...new Rows([[4], [], [5, 6]]).cells()]);
    console.log(deepEqual({ x: 1, y: "a" }, { x: 1, y: "a" }), deepEqual({ x: 1, y: "a" }, { x: 1, y: "b" }));

    console.log(deepIn(5), deepIn("a"), deepIn({ q: 1, r: "s" }));

    const s = Symbol("s");
    console.log({ a: { i: s } });

    const settled = await Promise.allSettled([fail()]);
    const first = settled[0];
    if (first.status === "rejected") {
        console.log(first.reason instanceof HttpError, first.reason.status);
    }

    console.log("done.");
}
