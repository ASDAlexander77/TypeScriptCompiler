// `for...of` over an object with an iterator of its own - a Map, a Set, a class with `[Symbol.iterator]` - that an arrow
// function captures (#2587): the compiler's name for the object iterated was taken for a variable to capture too, "can't
// resolve name: .this".

class Bag {
    items: number[] = [];
    *[Symbol.iterator]() { for (const v of this.items) yield v; }
}

function run(f: () => number): number { return f(); }

function main() {
    const m = new Map<number, number>();
    m.set(1, 10); m.set(2, 20);
    const s = new Set<number>([3, 4, 5]);
    const b = new Bag(); b.items.push(7, 8);

    const pairs = () => { let c: number = 0; for (const [key, v] of m) c += key + v; return c; };
    assert(pairs() == 33, "a Map's entries, destructured");
    const entries = () => { let c: number = 0; for (const e of m) c += e[0] + e[1]; return c; };
    assert(entries() == 33, "a Map's entries");
    assert(run(() => { let c: number = 0; for (const v of s) c += v; return c; }) == 12, "a Set, in an arrow given to a call");
    assert(run(() => { let c: number = 0; for (const v of b) c += v; return c; }) == 15, "a class's own iterator");

    // a function expression, and the object used after
    // (-mm=own refuses an arrow in an arrow that captures what the outer one borrows: its rule, not this)
    if (__MEMORY_MODEL__ !== "own") {
        const nested = () => () => { let c: number = 0; for (const [key] of m) c += key; return c; };
        assert(nested()() == 3, "an arrow in an arrow");
    }

    const fn = function (): number { let c: number = 0; for (const [, v] of m) c += v; return c; };
    assert(fn() == 30, "a function expression");
    m.set(3, 30);
    assert(pairs() == 66 && m.size == 3, "the Map itself is what was captured");

    print("done.");
}

main();
