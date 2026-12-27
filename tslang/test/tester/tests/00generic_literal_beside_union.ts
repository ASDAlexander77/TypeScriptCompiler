// `gen<T>(a: T[], p: T)` given an array of `Inner | null` and an object literal: T is the array's element, which the
// literal is one of - as a literal beside its own object type yields to it. T was the two merged, the array was given
// as an array of another element, and what the function pushed went to a copy; the next push failed (#2595).

type Inner = { n: number };

function gen<T>(a: T[], p: T): T { a.push(p); return a[a.length - 1]; }
function gen2<T>(p: T, a: T[]): number { a.push(p); return a.length; }

function main() {
    const ps: (Inner | null)[] = [];
    assert(gen(ps, { n: 2 })!.n == 2 && ps.length == 1, "the array itself is pushed to");
    assert(gen2({ n: 3 }, ps) == 2 && ps.length == 2 && ps[1]!.n == 3, "the literal first");
    assert(gen(ps, null) === null && ps.length == 3, "null, the union's other member");
    ps.push({ n: 9 });
    assert(ps.length == 4 && ps[3]!.n == 9, "and the array is whole after");

    const us: (Inner | undefined)[] = [];
    assert(gen(us, { n: 4 })!.n == 4 && us.length == 1, "an optional object");

    const ns: (number | null)[] = [];
    assert(gen(ns, 5) == 5 && ns.length == 1 && gen(ns, null) === null && ns.length == 2, "a number or null");

    const plain: Inner[] = [];
    assert(gen(plain, { n: 6 }).n == 6 && plain.length == 1, "no union: as before");

    const ss: (string | number)[] = [];
    assert(gen(ss, 7) == 7 && gen(ss, "x") == "x" && ss.length == 2, "a member of a union of values");

    print("done.");
}

main();
