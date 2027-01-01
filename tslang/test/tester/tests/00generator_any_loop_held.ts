// -mm=rc: an object made of an `any` in a loop of a generator, over a yield* (#2977)
type Tree = { v: number, s: string, kids: any[] };
type Leaf = { v: number, s: string };

function* leaf(t: Leaf) {
    yield t.s + t.v;
}

function* leaves(l: any[]) {
    for (const k of l) yield* leaf(k);
}

function* twice(l: any[]) {
    for (const k of l) {
        yield "<";
        yield* leaf(k);
        yield* leaf(k);
        yield ">";
    }
}

function* nested(l: any[]) {
    for (const a of l) for (const b of l) {
        const p: Leaf = b;
        for (const x of leaf(a)) yield x + p.s;
    }
}

function join(l: string[]) {
    let s = "";
    for (const x of l) s += x + " ";
    return s;
}

function check(got: string, expected: string) {
    if (got != expected) print("got", got, "expected", expected);
    assert(got == expected, "generator over any");
}

for (let round = 0; round < 50; round++) {
    const l: any[] = [{ v: 1, s: "a" + round }, { v: 2, s: "b" + round }];
    const a: string[] = [];
    for (const x of leaves(l)) a.push(x);
    check(join(a), "a" + round + "1 b" + round + "2 ");
    const b: string[] = [];
    for (const x of twice(l)) b.push(x);
    check(b.length + b[0] + b[1] + b[7], "8<a" + round + "1>");
    let n = 0;
    for (const x of nested(l)) n += x.length;
    check("" + n, round < 10 ? "20" : "28");
    // left early: the loop's object goes with the generator
    for (const x of leaves(l)) { check(x, "a" + round + "1"); break; }
}

print("done.");
