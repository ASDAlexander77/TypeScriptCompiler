// A literal's method given for an optional one (#1585): the literal had an undefined member of that name in front of its own,
// and the call found no function. And what an asserted literal lacks is empty (#1588).

type Runner = { run?: (n: number) => number };
type Counter = { x: number, next?: () => number };
type Nested = { n: { x: number, items: number[] } };

interface Point {
    x: number;
    y: number;
}

function method() {
    const r: Runner = { run(n: number) { return n + 1; } };
    assert(r.run!(1) == 2);
}

function arrowOfTheSameName() {
    const n: { a: string } = { a: "q" };
    const r: Runner = { run: (n: number) => n + 1 };
    assert(r.run!(1) == 2 && n.a == "q");
}

function captures() {
    let k = 5;
    const r: Runner = { run: (a: number) => a + k };
    assert(r.run!(1) == 6);
}

function usesThis() {
    const c: Counter = { x: 3, next() { return this.x + 1; } };
    assert(c.next!() == 4);
}

function asserted() {
    const a = { e: 1 } as { e: number, d: number, s: string };
    assert(a.e == 1 && a.d == 0 && a.s == "");

    const b = { n: { x: 1 } } as Nested;
    assert(b.n.x == 1);
    b.n.items = [1, 2];
    assert(b.n.items.length == 2);

    const l = [{ x: 1 }] as { x: number, y: number }[];
    assert(l[0].x == 1 && l[0].y == 0);

    const p = { x: 4 } as Point;
    assert(p.x == 4 && p.y == 0);
}

function main() {
    method();
    arrowOfTheSameName();
    captures();
    usesThis();
    asserted();
    print("done.");
}
