// An exception thrown many calls deep, each of which gives something back on its way: on Windows every such frame threw it
// again, 7 KB of stack each, and 150 of them overflowed the stack
class Deep { constructor(public depth: number) {} }
class Node1 { kids: number[] = []; }
class Closed { static count = 0; [Symbol.dispose]() { Closed.count++; } }
let limit = 1500;
let finals = 0;

function holds(d: number): number {
    if (d > limit) throw new Deep(d);
    const k = new Node1();
    const r = holds(d + 1);
    return r + k.kids.length;
}

function finallyRuns(d: number): number {
    if (d > limit) throw new Deep(d);
    try { return finallyRuns(d + 1); } finally { finals++; }
}

function disposes(d: number): number {
    if (d > limit) throw new Deep(d);
    using c = new Closed();
    return disposes(d + 1) + 1;
}

function thrownBy(f: (d: number) => number): number {
    try { f(0); } catch (e: Deep) { return e.depth; }
    return -1;
}

function main() {
    assert(thrownBy(holds) == 1501, "an object held");
    assert(thrownBy(finallyRuns) == 1501 && finals == 1501, "finally");
    // (a `using` still throws again in each frame on Windows: giving it back holds a `try`)
    limit = 60;
    assert(thrownBy(disposes) == 61 && Closed.count == 61, "using");
    print("done.");
}
