// TSLANG 240: once refused; the value given to the call that may free it now takes a reference of its own across
// the call (USER RULING 11-27, TSLANG 219), and the output matches -mm=rc.
// -mm=own used to reject: `pick` is passed to `reduce`, whose calls through its callback get the facts of the functions its
// callers pass there (spec 33), but `pick` is also held in a `let` and called through it, where -mm=own cannot see
// which function runs: its callers can't be told it keeps `acc`. `pick` itself takes a reference of its own to `acc`
// for the merge with a new value (TSLANG 224, USER RULING 11-28), but `reduce`'s loop, given such a `pick`, still
// can't prove what its accumulator borrows.
class V {
    constructor(public x: number) {}
    static plus(a: V, b: V) {
        return new V(a.x + b.x);
    }
}

function pick(acc: V, v: V) {
    return v.x > 2 ? acc : V.plus(acc, v);
}

function main() {
    const a = [new V(1), new V(3)];
    const q = a.reduce(pick, new V(0));
    let g = pick;
    const r = g(new V(1), new V(5));
    print(q.x, r.x);
}
