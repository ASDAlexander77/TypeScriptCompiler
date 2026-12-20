// A `?:` of two iterator results (`{ done, value }`, which stay tuples): its type is one tuple whose fields are the
// base of the two branches' (`value: number` of a number and an s32 literal). It was a union of the two tuples, and
// a field was read through the union's first member: `value` as an s32 of a number's bits, so 0 (#1999)
function step(n: number) {
    return n > 0 ? { done: false, value: n } : { done: true, value: 0 };
}

function stepValueFirst(n: number) {
    return n > 0 ? { value: n, done: false } : { value: 0, done: true };
}

class Countdown {
    constructor(private n: number) {}
    next() {
        return this.n > 0 ? { done: false, value: this.n-- } : { done: true, value: 0 };
    }
    [Symbol.iterator]() {
        return this;
    }
}

function main() {
    const r = step(3);
    assert(!r.done && r.value == 3, "done first");
    const e = step(0);
    assert(e.done && e.value == 0, "the other branch");

    const v = stepValueFirst(2.5);
    assert(!v.done && v.value == 2.5, "value first");

    let sum: number = 0;
    let count = 0;
    for (const x of new Countdown(3)) {
        sum += x;
        count++;
    }
    assert(sum == 6 && count == 3, "for...of over a next() of ?:");

    print("done.");
}
