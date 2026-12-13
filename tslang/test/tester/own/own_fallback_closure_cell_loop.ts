// -mm=own --own-fallback=count: a variable an escaping closure captures (a `let`, held in a cell) and that is assigned or
// used again after is counted as rc counts it: each closure's box takes a count of the cell, the frame keeps its own,
// and the cell's last owner gives back what it holds. Every value is read after churn() has reused anything freed too early.
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

function churn() {
    const junk: S[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new S(999));
    }
}

const handlers: (() => number)[] = [];

// a number captured, assigned after the closure escaped
function reassignedNumber(i: number) {
    let n = i;
    handlers.push(() => n);
    n = n + 1;
    churn();
    return handlers.pop()();
}

// a number captured by two closures, one assigns it
function sharedNumber(i: number) {
    let m = i;
    const inc = () => {
        m = m + 2;
        return m;
    };
    handlers.push(() => m);
    inc();
    churn();
    return handlers.pop()() + inc();
}

// an object captured, assigned a new object after the closure escaped (the old one given back once)
function reassignedObject(i: number) {
    let p = new S(i);
    handlers.push(() => p.x + p.v[0]);
    p = new S(i + 1);
    churn();
    return handlers.pop()() + p.seen;
}

// an object captured by two closures, never assigned again
function sharedNever(i: number) {
    let shared = new S(i);
    const a = () => shared.x;
    handlers.push(() => shared.v[0]);
    handlers.push(a);
    churn();
    return handlers.pop()() + handlers.pop()();
}

// a nested closure assigning a variable of the outer function
function nested(i: number) {
    let glb = 0;
    const outer = (a: number) => {
        const inner = () => {
            glb = glb + a;
        };
        inner();
        return inner;
    };
    handlers.push(() => {
        outer(i)();
        return glb;
    });
    churn();
    return handlers.pop()() + glb;
}

// with a throw
function cellThrown(i: number) {
    let r = 0;
    try {
        let p = new S(i);
        handlers.push(() => p.x);
        if (i % 3 == 0) throw new S(7);
        p = new S(i + 2);
        churn();
        r = handlers.pop()() + p.x;
    } catch (e) {
        r = 1;
        handlers.length = 0;
    }

    return r;
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += reassignedNumber(i) + sharedNumber(i) + reassignedObject(i) + sharedNever(i) + nested(i) + cellThrown(i);
    }

    print(total);
}
