// -mm=own --own-fallback=count: a parameter a closure captures and that is assigned keeps rc's count in its cell: the
// cell takes a count of the caller's value on entry, the assignment gives it back, and the cell's last release frees
// what it then holds. Every value is read after churn() has reused anything freed too early.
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

// assigned in the function after the closure is made
function assignedAfter(c: S, i: number) {
    const g = () => c.v[0];
    c = new S(i + 1);
    churn();
    return g() + c.x;
}

// assigned inside the closure
function assignedInside(c: S, i: number) {
    const g = () => {
        c = new S(i + 2);
        return c.x;
    };
    const n = g();
    churn();
    return n + c.v[0];
}

// assigned on one path only
function onePath(c: S, i: number) {
    const g = () => c.x;
    if (i % 2 == 0) {
        c = new S(i + 3);
    }
    churn();
    return g();
}

// assigned, then the closure escapes and runs after the function returned
function escapes(c: S, i: number) {
    handlers.push(() => c.v[0]);
    c = new S(i + 4);
}

// two closures over the same parameter, one assigns it
function twoClosures(c: S, i: number) {
    const set = () => {
        c = new S(i + 5);
    };
    const get = () => c.x;
    set();
    churn();
    return get();
}

// a throw after the assignment
function thrown(c: S, i: number) {
    const g = () => c.x;
    c = new S(i + 6);
    if (i % 3 == 0) {
        throw new S(g());
    }
    return g();
}

function viaThrow(c: S, i: number) {
    try {
        return thrown(c, i);
    } catch (e) {
        churn();
        return (<S>e).v[0];
    }
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        const c = new S(i);
        total += assignedAfter(c, i);
        total += assignedInside(c, i);
        total += onePath(c, i);
        escapes(c, i);
        churn();
        total += handlers.pop()();
        total += twoClosures(c, i);
        total += viaThrow(c, i);
        churn();
        total += c.v[0];
    }

    print(total);
}
