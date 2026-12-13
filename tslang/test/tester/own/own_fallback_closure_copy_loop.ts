// -mm=own --own-fallback=count: a const an escaping closure captures (by copy) and that is used again after the capture
// is counted as rc counts it: the closure's box takes a count of its own, the local keeps its own. Every value is read
// after churn() has reused anything freed too early.
class S {
    seen = 0;
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

class Keeper {
    cb: () => number = () => 0;
}

function churn() {
    const junk: S[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new S(999));
    }
}

// used after the closure that captured it escaped into a holder
function usedAfter(i: number) {
    const s = new S(i);
    const k = new Keeper();
    k.cb = () => s.seen + s.v[0];
    s.seen = 2;
    churn();
    return k.cb() + s.seen;
}

// captured by two escaping closures
function twoClosures(i: number) {
    const t = new S(i);
    const a = new Keeper();
    const b = new Keeper();
    a.cb = () => t.seen;
    b.cb = () => t.v[0];
    churn();
    return a.cb() + b.cb();
}

// captured by a returned closure, and kept elsewhere too
const keepS: S[] = [];
function returned(i: number) {
    const s = new S(i);
    const f = () => s.v[0];
    keepS.push(s);
    return f;
}

// captured anew in each round of a loop, read again in the same round
function loopRound(i: number) {
    const handlers: (() => number)[] = [];
    let total = 0;
    for (let r = 0; r < 3; r++) {
        const s = new S(r + i);
        handlers.push(() => s.seen + s.v[0]);
        total += s.v[0];
    }

    churn();
    for (const h of handlers) {
        total += h();
    }

    return total;
}

// used after the closure escaped, with a throw
function thrown(i: number) {
    let r = 0;
    try {
        const s = new S(i);
        const k = new Keeper();
        k.cb = () => s.seen + s.v[0];
        if (i % 3 == 0) throw new S(7);
        s.seen = 1;
        churn();
        r = k.cb() + s.seen;
    } catch (e) {
        r = 1;
    }

    return r;
}

// a parameter captured by a returned closure, called after the caller's object is gone
function paramReturned(c: S) {
    return () => c.v[0] + c.x;
}

// a parameter captured by a closure kept in another object, called after the caller let go of its object
function paramKept(c: S, k: Keeper) {
    k.cb = () => c.seen + c.v[0];
}

function viaParams(i: number) {
    let f: () => number = () => 0;
    const k = new Keeper();
    {
        const c = new S(i);
        f = paramReturned(c);
        paramKept(new S(i + 1), k);
    }
    churn();
    return f() + k.cb();
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += usedAfter(i) + twoClosures(i) + loopRound(i) + thrown(i) + viaParams(i);
        const f = returned(i);
        churn();
        total += f();
        if (keepS.length > 100) {
            keepS.length = 0;
        }
    }

    print(total);
}
