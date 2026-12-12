// -mm=own (#1302): a local that a `finally` passes to a call that only borrows it (`f(r)`) is given back when an
// exception leaves the function through that `finally`. It leaked once per throw: a call given the value counted as a
// possible move, so the frame's release of `r` was not copied to the end of the cleanup. A call that keeps its
// argument still moves it there (`keep(r)`), and the release is not copied. Under -mm=own the object is freed at once,
// so a WeakRef to it is dead after the exception (a leaked object stayed alive); gc and none may keep it.
class V {
    pad: number[] = [];
    constructor(public x: number) {
        for (let k = 0; k < 30; k++) this.pad.push(k);
    }
}
class N {
    constructor(public v: V) {}
}
class Holder {
    n: N | null = null;
}

@noinline function mk(i: number): N { return new N(new V(i)); }
@noinline function mayThrow(i: number): number { if (i % 3 == 0) throw "x"; return i % 7; }
function f(kept: N): number { return kept.v.x + kept.v.pad.length; }
@noinline function keep(h: Holder, n: N) { h.n = n; }
// lends its argument and throws on some rounds itself
@noinline function fThrows(kept: N, i: number): number { if (i % 5 == 0) throw "y"; return kept.v.x; }

let w: WeakRef<N> | null = null;
const H = new Holder();

// the issue's program: `r` borrowed by `f` in the `finally`, on some paths
function run(i: number): number {
    const r = mk(i);
    w = new WeakRef(r);
    try {
        return f(r) + mayThrow(i);
    } finally {
        if (i % 2 == 0) f(r);
    }
}

// borrowed by two calls, one before the throw too
function runTwice(i: number): number {
    const r = mk(i);
    w = new WeakRef(r);
    let s = f(r);
    try {
        s += mayThrow(i);
    } finally {
        s += f(r) + f(r);
    }

    return s;
}

// moved by `keep` in the `finally`: the holder owns it then
function runKept(i: number): number {
    const r = mk(i);
    w = new WeakRef(r);
    try {
        return f(r) + mayThrow(i);
    } finally {
        keep(H, r);
    }
}

// lent in the `finally` to a call that may throw too: either exception leaves through the end of the cleanup
function runLentThrows(i: number): number {
    const r = mk(i);
    w = new WeakRef(r);
    try {
        return f(r) + mayThrow(i);
    } finally {
        fThrows(r, i);
    }
}

// lent in a `catch` that throws again
function runRethrown(i: number): number {
    const r = mk(i);
    w = new WeakRef(r);
    try {
        return f(r) + mayThrow(i);
    } catch (e) {
        f(r);
        throw e;
    }
}

// -mm=own frees an object when its owner gives it up: only there is a dropped target certainly gone
function freesAtOnce() {
    return Shared.count(new Shared(0)) >= 0;
}

function dead(): boolean {
    return !w || w.deref() === undefined;
}

function main() {
    const FREES_AT_ONCE = freesAtOnce();
    let t: number = 0;
    for (let i = 0; i < 400; i++) {
        try {
            t += run(i);
        } catch (e) {
            t += 9;
        }
        assert(!FREES_AT_ONCE || dead(), "run");

        try {
            t += runTwice(i);
        } catch (e) {
            t += 5;
        }
        assert(!FREES_AT_ONCE || dead(), "runTwice");

        try {
            t += runKept(i);
        } catch (e) {
            t += 7;
        }
        const n = H.n;
        assert(n != null && n.v.x == i, "kept");
        assert(!FREES_AT_ONCE || !dead(), "kept alive");

        try {
            t += runLentThrows(i);
        } catch (e) {
            t += 3;
        }
        assert(!FREES_AT_ONCE || dead(), "runLentThrows");

        try {
            t += runRethrown(i);
        } catch (e) {
            t += 1;
        }
        assert(!FREES_AT_ONCE || dead(), "runRethrown");
    }

    print(t);
    assert(t == 422542, "total");
    print("done.");
}
