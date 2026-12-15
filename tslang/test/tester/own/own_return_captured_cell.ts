// -mm=own (#1432): `return kept` of a local a closure captures - assigns or only reads - is the value moving out of
// the local's cell, when nothing may read the cell after (the cell's release then frees the cell alone). It was
// refused as a second reference ("a value takes a second reference"). A closure that escapes, or one that may run
// after the read (a `finally` calling it), still refuses it.
class B {
    v: number;
    constructor(v: number) {
        this.v = v;
    }
}

function run(f: () => void) {
    f();
}

// the closure assigns the captured let
function keepBig(a: number[]): number[] {
    let kept: number[] = [];
    run(() => {
        kept = [a[1], a[2]];
    });
    return kept;
}

// a const the closure only reads
function readOnly(a: number[]): number[] {
    const kept: number[] = [a[0], a[1], a[2]];
    let n = 0;
    run(() => {
        n = kept.length;
    });
    return kept;
}

// two returns, one on each branch
function branches(a: number[], first: boolean): number[] {
    let kept: number[] = [a[0]];
    run(() => {
        kept = [a[0], a[1]];
    });
    if (first) {
        return kept;
    }

    run(() => {
        kept = [a[2]];
    });
    return kept;
}

// assigned several times by the closure, which reads it too: each old value given back
function many(a: number[]): number[] {
    let kept: number[] = [];
    const f = () => {
        kept = [a[0] + kept.length];
    };
    f();
    f();
    f();
    return kept;
}

// a class object: a second release of it would show
function object(i: number): B {
    let b = new B(i);
    run(() => {
        b = new B(b.v + 1);
    });
    return b;
}

// returned from inside a loop, or after it
function find(a: number[]): number[] {
    let kept: number[] = [];
    for (let i = 0; i < a.length; i++) {
        run(() => {
            kept = [a[i]];
        });
        if (a[i] > 10) {
            return kept;
        }
    }

    return kept;
}

function main() {
    let total: number = 0;
    for (let i = 0; i < 100000; i++) {
        const a = [i, i + 20, i + 30];
        total += keepBig(a).length + readOnly(a).length + branches(a, (i & 1) == 0).length + branches(a, false).length;
        total += many(a)[0] - i;
        total += object(i).v - i;
        total += find(a).length + find([1, 2]).length;
    }

    // per round: 2 + 3 + (2 or 1) + 1 + 1 + 1 + 2
    print(total);
    assert(total == 1150000);
    print("done.");
}
