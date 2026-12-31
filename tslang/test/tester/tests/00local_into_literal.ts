// A `let` given to a field of an object literal that is returned, stored, pushed or replaces it: the literal takes its value (#2871)
type T = { v: number; l: T | null };

type Ex = { kind: "num"; value: number } | { kind: "bin"; left: Ex; right: Ex };

function mk(n: number): T {
    return { v: n, l: null };
}

function returned(): T {
    let l = mk(4);
    l.v++;
    return { v: 1, l };
}

function named(): T {
    let l = mk(4);
    const m: T = { v: 1, l };
    m.v++;
    return m;
}

function chain(n: number): T {
    let l = mk(0);
    for (let i = 1; i < n; i++) {
        const m: T = { v: i, l };
        l = m;
    }

    return l;
}

function inOneArm(c: boolean): T {
    let l = mk(6);
    if (c) {
        const m: T = { v: 1, l };
        return m;
    }

    return l;
}

function pushed(a: T[]) {
    let l = mk(3);
    a.push({ v: 1, l });
}

class Holder {
    t: T | null = null;

    set() {
        let l = mk(8);
        this.t = { v: 1, l };
    }
}

// (not one that stays here: it borrows, and the local is used on)
function stays(): number {
    let l = mk(4);
    const m: T = { v: 1, l };
    l.v = 6;
    return m.l!.v + l.v;
}

function num(value: number): Ex {
    return { kind: "num", value };
}

function sum(n: number): Ex {
    let left = num(0);
    for (let i = 1; i < n; i++) {
        const right = num(i);
        left = { kind: "bin", left, right };
    }

    return left;
}

function once(): Ex {
    let left: Ex = num(5);
    const right = num(6);
    const e: Ex = { kind: "bin", left, right };
    return e;
}

function value(e: Ex): number {
    return e.kind == "num" ? e.value : value(e.left) + value(e.right);
}

function main() {
    for (let round = 0; round < 3; round++) {
        assert(returned().l!.v == 5);
        assert(named().v == 2 && named().l!.v == 4);
        const c = chain(5);
        assert(c.v == 4 && c.l!.v == 3 && c.l!.l!.l!.l!.v == 0);
        assert(inOneArm(true).l!.v == 6 && inOneArm(false).v == 6);
        const a: T[] = [];
        pushed(a);
        pushed(a);
        assert(a.length == 2 && a[1].l!.v == 3);
        const h = new Holder();
        h.set();
        h.set();
        assert(h.t!.l!.v == 8);
        assert(stays() == 12);
        assert(value(sum(5)) == 10);
        assert(value(once()) == 11);
    }

    print("done.");
}
