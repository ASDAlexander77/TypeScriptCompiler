// -mm=own --own-fallback=count: a record that borrows a `let` given a new value after it (`const h = { inner: o };
// o = new C(1); h.inner`) is counted as rc's record in a function with a `try` too. Each value is read after churn()
// has reused anything freed too early.
class C {
    v: number[] = [];
    constructor(public x: number) {
        this.v.push(x);
    }
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new C(999));
    }
}

function thrower(i: number) {
    if (i % 3 == 0) throw new C(7);
    return i;
}

// the `try` after the record, apart from it
function after(i: number) {
    let s = 0;
    let o = new C(i);
    const h = { inner: o };
    o = new C(1);
    churn();
    s += o.x + h.inner.v[0];
    try {
        s += thrower(i);
    } catch (e) {
        s += 1;
    }

    return s;
}

// the record made in the `try`, the exception thrown after it
function inside(i: number) {
    let s = 0;
    let o = new C(i);
    try {
        const h = { inner: o };
        o = new C(2);
        s += thrower(i);
        churn();
        s += o.x + h.inner.v[0];
    } catch (e) {
        s += 1;
    }

    churn();
    return s + o.v[0];
}

// the record made before the `try` and read in it, after the call that may throw
function around(i: number) {
    let s = 0;
    let o = new C(i);
    const h = { inner: o };
    o = new C(3);
    try {
        s += thrower(i);
        churn();
        s += h.inner.x;
    } catch (e) {
        s += 2;
    }

    churn();
    return s + o.x + h.inner.v[0];
}

// a `finally` the exception leaves through, to a `catch` around it
function fin(i: number) {
    let s = 0;
    let o = new C(i);
    const h = { inner: o };
    o = new C(4);
    try {
        try {
            s += thrower(i + 1);
        } finally {
            s += 3;
        }
    } catch (e) {
        s += 4;
    }

    churn();
    return s + o.x + h.inner.v[0];
}

function main() {
    let total = 0;
    for (let i = 0; i < 10000; i++) {
        total += after(i) + inside(i) + around(i) + fin(i);
    }

    print(total);
}
