// TSLANG 224: -mm=own, counted where own's analysis fails (USER RULING 2026-11-28), in every model:
// - a borrow merged with a new value (`c ? e : new B(1)` of `const e = arr[0]`) takes a reference of its own on its way
//   into the merge, which owns whichever value it holds;
// - `let x: C;` declared without a value starts empty and owns what it is given.
// Run-time strings and a churn after each, so a block freed too early reads another's value.

class B {
    constructor(public s: string) {}
}

function churn() {
    const junk: B[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new B("j" + i));
    }
}

function pick(arr: B[], i: number): string {
    const e = arr[i % arr.length];
    const f = i % 2 == 0 ? e : new B("n" + i);
    churn();
    return f.s;
}

function merges() {
    const arr = [new B("a" + 0), new B("a" + 1)];
    let line = "";
    for (let i = 0; i < 4; i++) {
        line = line + pick(arr, i) + ",";
    }

    assert(line == "a0,n1,a0,n3,", "a borrow or a new value");

    for (let i = 0; i < 3; i++) {
        const e = arr[0];
        const g = arr[1];
        const f = i == 0 ? e : (i == 1 ? new B("m" + i) : g);
        churn();
        assert(f.s == (i == 0 ? "a0" : i == 1 ? "m1" : "a1"), "two borrows and a new value");
    }

    const e = arr[1];
    const f = arr.length > 5 ? new B("x" + 9) : e;
    churn();
    assert(f.s == "a1" && e.s == "a1" && arr.length == 2, "the borrow read after the merge");
}

function step(i: number): number {
    const t = new B("t" + i);
    let x: B;
    if (i % 2 == 0) x = t; else x = new B("u" + i);
    churn();
    return x.s.length + t.s.length;
}

function letsWithoutValue() {
    let d: B;
    d = new B("d" + 1);
    churn();
    assert(d.s == "d1", "given a new value");

    const t = new B("t" + 2);
    let x: B;
    x = t;
    churn();
    assert(x.s == "t2" && t.s == "t2", "given another local's value");

    x = new B("y" + 4);
    churn();
    assert(x.s == "y4" && t.s == "t2", "given a value again");

    const arr = [new B("a" + 5), new B("a" + 6)];
    let z: B;
    z = arr[1];
    churn();
    assert(z.s == "a6" && arr.length == 2, "given an element");

    let total = 0;
    for (let i = 0; i < 10; i++) {
        total += step(i);
    }

    assert(total == 40, "given a value on each branch");
}

function main() {
    merges();
    letsWithoutValue();
    print("done.");
}
