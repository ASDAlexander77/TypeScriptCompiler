// Accepted under -mm=own since TSLANG 224 (USER RULING 11-28): a borrow merged with a new value (`c ? e : new B()`)
// takes a reference of its own on its way into the merge (rc's retain, kept), so the merge owns whichever it holds and
// gives it back at its end. It was an error: "'e' borrows 'arr[]' and cannot be stored, returned or captured".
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

function main() {
    const arr = [new B("a" + 0), new B("a" + 1)];
    let line = "";
    for (let i = 0; i < 4; i++) {
        line = line + pick(arr, i) + " ";
    }
    print(line);

    // two borrows and a new value, nested
    for (let i = 0; i < 3; i++) {
        const e = arr[0];
        const g = arr[1];
        const f = i == 0 ? e : (i == 1 ? new B("m" + i) : g);
        churn();
        print(f.s);
    }

    // the borrowed side read again after the merge
    const e = arr[1];
    const f = arr.length > 5 ? new B("x" + 9) : e;
    churn();
    print(f.s, e.s, arr.length);
}
