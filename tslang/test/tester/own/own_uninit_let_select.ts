// -mm=own: a `let` declared without a value and given a select (`n = b ? h : h2`) is counted with the select and
// both its values (countedGroup), as for any value it is given (USER RULING 2026-11-28): it was refused as a second
// reference. Looped, so a wrong count frees a block still used, or leaks.
class C {
    v: number[] = [];
    constructor(public dist: number) {}
}

function churn() {
    const junk: C[] = [];
    for (let i = 0; i < 64; i++) {
        const c = new C(999);
        c.v.push(99);
        junk.push(c);
    }
}
function assignedOutside(b: boolean) {
    const h2 = new C(30);
    let n: C;
    if (b) {
        const h = new C(3);
        n = b ? h : h2;
    } else {
        n = h2;
    }

    churn();
    return n.dist;
}
function main() {
    let t = 0;
    for (let i = 0; i < 30000; i++) { t += assignedOutside(i % 3 != 0); }
    print(t);
}
