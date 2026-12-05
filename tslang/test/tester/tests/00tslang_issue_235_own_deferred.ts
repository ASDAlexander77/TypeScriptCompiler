// -mm=own deferred releases: a field assigned in this function (`a.next = null`) while a local borrow of its old
// value is still used (`let q = a; q = q.next; a.next = null; q.i`). The old value is kept in a function-local
// temporary and freed at the function's exit, after the borrow's last use; a cut on one branch only frees what the
// temporary holds, nothing where the cut did not run. Each runs as under gc and rc; the allocations after each cut
// would reuse a block freed too early.
class L {
    i: int;
    next: L | null = null;
    constructor(i: int) { this.i = i; }
}

let G = 1;

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t = new L(100 + k);
        s += t.i & 1;
    }

    return s;
}

function cutAfterStep(): int {
    const a = new L(0);
    a.next = new L(G);
    a.next.next = new L(G + 1);
    let q: L | null = a;
    q = q.next;
    a.next = null;
    churn();
    return q ? q.i : 0;
}

function cutAfterTwoSteps(): int {
    const a = new L(0);
    a.next = new L(G);
    a.next.next = new L(G + 1);
    let q: L | null = a;
    q = q.next;
    q = q!.next;
    a.next = null;
    churn();
    return q ? q.i : 0;
}

function cutOnBranch(c: boolean): int {
    const a = new L(0);
    a.next = new L(G + 2);
    let q: L | null = a;
    q = q.next;
    if (c) {
        a.next = null;
    }

    churn();
    return q ? q.i : 0;
}

function cutThenReplace(): int {
    const a = new L(0);
    a.next = new L(G);
    const n = a.next;
    a.next = new L(G + 4);
    churn();
    return n.i + (a.next ? a.next.i : 0);
}

function main() {
    let total: int = 0;
    for (let k: int = 0; k < 1000; k++) {
        total += cutAfterStep() + cutAfterTwoSteps() + cutOnBranch((k & 1) == 0) + cutThenReplace();
    }

    print(cutAfterStep(), cutAfterTwoSteps(), cutOnBranch(true), cutOnBranch(false), cutThenReplace(), total);
    assert(cutAfterStep() == 1 && cutAfterTwoSteps() == 2 && cutOnBranch(true) == 3 && cutThenReplace() == 6);
    assert(total == 12000);
    print("done.");
}
