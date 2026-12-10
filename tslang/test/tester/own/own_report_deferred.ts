// --own-report: `a.next = null` while q still borrows its old value - the old value is released at the exit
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

function main() {
    print(cutAfterStep());
}
