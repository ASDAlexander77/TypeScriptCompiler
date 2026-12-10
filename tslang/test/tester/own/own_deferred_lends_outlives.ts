// -mm=own: accepted since deferred releases (TSLANG 247), and since USER RULING 2026-12-10 (the deferred release
// removed) the local that still uses the field's old value is counted, with a warning. Was own_err_lends_outlives:
// `n` is lent by `firstOf(l)` (`@lends`), and `l.first` is overwritten before `n.v` is read.

function churn(): int {
    let s: int = 0;
    for (let k: int = 0; k < 64; k++) {
        const t: number[] = [777, 778];
        s += t.length;
    }
    return s;
}

export class Node {
    constructor(public v: number) {}
}
export class List {
    first: Node = new Node(1);
}
@lends("l")
export function firstOf(l: List): Node {
    return l.first;
}
function f(): number {
    const l = new List();
    const n = firstOf(l);
    l.first = new Node(9);
    churn();
    return n.v * 10 + l.first.v;
}
function main() {
    let t: number = 0;
    for (let i = 0; i < 1000; i++) t += f();
    print(f(), t);
}
