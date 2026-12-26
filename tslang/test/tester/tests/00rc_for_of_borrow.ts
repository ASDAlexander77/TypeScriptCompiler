// -mm=rc: the variable of `for (const p of ps)` over an array of objects borrows the element where the body calls
// nothing that may let go of a reference: it was counted up and down for each element (#2549). Where the body may
// (a call, a `break`, the element kept elsewhere) the counts stay, and every object is still freed once.
class P {
    x: number;
    y: number;
    constructor(x: number, y: number) { this.x = x; this.y = y; }
    sum(): number { return this.x + this.y; }
}

export function sumOf(ps: P[]): number {
    let s: number = 0;
    for (const p of ps) s += p.x;
    return s;
}

export function sumOfBoth(ps: P[]): number {
    let s: number = 0;
    for (const p of ps) { s += p.x; s += p.y; }
    return s;
}

function sumOfCalls(ps: P[]): number {
    let s: number = 0;
    for (const p of ps) s += p.sum();
    return s;
}

function firstAbove(ps: P[], limit: number): P | null {
    let found: P | null = null;
    for (const p of ps) { if (p.x > limit) { found = p; break; } }
    return found;
}

function lastOf(ps: P[]): P | null {
    let last: P | null = null;
    for (const p of ps) last = p;
    return last;
}

function dropping(ps: P[]): number {
    // the array lets go of its elements while the loop holds one
    let s: number = 0;
    for (const p of ps) { ps.length = 0; s += p.x; }
    return s;
}

function make(n: number): P[] {
    const ps: P[] = [];
    for (let i = 0; i < n; i++) ps.push(new P(i, i * 2));
    return ps;
}

function main() {
    for (let round = 0; round < 3; round++) {
        const ps = make(100);
        assert(sumOf(ps) == 4950, "sum");
        assert(sumOfBoth(ps) == 14850, "both");
        assert(sumOfCalls(ps) == 14850, "calls");
        const first = firstAbove(ps, 41.5);
        assert(first != null && first!.x == 42, "break");
        const last = lastOf(ps);
        assert(last != null && last!.y == 198, "kept");
        assert(sumOf([]) == 0 && sumOf(make(1)) == 0, "short");
        assert(dropping(make(5)) == 0, "dropped");
        assert(first!.sum() == 126 && last!.sum() == 297, "still there");
    }

    print("done.");
}
