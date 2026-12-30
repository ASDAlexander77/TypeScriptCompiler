// --check-reads: `a[i] ?? d`, `a[i]?.x`, `a[i]?.f()` and `rows[y]?.[x]` ask whether the element is there: undefined outside the array
class Node1 {
    kids: Node1[] = [];
    v: string;
    constructor(v: string) { this.v = v; }
    name() { return "n" + this.v; }
}

function at<T>(a: T[], i: number, d: T): T { return a[i] ?? d; }

function neighbours(g: number[][], y: number, x: number) {
    let n = 0;
    for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) n += g[y + dy]?.[x + dx] ?? 0;
    return n;
}

let asked = 0;
function next(i: number) { asked++; return i; }

function texts(n: number) {
    const a: string[] = [];
    for (let i = 0; i < n; i++) a.push("s" + i);
    return a;
}

function main() {
    const xs = [3, 0, 5];
    let sum = 0;
    for (let i = -2; i < 6; i++) sum += xs[i] ?? 100;
    assert(sum == 508, "numbers");
    assert(at([1, 2], 9, 5) == 5 && at(["a"], 0, "b") == "a" && at(["a"], -1, "b") == "b" && at([true], 1, false) == false, "generic");

    const g = [[1, 2], [3, 4]];
    assert(neighbours(g, 0, 0) == 10 && neighbours(g, 2, 2) == 4, "grid");
    let y = 7;
    assert(g[y]?.[0] === undefined && g[0]?.[y] === undefined && g[1]?.[0] === 3, "rows");
    assert(g[y]?.length === undefined && g[1]?.length === 2, "length");

    // the index is evaluated once, the second one only where the row is there
    assert(g[next(5)]?.[next(0)] === undefined && asked == 1, "once");
    assert(g[next(1)]?.[next(1)] === 4 && asked == 3, "twice");

    const t = new Node1("r");
    t.kids.push(new Node1("a"));
    assert((t.kids[y]?.v ?? "no") == "no" && t.kids[0]?.v == "a", "field");
    assert((t.kids[y]?.name() ?? "no") == "no" && t.kids[0]?.name() == "na", "method");
    assert((t.kids[y]?.kids[0]?.kids[3]?.v ?? "deep") == "deep", "chain");

    const fs = [() => 1];
    assert(fs[y]?.() === undefined && fs[0]?.() === 1, "call");

    // a string made at run time: read, and released once
    let length = 0;
    for (let i = 0; i < 20; i++) length += (texts(3)[i % 5] ?? "none").length + (texts(2)[i % 4]?.length ?? 0);
    assert(length == 24 + 32 + 20, "strings");
    print("done.");
}
