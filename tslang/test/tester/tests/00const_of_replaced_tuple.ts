// A `const` given a tuple out of an array, a field or an element keeps what it was given when that place is given another
// tuple after it (#2660): the const was the place itself, and read what was written into it later.

type E = [number, string];

function make(): E[] { return [[1, "a"], [2, "b"]]; }

function replaced(h: E[]): string { const t = h[0]; h[0] = h[1]; return t[1]; }
function replacedLet(h: E[]): string { let t = h[0]; h[0] = h[1]; return t[1]; }
function destructured(h: E[]): string { const [x, y] = h[0]; h[0] = h[1]; return y; }
function destructuredLater(h: E[]): string { const t = h[0]; h[0] = h[1]; const [x, y] = t; return y; }
function field(o: { n: E }): string { const t = o.n; o.n = [5, "q"]; return t[1]; }
function emptied(h: E[]): string { const t = h[0]; h.length = 0; h.push([9, "y"]); return t[1]; }
function grown(h: E[]): string { const t = h[0]; for (let i = 0; i < 100; i++) h.push([i, "p" + i]); h[0] = [3, "w"]; return t[1]; }
function nested(h: [E, E][]): string { const t = h[0][0]; h[0][0] = [2, "b"]; return t[1]; }
function named(h: E[]): string { const t = h[0]; const s = t; h[0] = h[1]; return s[1]; }
function swapped(h: E[]): string { const t = h[0]; [h[0], h[1]] = [h[1], h[0]]; return t[1]; }
function numberOnly(h: E[]): number { const t = h[0]; h[0] = [7, "z"]; return t[0]; }
function last(h: E[]): string { const t = h[0]; const l = h.pop()!; if (h.length > 0) { h[0] = l; } return t[1]; }

class Holder {
    p: E = [1, "a"];
    take(): string { const t = this.p; this.p = [2, "b"]; return t[1]; }
}

// what a priority queue does: the first is taken, the last takes its place
class Queue {
    private h: E[] = [];
    add(p: number, v: string): void { this.h.push([p, v]); }
    pop(): string { const h = this.h; const t = h[0]; const l = h.pop()!; if (h.length > 0) h[0] = l; return t[1]; }
}

// text made at run time: the const holds it when the place no longer does
function made(n: number): string { const h: E[] = [[n, "m" + n], [n + 1, "k" + n]]; const t = h[0]; h[0] = [0, "z" + n]; return t[1] + h[0][1]; }

function main() {
    assert(replaced(make()) == "a", "replaced");
    assert(replacedLet(make()) == "a", "let");
    assert(destructured(make()) == "a", "destructured");
    assert(destructuredLater(make()) == "a", "destructured later");
    assert(field({ n: [1, "a"] }) == "a", "field");
    assert(emptied(make()) == "a", "emptied");
    assert(grown(make()) == "a", "grown");
    assert(nested([[[1, "a"], [1, "c"]]]) == "a", "nested");
    assert(named(make()) == "a", "named");
    assert(swapped(make()) == "a", "swapped");
    assert(numberOnly(make()) == 1, "number");
    assert(last(make()) == "a", "last");
    assert(new Holder().take() == "a", "class field");

    const q = new Queue();
    q.add(1, "a"); q.add(2, "b"); q.add(3, "c");
    assert(q.pop() == "a", "queue 1");
    assert(q.pop() == "c", "queue 2");
    assert(q.pop() == "b", "queue 3");

    for (let i = 0; i < 50; i++) {
        assert(made(i) == "m" + i + "z" + i, "made");
    }

    print("done.");
}
