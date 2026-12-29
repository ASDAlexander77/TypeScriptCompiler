// The new array `[...x]` a method is called on, or a function is given, is given back after the call when what it holds came
// out of an iterator: `[...map].map(([k, v]) => k + v)` leaked the array and its keys under -mm=own (#2664). The sanitizer
// runs find that, and what is given back twice.

type Pair = [string, number];

class Pairs {
    constructor(private n: number) { }
    *[Symbol.iterator]() { for (let i = 0; i < this.n; i++) yield ["key" + i, i] as Pair; }
}

function total(a: Pair[]): number { let t = 0; for (const e of a) t += e[0].length + e[1]; return t; }

function counted(a: Pair[], f: (e: Pair) => boolean): number { let n = 0; for (const e of a) if (f(e)) n++; return n; }

function called(n: number): number { return total([...new Pairs(n)]); }
function called2(n: number): number { const p = new Pairs(n); return total([...p]); }
function withCallback(n: number): number { return counted([...new Pairs(n)], ([k, v]) => v > 1 && k.length == 4); }
function two(n: number): number { const p = new Pairs(n); return total([...p, ...new Pairs(n)]); }
function withLiteral(n: number): number { return total([["a" + n, n] as Pair, ...new Pairs(n)]); }
function named(n: number): number { const a = [...new Pairs(n)]; return total(a) + a.length; }
function returned(n: number): Pair[] { return [...new Pairs(n)]; }

function main() {
    for (let i = 0; i < 20; i++) {
        assert(called(5) == 30, "called");
        assert(called2(5) == 30, "called, an object of its own");
        assert(withCallback(5) == 3, "with a callback");
        assert(two(5) == 60, "two");
        assert(withLiteral(5) == 37, "with a literal");
        assert(named(5) == 35, "named");
        assert(total(returned(5)) == 30, "returned");
    }

    print("done.");
}
