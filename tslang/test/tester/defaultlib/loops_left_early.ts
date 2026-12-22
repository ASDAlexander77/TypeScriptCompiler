// a for...of left early closes what it iterates, under every memory model (#2106)
function* numbers(): Generator<number> { try { yield 1; yield 2; } finally { console.log("closed"); } }
for (const v of numbers()) { console.log(v); break; }

// one generator inside another: the inner is closed first
function* twice(): Generator<number> { try { for (const x of numbers()) yield x * 2; } finally { console.log("outer"); } }
for (const v of twice()) { console.log(v); break; }
for (const v of twice()) console.log(v);

// a label, a throw and a return
outer: for (const a of [1, 2]) { for (const x of numbers()) { if (a == 1) continue outer; console.log(a, x); } }
try { for (const x of numbers()) throw new Error("e" + x); } catch (e) { console.log((e as Error).message); }
function firstOver(limit: number): number { for (const x of numbers()) if (x > limit) return x; return -1; }
console.log(firstOver(0), firstOver(1), firstOver(5));

// no type written, of strings made as it goes
function* words() { try { yield "a" + 1; yield "b" + 2; } finally { console.log("words closed"); } }
function* loud() { for (const x of words()) { yield x + "!"; } }
for (const x of loud()) { console.log(x); break; }
for (const x of loud()) console.log(x);

// an iterator written by hand
class Counter {
    closed = 0;
    i = 0;
    next() { return { value: "v" + this.i++, done: this.i > 3 }; }
    return() { this.closed++; return { value: "", done: true }; }
    [Symbol.iterator]() { return this; }
}
const counter = new Counter();
for (const x of counter) { console.log(x); break; }
console.log(counter.closed);
// a pattern that takes fewer than there are
const [w1] = numbers();
console.log(w1);
const [w2] = words();
console.log(w2);
console.log("done.");
