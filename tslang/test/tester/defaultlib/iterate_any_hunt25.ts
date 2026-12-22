// what an any holds, iterated (#2389): a Set, a Map, a generator and an object with an iterator of its own gave nothing
class Pair {
    *[Symbol.iterator]() { yield 1; yield 2; }
}
const counter = {
    [Symbol.iterator]() {
        let c = 0;
        return { next: () => ({ value: c++, done: c > 3 }) };
    }
};
function* letters() {
    try { yield "x"; yield "y"; yield "z"; } finally { console.log("closed"); }
}
const all: any[] = [new Set([1, 2]), new Map([["a", 1]]), "héy", [1, "b"], new Pair(), counter, letters()];
for (const a of all) console.log([...a]);

const set: any = new Set(["p", "q"]);
let text = "";
for (const x of set) text += x;
console.log(text, Array.from(set).length, new Set(set).size);

const one: any = letters();
for (const x of one) { console.log(x); break; }

const c: any = counter;
const [first, second] = c;
console.log(first, second);
const list: any = [3, 4];
const [p, q, r] = list;
console.log(p, q, r, Math.max(...list));

function nameOf(f: () => void): string {
    try { f(); return "none"; } catch (e) { return (e as Error).name; }
}
const plain: any = { a: 1 };
const five: any = 5;
const nothing: any = undefined;
console.log(nameOf(() => { for (const x of plain) console.log(x); }));
console.log(nameOf(() => { console.log([...five]); }));
console.log(nameOf(() => { for (const x of nothing) console.log(x); }));

// a generator given to a Map or a Set (#2388)
function* pairs(): Generator<[number, string]> { yield [1, "a"]; yield [2, "b"]; }
function* nums(): Generator<number> { yield 1; yield 1; yield 5; }
const map = new Map(pairs());
console.log(map, map.get(2), new Set(nums()));
console.log("done.");
