// Everyday programs that differed from Node (hunt 16), in every memory model.

// #2177: a Set of an object of a class with [Symbol.iterator]
class Items { items = [1, 2]; *[Symbol.iterator]() { for (const c of this.items) yield c; } }

// #2192: the name of a class
const Named = class Inner { v = 1 };
const Unnamed = class { v = 2 };
class Declared { }

// #2195: a module's variable assigned in the condition
class Node1 { v: number; constructor(v: number) { this.v = v; } }
function make(n: number): Node1 | null { return n > 2 ? null : new Node1(n); }
let at = 0;
let held: Node1 | null;

const re = /\d/g;
const digits = "a1b2";
let match: RegExpExecArray | null;

function* numbers() { yield 1; }

function named(n: number) { return n; }
const arrow = (n: number) => n + 1;

function main() {
    const l = new Items();
    const s = new Set(l);
    console.log(s.has(2), s.size);

    console.log(new Named().v, Named.name, Unnamed.name, Declared.name);

    // #2188: accessors printed as such
    const o = { a: 1, get b() { return this.a + 1; }, set b(v) { this.a = v; } };
    console.log(o);
    console.log({ get z() { return 1; } }, { set q(v: number) { } });

    // #2194: a spread of null, undefined, and an array
    const f = { ...null, ...undefined, k: 1 };
    console.log(f);
    console.log({ ...[1, 2] }, { ...["a", "b"] });

    // #2189: a number and a bigint in an any
    const a: any = 5;
    const big: any = 5n;
    console.log(5n == a, a == 5n, big == a, big === a, big != a, big > 4);

    while ((held = make(at++)) !== null) console.log(held.v);
    while ((match = re.exec(digits)) !== null) console.log(match.index, match[0]);

    // #2184: a generator's object
    console.log(numbers());

    // #2186: the names of functions held in an array
    console.log([named, arrow]);
    console.log("done.");
}
