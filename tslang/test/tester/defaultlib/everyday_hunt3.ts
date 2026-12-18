// Everyday programs, compared with Node (3): each was refused, crashed, or gave something else

// `Array(n).fill(x)` given as an array of a literal union (#1797)
type Cell = "X" | "O" | " ";
function filledArrays() {
    const b: Cell[] = Array(9).fill(" ");
    const c: string[] = new Array(3).fill("x");
    assert(b.length == 9 && b[4] == " " && c.join("") == "xxx");
}

// `??=`, `||=` and `&&=` of an optional field of an interface (#1798, #1799)
interface Config { tags?: string[]; retries?: number; name?: string; verbose?: boolean }
function logicalAssignments() {
    const c: Config = {};
    c.tags ??= [];
    c.tags.push("x");
    assert(c.tags.length == 1);
    const d: Config = { name: "" };
    d.retries ??= 3;
    d.name ||= "default";
    d.verbose &&= false;
    assert(d.retries == 3 && d.name == "default" && d.verbose === undefined);
}

// a recursive call with an `Array.isArray`-narrowed unknown (#1802)
function flat(a: unknown[]): unknown[] {
    let acc: unknown[] = [];
    for (const x of a) acc = Array.isArray(x) ? acc.concat(flat(x)) : acc.concat([x]);
    return acc;
}

function count(a: unknown[]): number {
    let n = 0;
    for (const x of a) {
        if (Array.isArray(x)) n += count(x);
        else n += 1;
    }
    return n;
}

function flattened() {
    assert(flat([1, [2, [3, [4]], 5]]).join(",") == "1,2,3,4,5");
    assert(count([1, [2, [3, [4]], 5]]) == 5);
}

// hasOwnProperty, of a record and of an object (#1803)
function ownProperties() {
    const scores: Record<string, number> = { ann: 90 };
    assert(scores.hasOwnProperty("ann") && !scores.hasOwnProperty("bob"));
    const o = { a: 1 };
    assert(o.hasOwnProperty("a") && !Object.prototype.hasOwnProperty.call(o, "b"));
}

// JSON.parse given to an interface of fields (#1804)
interface Order { id: number; note: string }
interface Note { id: number; note: string | null; extra?: number }
function parsedInterfaces() {
    const back: Order = JSON.parse('{"id":7,"note":"n"}');
    assert(back.id == 7 && back.note == "n");
    const other = <Order>JSON.parse('{"id":8,"note":"m"}');
    assert(other.id + 1 == 9 && other.note.length == 1);
    const n: Note = JSON.parse('{"id":1,"note":null}');
    assert(n.id == 1 && n.note === null);
}

// an array of arrays made by Array.from of a conditional (#1807)
type M = number[][];
const identity = (n: number): M => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
function arraysFrom() {
    assert(JSON.stringify(identity(3)) == "[[1,0,0],[0,1,0],[0,0,1]]");
    const row: number[] = Array.from({ length: 2 }, (_, j) => (j === 0 ? 1 : 0));
    assert(row.join(",") == "1,0");
}

// `x?.join()` of a tuple or null, and of a match result (#1808)
function optionalJoins() {
    const found: [number, number] | null = [1, 2];
    assert(found?.join(",") == "1,2");
    const none: [number, number] | null = null;
    assert(none?.join(",") === undefined);
    const m = "a1b22".match(/\d+/g);
    assert(m?.join("|") == "1|22");
}

// an array literal of null, undefined and other values (#1809)
function mixedLiterals() {
    const xs = [null, undefined, "abc", 1.5, false];
    assert(xs.length == 5 && typeof xs[2] == "string" && typeof xs[0] == "object");
}

// a generic class with swap() and a generic method (#1810)
class Pair<A, B> {
    constructor(readonly first: A, readonly second: B) { }
    swap(): Pair<B, A> { return new Pair(this.second, this.first); }
    map<C>(f: (a: A) => C): Pair<C, B> { return new Pair(f(this.first), this.second); }
}

function genericPairs() {
    const p = new Pair(1, "one");
    assert(p.swap().first == "one" && p.map(x => x * 2.5).first == 2.5);
}

// the result of an overloaded function is of the overload called (#1811)
function pick(x: string): string;
function pick(x: number): number;
function pick(x: string | number): string | number {
    return typeof x === "string" ? x.toUpperCase() : x * 2;
}

function overloads() {
    const a = pick("abc");
    assert(a.length == 3 && pick(21) + 1 == 43);
}

// a record read of an unknown (#1812)
function get(a: unknown, k: string): unknown {
    return (a as Record<string, unknown>)[k];
}

function recordReads() {
    assert(get({ a: 1 }, "a") == 1);
}

// Promise.any (#1813)
async function f(id: number): Promise<number> {
    if (id < 0) throw new Error("bad");
    return id;
}

async function promiseAny() {
    assert((await Promise.any([f(-3), f(5)])) == 5);
}

// a tuple spread into a call with an optional parameter more (#1814)
function fmt(a: string, b: number, c?: boolean) { return `${a}-${b}-${c ?? "none"}`; }
function spreadTuples() {
    const args: [string, number] = ["x", 5];
    assert(fmt(...args) == "x-5-none" && fmt(...args, true) == "x-5-true");
}

// a field initialized by an integer that the interface it implements has as a number (#1815)
interface Animal { name: string; legs?: number }
class Dog implements Animal { constructor(public name: string) { } legs = 4; }
function implementedFields() {
    const a: Animal = new Dog("rex");
    assert(a.name == "rex" && a.legs == 4);
}

async function main() {
    filledArrays();
    logicalAssignments();
    flattened();
    ownProperties();
    parsedInterfaces();
    arraysFrom();
    optionalJoins();
    mixedLiterals();
    genericPairs();
    overloads();
    recordReads();
    await promiseAny();
    spreadTuples();
    implementedFields();
    print("done.");
}
