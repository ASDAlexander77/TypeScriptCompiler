// Everyday programs, compared with Node (3): each was refused, crashed, or gave something else

// `Array(n).fill(x)` given as an array of a literal union (#1797)
type Cell = "X" | "O" | " ";
function filledArrays() {
    const b: Cell[] = Array(9).fill(" ");
    const c: string[] = new Array(3).fill("x");
    assert(b.length == 9 && b[4] == " " && c.join("") == "xxx");
}

// `??=` of an optional field the object has: the field is written, not a copy of it (#1798)
interface Config { tags?: string[] }
function logicalAssignments() {
    const c: Config = { tags: undefined };
    c.tags ??= [];
    c.tags.push("x");
    assert(c.tags.length == 1);
    c.tags ??= ["y"];
    assert(c.tags.length == 1 && c.tags[0] == "x");

    // ...and one the literal left out (#1798)
    const e: Config = {};
    e.tags ??= [];
    e.tags.push("z");
    assert(e.tags.length == 1 && e.tags[0] == "z");
}

// A literal given to an interface has a place for each optional field it leaves out, written later; one not set
// is not there for `in`, `Object.keys`, `for...in` and JSON (#1799)
interface Todo { id: number; title: string; done?: boolean; due?: string }
interface Inner { v?: number }
interface Outer { name: string; inner?: Inner; list?: Inner[] }
function keysOf(t: Todo) {
    let r = "";
    for (const k in t) r += k + ";";
    return r;
}
function makeTodo(id: number): Todo { return { id, title: "t" + id }; }
function optionalPlaces() {
    const t: Todo = { id: 1, title: "a" };
    assert(!("done" in t) && Object.keys(t).join(",") == "id,title" && keysOf(t) == "id;title;");
    assert(JSON.stringify(t) == "{\"id\":1,\"title\":\"a\"}");
    t.done ??= false;
    t.due = "mon";
    assert("done" in t && t.done === false && t.due == "mon");
    assert(Object.keys(t).join(",") == "id,title,done,due" && keysOf(t) == "id;title;done;due;");
    const a: any = t;
    assert("due" in a && !("nope" in a));

    // given to a parameter, returned, pushed into an array of the interface
    const todos: Todo[] = [];
    todos.push({ id: 2, title: "b" }, makeTodo(3));
    for (const x of todos) x.done ??= true;
    assert(todos[0].done === true && todos[1].done === true);

    // a literal inside one, and one through any
    const o: Outer = { name: "o" };
    o.inner ??= {};
    o.inner.v = 4;
    o.list ??= [];
    o.list.push({ v: 1 }, {});
    assert(JSON.stringify(o) == "{\"name\":\"o\",\"inner\":{\"v\":4},\"list\":[{\"v\":1},{}]}");
    assert(Object.keys(o.list[1]).length == 0);
    const p: Outer = { name: "p" };
    const ap: any = p;
    assert(!("inner" in ap));
    ap.name = "q";
    p.inner = { v: 5 };
    assert("inner" in ap && ap.name == "q" && p.inner.v == 5);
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

// `==` of a union that may be null and undefined (#1816); a boolean member and a string compare as numbers
function unionEquality() {
    const x: string | number | null | undefined = "abc";
    assert(x == "abc" && !(x != "abc") && x === "abc");
    let y: string | number | null | undefined;
    assert(!(y == "abc") && y != "abc");
    const xs = [null, undefined, "abc", 1.5, false];
    assert(xs[2] == "abc" && !(xs[1] == "abc") && xs[3] == 1.5 && !(xs[4] == "abc"));
    assert(xs[4] == "0" && !(xs[4] == "1"));
    assert(looseEquals(false, "0") && looseEquals(true, "1") && !looseEquals(true, "0") && !looseEquals(null, "x"));
}
function looseEquals(b: boolean | string | null | undefined, s: string) { return b == s; }

// `==` of a boolean and a string compares both as numbers (#1820)
function booleanStringEquality() {
    const b: boolean | string = false;
    assert(b == "0" && !(b == "1") && !(b != "0"));
    let t = true;
    assert(t == "1" && "1" == t && !(t == "") && t != "x");
}

// an object literal written through any into a field of an interface of fields only (#1818); an any holding
// undefined given as `T | undefined` is the empty one
interface Point2 { v: number; w?: string }
interface Holder { name: string; inner: Point2 }
function throughAny() {
    const h: Holder = { name: "h", inner: { v: 1 } };
    const ah: any = h;
    ah.inner = { v: 5 };
    assert(h.inner.v == 5 && h.inner.w === undefined);
    const q: any = { v: 7, w: "s" };
    const p: Point2 = q;
    assert(p.v == 7 && p.w == "s");
    const u: any = undefined;
    const s: string | undefined = u;
    const n: number | undefined = u;
    assert(s === undefined && typeof n == "undefined");
}

// a literal a `map` callback returns, given as an array of an interface, has its places (#1819)
interface Pt { x: number; y?: number }
function mappedPlaces() {
    const ps: Pt[] = [1, 2].map(x => ({ x }));
    ps[0].y = 9;
    assert(ps[0].y == 9 && Object.keys(ps[1]).join(",") == "x");
}

async function main() {
    filledArrays();
    logicalAssignments();
    optionalPlaces();
    unionEquality();
    booleanStringEquality();
    throughAny();
    mappedPlaces();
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
