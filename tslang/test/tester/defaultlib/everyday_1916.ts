// A pattern default that returns nothing (#1918), an array pattern's default shorter than the pattern (#1920), a module's
// const of a function with untyped parameters (#1922), private members read through any and a static field's class
// expression (#1923), an empty class expression (#1925), an object literal's setter-only and getter-only accessors read
// through any (#1926), new of a generic class in a function returning its specialization (#1929), the number of an any
// holding a class with valueOf (#1902), a promise chain after a callback with no return value (#1892),
// a function's name (#1912), globalThis itself (#1914), a class's string index signature written (#1876)

let ran = 0;
function nothing() { ran++; }
function withDefault({ x = nothing() } = {}) { return x === undefined; }

function first([x] = []) { return x; }
function nested([[a, b, c] = [4, 5, 6]] = []) { return a + b + c; }

function check(args) { return args.n; }
const alias = check;

class Outer {
    static B = class {
        #m() { return "inner"; }
        static access(o: any) { return o.#m(); }
        n() { return 1; }
    };
}

const Priv = class {
    #m() { return "p"; }
    static access(o: any) { return o.#m(); }
};

const Empty = class {};
const Typed = class { x: number; };

class Box<T> { constructor(public v: T) {} }
function makeBox(): Box<number> { return new Box(5); }

class Three { valueOf() { return 3; } }

async function one() { return 1; }
function selfName() { return selfName.name; }
function named() { return 1; }
const arrowNamed = (x: number) => x;
let chained = 0;

let seen: any = 0;
const acc = { v: 1, set foo(n: number) { this.v = n; seen = this; }, get bar() { return 9; } };

class Registry1876 { [key: string]: any; register(n: string, v: number) { this[n] = v; } read(n: string) { return this[n]; } }
class Counts1876 { [word: string]: number; }

function main() {
    // #1918
    assert(withDefault() && ran == 1, "a default that returns nothing is undefined, after its call");
    assert(withDefault({ x: 1 }) == false && ran == 1, "a default not taken is not run");

    // #1920
    assert(first() === undefined, "a missing place of a short default is undefined");
    assert(first([5]) == 5, "a place given");
    assert(nested() == 15, "a nested pattern's default");

    // #1922
    assert(alias({ n: 2 }) == 2, "a call through a module's const");

    // #1923
    assert(Outer.B.access(new Outer.B()) == "inner", "a private method of a static field's class expression through any");
    assert(new Outer.B().n() == 1, "a method of a static field's class expression");
    assert(Priv.access(new Priv()) == "p", "a private method through any");

    // #1925
    const e = new Empty();
    assert(e instanceof Empty, "new of an empty class expression");
    const t = new Typed();
    t.x = 3;
    assert(t.x == 3, "new of a class expression with a typed field");

    // #1926
    const a: any = acc;
    assert(a.foo === undefined, "a setter-only accessor reads as undefined through any");
    assert(a.bar == 9, "a getter-only accessor reads through any");
    a.foo = 4;
    assert(acc.v == 4 && seen === acc, "a setter called through any, its this the object");

    // #1902
    const cv: any = new Three();
    assert(cv < 5 && cv * 2 == 6, "a class's integer valueOf through any");

    // #1892
    one().then((v) => { chained += v; }).then(() => { chained += 10; });
    assert(chained == 11, "then after a callback with no return value");

    // #1912
    assert(selfName() == "selfName" && named.name == "named" && arrowNamed.name == "arrowNamed", "a function's name");

    // #1876
    const registry = new Registry1876();
    registry.register("x", 5);
    registry["y"] = 7;
    assert(registry.read("x") == 5 && registry["x"] == 5 && registry.read("y") == 7, "a class's string index");
    const counts = new Counts1876();
    for (const w of ["a", "b", "a"]) counts[w] = (counts[w] ?? 0) + 1;
    assert(counts["a"] == 2 && counts["b"] == 1, "a class's number entries");

    // #1914
    assert(typeof globalThis == "object", "globalThis is an object");

    // #1929
    assert(makeBox().v == 5, "new of a generic class returned as its specialization");

    print("done.");
}
