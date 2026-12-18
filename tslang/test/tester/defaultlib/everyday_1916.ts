// A pattern default that returns nothing (#1918), an array pattern's default shorter than the pattern (#1920), a module's
// const of a function with untyped parameters (#1922), an empty class expression (#1925), an object literal's setter-only
// and getter-only accessors read through any (#1926)

let ran = 0;
function nothing() { ran++; }
function withDefault({ x = nothing() } = {}) { return x === undefined; }

function first([x] = []) { return x; }
function nested([[a, b, c] = [4, 5, 6]] = []) { return a + b + c; }

function check(args) { return args.n; }
const alias = check;

const Empty = class {};
const Typed = class { x: number; };

let seen: any = 0;
const acc = { v: 1, set foo(n: number) { this.v = n; seen = this; }, get bar() { return 9; } };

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

    print("done.");
}
