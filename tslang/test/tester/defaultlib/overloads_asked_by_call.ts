// What a call of an overloaded function gives is what the signature it is a call of says, one with type parameters or literal parameter
// types too (#3039); `q[k] ??= isList ? [] : {}` of an `any` (#3041)
function pipe<A, B>(a: A, f: (a: A) => B): B;
function pipe<A, B, C>(a: A, f: (a: A) => B, g: (b: B) => C): C;
function pipe(v: unknown, ...fns: ((x: any) => unknown)[]): unknown {
    let r = v;
    for (const f of fns) r = f(r);
    return r;
}
console.log(pipe([1, 2], (x) => x.length) + 1);
const text = pipe(3, (x) => x + 1, (y) => "s" + y);
console.log(text.length, text.toUpperCase());

function first<T>(xs: T[]): T | undefined;
function first<T>(xs: T[], n: number): T[];
function first<T>(xs: T[], n?: number): T | T[] | undefined { return n === undefined ? xs[0] : xs.slice(0, n); }
console.log(first([1, 2, 3], 2).length, first(["a"])?.length);

interface Link { href: string }
interface Input { type: string }
function make(tag: "a"): Link;
function make(tag: "input"): Input;
function make(tag: string): Link | Input { return tag === "a" ? { href: "h" } : { type: "t" }; }
console.log(make("a").href, make("input").type);

function shape(tag: "a"): { href: string };
function shape(tag: "b"): { type: string };
function shape(tag: string): any { return tag === "a" ? { href: "h" } : { type: "t" }; }
console.log(shape("a").href, shape("b").type);

const query: any = {};
for (const key of ["list", "map", "list"]) {
    query[key] ??= key === "list" ? [] : {};
    if (key === "list") query[key].push(key.length);
    else query[key].size = key.length;
}
console.log(JSON.stringify(query));
console.log("done.");
