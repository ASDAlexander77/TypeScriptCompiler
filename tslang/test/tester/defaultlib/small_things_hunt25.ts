// replace: a group that took no part is undefined where its parameter can say so (#2372)
console.log("ab".replace(/(a)|(b)/g, (all, x, y) => "[" + x + "," + y + "]"));
console.log("a1b".replace(/([a-z])(\d)?/g, (all, x, d) => x + (d ?? "-")));
console.log("a1b".replace(/([a-z])(\d)?/g, (all, x: string, d: string | undefined, at: number) => `${x}${d === undefined}${at + 1}`));
console.log("k=v; q".replace(/(\w)(=(\w))?/g, (_, k, eq, v) => v ? v.toUpperCase() + k : k.toUpperCase()));
console.log("x-y".replace(/(\w)-(\w)/, (_, a, b) => b + a));
const re = /(x)|(y)/g;
console.log("xy".replace(re, (m, a: string | undefined, b: string | undefined) => a ? "1" : b ? "2" : "3"));
console.log("ab".replace(/(a)|b/g, (m, ...rest) => rest.length + (rest[0] === undefined ? "u" : "a")));

// an optional method whose result may be undefined (#2373)
interface Plugin { up?(n: number): void | (() => void); size?(): number | undefined; }
const plugins: Plugin[] = [{ up(n) { return () => console.log("down" + n); }, size() { return 4; } }, {}];
const down = plugins[0].up?.(1);
if (typeof down === "function") down();
console.log(plugins[1].up?.(1), plugins[0].size?.(), plugins[1].size?.());

// a chain after an optional call (#2375), and values that are 0 or "" (#2376)
type Holder = { b?: () => number[]; s?: () => string };
const empty: Holder = {};
const full: Holder = { b: () => [7, 8], s: () => "abc" };
console.log(empty.b?.()[0], empty.s?.().length, full.b?.()[1], full.s?.().length);
const sizes = (n?: number, s?: string) => [n?.toFixed(1).length, s?.trim().length];
console.log(sizes(0, ""), sizes());

// functions that are not there (#2377, #2378)
console.log(empty.b, empty, full);
let nothing: (() => number) | null = null;
console.log(nothing, [nothing]);

// a bigint negated is a bigint (#2384)
const five = 5n;
const negated = (x: bigint) => -x;
console.log(-five, -(five + 1n), -5n, typeof -five, negated(3n) * 2n, ~five, -negated(-2n));

// numeric keys are printed, and first (#2385)
const byNumber = { x: 3, 2: "b", 1: "a" };
console.log(byNumber, [byNumber]);
interface Numbered { 1: string; }
const numbered: Numbered = { 1: "z" };
console.log(numbered);

// a generic instance's typeof test beside another (#2387)
function keysOf<T>(x: T): string {
    if (x && typeof x === "object") return Object.keys(x).join();
    return x && typeof x === "string" ? x.toUpperCase() : "none";
}
console.log(keysOf({ a: 1, b: 2 }), keysOf(5), keysOf("s"), keysOf(true));

// a string's member by its name (#2390)
const word = "abc";
const member = "length";
console.log("abc"["length"], word[member] + 1, word["1"], word[0]);

// Disposable (#2386)
class Resource implements Disposable {
    constructor(private name: string) { console.log("open " + name); }
    [Symbol.dispose]() { console.log("close " + this.name); }
}
function use(d: Disposable) { d[Symbol.dispose](); }
{
    using a = new Resource("a");
    using b = new Resource("b");
    console.log("body");
}
use(new Resource("c"));

console.log("done.");
