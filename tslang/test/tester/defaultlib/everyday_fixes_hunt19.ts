// Hunt 19's fixes that every memory model has.

type EventMap = { a: number; b: void };
type Head<P extends string> = P extends `${infer H}.${infer R}` ? H : P;
type AtPath<T, P extends string> = P extends `${infer H}.${infer R}` ? H extends keyof T ? AtPath<T[H], R> : never
    : P extends keyof T ? T[P] : never;

// #2247: a void member of an event map
function emit<K extends keyof EventMap>(k: K, p: EventMap[K]) {
    console.log(k, p);
}

// #2248: a recursive arrow with a default of no written type
const walk = (b?: number, d = 0): string[] => (b === 3 ? [] : [b ?? 0]).flatMap(e => [`${e}`, ...walk(e + 1, d + 1)]);
const count = (b: number, d = 0): number[] => (b === 3 ? [] : [b]).flatMap(e => count(e + 1, 1));

// #2251: String.raw as a call
const tag = (s: TemplateStringsArray, ...v: string[]) => String.raw(s, ...v);

// #2254: an object or false
function certOf(tls: { cert: string } | false = false) {
    return tls ? tls.cert.length : -1;
}

const half = <T>(d: T, f: { g: (c: T) => T }) => f.g(d);

function applyAll(...f: ((x: any) => string)[]) {
    return f[0](5);
}

function main() {
    emit("a", 1);
    emit("b", undefined);
    console.log(walk(), count(0, 1));

    // #2250
    const list = { *[Symbol.iterator]() { yield 1; yield 2; } };
    console.log(new Set(list).size, new Set<number>(list).has(2));
    const byName = new Map([["a", 1], ["b", 2]]);
    console.log(new Set(byName.keys()).size, new Set(byName.values()).has(2), new Map(byName.entries()).get("b"));

    console.log(tag`x${"1"}\n`, String.raw({ raw: ["a", "b", "c"] }, 1, true));
    console.log(certOf(), certOf({ cert: "c" }));

    // #2255: an empty array beside one of strings
    const inv = [{ t: ["x", "y"] }, { t: [] }];
    console.log(inv[0].t.includes("x"), inv[1].t.includes("x"), inv[0].t[1]);

    // #2256: a number, not an integer
    console.log(half(3, { g: c => c / 2 }));

    // #2257
    console.log(applyAll(String));

    // #2258: a symbol in a literal, printed
    const s = Symbol("s");
    console.log({ i: s, n: undefined });
    console.log({ i: Symbol("q") });

    // #2259: two class expressions of one name
    const o = { a: class Foo { x = 1; }, b: class Foo { y = 2; self() { return new Foo().y; } } };
    console.log(new o.a().x, new o.b().y, new o.b().self());

    // #2260: computed keys in their order
    let i = 0;
    const next = () => ++i;
    console.log({ [`k${next()}`]: next(), [next()]: "n" }, i);

    // #2261: a replacer with the offset
    console.log("a1b22".replace(/([a-z])(\d+)/g, (_, l: string, d: string, off: number) => `${l}${+d * 2}@${off + 1};`));
    console.log("a1b22".replace(/([a-z])(\d+)/g, (m, l, d, off) => `${l}${d}@${off + 1};`));
    console.log("a-b".replace("-", (m, off) => `<${off + 1}>`));

    // #2262: template literal types with infer
    const head: Head<"a.b"> = "a";
    const at: AtPath<{ a: { b: number } }, "a.b"> = 5;
    console.log(head, at + 1);

    // #2263: a string's method bound to its string
    const has = "abc".includes.bind("abc");
    console.log(has("a"), has("z"), "abc".indexOf.bind("abc")("c"));

    console.log("done.");
}
