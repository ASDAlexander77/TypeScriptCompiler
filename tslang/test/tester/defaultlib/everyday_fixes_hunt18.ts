// Everyday programs that differed from Node (hunt 18), in every memory model.

// #2225, #2241: a static method given its class as `this`
class Animal {
    static create<T extends Animal>(this: new (n: string) => T, n: string): T { return new this(n); }
    constructor(public name: string) { }
}
class Dog extends Animal { legs = 4; }
abstract class Base {
    static make<T extends Base>(this: new (n: string) => T, n: string): T { return new this(n); }
    constructor(protected readonly name: string) { }
    abstract s(): string;
}
class Derived extends Base { s() { return this.name + "!"; } }

// #2229: an enum by a union of its names
enum Flag { None = 0, A = 1, B = 2 }
type Name = keyof typeof Flag;

// #2230: a static generic method of a generic class, given an Iterable
class Stack<T> {
    xs: T[] = [];
    static from<U>(xs: Iterable<U>): Stack<U> { const s = new Stack<U>(); for (const x of xs) s.xs.push(x); return s; }
}

// #2233: a class's own toString before its tag
class Tagged { toString() { return "text"; } get [Symbol.toStringTag]() { return "Tag"; } }

// #2234: an array of functions given to a generic call
const pipe = <T>(d: T, fs: ((c: T) => T)[]) => fs.reduce((a, f) => f(a), d);

function classes() {
    console.log(Animal.create("p").name, Dog.create("q").name, Dog.create("q").legs);
    console.log(Derived.make("Rex").s());
    console.log(Stack.from("abc").xs, Stack.from([1, 2]).xs);
    const m = new Tagged();
    console.log(`${m}`, String(m), "" + m);
}

function calls() {
    const ks: Name[] = ["A", "B"];
    for (const k of ks) console.log(Flag[k]);
    console.log(pipe(3, [c => c + 1, c => c * 2]));
}

function objects() {
    console.log(JSON.stringify(Object.groupBy(["a", "bb"], x => x.length)));
    const m: Record<string, { q: number }> = { z: { q: 1 } };
    for (const k in m) { for (const j in m[k]) console.log(k, j); }
    const s = Symbol("d");
    console.log({ [s]: 1, z: 2 });
}

function main() {
    classes();
    calls();
    objects();
    console.log("done.");
}
