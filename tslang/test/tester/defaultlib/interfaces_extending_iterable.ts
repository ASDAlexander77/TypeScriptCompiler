// An interface that extends Iterable is what has `[Symbol.iterator]`: a class whose method gives an Iterator, a Generator, an
// IterableIterator or has no type written is one, and is iterated, spread and given on as an Iterable (#3024)
interface Col<T> extends Iterable<T> { readonly size: number; add(x: T): void; }

class A<T> implements Col<T> {
    private xs: T[] = [];
    get size() { return this.xs.length; }
    add(x: T) { this.xs.push(x); }
    *[Symbol.iterator](): Iterator<T> { for (const x of this.xs) yield x; }
}
class B<T> implements Col<T> {
    private xs: T[] = [];
    get size() { return this.xs.length; }
    add(x: T) { this.xs.push(x); }
    *[Symbol.iterator](): Generator<T> { for (const x of this.xs) yield x; }
}
class C<T> implements Col<T> {
    private xs: T[] = [];
    get size() { return this.xs.length; }
    add(x: T) { this.xs.push(x); }
    *[Symbol.iterator]() { for (const x of this.xs) yield x; }
}
class D<T> implements Col<T> {
    private xs: T[] = [];
    get size() { return this.xs.length; }
    add(x: T) { this.xs.push(x); }
    [Symbol.iterator](): IterableIterator<T> { return this.xs[Symbol.iterator](); }
}

function sum(i: Iterable<number>) { let t = 0; for (const x of i) t += x; return t; }
function show(name: string, c: Col<number>) {
    c.add(4);
    c.add(5.5);
    for (const x of c) console.log(name, x);
    console.log([...c], sum(c), c.size, Array.from(c).length, new Set(c).size);
    for (const x of c) { if (x > 1) break; }
    const [first] = [...c];
    console.log(first);
}
show("A", new A<number>());
show("B", new B<number>());
show("C", new C<number>());
show("D", new D<number>());

// an interface with a member that may be missing, seen as its `unknown` version (#3025)
interface P<T> { v: T; o?: T; n?: number; }
const p: P<string> = { v: "a", o: "b" };
const u: P<unknown> = p;
console.log(u.v, u.o, u.n);
p.o = "c";
console.log(u.o);
p.o = undefined;
console.log(u.o, u.o === undefined);
u.o = "w";
console.log(p.o);
u.n = 3;
console.log(u.n);
u.o = undefined;
console.log(p.o);
console.log("done.");
