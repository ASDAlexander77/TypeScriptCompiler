// One of two classes chosen where their base is wanted: by a callback (#3037), an override with fewer parameters than the generic method it
// is (#3038), and an object made in a branch and seen there as its base class (#3044)
function same(name: string, got: string, expected: string) {
    if (got != expected) { print(name, got, expected); throw "failed"; }
}

abstract class Opt<T> {
    abstract flatMap<U>(fn: (v: T) => Opt<U>): Opt<U>;
    abstract or(d: T): T;
    filter(p: (v: T) => boolean): Opt<T> { return this.flatMap((v) => (p(v) ? this : new None<T>())); }
}
class Some<T> extends Opt<T> {
    value: T;
    constructor(v: T) { super(); this.value = v; }
    flatMap<U>(fn: (v: T) => Opt<U>): Opt<U> { return fn(this.value); }
    or(): T { return this.value; }
}
class None<T> extends Opt<T> {
    flatMap<U>(): Opt<U> { return new None<U>(); }
    or(d: T): T { return d; }
}
const three: Opt<number> = new Some(3);
same("filter", `${three.filter((x) => x > 2).or(0)} ${three.filter((x) => x > 5).or(7)}`, "3 7");
same("none", `${three.filter((x) => x > 5).flatMap((x) => new Some(x + 1)).or(8)}`, "8");
const chosen = three.flatMap((v) => v > 5 ? three : new None<number>());
same("chosen", `${chosen.or(1)}`, "1");

class Base { n = 1; }
class Derived extends Base { k = 3; }
class Further extends Derived { z = 5; }
const other: Base = new Derived();
// (-mm=rc freed the object of a branch, seen as its base class, #3044)
function baseOf(a: Base | null) { const r = a ?? (new Derived() as Base); return r.n; }
function oneOf(c: number) { const r = c > 1 ? other : c > 0 ? new Further() : new Derived(); return r.n; }
function either(a: Base | null) { return a || (new Further() as Base); }
let total = 0;
for (let i = 0; i < 300; i++) total += baseOf(null) + oneOf(i % 3) + either(null).n;
same("upcast", `${total}`, "900");
print("done.");
