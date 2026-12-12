// Object-literal references under -mm=own (stage 4): a value of an object type is one object, owned once; the same
// program under gc, rc and none prints the same.

class C { n = 1; }

// a literal made for a call, holding a borrowed object: a borrowing record in an object box
function label(x: { label: C }) { return x.label.n; }

// a method's `this` is the object, and its change is seen through the caller's
function bump(o: { x: number; inc(): void }) { o.inc(); }

// a method read out of a method field: what it returns is the caller's
type B = { kind: "b"; method(x: number): string };
function invoke(item: B) { return item.kind === "b" ? item.method(42) : "z"; }

// an interface made of an object of fields is a view of it
interface Options<T> { produce: () => T }
function readOptions(o: Options<number>) { return o.produce(); }
interface N { s: string; v: number }

// the rest of an optional object
type U = { a: number; s: string; t: string };
function restOf(u: U | undefined) {
    if (!u) return "none";
    const { a, ...rest } = u;
    return rest.s + rest.t + a;
}

// a global's initializer converting a literal to another layout for a call
function wrap<X>(x: X): { x: X } { return { x }; }
function call<A extends unknown[], T>(x: { x: (...args: A) => T }, ...args: A): T { return x.x(...args); }
const kept = call(wrap(<T>(x: T) => x), 1);

function main() {
    let o = new C();
    const a = { x: 0, inc() { this.x = this.x + 1; } };
    let t = 0;
    for (let i = 0; i < 1000; i++) {
        t += label({ label: o });
        bump(a);
    }
    assert(t == 1000 && a.x == 1000 && o.n == 1);

    assert(invoke({ kind: "b", method(x: number) { return "n" + x; } }) == "n42");

    let held = { produce: () => 46 };
    const q: Options<number> = held;
    assert(q.produce() / 4 == 11.5 && readOptions(held) / 4 == 11.5);

    let total: number = 0;
    for (let i = 0; i < 1000; i++) {
        const v = { s: "a" + i, v: i as number };
        const n: N = v;
        total += n.s.length + n.v;
    }
    assert(total == 3890 + 499500);

    assert(restOf({ a: 1, s: "x", t: "y" }) == "xy1" && restOf(undefined) == "none");

    // a plain-data literal given for `any` stays a value in its box
    const boxed: any = { a: 1 };
    const back = <{ a: number }>boxed;
    assert(back.a == 1);

    assert(kept == 1);

    print("done.");
}
