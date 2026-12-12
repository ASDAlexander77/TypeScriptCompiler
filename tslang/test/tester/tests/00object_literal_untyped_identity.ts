// Object-literal references, stage 3 (#1205): an untyped object literal is an object too, as in JavaScript - `o === o`,
// an alias that writes, a field holding it. Its integer fields stay s32 (USER RULING 2026-12-12): given for a type with a
// number field it is a copy, said with a warning ("Cloned object is used"), so these use number fields or no type.

function sameAny(p: object, q: object) { return p === q; }

function bumpN(p: { a: number }) { p.a += 10; }

function main() {
    const o = { a: 1, s: "x" };
    assert(o === o, "o === o");
    const alias = o;
    alias.a = 5;
    assert(o.a == 5 && alias === o, "an alias writes the object");
    assert(sameAny(o, alias), "as an object");

    const holder = { inner: o };
    holder.inner.s = "y";
    assert(o.s == "y", "a field holds the object");

    // number fields: the parameter is the object
    const n = { a: 1 as number };
    bumpN(n);
    assert(n.a == 11, "given for its own type, the same object");

    // array elements are the objects
    const list = [{ k: 1 }, { k: 2 }];
    const first = list[0];
    first.k = 7;
    assert(list[0].k == 7, "an element is the object");

    // numeric keys and destructuring of a boxed literal
    const car = { 7: "Mazda", m: { b: "Jeep" } };
    assert(car[7] == "Mazda" && car.m.b == "Jeep");
    let { 0: z, 1: w } = { 0: 10, 1: "hello" };
    assert(z == 10 && w == "hello");

    print("done.");
}
