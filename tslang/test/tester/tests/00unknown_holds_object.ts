// An `unknown` holds what an `any` does, the same box (#2793): under -mm=own a parameter's object asserted through it was
// freed twice. The object is used again after each function here, and new ones are made in between.
interface HasA { a: number }
interface HasB { b: number }

class Both implements HasA, HasB {
    a = 1;
    b = 2;
}

let made = 0;

function makeOthers() {
    for (let i = 0; i < 50; i++) {
        const other = new Both();
        other.a = i;
        made += other.a;
    }
}

function throughUnknown(x: Both) {
    return (x as unknown as Both).b;
}

function toUnrelated(x: HasA) {
    return (x as unknown as HasB).b;
}

function inLocal(x: Both) {
    const u: unknown = x;
    return (u as Both).a;
}

function readTwice(x: Both) {
    const u: unknown = x;
    const back = u as Both;
    return back.a + back.b;
}

function text(s: string) {
    return (s as unknown as string).length;
}

assert(throughUnknown(new Both()) == 2, "through unknown");
assert(toUnrelated(new Both()) == 2, "to an unrelated interface");
assert(inLocal(new Both()) == 1, "in a local");
assert(readTwice(new Both()) == 3, "read twice");
assert(text("a" + made) == 2, "a text");

function kept() {
    const o = new Both();
    const sum = throughUnknown(o) + toUnrelated(o) + inLocal(o) + readTwice(o);
    makeOthers();
    return sum + o.a * 100 + o.b * 10;
}

assert(kept() == 128, "used after");

// held by the unknown itself
function holds() {
    let u: unknown = new Both();
    u = new Both();
    makeOthers();
    return (u as Both).b;
}

assert(holds() == 2, "held");
print("done.");
