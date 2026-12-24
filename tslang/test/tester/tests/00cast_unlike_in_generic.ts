// A cast to a type the value is not of, in a function made for given types, may be code they never reach: it is no compile
// error, and throws where it is reached (#2437)
type P = { city?: string };

function numberOf<T>(value: T): number {
    if (typeof value == "number") return <number>value;
    return -1;
}

function forced<T>(value: T): number {
    return <number>value;
}

function throws(f: () => void): boolean {
    try {
        f();
    } catch (e) {
        return true;
    }

    return false;
}

class C { x = 5; }

const p: P = { city: "a" };
assert(numberOf(p) == -1);
assert(numberOf([1, 2]) == -1);
assert(numberOf(7) == 7);
assert(numberOf(2.5) == 2.5);

assert(forced(3) == 3);
assert(throws(() => { forced(p); }));
assert(throws(() => { forced([1, 2]); }));

// a member of a union that is not of the type asked for: the others are read, and that one throws
function pick(n: number): number | { c: string } {
    if (n > 0) return { c: "text" };
    return n;
}

assert((pick(1) as { c: string }).c == "text");
assert(throws(() => { print((pick(0) as { c: string }).c); }));

print("done.");
