// a union asserted to be one of its members: what is of another kind is a TypeError (#2431)
type Obj = { a: number };
class Box { v = 3; }
type Fn = () => number;

function pick(k: number): number | number[] | Obj | Box {
    if (k == 0) return 5;
    if (k == 1) { const a: number[] = [1, 2]; return a; }
    if (k == 2) { const o: Obj = { a: 6 }; return o; }
    return new Box();
}

function pickArrays(k: number): number | string[] | number[] {
    if (k == 0) return 5;
    if (k == 1) { const a: string[] = ["x"]; return a; }
    const b: number[] = [1, 2, 3];
    return b;
}

function pickFn(k: number): number[] | string | Fn {
    if (k == 0) return "s";
    if (k == 1) { const a: number[] = [1]; return a; }
    const f: Fn = () => 8;
    return f;
}

function throws(f: () => void): boolean {
    try { f(); } catch (e) { return true; }
    return false;
}

function main() {
    assert((pick(1) as number[]).length == 2, "an array beside a number, an object and a class");
    assert((pick(2) as Obj).a == 6, "an object");
    assert((pick(3) as Box).v == 3, "a class");
    assert((pickArrays(2) as number[]).length == 3, "one of two arrays");
    assert((pickArrays(1) as string[])[0] == "x", "the other");
    assert((pickFn(2) as Fn)() == 8, "a function");
    assert((pickFn(0) as string) == "s", "a string beside a function");

    assert(throws(() => { print((pick(0) as number[]).length); }), "a number is no array");
    assert(throws(() => { print((pick(2) as number[]).length); }), "nor an object");
    assert(throws(() => { print((pick(1) as Obj).a); }), "an array is no object");
    assert(throws(() => { print((pickArrays(1) as number[]).length); }), "one array is not the other");
    assert(throws(() => { print((pickFn(1) as Fn)()); }), "an array is no function");
    assert(throws(() => { print(pickFn(2) as string); }), "a function is no string");
    print("done.");
}
