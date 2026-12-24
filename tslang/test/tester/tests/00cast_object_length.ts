// An array and a string are an object of a `length` where that is all that is wanted (#2440), an object type with a call
// signature is a function where one is wanted (#2441; one that captures: 00callable_object_as_function.ts), and a @value
// class is a number by its own valueOf or [Symbol.toPrimitive], as an ordinary class is (#2437). All three read one thing's
// bytes as the other's.

type Sized = { length: number };
type Tagged = { (x: number): number; tag?: string };

function size(x: Sized): number {
    return x.length;
}

function sizeOrNone(x: Sized | null): number {
    return x ? x.length : -1;
}

function sizeOptional(x?: Sized): number {
    return x ? x.length : -1;
}

function count(x: { readonly length: int }): int {
    return x.length;
}

function lengths() {
    const list: number[] = [1];
    list.push(2);
    let text = "ab";
    text += list.length;
    assert(size(list) == 2 && size([1, 2, 3]) == 3 && size([]) == 0, "arrays");
    assert(size(text) == 3 && size("") == 0 && size("abcd") == 4, "strings");
    assert(sizeOrNone(text) == 3 && sizeOrNone(list) == 2 && sizeOrNone(null) == -1, "or null");
    assert(sizeOptional(text) == 3 && sizeOptional(list) == 2 && sizeOptional() == -1, "optional");
    assert(count(text) == 3 && count(list) == 2, "an int");

    const names = ["a" + list.length, "b"];
    const held: Sized = names;
    assert(held.length == 2 && names[0] == "a2", "a variable");
}

function apply(f: (x: number) => number, x: number): number {
    return f(x);
}

function callable() {
    const twice: Tagged = (x: number) => x * 2;
    twice.tag = "t" + 1;
    assert(apply(twice, 4) == 8 && apply(twice, 5) == 10 && twice.tag == "t1", "a callable object as a function");
}

@value
class Metres {
    constructor(public readonly n: number) {}

    valueOf(): number {
        return this.n;
    }
}

@value
class Celsius {
    constructor(public readonly n: number) {}

    [Symbol.toPrimitive](hint: string): number {
        return this.n + 0.5;
    }
}

function values() {
    const m = new Metres(5);
    const c = new Celsius(20);
    assert(+m == 5 && <number>m == 5, "valueOf");
    assert(+c == 20.5 && <number>c == 20.5, "toPrimitive");
}

function main() {
    lengths();
    callable();
    values();
    print("done.");
}
