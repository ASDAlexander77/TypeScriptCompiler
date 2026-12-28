// A program's own names that the code the compiler writes, and the library's generics made in the program, use as well:
// they mean JavaScript's. `const TypeError` did not compile, `const RangeError` turned a check off (#2620)

const NaN = 1;
const TypeError = 2;
const RangeError = 3;

function sumOf(Array: number): number {
    const items: any = [1, 2];
    let sum = 0;
    for (const item of items) sum += <number>item;
    return sum + Array;
}

function nameOf(f: () => void): string {
    try {
        f();
    } catch (e) {
        return e instanceof Error ? (e as Error).name : "?";
    }

    return "";
}

function main() {
    const u: any = undefined;
    const n = <number>u;
    assert(n != n, "undefined is NaN");

    const five: any = 5;
    assert(nameOf(() => { five(1); }) == "TypeError", "a call of a number");
    assert(nameOf(() => { const a = [1]; a[-1] = 2; }) == "RangeError", "a negative index");
    assert(sumOf(4) == 7, "a parameter named Array");
    assert(JSON.stringify([1, { a: 2 }]) == '[1,{"a":2}]', "a generic of the library");
    assert(NaN == 1 && TypeError == 2 && RangeError == 3, "the program's own");
    print("done.");
}
