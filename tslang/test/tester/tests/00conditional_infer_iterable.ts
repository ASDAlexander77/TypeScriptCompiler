// an array, a string and a generator extend an iterator interface by their element:
// `C extends Iterable<infer E> ? E : never` (#1910)
interface Iterable<T> {
    next: () => { value: T, done: boolean };
}

type ElementOf<C> = C extends Iterable<infer E> ? E : never;

function allOf<C, T = ElementOf<C>>(values: C): T[] {
    const results: T[] = [];
    for (const value of values) {
        results.push(value);
    }

    return results;
}

function* gen() {
    yield 1;
    yield 2;
}

function main() {
    const n: ElementOf<number[]> = 1.5;
    const s: ElementOf<string> = "s";
    assert(n == 1.5 && s == "s", "element types");

    const r = allOf([10, 20, 30]);
    assert(r.length == 3 && r[1] + 1 == 21, "an array");
    assert(allOf(gen()).length == 2, "a generator");
    assert(allOf("abc").length == 3, "a string");

    print("done.");
}
