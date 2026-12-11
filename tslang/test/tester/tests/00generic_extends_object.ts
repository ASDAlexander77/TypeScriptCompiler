// a class's instance, an interface, an array and an object satisfy a type parameter's `extends object` (#1210)
class Key {
    constructor(public id: number) {}
}

interface Named {
    name: string;
}

function tag<K extends object>(key: K): number {
    return 1;
}

function same<K extends object>(a: K, b: K): boolean {
    return a === b;
}

function main() {
    const k = new Key(1);
    assert(tag(k) == 1 && tag<Key>(k) == 1, "a class's instance");

    const n: Named = { name: "n" };
    assert(tag(n) == 1, "an interface");

    assert(tag([1, 2, 3]) == 1, "an array");
    assert(tag({ a: 1 }) == 1, "an object");

    assert(same(k, k) && !same(k, new Key(1)), "compared by identity");

    print("done.");
}
