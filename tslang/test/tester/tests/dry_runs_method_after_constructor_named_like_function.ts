// A constructor that calls a method the class declares after it, whose name is also a function of the library
// (`set`: Reflect.set, called on an object): the method, not that function. `main` has no `return <value>`, so it has
// no discovery-pass body (cheap dry runs) and the class is first made by the real pass, the constructor before
// the method: the call found no `set` of the class yet and took the library's (WeakMap's constructor from entries
// made an empty map).
class Table<K, V> {
    n = 0;

    constructor(entries: [K, V][]) {
        for (const [key, value] of entries) {
            this.set(key, value);
        }
    }

    set(key: K, value: V) {
        this.n += 100;
    }
}

function main() {
    assert(new Table<number, number>([[1, 1], [2, 2]]).n == 200);
    print("done.");
}
