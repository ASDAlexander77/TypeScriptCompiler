// everyday classes over the default library
// `new Map<K, V>()` in a class whose type parameters are K and V (#1753)
class Cache<K, V> {
    private m = new Map<K, V>();

    constructor(private cap: number) {
    }

    put(k: K, v: V) {
        this.m.set(k, v);
        return this.m.size <= this.cap;
    }

    has(k: K) {
        return this.m.has(k);
    }
}

// a parameter property made with `new` of an earlier parameter (#1756)
class Grid {
    constructor(readonly rows: number, private cells = new Array<string>(rows), private raw = new Float64Array(rows * 2)) {
    }

    size() {
        return this.cells.length + this.raw.length;
    }
}

function main() {
    const c = new Cache<string, number>(1);
    assert(c.put("a", 1) && c.has("a") && !c.has("b") && !c.put("b", 2), "cache");
    assert(new Grid(3).size() == 9, "parameter properties");

    print("done.");
}
