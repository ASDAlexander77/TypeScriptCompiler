// A function whose return type is declared has no discovery-pass body (cheap dry runs 1a-ii), so Bag<number> is
// first instantiated by the real pass. Its method `copy()`, with no declared return type, is dry run then, and makes
// a Bag<V> itself: that instantiation finishes the class and makes its vtable inside the dry run, whose globals map
// scope goes with it, and the vtable was made again after it: "redefinition of symbol named 'Bag<!ts.number>..vtbl'".
// The default library's Set (`difference`) did the same (test-*-dry-runs-set-in-declared-function).
class Bag<V> {
    items: V[] = [];

    add(v: V) {
        this.items.push(v);
        return this;
    }

    copy() {
        const r = new Bag<V>();
        for (const v of this.items) r.add(v);
        return r;
    }

    get size() {
        return this.items.length;
    }
}

function copiedSize(i: number): number {
    return new Bag<number>().add(i).add(i + 1).copy().size;
}

function main() {
    assert(copiedSize(1) == 2);
    print("done.");
}
