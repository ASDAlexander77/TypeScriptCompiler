// A generator method's local is a field of its state object. A generic class first made inside a function that has a
// local of the same name (`value` in `logged`) must not see that local: it renamed the field in the pass that lays
// the state out but not in the one that generates the body, and under -mm=own the state then released a string it
// only borrowed.
class Bag<V> {
    items: V[] = [];

    add(v: V) {
        this.items.push(v);
    }

    @borrows("this")
    private *iter() {
        for (let i = 0; i < this.items.length; i++) {
            const value = this.items[i];
            yield value;
        }
    }

    @borrows("this")
    [Symbol.iterator]() {
        return this.iter();
    }
}

function joined(i: number): string {
    const b = new Bag<string>();
    b.add("s" + i);
    b.add("t" + i);
    let text = "";
    for (const s of b) {
        text += s;
    }

    return text;
}

function logged(i: number) {
    const value = "x" + i;
    const b = new Bag<string>();
    b.add("u" + i);
    for (const s of b) {
        print(s, value);
    }
}

function main() {
    logged(1);

    let total: number = 0;
    for (let i = 0; i < 20000; i++) {
        total += joined(i).length;
    }

    assert(total > 0, "many times");
    print("done.");
}
