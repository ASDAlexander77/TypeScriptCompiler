// TSLANG 225: one string put into a tuple twice, in every memory model. Under -mm=own the tuple owns each of its fields,
// and its release gave the one string back twice - a double free: a generator yielding `<[V, V]>[value, value]` (a
// Set's entries()) hung or crashed at exit, and `const p = <[string, string]>[s, s]` freed `s` twice. Each repeat is
// a copy of its own now.
class Bag {
    items: string[] = [];

    @borrows("this")
    *pairs() {
        for (let i = 0; i < this.items.length; i++) {
            const value = this.items[i];
            yield <[string, string]>[value, value];
        }
    }
}

class Junk {
    constructor(public s: string) {}
}

function churn() {
    const junk: Junk[] = [];
    for (let i = 0; i < 64; i++) {
        junk.push(new Junk("j" + i));
    }
}

function twice(k: number): number {
    const s = "s" + k;
    const p = <[string, string]>[s, s];
    churn();
    return p[0].length + p[1].length;
}

function main() {
    let total: number = 0;
    for (let k = 0; k < 100; k++) {
        const b = new Bag();
        b.items.push("a" + k);
        b.items.push("b" + k);
        for (const [x, y] of b.pairs()) {
            assert(x == y, "the same value");
            total += x.length + y.length;
        }

        for (const e of b.pairs()) {
            total += e[0].length + e[1].length;
        }

        total += twice(k);
    }

    print(total);
    assert(total == 2900, "the total");
    print("done.");
}
