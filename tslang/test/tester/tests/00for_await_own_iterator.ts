// A `for await` left early calls the return() of the program's iterator (#2671), and a list walked through a narrowed field
// (#2670). Not under -mm=own, which takes neither `return this` nor `o.l = o.l.next`.

let log = "";

interface Link2 { v: number; next: Link2 | null; }

function sameKind(o: { l: Link2 | null }): number {
    let r = 0;
    while (o.l !== null) {
        r += o.l.v;
        o.l = o.l.next;
    }

    return r;
}

class Counter {
    n = 0;

    [Symbol.asyncIterator]() {
        return this;
    }

    async next() {
        this.n++;
        return { value: this.n, done: this.n > 5 };
    }

    async return() {
        log += "r" + this.n;
        return { value: 0, done: true };
    }
}

async function ownIterator() {
    for await (const x of new Counter()) {
        if (x == 3) {
            break;
        }
    }

    for await (const x of new Counter()) {
    }
}

async function check() {
    assert(sameKind({ l: { v: 1, next: { v: 2, next: null } } }) == 3, "of the same kind");
    await ownIterator();
    assert(log == "r3", "an iterator of the program's");
    print("done.");
}

function main() {
    check();
}
