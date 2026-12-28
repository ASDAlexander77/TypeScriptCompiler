// A local thrown inside the block it is declared in, caught there, and used after the `catch`: the `throw` and the `return`
// each took its one reference, and -mm=rc freed it twice (#2643). -mm=own refuses it: it would have two owners.

let n = 0;

class Box {
    public t: string;
    constructor(i: number) { this.t = "v" + i; }
}

function thrownAndReturned(i: number): Box {
    const o = new Box(i);
    try {
        if (i % 2) throw o;
    } catch (e: Box) {
        n += e.t.length;
    }

    return o;
}

function main() {
    for (let i = 0; i < 6; i++) {
        const b = thrownAndReturned(i);
        const other = new Box(50 + i);
        assert(b.t == "v" + i, "thrown and returned");
        assert(other.t == "v" + (50 + i), "made after it");
    }

    assert(n == 6, "caught");
    print("done.");
}
