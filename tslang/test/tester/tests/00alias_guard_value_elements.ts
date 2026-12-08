// Alias-tag guard (GitHub #1144 part b): a field of an array element written next to reads of the whole
// element. A field access inside an element is element memory, never an object field.

function tupleLoop(ts: [number, number][], n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        ts[i][0] = ts[i][1] + 1;
        const copy = ts[i];
        s += copy[0] + copy[1];
    }

    return s;
}

type Bumper = { x: number, bump(): void };

function literalLoop(ps: Bumper[], n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        ps[i].bump();
        s += ps[i].x;
    }

    return s;
}

function main() {
    const ts: [number, number][] = [[0, 1], [0, 2], [0, 3]];
    assert(tupleLoop(ts, 3) == 15, "each tuple (y + 1, y) summed");
    assert(ts[0][0] == 2 && ts[2][0] == 4, "tuple fields written in place");

    const ps: Bumper[] = [];
    for (let i = 0; i < 3; i++) {
        // <number>: an int field read through a number type is TSLANG 268
        ps.push({ x: <number>i, bump() { this.x = this.x + 10; } });
    }

    assert(literalLoop(ps, 3) == 33, "each literal bumped by 10 before it is read");
    assert(ps[1].x == 11, "the bump stays");

    print("done.");
}
