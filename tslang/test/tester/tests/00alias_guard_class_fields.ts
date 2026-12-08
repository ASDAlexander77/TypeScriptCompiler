// Alias-tag guard (GitHub #1144 part b): class fields written in the same loop as array elements, and an
// array held in a field and pushed to inside the loop.

class Particle {
    constructor(public x: number, public v: number) {}
}

function moveAll(ps: Particle[], xs: number[], n: int) {
    for (let i = 0; i < n; i++) {
        ps[i].x += ps[i].v;
        xs[i] = ps[i].x;
    }
}

class Holder {
    items: number[] = [];
}

function pushLoop(h: Holder, n: int): number {
    let s = 0.0;
    for (let i = 0; i < n; i++) {
        h.items.push(i);
        h.items[i] = h.items[i] * 2;
        s += h.items.length;
    }

    return s;
}

function main() {
    const ps: Particle[] = [new Particle(1, 10), new Particle(2, 20), new Particle(3, 30)];
    const xs: number[] = [0, 0, 0];
    moveAll(ps, xs, 3);
    assert(xs[0] == 11 && xs[1] == 22 && xs[2] == 33, "positions read back after the move");
    assert(ps[2].x == 33, "the field keeps the move");

    const h = new Holder();
    assert(pushLoop(h, 4) == 10, "length seen after each push: 1 + 2 + 3 + 4");
    assert(h.items[3] == 6 && h.items.length == 4, "pushed then doubled");

    print("done.");
}
