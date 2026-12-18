// #1843: a `Shape` that holds a `Big` (an interface extending it) calls through `Big`'s vtable, which no vtable of
// `Shape` shows: the methods of `Shape`'s vtables are not all a call through it may run. Here `Huge.area`, reached
// only that way, pops its own object out of the global array it is read from and then reads `this`: under rc the
// caller still holds the object across the call. `Sq`s are allocated right after, so a freed block is reused at once.
interface Shape {
    area(): number;
}

interface Big extends Shape {
    more(): number;
}

class Sq implements Shape {
    constructor(public s: number) {}
    area(): number {
        return this.s * this.s;
    }
}

class Huge implements Big {
    constructor(public s: number, public pad: number[]) {}
    area(): number {
        G.pop();
        for (let k = 0; k < 64; k++) G.push(new Sq(999));
        for (let k = 0; k < 64; k++) G.pop();
        return this.s + this.pad.length;
    }
    more(): number {
        return 1;
    }
}

let G: Shape[] = [];

function last(shapes: Shape[]): number {
    return shapes[shapes.length - 1].area();
}

function main() {
    let total: number = 0;
    for (let i = 0; i < 1000; i++) {
        const b: Big = new Huge(i, [1, 2, 3]);
        G.push(b);
        total += last(G);
    }
    assert(total == 502500, "Huge.area");
    print("done.");
}
