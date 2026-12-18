// #1843: under rc a call through an interface holds its object only where one of the interface's methods may free
// it. Here they do: `Big.take` pops the element it was called on out of the global array, and `Reset.take` replaces
// the array, then each reads `this`. The caller reads the object out of the array it is given, and holds it across
// the call. `Small`s are allocated right after, so a freed block would be reused at once.
interface Item {
    take(): number;
}

class Big implements Item {
    constructor(public v: number, public pad: number[]) {}
    take(): number {
        G.pop();
        for (let k = 0; k < 64; k++) G.push(new Small(999));
        for (let k = 0; k < 64; k++) G.pop();
        return this.v + this.pad.length;
    }
}

class Reset implements Item {
    constructor(public v: number, public pad: number[]) {}
    take(): number {
        G = [];
        for (let k = 0; k < 64; k++) G.push(new Small(999));
        G = [];
        return this.v + this.pad.length;
    }
}

class Small implements Item {
    constructor(public v: number) {}
    take(): number {
        return this.v;
    }
}

let G: Item[] = [];

function last(items: Item[]): number {
    return items[items.length - 1].take();
}

function main() {
    let total: number = 0;
    for (let i = 0; i < 1000; i++) {
        G.push(new Big(i, [1, 2, 3]));
        total += last(G);
    }
    assert(total == 502500, "Big.take");

    let total2: number = 0;
    for (let i = 0; i < 1000; i++) {
        G.push(new Reset(i, [1, 2]));
        total2 += last(G);
    }
    assert(total2 == 501500, "Reset.take");

    print("done.");
}
