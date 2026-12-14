// Counting what kernels relink under -mm=rc, each launch inside gpuBatch: moves, swaps, drops, and an array of objects a field holds.
class Item {
    v: number;
    big: number[];
    constructor(v: number) {
        this.v = v;
        this.big = [];
        this.big.length = 1024; // 8 KB each, so a leak shows
    }
}

class Pair {
    a: Item | null;
    b: Item | null;
    constructor(a: Item | null, b: Item | null) {
        this.a = a;
        this.b = b;
    }
}

class Shelf {
    items: Item[];
    constructor(n: int) {
        this.items = [];
        for (let i = 0; i < n; i++) this.items.push(new Item(i));
    }
}

@kernel
function move(i: int, ps: Pair[]) {
    // the only reference to a's item moves to b; b's item is dropped
    ps[i].b = ps[i].a;
    ps[i].a = null;
}

@kernel
function swap(i: int, ps: Pair[]) {
    const t = ps[i].a;
    ps[i].a = ps[i].b;
    ps[i].b = t;
}

@kernel
function drop(i: int, ps: Pair[]) {
    ps[i].a = null;
    ps[i].b = null;
}

@kernel
function rotate(i: int, shelves: Shelf[]) {
    const s = shelves[i];
    const first = s.items[0];
    s.items[0] = s.items[1];
    s.items[1] = s.items[2];
    s.items[2] = first;
}

function churn(): number {
    // reuse freed memory: an item freed too early would now read as one of these
    let s: number = 0;
    for (let k = 0; k < 200; k++) {
        const junk = new Item(-1000 - k);
        s += junk.v;
    }
    return s;
}

function round(r: int): number {
    const n = 64;
    const ps: Pair[] = [];
    for (let i = 0; i < n; i++) ps.push(new Pair(new Item(i), new Item(100 + i)));

    gpuBatch(() => { gpuLaunch(move, n, ps); });
    churn();
    let bad = 0;
    for (let i = 0; i < n; i++) {
        if (ps[i].a !== null) bad++;
        if (ps[i].b === null || ps[i].b!.v !== i || ps[i].b!.big.length !== 1024) bad++;
    }

    gpuBatch(() => { gpuLaunch(swap, n, ps); });
    churn();
    for (let i = 0; i < n; i++) {
        if (ps[i].b !== null) bad++;
        if (ps[i].a === null || ps[i].a!.v !== i) bad++;
    }

    gpuBatch(() => { gpuLaunch(drop, n, ps); });
    churn();
    for (let i = 0; i < n; i++) if (ps[i].a !== null || ps[i].b !== null) bad++;

    const shelves: Shelf[] = [];
    for (let i = 0; i < 16; i++) shelves.push(new Shelf(3));
    gpuBatch(() => { gpuLaunch(rotate, 16, shelves); });
    churn();
    for (let i = 0; i < 16; i++) {
        const it = shelves[i].items;
        if (it[0].v !== 1 || it[1].v !== 2 || it[2].v !== 0 || it[2].big.length !== 1024) bad++;
    }
    return bad;
}

function main() {
    let bad = 0;
    for (let r = 0; r < 300; r++) bad += round(r);
    print("relink bad =", bad);
}
