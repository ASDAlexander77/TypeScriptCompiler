// Counting what kernels do to array fields under -mm=rc: swaps, moves (the old array dropped), arrays of objects,
// a base class's array field in a subclass's object.
class Item {
    v: number;
    constructor(v: number) { this.v = v; }
}

class Box {
    xs: number[];
    items: Item[];
    constructor(v: number) {
        this.xs = [];
        for (let i = 0; i < 512; i++) this.xs.push(v); // 4 KB each, so a leak shows
        this.items = [new Item(v), new Item(v + 1)];
    }
}

class Tagged extends Box {
    tag: number;
    constructor(v: number) { super(v); this.tag = v; }
}

@kernel
function swapXs(i: int, bs: Box[]) {
    const n = bs.length;
    if (i % 2 == 0 && i + 1 < n) {
        const t = bs[i].xs;
        bs[i].xs = bs[i + 1].xs;
        bs[i + 1].xs = t;
    }
}

@kernel
function shareXs(i: int, bs: Box[]) {
    // every box takes box 0's array: the others are dropped
    if (i > 0) bs[i].xs = bs[0].xs;
}

@kernel
function swapItems(i: int, bs: Box[]) {
    const n = bs.length;
    if (i % 2 == 0 && i + 1 < n) {
        const t = bs[i].items;
        bs[i].items = bs[i + 1].items;
        bs[i + 1].items = t;
    }
}

function churn(): number {
    let s: number = 0;
    for (let k = 0; k < 64; k++) {
        const junk: number[] = [];
        for (let j = 0; j < 512; j++) junk.push(-1);
        s += junk[0];
    }
    return s;
}

function round(r: int): number {
    let bad = 0;
    const bs: Box[] = [];
    for (let i = 0; i < 32; i++) bs.push(i % 3 == 0 ? new Tagged(i) : new Box(i));

    gpuLaunch(swapXs, 32, bs);
    churn();
    for (let i = 0; i < 32; i++) {
        const want = i % 2 == 0 ? i + 1 : i - 1;
        if (bs[i].xs.length != 512 || bs[i].xs[0] != want || bs[i].xs[511] != want) bad++;
    }

    gpuLaunch(swapItems, 32, bs);
    churn();
    for (let i = 0; i < 32; i++) {
        const want = i % 2 == 0 ? i + 1 : i - 1;
        if (bs[i].items.length != 2 || bs[i].items[0].v != want || bs[i].items[1].v != want + 1) bad++;
    }

    gpuLaunch(shareXs, 32, bs);
    churn();
    for (let i = 0; i < 32; i++) if (bs[i].xs[0] != 1 || bs[i].xs.length != 512) bad++;
    bs[5].xs[3] = 42;
    if (bs[0].xs[3] != 42) bad++;
    return bad;
}

function main() {
    let bad = 0;
    for (let r = 0; r < 300; r++) bad += round(r);
    print("array fields bad =", bad);
}
