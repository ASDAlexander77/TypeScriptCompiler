// gpu_array_fields_rc.ts under -mm=own (docs/gpu.md's own section): kernels that swap array fields - arrays of numbers
// and of objects, a base class's field in a subclass's object - with own's destructuring exchange; the copy back checks
// each array has one owner. rc's `shareXs` (every box takes box 0's array) gives an array a second owner, which own
// cannot do, so it is left out. Each Box holds 4 KB, so a leak shows in 300 rounds.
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
        [bs[i].xs, bs[i + 1].xs] = [bs[i + 1].xs, bs[i].xs];
    }
}

@kernel
function swapItems(i: int, bs: Box[]) {
    const n = bs.length;
    if (i % 2 == 0 && i + 1 < n) {
        [bs[i].items, bs[i + 1].items] = [bs[i + 1].items, bs[i].items];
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

    // swapped back: each box has its own array again
    gpuLaunch(swapXs, 32, bs);
    churn();
    for (let i = 0; i < 32; i++) if (bs[i].xs[0] != i || bs[i].xs.length != 512) bad++;
    return bad;
}

function main() {
    let bad = 0;
    for (let r = 0; r < 300; r++) bad += round(r);
    print("array fields bad =", bad);
}
