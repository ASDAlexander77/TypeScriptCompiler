// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md R1 as revised): a launch whose kernel changes which
// object a field holds may free the field's old object at its copy back, so a borrow of that field read before it is
// not used after it ("'held' borrows 'slots[].item' but is used here after it may be released or overwritten").
class Item {
    v: number;
    constructor(v: number) { this.v = v; }
}

class Slot {
    item: Item | null;
    constructor(v: number) { this.item = new Item(v); }
}

@kernel
function drop(i: int, slots: Slot[]) {
    slots[i].item = null;
}

function main() {
    const slots: Slot[] = [new Slot(1), new Slot(2)];
    const held = slots[0].item;
    gpuLaunch(drop, 2, slots);
    print(held ? held.v : -1);
}
