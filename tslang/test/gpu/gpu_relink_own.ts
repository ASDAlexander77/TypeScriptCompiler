// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md, R1 as revised): a kernel may change which object a
// field of the launch's objects holds, as own's code on the CPU may - `= null`, a swap (`[a.f, b.f] = [b.f, a.f]`), a
// move through a local (`[t, a.f] = [a.f, t]`). The copy back checks that each object has one owner still, and frees
// what no field holds any longer. The same steps on the CPU give what the GPU must; a loop of rounds shows a leak or
// a double free. Needs a GPU and its driver.
//
//   tslang --emit=exe -mm=own gpu_relink_own.ts -o gpu_relink_own.exe

class Item {
    v: number;
    constructor(v: number) {
        this.v = v;
    }
}

class Slot {
    id: number;
    item: Item | null;
    constructor(id: number, v: number) {
        this.id = id;
        this.item = new Item(v);
    }
}

// thread i: slot i's item goes (null); the item of slot i + 1 when i is a multiple of 4
@kernel
function drop(i: int, slots: Slot[]) {
    if (i % 4 == 0) {
        slots[i].item = null;
    }
}

// pairs swap their items: 0 and 1, 2 and 3, ...
@kernel
function swapPairs(i: int, slots: Slot[]) {
    if (i % 2 == 0 && i + 1 < slots.length) {
        [slots[i].item, slots[i + 1].item] = [slots[i + 1].item, slots[i].item];
    }
}

// thread i of each 3: the item of slot i + 2 moves to slot i (whose old one goes), slot i + 2 left empty
@kernel
function moveDown(i: int, slots: Slot[]) {
    if (i % 3 == 0 && i + 2 < slots.length) {
        let taken: Item | null = null;
        [taken, slots[i + 2].item] = [slots[i + 2].item, taken];
        [slots[i].item, taken] = [taken, slots[i].item];
    }
}

function cpuDrop(slots: Slot[]) {
    for (let i = 0; i < slots.length; i++) {
        if (i % 4 == 0) {
            slots[i].item = null;
        }
    }
}

function cpuSwapPairs(slots: Slot[]) {
    for (let i = 0; i + 1 < slots.length; i += 2) {
        [slots[i].item, slots[i + 1].item] = [slots[i + 1].item, slots[i].item];
    }
}

function cpuMoveDown(slots: Slot[]) {
    for (let i = 0; i + 2 < slots.length; i += 3) {
        let taken: Item | null = null;
        [taken, slots[i + 2].item] = [slots[i + 2].item, taken];
        [slots[i].item, taken] = [taken, slots[i].item];
    }
}

function make(n: int): Slot[] {
    const slots: Slot[] = [];
    for (let i = 0; i < n; i++) {
        slots.push(new Slot(i, i * 10));
    }

    return slots;
}

function sum(slots: Slot[]): number {
    let total: number = 0;
    for (let i = 0; i < slots.length; i++) {
        const item = slots[i].item;
        total += item ? item.v * (i + 1) : -(i + 1);
    }

    return total;
}

function main() {
    const n: int = 30;
    let bad = 0;
    for (let round = 0; round < 2000; round++) {
        const gpu = make(n);
        const cpu = make(n);
        gpuLaunch(drop, n, gpu);
        cpuDrop(cpu);
        gpuLaunch(swapPairs, n, gpu);
        cpuSwapPairs(cpu);
        gpuLaunch(moveDown, n, gpu);
        cpuMoveDown(cpu);
        if (sum(gpu) != sum(cpu)) {
            bad++;
        }

        if (round == 0) {
            print("gpu", sum(gpu), "cpu", sum(cpu));
        }
    }

    print("bad", bad);
    assert(bad == 0);
    print("done.");
}
