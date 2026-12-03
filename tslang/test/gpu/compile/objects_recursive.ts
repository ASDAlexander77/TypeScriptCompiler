// A kernel that makes objects in a function that calls itself, as deep as the thread's index says: its copies are
// inlined, 16 calls deep (a kernel's objects are made in its functions inlined); deeper is a fault
class Box {
    constructor(public value: number) {}
}

function deep(n: int): Box {
    return n <= 0 ? new Box(0) : new Box(deep(n - 1).value + 1);
}

@kernel
function k(i: int, out: number[]) {
    out[i] = deep(i).value;
}

function main() {
    const out: number[] = [0, 0];
    gpuLaunch(k, 2, out);
}
