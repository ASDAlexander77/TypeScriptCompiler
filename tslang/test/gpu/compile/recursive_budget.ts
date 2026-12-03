// A function that makes objects and calls itself twice, as deep as the thread's index says: its copies, inlined 16
// calls deep, double at each, and are too many (an error that says how to write it instead)
class Box {
    constructor(public value: number) {}
}

function tree(n: int): Box {
    return n <= 0 ? new Box(1) : new Box(tree(n - 1).value + tree(n - 2).value);
}

@kernel
function k(i: int, out: number[]) {
    out[i] = tree(i).value;
}

function main() {
    const out: number[] = [0, 0];
    gpuLaunch(k, 2, out);
}
