// a function that calls itself and makes objects, called deeper than its copies on the GPU go (16 calls)
class Box {
    constructor(public value: number) {}
}

function deep(n: int): Box {
    return n <= 0 ? new Box(0) : new Box(deep(n - 1).value + 1);
}

@kernel
function k(i: int, a: number[]) {
    a[i] = deep(i * 10).value;
}

function main() {
    const a: number[] = [0, 0, 0, 0];
    print("before");
    gpuLaunch(k, 4, a);
    print("after");
}
