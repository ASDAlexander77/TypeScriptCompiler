// A kernel that chains objects it makes in a loop, each holding the one before: refused (each has one slot)
class Node {
    constructor(public value: number, public next: Node | null) {}
}

@kernel
function k(i: int, out: number[]) {
    let head: Node | null = null;
    for (let j = 0; j < 4; j++) {
        head = new Node(j, head);
    }
    out[i] = head ? head.value : 0;
}

function main() {
    const out: number[] = [0, 0];
    gpuLaunch(k, 2, out);
}
