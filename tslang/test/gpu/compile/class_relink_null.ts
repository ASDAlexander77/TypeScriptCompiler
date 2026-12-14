// -mm=rc: a kernel that sets a reference field to null gives up the reference the field held, uncounted on the GPU
class Node {
    v: number = 0;
    next: Node | null = null;
}

@kernel
function k(i: int, nodes: Node[]) {
    nodes[i].next = null;
}

function main() {
    const nodes: Node[] = [new Node(), new Node()];
    nodes[1].next = nodes[0];
    gpuLaunch(k, 2, nodes);
}
