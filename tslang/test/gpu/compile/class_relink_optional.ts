// -mm=rc: an optional field's reference, stored with whether it is there, is a reference too
class Node {
    v: number = 0;
    next?: Node;
}

@kernel
function k(i: int, nodes: Node[]) {
    nodes[i].next = nodes[0];
}

function main() {
    const nodes: Node[] = [new Node(), new Node()];
    gpuLaunch(k, 2, nodes);
}
