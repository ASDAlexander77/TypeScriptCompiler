// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md R1, USER RULING): a kernel that changes which object
// a field of the launch's objects holds is an error - a field owns what it holds, and a kernel cannot move one. The
// CPU's code is own's: each node made and pushed, its field owning its next.
class Node {
    v: number;
    next: Node | null = null;
    constructor(v: number) { this.v = v; }
}

@kernel
function unlink(i: int, nodes: Node[]) {
    nodes[i].v = nodes[i].v * 2;
    nodes[i].next = null;
}

function main() {
    const nodes: Node[] = [];
    for (let i = 0; i < 8; i++) nodes.push(new Node(i));
    gpuLaunch(unlink, 8, nodes);
    print(nodes[3].v);
}
