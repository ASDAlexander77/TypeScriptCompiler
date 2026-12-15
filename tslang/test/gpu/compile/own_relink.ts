// -mm=own (docs/superpowers/specs/2026-12-14-gpu-own-design.md R1 as revised, USER RULING): a kernel may change which
// object a field of the launch's objects holds - here `= null` - and the copy back frees what no field holds any
// longer (GpuRuntime.c's gpuRelinksOwn). The CPU's code is own's: each node made and pushed, its field owning its next.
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
