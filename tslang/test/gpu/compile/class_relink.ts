// a kernel that stores a reference into a field of an object the launch gave it: under gc the field comes back and
// the collector sees it; -mm=rc refuses it (the GPU has no counts, so the object it names would be freed while the
// field holds it)
class Node {
    v: number = 0;
    next: Node | null = null;
}

@kernel
function k(i: int, nodes: Node[]) {
    nodes[i].next = nodes[0];
}

function main() {
    const nodes: Node[] = [new Node(), new Node()];
    gpuLaunch(k, 2, nodes);
}
