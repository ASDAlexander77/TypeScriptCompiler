// A kernel that stores an object it made into an object the launch gave it: refused (it lives only on the thread)
class Node {
    next: Node | null = null;
    value: number = 0;
}

@kernel
function k(i: int, nodes: Node[]) {
    const made = new Node();
    made.value = i;
    nodes[i].next = made;
}

function main() {
    const nodes: Node[] = [new Node(), new Node()];
    gpuLaunch(k, 2, nodes);
}
