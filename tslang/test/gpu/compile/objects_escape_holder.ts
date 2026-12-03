// A kernel that keeps an object it made in an object on its stack, then stores what it reads back into an object the
// launch gave it: refused, as storing it there straight is
class Node {
    next: Node | null = null;
    value: number = 0;
}

class Holder {
    n: Node | null = null;
}

@kernel
function k(i: int, nodes: Node[]) {
    const h = new Holder();
    h.n = new Node();
    const m = h.n;
    if (m) nodes[i].next = m;
}

function main() {
    const nodes: Node[] = [new Node(), new Node()];
    gpuLaunch(k, 2, nodes);
}
