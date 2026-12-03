// a class object whose field holds another (`next: Node | null`): the runtime is given the field's offset (16:
// after the vtable's pointer and value) to follow it, and the kernel reads through it
class Node {
    value: number = 1;
    next: Node | null = null;
}

@kernel
function k(i: int, nodes: Node[]) {
    const next = nodes[i].next;
    if (next) {
        nodes[i].value = next.value;
    }
}

function main() {
    const a = new Node();
    const b = new Node();
    a.next = b;
    gpuLaunch(k, 1, [a]);
}
