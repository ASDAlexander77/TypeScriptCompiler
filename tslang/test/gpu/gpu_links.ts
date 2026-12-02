// Class objects that point to other objects, given to a kernel (docs/gpu.md): the objects their fields reach go to
// the GPU too, each once (a ring of them included), the fields there point at the GPU's copies, and a field a
// kernel changes (`a.next = b`, `a.next = null`) holds the CPU's object again when it comes back. Inside gpuBatch
// the linked objects stay on the GPU as the others do. Needs a GPU and its driver, so it is not part of the test
// suite (test/gpu/CMakeLists.txt compiles kernels on these). It prints:
//
//   links: ok
//
//   tslang --emit=exe gpu_links.ts -o gpu_links.exe     (or tslang --emit=jit gpu_links.ts)

class Node {
    value: number;
    next: Node | null = null;
    seen: int = 0;

    constructor(value: number) {
        this.value = value;
    }
}

class Big extends Node {
    extra: number = 100;
}

class Chain {
    head: Node;
    total: number = 0;

    constructor(head: Node) {
        this.head = head;
    }
}

// each thread: the sum of its chain (not in the array: reached through the links), and it marks the nodes
@kernel
function sum(i: int, chains: Chain[]) {
    const chain = chains[i];
    let node = chain.head;
    let total: number = 0;
    let steps = 0;
    while (steps < 5) {
        total = total + node.value;
        node.seen = node.seen + 1;
        const next = node.next;
        if (!next) {
            break;
        }
        node = next;
        steps++;
    }
    chain.total = total;
}

// each thread: its chain's head skips its second node, and its last node's link goes
@kernel
function relink(i: int, chains: Chain[]) {
    const head = chains[i].head;
    const second = head.next;
    if (second) {
        head.next = second.next;
        second.next = null;
    }
}

// a ring: each node adds the next one's value to its own
@kernel
function ring(i: int, nodes: Node[]) {
    const next = nodes[i].next;
    if (next) {
        nodes[i].seen = nodes[i].seen + 1;
        nodes[i].value = nodes[i].value + next.value * 0;
    }
}

function chains(n: int): Chain[] {
    const all: Chain[] = [];
    for (let i = 0; i < n; i++) {
        // a chain of 4: i, i + 1, i + 2 (a Big), i + 3
        const d = new Node(i + 3);
        const c = new Big(i + 2);
        c.next = d;
        const b = new Node(i + 1);
        b.next = c;
        const a = new Node(i);
        a.next = b;
        all.push(new Chain(a));
    }

    return all;
}

function check(all: Chain[], what: string): int {
    let wrong = 0;
    for (let i = 0; i < all.length; i++) {
        const chain = all[i];
        // after relink: a -> c -> d (b alone)
        const a = chain.head;
        const c = a.next;
        const d = c ? c.next : null;
        const ok = chain.total == 4 * i + 6 && c != null && d != null && d.next == null && a.seen == 1 &&
                   c.value == i + 2 && c.seen == 1 && (c as Big).extra == 100 && d.value == i + 3 && d.seen == 1;
        if (!ok) {
            if (wrong < 3) {
                print(what, "chain", i, "total", chain.total, "a.seen", a.seen);
            }
            wrong++;
        }
    }

    return wrong;
}

function main() {
    let wrong = 0;

    // a launch: the chains' nodes go with them; relink is seen by the CPU as its own objects
    const gpu = chains(100);
    const seconds: Node[] = [];
    for (let i = 0; i < gpu.length; i++) {
        seconds.push(gpu[i].head.next as Node);
    }
    gpuLaunch(sum, gpu.length, gpu);
    gpuLaunch(relink, gpu.length, gpu);
    for (let i = 0; i < gpu.length; i++) {
        const a = gpu[i].head;
        // a's link is now the third node, the CPU's own object
        if (a.next == null || a.next == seconds[i] || seconds[i].next != null) {
            wrong++;
        }
    }
    wrong += check(gpu, "launch");

    // in a batch: the same, the nodes kept between the launches
    const kept = chains(100);
    gpuBatch(() => {
        gpuLaunch(sum, kept.length, kept);
        gpuLaunch(relink, kept.length, kept);
    });
    wrong += check(kept, "batch");

    // a ring of 64: every node reached from the first, each once
    const nodes: Node[] = [];
    for (let i = 0; i < 64; i++) {
        nodes.push(new Node(i));
    }
    for (let i = 0; i < 64; i++) {
        nodes[i].next = nodes[(i + 1) % 64];
    }
    gpuLaunch(ring, 1, nodes.slice(0, 1));
    gpuLaunch(ring, nodes.length, nodes);
    for (let i = 0; i < 64; i++) {
        if (nodes[i].next != nodes[(i + 1) % 64] || nodes[i].seen != (i == 0 ? 2 : 1)) {
            if (wrong < 5) {
                print("ring", i, nodes[i].seen);
            }
            wrong++;
        }
    }

    print(wrong == 0 ? "links: ok" : "links: wrong " + wrong);
}
